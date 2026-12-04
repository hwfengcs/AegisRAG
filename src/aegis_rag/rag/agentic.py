"""Adaptive Agentic CRAG Controller: Query Complexity Routing, Multi-Query RRF, Retrieval Grading & Strip-and-Refine Distillation."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

from aegis_rag.privacy.rbac import AccessContext
from aegis_rag.retrieval.bm25 import multilingual_tokenize
from aegis_rag.retrieval.hybrid import HybridRetriever, RetrievalHit


class RetrievalVerdict(str, Enum):
    """Corrective RAG (CRAG) evidence quality grades."""

    CORRECT = "correct"
    AMBIGUOUS = "ambiguous"
    INCORRECT = "incorrect"


@dataclass
class AgenticTrace:
    """Observable execution trace of adaptive query routing and corrective retrieval."""

    route: str  # direct | decomposed
    sub_queries: List[str] = field(default_factory=list)
    initial_confidence: float = 0.0
    final_confidence: float = 0.0
    verdict: str = RetrievalVerdict.CORRECT.value
    corrective_pass_triggered: bool = False
    distilled_sentences: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "route": self.route,
            "sub_queries": list(self.sub_queries),
            "initial_confidence": round(self.initial_confidence, 4),
            "final_confidence": round(self.final_confidence, 4),
            "verdict": self.verdict,
            "corrective_pass_triggered": self.corrective_pass_triggered,
            "distilled_sentences": self.distilled_sentences,
        }


_SPLIT_CLAUSE_RE = re.compile(
    r"\b(?:and|versus|vs\.?|compared\s+to|as\s+well\s+as)\b|[，,;；以及和与对比]",
    re.IGNORECASE,
)
_SENTENCE_RE = re.compile(r"(?<=[。！？.!?;\n])\s*")
_STOPWORDS = {
    "what", "how", "when", "where", "which", "who", "why", "the", "are", "is", "for", "with",
    "that", "this", "from", "into", "about", "does", "do", "can", "of", "in", "on", "to", "a", "an",
    "什么", "如何", "怎么", "哪些", "是否", "关于", "的", "了", "吗", "呢", "是", "在", "和",
}


class AgenticRetrievalController:
    """Implements Adaptive Query Routing + CRAG Grading + Strip-and-Refine Evidence Distillation."""

    def __init__(
        self,
        retriever: HybridRetriever,
        *,
        correct_threshold: float = 0.42,
        ambiguous_threshold: float = 0.16,
    ) -> None:
        self.retriever = retriever
        self.correct_threshold = correct_threshold
        self.ambiguous_threshold = ambiguous_threshold

    def route_and_decompose(self, query: str) -> Tuple[str, List[str]]:
        """Classify query complexity and decompose multi-hop/comparative queries into targeted sub-queries."""
        clauses = [c.strip(" ?!。？！") for c in _SPLIT_CLAUSE_RE.split(query) if len(c.strip()) >= 8]
        # Only trigger multi-query decomposition when there are >=2 substantive semantic clauses
        if len(clauses) >= 2 and len(multilingual_tokenize(query)) >= 6:
            sub_queries = [query] + clauses[:3]
            return "decomposed", sub_queries
        return "direct", [query]

    def grade_retrieval(self, query: str, hits: List[RetrievalHit]) -> Tuple[RetrievalVerdict, float]:
        """Compute calibrated retrieval confidence combining lexical coverage, dual-index agreement & rank density."""
        if not hits:
            return RetrievalVerdict.INCORRECT, 0.0

        q_terms = {t for t in multilingual_tokenize(query) if t not in _STOPWORDS and len(t) >= 2}
        if not q_terms:
            q_terms = set(multilingual_tokenize(query))

        top_hits = hits[:3]
        combined_text = " ".join(h.content for h in top_hits)
        doc_terms = set(multilingual_tokenize(combined_text))

        # Signal 1: Query term coverage across top-3 retrieved segments
        coverage = (len(q_terms & doc_terms) / len(q_terms)) if q_terms else 0.0

        # Signal 2: Cross-index agreement (both Dense vector and Sparse BM25 independently surfaced top hits)
        dual_hits = sum(1 for h in top_hits if h.dense_rank is not None and h.sparse_rank is not None)
        agreement = dual_hits / len(top_hits)

        # Signal 3: Normalized top-1 score strength
        top_score = min(1.0, max(0.0, float(top_hits[0].score)))

        confidence = 0.55 * coverage + 0.25 * agreement + 0.20 * top_score
        if confidence >= self.correct_threshold:
            return RetrievalVerdict.CORRECT, confidence
        if confidence >= self.ambiguous_threshold:
            return RetrievalVerdict.AMBIGUOUS, confidence
        return RetrievalVerdict.INCORRECT, confidence

    def _fuse_multi_query_hits(
        self,
        hit_lists: List[List[RetrievalHit]],
        top_k: int,
        rrf_k: int = 60,
    ) -> List[RetrievalHit]:
        """Reciprocal Rank Fusion across decomposed sub-query result lists."""
        scores: Dict[str, float] = {}
        by_key: Dict[str, RetrievalHit] = {}
        for hits in hit_lists:
            for rank, hit in enumerate(hits, start=1):
                key = hit.parent_id or hit.chunk_id
                scores[key] = scores.get(key, 0.0) + 1.0 / (rrf_k + rank)
                if key not in by_key or hit.score > by_key[key].score:
                    by_key[key] = hit
        ordered = sorted(scores.items(), key=lambda pair: pair[1], reverse=True)[:top_k]
        result: List[RetrievalHit] = []
        for key, fused_score in ordered:
            base = by_key[key]
            result.append(
                RetrievalHit(
                    chunk_id=base.chunk_id,
                    filename=base.filename,
                    content=base.content,
                    score=round(fused_score, 6),
                    dense_rank=base.dense_rank,
                    sparse_rank=base.sparse_rank,
                    parent_id=base.parent_id,
                    section_path=base.section_path,
                )
            )
        return result

    def _strip_and_refine(self, query: str, hits: List[RetrievalHit], max_sentences_per_hit: int = 4) -> Tuple[List[RetrievalHit], int]:
        """CRAG knowledge distillation: extract the highest-signal sentences from ambiguous chunks."""
        q_terms = {t for t in multilingual_tokenize(query) if t not in _STOPWORDS}
        refined: List[RetrievalHit] = []
        kept_total = 0

        for hit in hits:
            sentences = [s.strip() for s in _SENTENCE_RE.split(hit.content) if len(s.strip()) >= 12]
            if len(sentences) <= max_sentences_per_hit:
                refined.append(hit)
                kept_total += len(sentences)
                continue

            scored = []
            for idx, sent in enumerate(sentences):
                s_terms = set(multilingual_tokenize(sent))
                overlap = len(q_terms & s_terms) / max(len(q_terms), 1)
                scored.append((idx, overlap, sent))

            top_sents = sorted(scored, key=lambda x: x[1], reverse=True)[:max_sentences_per_hit]
            top_sents.sort(key=lambda x: x[0])  # restore original reading order
            distilled_text = " ".join(s for _, _, s in top_sents)
            kept_total += len(top_sents)
            refined.append(
                RetrievalHit(
                    chunk_id=hit.chunk_id,
                    filename=hit.filename,
                    content=distilled_text,
                    score=hit.score,
                    dense_rank=hit.dense_rank,
                    sparse_rank=hit.sparse_rank,
                    parent_id=hit.parent_id,
                    section_path=hit.section_path,
                )
            )
        return refined, kept_total

    def execute(
        self,
        query: str,
        *,
        top_k: int = 8,
        candidate_k: int = 30,
        enable_rerank: bool = True,
        access_context: Optional[AccessContext] = None,
    ) -> Tuple[List[RetrievalHit], AgenticTrace]:
        """Run adaptive routing -> hybrid retrieval -> CRAG grading -> optional corrective pass & distillation."""
        route, sub_queries = self.route_and_decompose(query)

        if route == "decomposed":
            sub_lists = [
                self.retriever.retrieve(
                    sq,
                    top_k=top_k,
                    candidate_k=candidate_k,
                    enable_rerank=enable_rerank,
                    access_context=access_context,
                )
                for sq in sub_queries
            ]
            hits = self._fuse_multi_query_hits(sub_lists, top_k=top_k)
        else:
            hits = self.retriever.retrieve(
                query,
                top_k=top_k,
                candidate_k=candidate_k,
                enable_rerank=enable_rerank,
                access_context=access_context,
            )

        verdict, init_conf = self.grade_retrieval(query, hits)
        trace = AgenticTrace(
            route=route,
            sub_queries=sub_queries,
            initial_confidence=init_conf,
            final_confidence=init_conf,
            verdict=verdict.value,
        )

        # Corrective pass for AMBIGUOUS retrieval: expand keywords, widen candidate pool, and apply Strip-and-Refine
        if verdict == RetrievalVerdict.AMBIGUOUS:
            trace.corrective_pass_triggered = True
            salient_terms = [t for t in multilingual_tokenize(query) if t not in _STOPWORDS and len(t) >= 2]
            expanded_query = " ".join(dict.fromkeys(salient_terms)) or query
            wider_hits = self.retriever.retrieve(
                expanded_query,
                top_k=top_k,
                candidate_k=max(candidate_k * 2, 40),
                enable_rerank=enable_rerank,
                access_context=access_context,
                enable_mmr=True,
            )
            merged = self._fuse_multi_query_hits([hits, wider_hits], top_k=top_k)
            hits, kept = self._strip_and_refine(query, merged)
            final_verdict, final_conf = self.grade_retrieval(query, hits)
            trace.final_confidence = final_conf
            trace.verdict = final_verdict.value
            trace.distilled_sentences = kept

        return hits, trace
