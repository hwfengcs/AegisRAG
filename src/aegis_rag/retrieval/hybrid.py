"""Tri-Modal Hybrid Retriever: Pre-Fusion RBAC -> Dense FAISS + Sparse BM25 + Entity Graph -> 3-Way RRF -> Rerank -> MMR -> Parent Expansion."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from aegis_rag.ingestion.chunker import DocumentChunk
from aegis_rag.privacy.rbac import AccessContext
from aegis_rag.retrieval.bm25 import BM25Index
from aegis_rag.retrieval.embeddings import BaseEmbedder
from aegis_rag.retrieval.graph import EntityGraphIndex
from aegis_rag.retrieval.reranker import BaseReranker
from aegis_rag.retrieval.vector_store import PersistentVectorStore


@dataclass
class RetrievalHit:
    """Single ranked retrieval result with tri-modal diagnostic breakdown."""

    chunk_id: str
    filename: str
    content: str
    score: float
    dense_rank: Optional[int] = None
    sparse_rank: Optional[int] = None
    graph_rank: Optional[int] = None
    graph_paths: List[str] = field(default_factory=list)
    parent_id: Optional[str] = None
    section_path: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "filename": self.filename,
            "content": self.content,
            "score": round(float(self.score), 6),
            "dense_rank": self.dense_rank,
            "sparse_rank": self.sparse_rank,
            "graph_rank": self.graph_rank,
            "graph_paths": list(self.graph_paths),
            "parent_id": self.parent_id,
            "section_path": self.section_path,
        }


def _cosine_sim(a: List[float], b: List[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


class HybridRetriever:
    """Tri-Modal Retrieval Engine: Pre-Fusion ACL + Dense + BM25 + ACL-Pruned Entity Graph + 3-Way RRF + Rerank + MMR."""

    def __init__(
        self,
        embedder: BaseEmbedder,
        vector_store: PersistentVectorStore,
        reranker: Optional[BaseReranker] = None,
        *,
        rrf_k: int = 60,
        dense_weight: float = 0.50,
        sparse_weight: float = 0.30,
        graph_weight: float = 0.20,
    ) -> None:
        self.embedder = embedder
        self.vector_store = vector_store
        self.reranker = reranker
        self.rrf_k = rrf_k
        self.dense_weight = dense_weight
        self.sparse_weight = sparse_weight
        self.graph_weight = graph_weight
        self.bm25 = BM25Index()
        self.graph = EntityGraphIndex()

    def index_chunks(self, chunks: List[DocumentChunk], persist: bool = True) -> Dict[str, Any]:
        texts = [c.content for c in chunks]
        vectors = self.embedder.encode(texts)
        self.vector_store.build(vectors, chunks)
        self.bm25.fit(texts)
        graph_stats = self.graph.build(chunks)
        if persist:
            self.vector_store.save()
        return {**self.vector_store.get_statistics(), "graph": graph_stats}

    def load_existing(self) -> bool:
        if not self.vector_store.load():
            return False
        self.bm25.fit([c.content for c in self.vector_store.chunks])
        self.graph.build(self.vector_store.chunks)
        return True

    def _apply_mmr(
        self,
        candidates: List[Tuple[Dict[str, Any], float]],
        top_k: int,
        mmr_lambda: float = 0.72,
    ) -> List[Tuple[Dict[str, Any], float]]:
        if len(candidates) <= 1:
            return candidates[:top_k]

        max_rel = max((score for _, score in candidates), default=1.0) or 1.0
        selected: List[Tuple[Dict[str, Any], float]] = []
        selected_vecs: List[Optional[List[float]]] = []
        remaining = list(candidates)

        while remaining and len(selected) < top_k:
            best_pos = 0
            best_mmr = -1e9
            for pos, (doc, rel_score) in enumerate(remaining):
                norm_rel = rel_score / max_rel
                vec = self.vector_store.get_vector(doc["_store_idx"])
                if not selected or vec is None:
                    max_sim = 0.0
                else:
                    sims = [_cosine_sim(vec, sv) for sv in selected_vecs if sv is not None]
                    max_sim = max(sims) if sims else 0.0
                mmr_score = mmr_lambda * norm_rel - (1.0 - mmr_lambda) * max_sim
                if mmr_score > best_mmr:
                    best_mmr = mmr_score
                    best_pos = pos

            chosen_doc, chosen_score = remaining.pop(best_pos)
            selected.append((chosen_doc, chosen_score))
            selected_vecs.append(self.vector_store.get_vector(chosen_doc["_store_idx"]))

        return selected

    def retrieve(
        self,
        query: str,
        top_k: int = 8,
        candidate_k: int = 30,
        enable_rerank: bool = True,
        *,
        mode: str = "tri_modal",  # tri_modal | hybrid | dense | sparse | graph
        access_context: Optional[AccessContext] = None,
        enable_mmr: bool = True,
        mmr_lambda: float = 0.72,
        expand_parents: bool = True,
    ) -> List[RetrievalHit]:
        if self.vector_store.size == 0:
            return []

        allowed_indices = self.vector_store.permitted_indices(access_context)
        if allowed_indices is not None and not allowed_indices:
            return []

        dense_results: List[Tuple[int, float]] = []
        sparse_results: List[Tuple[int, float]] = []
        graph_hits = []

        if mode in {"tri_modal", "hybrid", "dense"}:
            q_vec = self.embedder.encode_query(query)
            dense_results = self.vector_store.search(q_vec, top_k=candidate_k, allowed_indices=allowed_indices)
        if mode in {"tri_modal", "hybrid", "sparse"}:
            sparse_results = self.bm25.search(query, top_k=candidate_k, allowed_indices=allowed_indices)
        if mode in {"tri_modal", "graph"}:
            graph_hits = self.graph.search(query, top_k=candidate_k, allowed_indices=allowed_indices)

        dense_ranks = {idx: rank for rank, (idx, _) in enumerate(dense_results, start=1)}
        sparse_ranks = {idx: rank for rank, (idx, _) in enumerate(sparse_results, start=1)}
        graph_ranks = {gh.chunk_idx: rank for rank, gh in enumerate(graph_hits, start=1)}
        graph_paths_map = {gh.chunk_idx: gh.hop_paths for gh in graph_hits}

        fused_scores: Dict[int, float] = {}
        all_indices = set(dense_ranks.keys()) | set(sparse_ranks.keys()) | set(graph_ranks.keys())
        for idx in all_indices:
            score = 0.0
            if idx in dense_ranks:
                w_d = 1.0 if mode == "dense" else self.dense_weight
                score += w_d / (self.rrf_k + dense_ranks[idx])
            if idx in sparse_ranks:
                w_s = 1.0 if mode == "sparse" else self.sparse_weight
                score += w_s / (self.rrf_k + sparse_ranks[idx])
            if idx in graph_ranks:
                w_g = 1.0 if mode == "graph" else self.graph_weight
                score += w_g / (self.rrf_k + graph_ranks[idx])
            fused_scores[idx] = score

        ordered = sorted(fused_scores.items(), key=lambda pair: pair[1], reverse=True)[:candidate_k]
        candidates: List[Tuple[Dict[str, Any], float]] = []
        for idx, score in ordered:
            chunk = self.vector_store.chunks[idx]
            candidates.append(
                (
                    {
                        "_store_idx": idx,
                        "chunk_id": chunk.chunk_id,
                        "filename": chunk.filename,
                        "content": chunk.content,
                        "parent_id": chunk.parent_id,
                        "parent_content": chunk.parent_content,
                        "section_path": chunk.section_path,
                        "dense_rank": dense_ranks.get(idx),
                        "sparse_rank": sparse_ranks.get(idx),
                        "graph_rank": graph_ranks.get(idx),
                        "graph_paths": graph_paths_map.get(idx, []),
                    },
                    score,
                )
            )

        rerank_pool = max(top_k * 2, top_k) if enable_mmr else top_k
        if enable_rerank and self.reranker is not None and len(candidates) > 1:
            ranked_pairs = self.reranker.rerank(query, candidates, top_k=rerank_pool)
        else:
            ranked_pairs = candidates[:rerank_pool]

        if enable_mmr and len(ranked_pairs) > 1:
            selected_pairs = self._apply_mmr(ranked_pairs, top_k=top_k, mmr_lambda=mmr_lambda)
        else:
            selected_pairs = ranked_pairs[:top_k]

        hits: List[RetrievalHit] = []
        seen_parents: set[str] = set()
        for doc, score in selected_pairs:
            pid = doc.get("parent_id")
            p_content = doc.get("parent_content")
            if expand_parents and pid and p_content:
                if pid in seen_parents:
                    continue
                seen_parents.add(pid)
                final_content = p_content
            else:
                final_content = doc["content"]

            hits.append(
                RetrievalHit(
                    chunk_id=doc["chunk_id"],
                    filename=doc["filename"],
                    content=final_content,
                    score=score,
                    dense_rank=doc.get("dense_rank"),
                    sparse_rank=doc.get("sparse_rank"),
                    graph_rank=doc.get("graph_rank"),
                    graph_paths=doc.get("graph_paths", []),
                    parent_id=pid,
                    section_path=doc.get("section_path", ""),
                )
            )
            if len(hits) >= top_k:
                break

        return hits
