"""Reranking layer supporting Cross-Encoder neural reranking and Hybrid semantic+lexical reranking."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple

from aegis_rag.retrieval.bm25 import BM25Index
from aegis_rag.retrieval.embeddings import BaseEmbedder

logger = logging.getLogger(__name__)


class BaseReranker(ABC):
    """Abstract reranker refining candidate retrieval hits."""

    @abstractmethod
    def rerank(
        self,
        query: str,
        candidates: List[Tuple[Dict[str, Any], float]],
        top_k: int = 8,
    ) -> List[Tuple[Dict[str, Any], float]]:
        """Return candidates re-ordered by relevance score."""


class HybridReranker(BaseReranker):
    """Combines dense semantic similarity with candidate-scoped BM25 lexical precision."""

    def __init__(
        self,
        embedder: Optional[BaseEmbedder] = None,
        semantic_weight: float = 0.65,
        lexical_weight: float = 0.35,
    ) -> None:
        self.embedder = embedder
        self.semantic_weight = semantic_weight
        self.lexical_weight = lexical_weight

    def rerank(
        self,
        query: str,
        candidates: List[Tuple[Dict[str, Any], float]],
        top_k: int = 8,
    ) -> List[Tuple[Dict[str, Any], float]]:
        if not candidates:
            return []

        texts = [doc["content"] for doc, _ in candidates]

        # Candidate-scoped BM25 scores
        bm25 = BM25Index()
        bm25.fit(texts)
        bm25_hits = dict(bm25.search(query, top_k=len(texts)))
        max_bm25 = max(bm25_hits.values(), default=0.0)

        # Semantic scores (re-encoded if embedder supplied, else normalized prior RRF score)
        if self.embedder is not None:
            q_vec = self.embedder.encode_query(query)
            d_vecs = self.embedder.encode(texts)
            sem_scores = [sum(a * b for a, b in zip(q_vec, dv)) for dv in d_vecs]
        else:
            raw = [score for _, score in candidates]
            max_raw = max(raw) if raw else 1.0
            sem_scores = [(s / max_raw) if max_raw > 0 else 0.0 for s in raw]

        rescored: List[Tuple[Dict[str, Any], float]] = []
        for idx, (doc, _orig_score) in enumerate(candidates):
            lex = (bm25_hits.get(idx, 0.0) / max_bm25) if max_bm25 > 0 else 0.0
            sem = max(0.0, sem_scores[idx])
            final_score = self.semantic_weight * sem + self.lexical_weight * lex
            rescored.append((doc, round(float(final_score), 6)))

        rescored.sort(key=lambda pair: pair[1], reverse=True)
        return rescored[:top_k]


class CrossEncoderReranker(BaseReranker):
    """Neural cross-encoder reranker (e.g., BAAI/bge-reranker-v2-m3 or ms-marco MiniLM)."""

    def __init__(self, model_name: str = "BAAI/bge-reranker-v2-m3") -> None:
        self.model_name = model_name
        self._model = None

    def _ensure_loaded(self) -> None:
        if self._model is None:
            from sentence_transformers import CrossEncoder  # type: ignore

            logger.info("Loading CrossEncoder reranker: %s", self.model_name)
            self._model = CrossEncoder(self.model_name)

    def rerank(
        self,
        query: str,
        candidates: List[Tuple[Dict[str, Any], float]],
        top_k: int = 8,
    ) -> List[Tuple[Dict[str, Any], float]]:
        if not candidates:
            return []
        try:
            self._ensure_loaded()
            pairs = [(query, doc["content"]) for doc, _ in candidates]
            scores = self._model.predict(pairs)
            rescored = [(doc, float(score)) for (doc, _), score in zip(candidates, scores)]
            rescored.sort(key=lambda pair: pair[1], reverse=True)
            return rescored[:top_k]
        except Exception as exc:
            logger.warning("CrossEncoder rerank failed (%s); falling back to candidate order", exc)
            return candidates[:top_k]


def create_reranker(
    reranker_type: str = "hybrid",
    *,
    embedder: Optional[BaseEmbedder] = None,
    cross_encoder_model: str = "BAAI/bge-reranker-v2-m3",
) -> Optional[BaseReranker]:
    normalized = reranker_type.strip().lower()
    if normalized in {"none", "disabled", ""}:
        return None
    if normalized == "hybrid":
        return HybridReranker(embedder=embedder)
    if normalized == "cross_encoder":
        return CrossEncoderReranker(model_name=cross_encoder_model)
    raise ValueError(f"Unsupported reranker type: {reranker_type}")
