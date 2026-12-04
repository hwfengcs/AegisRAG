"""Persistent FAISS vector store with pre-fusion RBAC filtering and transparent NumPy / Python cosine fallback."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from aegis_rag.ingestion.chunker import DocumentChunk
from aegis_rag.privacy.rbac import AccessContext

logger = logging.getLogger(__name__)

try:
    import numpy as np  # type: ignore
except ImportError:  # pragma: no cover
    np = None

try:
    import faiss  # type: ignore
except ImportError:  # pragma: no cover
    faiss = None


class PersistentVectorStore:
    """Stores L2-normalized embeddings and chunk payloads with JSON + FAISS persistence and pre-fusion ACL filtering."""

    def __init__(self, store_dir: str | Path) -> None:
        self.store_dir = Path(store_dir)
        self.chunks: List[DocumentChunk] = []
        self._vectors: List[List[float]] = []
        self._faiss_index: Any = None
        self.dimension: int = 0

    @property
    def size(self) -> int:
        return len(self.chunks)

    def get_vector(self, idx: int) -> Optional[List[float]]:
        if 0 <= idx < len(self._vectors):
            return self._vectors[idx]
        if self._faiss_index is not None and 0 <= idx < self.size:
            try:
                return self._faiss_index.reconstruct(idx).tolist()
            except Exception:
                return None
        return None

    def permitted_indices(self, access: Optional[AccessContext]) -> Optional[Set[int]]:
        """Compute authorized chunk index set BEFORE dense/sparse ranking."""
        if access is None:
            return None
        return {
            idx
            for idx, chunk in enumerate(self.chunks)
            if access.permits(chunk.get_security_label())
        }

    def build(self, vectors: List[List[float]], chunks: List[DocumentChunk]) -> None:
        if len(vectors) != len(chunks):
            raise ValueError("vectors and chunks length mismatch")
        self.chunks = list(chunks)
        self._vectors = [list(v) for v in vectors]
        self.dimension = len(vectors[0]) if vectors else 0
        self._faiss_index = None

        if faiss is not None and np is not None and self.dimension > 0:
            mat = np.asarray(self._vectors, dtype=np.float32)
            index = faiss.IndexFlatIP(self.dimension)
            index.add(mat)
            self._faiss_index = index

    def search(
        self,
        query_vector: List[float],
        top_k: int = 20,
        allowed_indices: Optional[Set[int]] = None,
    ) -> List[Tuple[int, float]]:
        if not self.chunks:
            return []
        if allowed_indices is not None and not allowed_indices:
            return []

        k = min(top_k, len(allowed_indices) if allowed_indices is not None else len(self.chunks))

        # When ACL filtering is active on FAISS, search a bounded subset or over-fetch safely via IDSelector if available
        if self._faiss_index is not None and np is not None and allowed_indices is None:
            q = np.asarray([query_vector], dtype=np.float32)
            scores, indices = self._faiss_index.search(q, k)
            return [
                (int(idx), float(score))
                for idx, score in zip(indices[0], scores[0])
                if 0 <= int(idx) < len(self.chunks)
            ]

        candidate_ids = sorted(allowed_indices) if allowed_indices is not None else list(range(len(self.chunks)))

        if np is not None and self._vectors:
            sub_mat = np.asarray([self._vectors[i] for i in candidate_ids], dtype=np.float32)
            q = np.asarray(query_vector, dtype=np.float32)
            sims = sub_mat @ q
            order = np.argsort(-sims)[:k]
            return [(candidate_ids[int(pos)], float(sims[pos])) for pos in order]

        scored: List[Tuple[int, float]] = []
        for idx in candidate_ids:
            vec = self.get_vector(idx)
            if vec is None:
                continue
            scored.append((idx, sum(a * b for a, b in zip(vec, query_vector))))
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:k]

    def save(self) -> None:
        self.store_dir.mkdir(parents=True, exist_ok=True)
        meta_path = self.store_dir / "chunks.json"
        with open(meta_path, "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "dimension": self.dimension,
                    "chunks": [c.to_dict() for c in self.chunks],
                },
                fh,
                ensure_ascii=False,
                indent=2,
            )

        if self._faiss_index is not None and faiss is not None:
            faiss.write_index(self._faiss_index, str(self.store_dir / "index.faiss"))
        with open(self.store_dir / "vectors.json", "w", encoding="utf-8") as fh:
            json.dump(self._vectors, fh)

    def load(self) -> bool:
        meta_path = self.store_dir / "chunks.json"
        if not meta_path.exists():
            return False

        try:
            payload = json.loads(meta_path.read_text(encoding="utf-8"))
            self.dimension = int(payload.get("dimension", 0))
            self.chunks = [DocumentChunk(**item) for item in payload.get("chunks", [])]

            faiss_path = self.store_dir / "index.faiss"
            vec_path = self.store_dir / "vectors.json"
            if vec_path.exists():
                self._vectors = json.loads(vec_path.read_text(encoding="utf-8"))
            if faiss is not None and faiss_path.exists():
                self._faiss_index = faiss.read_index(str(faiss_path))
                return True
            if self._vectors:
                if faiss is not None and np is not None:
                    mat = np.asarray(self._vectors, dtype=np.float32)
                    index = faiss.IndexFlatIP(self.dimension)
                    index.add(mat)
                    self._faiss_index = index
                return True
            return False
        except Exception as exc:
            logger.error("Failed to load vector store from %s: %s", self.store_dir, exc)
            return False

    def get_filenames(self) -> List[str]:
        return sorted({c.filename for c in self.chunks})

    def get_statistics(self) -> Dict[str, Any]:
        unique_parents = {c.parent_id for c in self.chunks if c.parent_id}
        return {
            "total_chunks": len(self.chunks),
            "unique_parents": len(unique_parents),
            "unique_documents": len(self.get_filenames()),
            "embedding_dimension": self.dimension,
            "backend": "faiss" if self._faiss_index is not None else ("numpy" if np is not None else "python"),
        }
