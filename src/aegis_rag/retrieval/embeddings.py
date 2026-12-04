"""Pluggable embedding backends: SentenceTransformers, BGE local-cached HF, OpenAI-compatible, and deterministic hash projection."""

from __future__ import annotations

import hashlib
import logging
import math
import os
from abc import ABC, abstractmethod
from pathlib import Path
from typing import List, Optional

from aegis_rag.retrieval.bm25 import multilingual_tokenize

logger = logging.getLogger(__name__)


class BaseEmbedder(ABC):
    """Abstract interface for dense text embedding models."""

    dimension: int

    @abstractmethod
    def encode(self, texts: List[str]) -> List[List[float]]:
        """Encode passage texts into L2-normalized dense vectors."""

    def encode_query(self, query: str) -> List[float]:
        """Encode a single user query (override for asymmetric retrieval prefixes like BGE)."""
        return self.encode([query])[0]


class HashProjectionEmbedder(BaseEmbedder):
    """Zero-dependency deterministic L2-normalized projection embedder for fast CI, air-gapped smoke tests, and offline demos."""

    def __init__(self, dimension: int = 384) -> None:
        self.dimension = dimension

    def encode(self, texts: List[str]) -> List[List[float]]:
        vectors: List[List[float]] = []
        for text in texts:
            vec = [0.0] * self.dimension
            tokens = multilingual_tokenize(text)
            if not tokens:
                vectors.append(vec)
                continue
            for tok in tokens:
                digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
                h = int.from_bytes(digest[:4], "little")
                sign = 1.0 if (digest[4] & 1) == 0 else -1.0
                vec[h % self.dimension] += sign
            norm = math.sqrt(sum(v * v for v in vec))
            if norm > 1e-12:
                vec = [v / norm for v in vec]
            vectors.append(vec)
        return vectors


class SentenceTransformerEmbedder(BaseEmbedder):
    """High-accuracy local multilingual embeddings powered by `sentence-transformers`."""

    def __init__(self, model_name: str = "BAAI/bge-m3", cache_dir: Optional[str] = None) -> None:
        from sentence_transformers import SentenceTransformer  # type: ignore

        self.model_name = model_name
        self._model = SentenceTransformer(model_name, cache_folder=cache_dir)
        self.dimension = int(self._model.get_sentence_embedding_dimension())
        logger.info("Loaded SentenceTransformer model %s (dim=%d)", model_name, self.dimension)

    def encode(self, texts: List[str]) -> List[List[float]]:
        vecs = self._model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return [v.tolist() for v in vecs]


class BGELocalEmbedder(BaseEmbedder):
    """Transformers-native BGE embedder with automatic local disk caching and GPU->CPU OOM fallback."""

    BGE_ZH_QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："

    def __init__(self, model_name: str = "BAAI/bge-large-zh-v1.5", local_model_dir: str = "./models") -> None:
        import torch  # type: ignore
        from transformers import AutoModel, AutoTokenizer  # type: ignore

        self._torch = torch
        self.model_name = model_name
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        cache_path = Path(local_model_dir) / model_name.replace("/", "_")

        if (cache_path / "config.json").exists():
            logger.info("Loading cached BGE model from %s", cache_path)
            self.tokenizer = AutoTokenizer.from_pretrained(str(cache_path))
            self.model = AutoModel.from_pretrained(str(cache_path))
        else:
            logger.info("Downloading BGE model %s and caching to %s", model_name, cache_path)
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModel.from_pretrained(model_name)
            cache_path.mkdir(parents=True, exist_ok=True)
            self.tokenizer.save_pretrained(str(cache_path))
            self.model.save_pretrained(str(cache_path))

        try:
            self.model.to(self.device)
        except RuntimeError:
            self.device = "cpu"
            self.model.to("cpu")
        self.model.eval()
        self.dimension = int(self.model.config.hidden_size)

    def encode(self, texts: List[str], batch_size: int = 32) -> List[List[float]]:
        torch = self._torch
        results: List[List[float]] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            encoded = self.tokenizer(batch, padding=True, truncation=True, max_length=512, return_tensors="pt")
            encoded = {k: v.to(self.device) for k, v in encoded.items()}
            with torch.no_grad():
                outputs = self.model(**encoded)
                cls_vecs = torch.nn.functional.normalize(outputs.last_hidden_state[:, 0], p=2, dim=1)
                results.extend(cls_vecs.cpu().tolist())
        return results

    def encode_query(self, query: str) -> List[float]:
        prefixed = f"{self.BGE_ZH_QUERY_PREFIX}{query}" if "zh" in self.model_name.lower() else query
        return self.encode([prefixed], batch_size=1)[0]


class OpenAIEmbedder(BaseEmbedder):
    """OpenAI-compatible remote embedding client (OpenAI, vLLM, SiliconFlow, Ollama)."""

    def __init__(self, model_name: str = "text-embedding-3-small", api_key: str = "", base_url: Optional[str] = None) -> None:
        from openai import OpenAI  # type: ignore

        self.model_name = model_name
        self._client = OpenAI(api_key=api_key or os.getenv("OPENAI_API_KEY", ""), base_url=base_url)
        self.dimension = 1536

    def encode(self, texts: List[str]) -> List[List[float]]:
        resp = self._client.embeddings.create(model=self.model_name, input=texts)
        vectors = [item.embedding for item in resp.data]
        if vectors:
            self.dimension = len(vectors[0])
        return vectors


def create_embedder(
    backend: str = "sentence_transformer",
    model_name: str = "BAAI/bge-m3",
    *,
    local_model_dir: str = "./models",
    api_key: str = "",
    base_url: Optional[str] = None,
) -> BaseEmbedder:
    """Factory that constructs the requested embedder with graceful fallback to HashProjectionEmbedder."""
    normalized = backend.strip().lower()
    if normalized == "hash":
        return HashProjectionEmbedder()
    if normalized == "openai":
        return OpenAIEmbedder(model_name=model_name, api_key=api_key, base_url=base_url)
    if normalized == "bge":
        try:
            return BGELocalEmbedder(model_name=model_name, local_model_dir=local_model_dir)
        except Exception as exc:
            logger.warning("BGE backend unavailable (%s); falling back to HashProjectionEmbedder", exc)
            return HashProjectionEmbedder()
    if normalized == "sentence_transformer":
        try:
            return SentenceTransformerEmbedder(model_name=model_name, cache_dir=local_model_dir)
        except Exception as exc:
            logger.warning("SentenceTransformer unavailable (%s); falling back to HashProjectionEmbedder", exc)
            return HashProjectionEmbedder()
    raise ValueError(f"Unsupported embedding backend: {backend}")
