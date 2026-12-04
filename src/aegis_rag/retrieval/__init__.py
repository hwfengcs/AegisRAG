"""Tri-Modal Retrieval: Dense FAISS + Multilingual BM25 + ACL-Pruned Entity Graph + RRF + Reranking + MMR."""

from aegis_rag.retrieval.bm25 import BM25Index, multilingual_tokenize
from aegis_rag.retrieval.embeddings import BaseEmbedder, create_embedder
from aegis_rag.retrieval.graph import EntityGraphIndex, GraphHit, extract_entities
from aegis_rag.retrieval.hybrid import HybridRetriever, RetrievalHit
from aegis_rag.retrieval.reranker import BaseReranker, CrossEncoderReranker, HybridReranker, create_reranker
from aegis_rag.retrieval.vector_store import PersistentVectorStore

__all__ = [
    "BM25Index",
    "BaseEmbedder",
    "BaseReranker",
    "CrossEncoderReranker",
    "EntityGraphIndex",
    "GraphHit",
    "HybridReranker",
    "HybridRetriever",
    "PersistentVectorStore",
    "RetrievalHit",
    "create_embedder",
    "create_reranker",
    "extract_entities",
    "multilingual_tokenize",
]
