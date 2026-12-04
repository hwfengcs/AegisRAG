"""Tests for Hybrid RRF Retrieval (Dense + Multilingual BM25) and Reranking."""

import tempfile
import unittest

from aegis_rag.ingestion.chunker import DocumentChunk
from aegis_rag.retrieval import (
    BM25Index,
    HybridReranker,
    HybridRetriever,
    PersistentVectorStore,
    create_embedder,
    multilingual_tokenize,
)


class TestHybridRetrieval(unittest.TestCase):
    def test_multilingual_bm25_en_and_cjk(self) -> None:
        tokens = multilingual_tokenize("AegisRAG 隐私保护混合检索 BM25")
        self.assertIn("aegisrag", tokens)
        self.assertIn("bm25", tokens)
        self.assertTrue(any("隐私" in t for t in tokens))

        bm25 = BM25Index()
        bm25.fit([
            "Enterprise privacy guardrails redact PII and internal filenames.",
            "Margin collateral ratio threshold is 140 percent warning and 130 percent liquidation.",
            "隐私保护系统自动过滤敏感信息并实现零来源暴露。",
        ])
        hits_en = bm25.search("collateral ratio 140 liquidation", top_k=2)
        self.assertEqual(hits_en[0][0], 1)

        hits_zh = bm25.search("隐私保护 零来源暴露", top_k=2)
        self.assertEqual(hits_zh[0][0], 2)

    def test_hybrid_rrf_rerank_and_persistence(self) -> None:
        embedder = create_embedder("hash")
        chunks = [
            DocumentChunk("c1", "d1", "governance.md", 0, "Three-layer privacy defense: PII redaction, metadata isolation, egress scrubbing.", 20),
            DocumentChunk("c2", "d2", "compliance.md", 0, "Retail clients are assessed from C1 to C5 risk suitability levels.", 18),
            DocumentChunk("c3", "d3", "research.md", 0, "Q3 cloud fintech revenue grew 34.2% YoY with 74.8% gross margin.", 20),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            store = PersistentVectorStore(tmp)
            reranker = HybridReranker(embedder=embedder)
            retriever = HybridRetriever(embedder, store, reranker=reranker)
            retriever.index_chunks(chunks, persist=True)

            hits = retriever.retrieve("PII redaction and metadata isolation", top_k=2)
            self.assertEqual(hits[0].filename, "governance.md")

            # Verify reload from disk
            store2 = PersistentVectorStore(tmp)
            retriever2 = HybridRetriever(embedder, store2, reranker=reranker)
            self.assertTrue(retriever2.load_existing())
            hits2 = retriever2.retrieve("Q3 cloud fintech revenue growth 34.2%", top_k=2)
            self.assertEqual(hits2[0].filename, "research.md")


if __name__ == "__main__":
    unittest.main()
