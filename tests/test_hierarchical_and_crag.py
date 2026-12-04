"""Tests for Hierarchical Parent-Child Chunking, Adaptive CRAG Routing, Scoped Cache & Ablation Study."""

import tempfile
import unittest
from pathlib import Path

from aegis_rag.config import AegisConfig
from aegis_rag.core.cache import ScopedQueryCache
from aegis_rag.evaluation import EvalCase, format_ablation_markdown, run_ablation_study
from aegis_rag.ingestion import HierarchicalChunker, RawDocument
from aegis_rag.llm.base import ExtractiveFallbackLLM
from aegis_rag.privacy.rbac import AccessContext, ClearanceLevel
from aegis_rag.rag import AgenticRAGEngine, RetrievalVerdict


class TestHierarchicalAndCRAG(unittest.TestCase):
    def test_hierarchical_parent_child_breadcrumbs(self) -> None:
        md = (
            "# Governance Guide\n\n"
            "## Layer 1 Ingress\n"
            + ("PII redaction scans emails and keys before vector retrieval. " * 25)
            + "\n\n## Layer 2 Isolation\n"
            + ("Metadata isolation strips filenames and directory paths prior to prompt assembly. " * 25)
        )
        doc = RawDocument("doc1", "guide.md", md, "/tmp/guide.md")
        children = HierarchicalChunker(parent_chunk_size=180, child_chunk_size=60, child_overlap=15).chunk_documents([doc])
        self.assertGreater(len(children), 3)
        self.assertTrue(all(c.parent_id is not None and c.parent_content is not None for c in children))
        self.assertTrue(any("Layer 1 Ingress" in c.section_path for c in children))

    def test_crag_decomposition_scoped_cache_and_ablation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = AegisConfig()
            cfg.llm.provider = "mock"
            cfg.privacy.mode = "strict_zero_leak"
            cfg.privacy.audit_log_path = str(Path(tmp) / "audit.jsonl")
            cfg.retrieval.data_dir = str(Path(__file__).resolve().parents[1] / "examples" / "sample_knowledge_base")
            cfg.retrieval.vector_store_dir = str(Path(tmp) / "vectors")
            cfg.retrieval.embedding_backend = "hash"

            engine = AgenticRAGEngine(cfg, llm=ExtractiveFallbackLLM())
            stats = engine.initialize(force_rebuild=True)
            self.assertGreater(stats["unique_parents"], 0)

            # Complex comparative query should trigger decomposition route
            complex_q = "Compare enterprise AI PII redaction layers versus retail client C1 to C5 risk suitability rules"
            ans = engine.ask(complex_q, use_history=False, top_k=4)
            self.assertEqual(ans.agentic_trace["route"], "decomposed")
            self.assertGreaterEqual(len(ans.agentic_trace["sub_queries"]), 2)
            self.assertIn(ans.agentic_trace["verdict"], {RetrievalVerdict.CORRECT.value, RetrievalVerdict.AMBIGUOUS.value})
            self.assertFalse(ans.cache_hit)

            # Second identical query with same scope hits ScopedQueryCache
            ans_cached = engine.ask(complex_q, use_history=False, top_k=4)
            self.assertTrue(ans_cached.cache_hit)

            # Different security clearance MUST NOT hit the same cache entry
            low_ctx = AccessContext.create(tenant_id="default", clearance=ClearanceLevel.PUBLIC)
            ans_low = engine.ask(complex_q, use_history=False, top_k=4, access_context=low_ctx)
            self.assertFalse(ans_low.cache_hit)

            # Verify ablation benchmark runs cleanly across all 4 variants
            cases = [
                EvalCase("enterprise AI data governance PII redaction", ["01_enterprise_ai_governance_policy.md"]),
                EvalCase("retail clients C1 to C5 risk suitability", ["02_regulatory_compliance_handbook.md"]),
                EvalCase("Q3 cloud fintech revenue growth 34.2% margin", ["03_quarterly_fintech_research_sample.md"]),
            ]
            rows = run_ablation_study(engine, cases, top_k=3)
            self.assertEqual(len(rows), 5)
            md_table = format_ablation_markdown(rows)
            self.assertIn("AegisRAG Tri-Modal", md_table)
            self.assertEqual(rows[-1].privacy_leakage_rate, 0.0)

    def test_scoped_cache_key_isolation(self) -> None:
        k1 = ScopedQueryCache.build_key("query", privacy_mode="strict_zero_leak", principal_scope="t1:L1:", model_name="m", top_k=5)
        k2 = ScopedQueryCache.build_key("query", privacy_mode="citation_safe", principal_scope="t1:L1:", model_name="m", top_k=5)
        k3 = ScopedQueryCache.build_key("query", privacy_mode="strict_zero_leak", principal_scope="t2:L1:", model_name="m", top_k=5)
        self.assertNotEqual(k1, k2)
        self.assertNotEqual(k1, k3)


if __name__ == "__main__":
    unittest.main()
