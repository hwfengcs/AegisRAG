"""Tests for the Retrieval Quality & Privacy Compliance Evaluation Suite."""

import tempfile
import unittest
from pathlib import Path

from aegis_rag.config import AegisConfig
from aegis_rag.evaluation import (
    EvalCase,
    RAGEvaluator,
    compute_mrr,
    compute_ndcg_at_k,
    compute_recall_at_k,
)
from aegis_rag.llm.base import ExtractiveFallbackLLM
from aegis_rag.rag import AgenticRAGEngine


class TestEvaluationSuite(unittest.TestCase):
    def test_ir_metrics_math(self) -> None:
        self.assertAlmostEqual(compute_recall_at_k(["a", "b", "c"], ["b", "d"], k=3), 0.5)
        self.assertAlmostEqual(compute_mrr(["x", "b", "c"], ["b"]), 0.5)
        self.assertAlmostEqual(compute_ndcg_at_k(["a", "b"], ["a"], k=2), 1.0)

    def test_end_to_end_benchmark_zero_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = AegisConfig()
            cfg.llm.provider = "mock"
            cfg.privacy.mode = "strict_zero_leak"
            cfg.privacy.audit_log_path = str(Path(tmp) / "audit.jsonl")
            cfg.retrieval.data_dir = str(Path(__file__).resolve().parents[1] / "examples" / "sample_knowledge_base")
            cfg.retrieval.vector_store_dir = str(Path(tmp) / "vectors")
            cfg.retrieval.embedding_backend = "hash"

            engine = AgenticRAGEngine(cfg, llm=ExtractiveFallbackLLM())
            engine.initialize(force_rebuild=True)

            cases = [
                EvalCase(
                    query="Three-layer privacy defense PII redaction and metadata isolation",
                    expected_filenames=["01_enterprise_ai_governance_policy.md"],
                    expected_keywords=["PII", "privacy"],
                ),
                EvalCase(
                    query="Retail clients C1 to C5 risk suitability assessment",
                    expected_filenames=["02_regulatory_compliance_handbook.md"],
                    expected_keywords=["risk", "suitability"],
                ),
                EvalCase(
                    query="Q3 cloud fintech revenue growth 34.2% gross margin",
                    expected_filenames=["03_quarterly_fintech_research_sample.md"],
                    expected_keywords=["margin", "34.2%"],
                ),
            ]
            summary = RAGEvaluator(engine).evaluate(cases, top_k=3)
            self.assertGreaterEqual(summary.recall_at_k, 0.99)
            self.assertEqual(summary.privacy_leakage_rate, 0.0)


if __name__ == "__main__":
    unittest.main()
