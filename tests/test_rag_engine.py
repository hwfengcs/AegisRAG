"""End-to-end integration tests for AgenticRAGEngine."""

import tempfile
import unittest
from pathlib import Path

from aegis_rag.config import AegisConfig
from aegis_rag.llm.base import ExtractiveFallbackLLM
from aegis_rag.rag import AgenticRAGEngine


class TestAgenticRAGEngine(unittest.TestCase):
    def _build_engine(self, tmp_dir: str, mode: str = "strict_zero_leak") -> AgenticRAGEngine:
        cfg = AegisConfig()
        cfg.llm.provider = "mock"
        cfg.privacy.mode = mode
        cfg.privacy.audit_log_path = str(Path(tmp_dir) / "audit.jsonl")
        cfg.retrieval.data_dir = str(Path(__file__).resolve().parents[1] / "examples" / "sample_knowledge_base")
        cfg.retrieval.vector_store_dir = str(Path(tmp_dir) / "vectors")
        cfg.retrieval.embedding_backend = "hash"
        engine = AgenticRAGEngine(cfg, llm=ExtractiveFallbackLLM())
        engine.initialize(force_rebuild=True)
        return engine

    def test_strict_zero_leak_ask_hides_sources_and_redacts_pii(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            engine = self._build_engine(tmp, mode="strict_zero_leak")
            ans = engine.ask("My email is ceo@bank.com. Explain three-layer privacy defense.")
            self.assertEqual(ans.privacy_mode, "strict_zero_leak")
            self.assertEqual(ans.sources, [])
            self.assertNotIn("ceo@bank.com", ans.sanitized_query)
            self.assertNotIn("01_enterprise_ai_governance_policy.md", ans.answer)
            self.assertGreater(ans.num_segments_used, 0)

    def test_citation_safe_exposes_opaque_ids(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            engine = self._build_engine(tmp, mode="citation_safe")
            ans = engine.ask("Explain investor classification tiers and suitability.")
            self.assertGreater(len(ans.sources), 0)
            self.assertEqual(ans.sources[0]["source_id"], "SRC-01")
            self.assertNotIn("filename", ans.sources[0])

    def test_streaming_events_sequence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            engine = self._build_engine(tmp)
            events = list(engine.ask_stream("What drove Q3 cloud fintech margin efficiency?"))
            event_types = [e["type"] for e in events]
            self.assertEqual(event_types[0], "meta")
            self.assertIn("token", event_types)
            self.assertEqual(event_types[-1], "done")


if __name__ == "__main__":
    unittest.main()
