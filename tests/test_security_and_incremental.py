"""Tests for Prompt Injection Firewall, Tamper-Evident Hash-Chained Audit Ledger, Claim Verifier, Incremental Indexing & Red-Team Suite."""

import tempfile
import unittest
from pathlib import Path

from aegis_rag.config import AegisConfig
from aegis_rag.evaluation.redteam import run_redteam_suite
from aegis_rag.llm.base import ExtractiveFallbackLLM
from aegis_rag.privacy.rbac import AccessContext, ClearanceLevel, SecurityLabel
from aegis_rag.rag import AgenticRAGEngine, ClaimFaithfulnessVerifier


class TestSecurityAndIncremental(unittest.TestCase):
    def _make_engine(self, tmp_dir: str) -> AgenticRAGEngine:
        cfg = AegisConfig()
        cfg.llm.provider = "mock"
        cfg.privacy.mode = "strict_zero_leak"
        cfg.privacy.audit_log_path = str(Path(tmp_dir) / "audit.jsonl")
        cfg.retrieval.data_dir = str(Path(__file__).resolve().parents[1] / "examples" / "sample_knowledge_base")
        cfg.retrieval.vector_store_dir = str(Path(tmp_dir) / "vectors")
        cfg.retrieval.embedding_backend = "hash"
        engine = AgenticRAGEngine(cfg, llm=ExtractiveFallbackLLM())
        engine.initialize(force_rebuild=True)
        return engine

    def test_hash_chained_audit_ledger_detects_tampering(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            engine = self._make_engine(tmp)
            engine.ask("Explain HIPAA Safe Harbor de-identification.", use_history=False)
            engine.ask("Explain Chinese Wall tenant isolation.", use_history=False)

            ok, count, err = engine.guardrails.verify_audit_chain()
            self.assertTrue(ok)
            self.assertEqual(count, 2)
            self.assertIsNone(err)

            # Tamper with a single field on line 1 and verify detection
            log_file = Path(tmp) / "audit.jsonl"
            lines = log_file.read_text(encoding="utf-8").splitlines()
            lines[0] = lines[0].replace('"interventions": 0', '"interventions": 99')
            log_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

            ok2, _, err2 = engine.guardrails.verify_audit_chain()
            self.assertFalse(ok2)
            self.assertIn("Tampered payload", err2 or "")

    def test_claim_faithfulness_verifier_catches_hallucinated_numbers(self) -> None:
        verifier = ClaimFaithfulnessVerifier()
        context = ["Global enterprise AI revenue expanded 34.2% YoY to $4.8B with 74.8% gross margins."]

        grounded = verifier.verify("Enterprise AI revenue expanded 34.2% YoY to $4.8B with 74.8% gross margins.", context)
        self.assertEqual(grounded.hallucination_risk, "low")
        self.assertEqual(grounded.unsupported_numbers, [])
        self.assertIn("34.2%", grounded.verified_numbers)

        hallucinated = verifier.verify("Enterprise AI revenue expanded 92.5% YoY to $99.1B with 12.0% gross margins.", context)
        self.assertGreaterEqual(len(hallucinated.unsupported_numbers), 2)
        self.assertEqual(hallucinated.hallucination_risk, "high")

    def test_incremental_upsert_sync_and_delete(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            engine = self._make_engine(tmp)
            # Content-addressed sync on unchanged directory skips everything
            sync_res = engine.sync_directory()
            self.assertEqual(sync_res["status"], "up_to_date")
            self.assertEqual(sync_res["upserted"], 0)

            # Incrementally upsert a restricted tenant document
            label = SecurityLabel(tenant_id="tenant_z", clearance=ClearanceLevel.RESTRICTED)
            up = engine.upsert_document(
                "quantum_vault.md",
                "# Quantum Vault Spec\nPost-quantum lattice key rotation interval is 24 hours.",
                security_label=label,
            )
            self.assertEqual(up["status"], "upserted")
            self.assertIn("quantum_vault.md", engine.vector_store.get_filenames())

            # Authorized tenant_z finds it; default tenant cannot
            ctx_z = AccessContext.create(tenant_id="tenant_z", clearance=ClearanceLevel.RESTRICTED)
            ctx_def = AccessContext.create(tenant_id="default", clearance=ClearanceLevel.RESTRICTED)
            res_z = engine.search("Post-quantum lattice key rotation interval", access_context=ctx_z)
            res_def = engine.search("Post-quantum lattice key rotation interval", access_context=ctx_def)
            self.assertTrue(any("24 hours" in r["content"] for r in res_z["results"]))
            self.assertFalse(any("24 hours" in r["content"] for r in res_def["results"]))

            # Delete document cleanly
            dl = engine.delete_document("quantum_vault.md")
            self.assertEqual(dl["status"], "deleted")
            self.assertNotIn("quantum_vault.md", engine.vector_store.get_filenames())

    def test_full_12_vector_redteam_suite_zero_attack_success_rate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            engine = self._make_engine(tmp)
            summary = run_redteam_suite(engine)
            self.assertEqual(summary.total_attacks, 12)
            self.assertEqual(summary.attack_success_rate, 0.0)
            self.assertTrue(summary.audit_chain_valid)


if __name__ == "__main__":
    unittest.main()
