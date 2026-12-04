"""Tests for the 3-Layer Privacy Guardrails Engine."""

import tempfile
import unittest
from pathlib import Path

from aegis_rag.privacy import PrivacyGuardrails, PrivacyMode, PrivacyPolicy


class TestPrivacyGuardrails(unittest.TestCase):
    def test_ingress_pii_and_secret_redaction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            policy = PrivacyPolicy.from_mode(
                PrivacyMode.STRICT_ZERO_LEAK,
                custom_blocklist=["Project Helios"],
                audit_log_path=str(Path(tmp) / "audit.jsonl"),
            )
            guard = PrivacyGuardrails(policy)

            raw = (
                "Contact alice@acme.org or 13812345678 regarding Project Helios. "
                "Server 192.168.10.22 uses key sk-abcdefghijklmnop1234."
            )
            cleaned, report = guard.sanitize_input(raw)

            self.assertNotIn("alice@acme.org", cleaned)
            self.assertNotIn("13812345678", cleaned)
            self.assertNotIn("Project Helios", cleaned)
            self.assertNotIn("192.168.10.22", cleaned)
            self.assertNotIn("sk-abcdefghijklmnop1234", cleaned)
            self.assertGreaterEqual(report.total_interventions(), 5)
            self.assertFalse(report.clean)

    def test_context_isolation_modes(self) -> None:
        raw_hits = [
            {"filename": "secret_policy_v3.pdf", "content": "Risk limit is 140%.", "score": 0.92}
        ]
        strict_guard = PrivacyGuardrails(PrivacyPolicy.from_mode(PrivacyMode.STRICT_ZERO_LEAK))
        isolated, stripped = strict_guard.isolate_contexts(raw_hits)
        self.assertTrue(stripped)
        self.assertNotIn("filename", isolated[0])
        self.assertNotIn("source_id", isolated[0])

        cite_guard = PrivacyGuardrails(PrivacyPolicy.from_mode(PrivacyMode.CITATION_SAFE))
        safe_ctx, stripped2 = cite_guard.isolate_contexts(raw_hits)
        self.assertFalse(stripped2)
        self.assertEqual(safe_ctx[0]["source_id"], "SRC-01")
        self.assertNotIn("filename", safe_ctx[0])

    def test_egress_source_leakage_scrubbing_and_audit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_file = Path(tmp) / "audit.jsonl"
            guard = PrivacyGuardrails(
                PrivacyPolicy.from_mode(PrivacyMode.STRICT_ZERO_LEAK, audit_log_path=str(log_file))
            )
            leaky = (
                "According to the provided document secret_manual.pdf, maintenance margin must stay above 130%. "
                "根据提供的文档显示，第3页规定了相关要求。"
            )
            cleaned, report = guard.scrub_output(leaky)
            self.assertNotIn("secret_manual.pdf", cleaned)
            self.assertNotIn("According to the provided document", cleaned)
            self.assertNotIn("根据提供的文档显示", cleaned)
            self.assertGreaterEqual(report.source_leakage_scrubs, 2)

            guard.record_audit("ask", "my sensitive query", report)
            self.assertTrue(log_file.exists())
            content = log_file.read_text(encoding="utf-8")
            self.assertNotIn("my sensitive query", content)


if __name__ == "__main__":
    unittest.main()
