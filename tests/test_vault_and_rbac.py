"""Tests for Cryptographic Pseudonymization Vault, Shannon-Entropy Secret Detection, and Pre-Fusion RBAC."""

import tempfile
import unittest

from aegis_rag.ingestion.chunker import DocumentChunk
from aegis_rag.privacy import (
    AccessContext,
    ClearanceLevel,
    PrivacyGuardrails,
    PrivacyMode,
    PrivacyPolicy,
    PseudonymVault,
    SecurityLabel,
    find_high_entropy_secrets,
)
from aegis_rag.retrieval import HybridRetriever, PersistentVectorStore, create_embedder


class TestVaultAndRBAC(unittest.TestCase):
    def test_pseudonym_vault_preserves_multi_entity_coreference(self) -> None:
        vault = PseudonymVault()
        guard = PrivacyGuardrails(PrivacyPolicy.from_mode(PrivacyMode.STRICT_ZERO_LEAK))
        text = "Compare risk alerts for alice@corp.com and bob@corp.com; notify alice@corp.com first."
        cleaned, report = guard.sanitize_input(text, vault=vault)

        self.assertIn("<EMAIL_1>", cleaned)
        self.assertIn("<EMAIL_2>", cleaned)
        self.assertEqual(cleaned.count("<EMAIL_1>"), 2)
        self.assertEqual(report.pseudonymized_entities, 2)
        self.assertEqual(vault.rehydrate(cleaned), text)

    def test_shannon_entropy_catches_unknown_high_entropy_secret(self) -> None:
        unknown_token = "xK9mP2qR7vW4zA8bC3dE6fG1hJ5nL0tY"
        hits = find_high_entropy_secrets(f"Authorization token is {unknown_token} for staging.")
        self.assertIn(unknown_token, hits)

        guard = PrivacyGuardrails(PrivacyPolicy.from_mode(PrivacyMode.STRICT_ZERO_LEAK))
        cleaned, report = guard.sanitize_input(f"Use token {unknown_token} to connect.")
        self.assertNotIn(unknown_token, cleaned)
        self.assertGreaterEqual(report.entropy_secrets_caught, 1)

    def test_pre_fusion_multi_tenant_rbac_and_clearance_isolation(self) -> None:
        embedder = create_embedder("hash")
        chunks = [
            DocumentChunk(
                "c_pub", "d1", "public.md", 0, "Quarterly risk policy overview for all teams.", 10,
                security_label=SecurityLabel(tenant_id="acme", clearance=ClearanceLevel.PUBLIC).to_dict(),
            ),
            DocumentChunk(
                "c_sec", "d2", "board.md", 0, "Quarterly risk policy merger acquisition restricted plan.", 10,
                security_label=SecurityLabel(
                    tenant_id="acme", clearance=ClearanceLevel.RESTRICTED, allowed_roles=frozenset({"exec"})
                ).to_dict(),
            ),
            DocumentChunk(
                "c_other", "d3", "beta.md", 0, "Quarterly risk policy for tenant beta.", 10,
                security_label=SecurityLabel(tenant_id="beta", clearance=ClearanceLevel.PUBLIC).to_dict(),
            ),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            store = PersistentVectorStore(tmp)
            retriever = HybridRetriever(embedder, store)
            retriever.index_chunks(chunks, persist=False)

            # Public caller on tenant acme must NEVER see restricted acme or beta chunks
            low_ctx = AccessContext.create(tenant_id="acme", clearance=ClearanceLevel.PUBLIC)
            hits_low = retriever.retrieve("Quarterly risk policy", top_k=5, access_context=low_ctx)
            self.assertEqual([h.chunk_id for h in hits_low], ["c_pub"])

            # Restricted exec caller on acme sees both acme docs, still never beta
            exec_ctx = AccessContext.create(tenant_id="acme", clearance=ClearanceLevel.RESTRICTED, roles={"exec"})
            hits_exec = retriever.retrieve("Quarterly risk policy", top_k=5, access_context=exec_ctx)
            self.assertEqual({h.chunk_id for h in hits_exec}, {"c_pub", "c_sec"})


if __name__ == "__main__":
    unittest.main()
