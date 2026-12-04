# Changelog

All notable changes to **AegisRAG** are documented here.

## [1.1.0] - 2026-12-04

### Added
- **Direct & Indirect Prompt Injection Firewall** (`aegis_rag.privacy.injection`): Blocks EN/ZH jailbreaks & provenance exfiltration probes on ingress and neutralizes adversarial instructions hidden inside untrusted retrieved documents.
- **Cryptographic Hash-Chained Tamper-Evident Audit Ledger** (`verify_audit_chain`, `aegis verify-audit`, `GET /api/privacy/audit/verify`): Links every compliance JSONL record via `SHA-256(prev_hash || canonical_payload)` to detect any line tampering or deletion.
- **Claim-Level Faithfulness & Numeric Fact Verifier** (`aegis_rag.rag.verifier`): Scores atomic factual claims and checks numeric/percentage/currency facts against retrieved evidence to flag hallucination risk in real time.
- **Content-Addressed Incremental Indexing** (`ContentManifest`, `aegis sync`, `POST /api/documents/upsert`, `DELETE /api/documents/{filename}`): O(1) skip for unchanged files and live per-document upsert/deletion without full corpus re-embedding.
- **12-Vector Adversarial Red-Team Suite** (`aegis redteam`, `POST /api/security/redteam`): Automated CI security gate verifying `Attack Success Rate (ASR) == 0.0%` across injection, exfiltration, PII echo, high-entropy secret, RBAC escalation, and audit tampering checks.
- **Expanded Multi-Domain Benchmark Corpus**: Added HIPAA Clinical AI, Legal M&A Virtual Data Room, and Bilingual Chinese-English Enterprise Security specs.

## [1.0.0] - 2026-12-04

### Added
- **3-Layer Privacy Defense Engine**: HMAC-SHA256 Pseudonym Vault, Shannon-Entropy Secret Detector, Context Metadata Isolation (`STRICT_ZERO_LEAK`, `CITATION_SAFE`, `AUDIT_ONLY`), and Egress Provenance Scrubber.
- **Pre-Fusion Multi-Tenant RBAC & Clearance Filtering**: Security labels enforced prior to Dense FAISS and Sparse BM25 ranking.
- **Hierarchical Small-to-Big Indexing + Adaptive CRAG Controller**: Parent-child heading breadcrumbs, query complexity routing, multi-query RRF, Cross-Encoder/Hybrid reranking, MMR diversity filtering, and Strip-and-Refine distillation.
- **Dual-Mode LLM Inference, Native MCP Server, Scoped LRU Cache, FastAPI Workbench & Docker Stack**.
