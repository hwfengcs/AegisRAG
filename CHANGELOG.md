# Changelog

All notable changes to **AegisRAG** are documented here.

## [1.2.0] - 2026-12-04

### Added
- **ACL-Pruned 2-Hop Entity Knowledge Graph** (`aegis_rag.retrieval.graph`): Extracts bilingual entities and co-occurrence edges anchored to per-chunk `SecurityLabel`s, pruning unauthorized edges BEFORE 2-hop diffusion to prevent transitive Chinese-Wall ACL leakage; integrated into **Tri-Modal 3-Way RRF** (`Dense + BM25 + Entity Graph`).
- **Budgeted Multi-Step ReAct Research Agent** (`aegis_rag.rag.react_agent`): Implements a bounded `Thought -> Action -> Observation` tool-use loop with loop detection, AST-sandboxed `safe_calculator`, `graph_hop`, `tri_modal_search`, and mid-loop `verify_claims` exposed via CLI (`aegis agent`), REST (`POST /api/agent/run`), and MCP (`aegis_research_agent`).
- **OpenTelemetry-Compatible Hierarchical Span Tracer** (`aegis_rag.core.tracing`): Records microsecond nested execution spans and latency breakdowns across firewalls, retrieval legs, tools, and verifiers.
- **5-Variant Multi-Hop Ablation Suite & Mathematical Design Spec** (`docs/ALGORITHMS_AND_DESIGN.md`): Adds cross-document multi-hop queries comparing Dense, BM25, Entity Graph, Hybrid RRF, and Tri-Modal AegisRAG.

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
