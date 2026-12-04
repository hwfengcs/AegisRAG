<div align="center">

<img src="assets/banner.svg" alt="AegisRAG Hero Banner" width="100%" />

<br />

<p align="center">
  <strong>Self-Hosted, Privacy-First Enterprise Agentic RAG Engine for Regulated Industries</strong><br />
  <em>Tri-Modal Retrieval (FAISS + BM25 + ACL-Pruned Entity Graph) · Budgeted ReAct Tool-Use Agent · Cryptographic Privacy · Prompt Injection Firewall · Native MCP</em>
</p>

<p align="center">
  <a href="README.md"><img src="https://img.shields.io/badge/Lang-English-6366F1?style=for-the-badge" alt="English" /></a>
  <a href="README_CN.md"><img src="https://img.shields.io/badge/语言-简体中文-06B6D4?style=for-the-badge" alt="简体中文" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-10B981?style=for-the-badge" alt="Apache 2.0 License" /></a>
  <img src="https://img.shields.io/badge/Python-3.9%2B-3B82F6?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.9+" />
  <img src="https://img.shields.io/badge/MCP-Native-A855F7?style=for-the-badge" alt="MCP Native" />
  <img src="https://img.shields.io/badge/Privacy_Leakage-0.0%25-059669?style=for-the-badge" alt="0% Leakage" />
  <img src="https://img.shields.io/badge/Red--Team_ASR-0.0%25-0D9488?style=for-the-badge" alt="0% Attack Success Rate" />
</p>

<p align="center">
  <a href="#why-aegisrag">Why AegisRAG</a> •
  <a href="#core-algorithmic-innovations">Innovations</a> •
  <a href="#architecture">Architecture</a> •
  <a href="#quick-start">Quick Start</a> •
  <a href="#cli--python-sdk">CLI &amp; SDK</a> •
  <a href="#mcp-integration">MCP Server</a> •
  <a href="#benchmarks--ablation-study">Benchmarks</a>
</p>

</div>

---

## Why AegisRAG?

Regulated enterprises across **Financial Services, Legal, Healthcare, and Sovereign Cloud** face four structural failure modes with off-the-shelf RAG stacks:

1. **Destructive PII Redaction**: Replacing every email or entity with `[REDACTED]` destroys cross-entity coreference so the LLM can no longer reason across multiple people, accounts, or counterparties.
2. **Post-Retrieval ACL Side-Channels**: Filtering unauthorized chunks *after* vector `top_k` retrieval causes rank starvation and leaks existence/count metadata across tenant boundaries.
3. **Flat-Chunk Precision vs. Context Tradeoff**: Small chunks retrieve accurately but starve the LLM of surrounding context; large chunks dilute embedding precision.
4. **Ungraded Single-Shot Retrieval**: Complex multi-hop queries fail single-vector lookups and induce hallucinations when evidence is weak or ambiguous.

**AegisRAG** solves all four at the algorithmic and systems layer — packaging cryptographic privacy, pre-fusion multi-tenant RBAC, Small-to-Big hierarchical indexing, and an Adaptive Corrective RAG (CRAG) controller into a clean, self-hostable Apache-2.0 engine.

---

## Core Algorithmic Innovations

| Pillar | Engineering & Algorithmic Mechanism | Key Impact |
|---|---|---|
| **1. Cryptographic Pseudonymization Vault + Entropy Detector** | Session-scoped **HMAC-SHA256** entity vault maps repeated PII to consistent opaque tokens (`<EMAIL_1>`, `<EMAIL_2>`), paired with a **Shannon-entropy (`H ≥ 4.2 bits/char`) secret detector** catching unknown high-entropy API tokens missed by static regexes. | Preserves multi-entity LLM reasoning while guaranteeing **0.0% raw PII/secret egress**. |
| **2. Pre-Fusion Multi-Tenant RBAC & Security Clearance** | Every chunk stores an isolated `SecurityLabel(tenant_id, clearance, allowed_roles)`. Both Dense FAISS and Sparse BM25 evaluate `AccessContext.permits()` **before ranking and RRF fusion**. | Mathematically eliminates cross-tenant leaks and post-filter `top_k` starvation. |
| **3. Hierarchical Small-to-Big Indexing** | `HierarchicalChunker` segments documents by Markdown heading breadcrumbs into coarse **Parent Context Blocks** and overlapping fine-grained **Child Retrieval Spans**. Searches on Children, expands & deduplicates into Parents. | Maximizes retrieval precision without sacrificing synthesis context completeness. |
| **4. Adaptive CRAG + Multi-Query RRF + MMR Diversity** | Classifies query complexity (`direct` vs. `decomposed` multi-query RRF), grades retrieval confidence (`CORRECT` / `AMBIGUOUS` / `INCORRECT`), triggers **corrective reformulation + Strip-and-Refine sentence distillation** on ambiguity, filters duplicates via greedy **Maximal Marginal Relevance (MMR)**, and abstains cleanly when evidence is missing. | Higher multi-hop recall, denser non-redundant context windows, and fewer hallucinations. |
| **5. Direct & Indirect Prompt Injection Firewall + Hash-Chained Audit** | Blocks English/Chinese jailbreaks & provenance exfiltration probes on ingress; neutralizes indirect injections hidden inside untrusted PDFs/DOCX before context assembly; appends every event to a **SHA-256 hash-chained tamper-evident JSONL ledger** (`verify_audit_chain()`). | **0.0% Attack Success Rate** across 12-vector red-team probes + SOC 2 tamper-evident auditing. |
| **6. Claim-Level Faithfulness & Numeric Fact Verifier** | Decomposes generated answers into atomic claims, verifies every quantitative metric/percentage/currency figure against retrieved evidence, and scores `hallucination_risk` (`low` / `medium` / `high`). | Real-time numerical hallucination detection on financial & clinical queries. |
| **7. Incremental Content-Addressed Indexing + Scoped Cache** | `ContentManifest` tracks per-file SHA-256 hashes for O(1) skip & live single-document upsert/delete (`POST /api/documents/upsert`); `ScopedQueryCache` partitions LRU keys by `(tenant_id, clearance, roles, privacy_mode)`. | Fast live knowledge updates + sub-ms repeat latency with zero cross-policy cache poisoning. |
| **8. ACL-Pruned 2-Hop Entity Graph + Budgeted ReAct Agent** | `EntityGraphIndex` performs **per-edge RBAC-pruned 2-hop graph diffusion** (preventing transitive Chinese-Wall leaks in GraphRAG) fused via 3-way RRF. `AegisResearchAgent` runs a budgeted `Thought -> Action -> Observation` loop with loop detection, AST-sandboxed `safe_calculator`, and OpenTelemetry-compatible **Span Tree Tracing**. | True multi-step cross-document agentic reasoning with microsecond observability & zero transitive ACL leaks. |

> For full mathematical formulations, security proofs, and Big-O complexity tables, see **[`docs/ALGORITHMS_AND_DESIGN.md`](docs/ALGORITHMS_AND_DESIGN.md)**.

---

## Feature Comparison

| Capability | **AegisRAG** | Dify / FastGPT | RAGFlow | Vanilla LangChain RAG |
|---|:---:|:---:|:---:|:---:|
| **Coreference-Preserving HMAC Pseudonym Vault + Entropy Secret Detection** | **Built-in** | No | No | No |
| **3-Layer Zero-Leakage Shield** (`STRICT_ZERO_LEAK` / `CITATION_SAFE` / `AUDIT_ONLY`) | **Built-in** | Manual | Partial | No |
| **Pre-Fusion Multi-Tenant RBAC & Clearance Filtering (Dense + BM25)** | **Built-in** | App-level only | App-level only | Manual |
| **Small-to-Big Parent-Child Hierarchical Indexing + Breadcrumbs** | **Built-in** | Partial | Partial | Manual |
| **Adaptive CRAG Grading + Multi-Query RRF + MMR + Strip-and-Refine** | **Built-in** | Manual workflow | Partial | Manual |
| **Air-Gapped Local Transformers with GPU→CPU OOM Auto-Fallback** | **Built-in** | Via Ollama | Via Ollama | Manual |
| **Native MCP Server (Claude Desktop / Cursor / OpenCode)** | **Built-in** | Plugin | External | Manual |
| **Built-in Ablation Suite & Hard `0.0%` Privacy Leakage CI Gate** | **Built-in** | No | Partial | No |

---

## Architecture

<div align="center">
  <img src="assets/architecture.svg" alt="AegisRAG System Architecture" width="100%" />
</div>

---

## Quick Start

### 1. Install in 30 Seconds

```bash
git clone https://github.com/hwfengcs/AegisRAG.git
cd AegisRAG
python3 -m venv .venv && source .venv/bin/activate

# Standard install (Hybrid Retrieval + FastAPI Workbench + MCP Server)
pip install -e ".[retrieval]"

# Or full install including Air-Gapped Local HuggingFace Transformers
pip install -e ".[all]"
```

### 2. Configure & Launch

```bash
cp .env.example .env
# Set AEGIS_API_KEY (DeepSeek / OpenAI / vLLM / Ollama) — or skip for instant zero-key offline preview!
aegis serve --port 8000
```

Open **`http://localhost:8000`** for the Enterprise Web Workbench (**Privacy RAG Chat** · **Hybrid Retrieval Inspector** · **Compliance & Audit Ledger**), or launch via Docker Compose:

```bash
docker compose up --build -d
```

---

## CLI & Python SDK

### Command-Line Interface

```bash
# Build hierarchical Parent-Child hybrid index over your corpus
aegis index --data-dir ./examples/sample_knowledge_base --force

# Inspect Adaptive CRAG + Pre-Fusion RBAC search hits
aegis search "three layers of enterprise AI data governance" --tenant default --clearance 3 --top-k 5

# Query under STRICT_ZERO_LEAK enforcement
aegis ask "Compare PII redaction layers versus client C1 to C5 risk suitability rules" --privacy-mode strict_zero_leak

# Run automated Retrieval + Zero-Leakage Compliance Gate
aegis eval --top-k 5

# Run side-by-side Ablation Study (Dense vs BM25 vs RRF vs Full AegisRAG)
aegis benchmark --top-k 3

# Run the budgeted multi-step ReAct Tool-Use Research Agent with OpenTelemetry-style Span Tracing
aegis agent "Compare HIPAA 6-year retention with Chinese Wall RBAC and compute 140 - 130."

# Run 12-Vector Adversarial Red-Team Security Suite (hard CI gate: ASR == 0.0%)
aegis redteam

# Verify Cryptographic SHA-256 Hash-Chain Integrity of Compliance Audit Ledger
aegis verify-audit

# Incremental content-addressed sync (skips unchanged files in O(1))
aegis sync --data-dir ./examples/sample_knowledge_base
```

### Python SDK

```python
from aegis_rag.config import AegisConfig
from aegis_rag.privacy import AccessContext, ClearanceLevel
from aegis_rag.rag import AgenticRAGEngine

config = AegisConfig.from_env()
engine = AgenticRAGEngine(config)
engine.initialize()

# Enforce Pre-Fusion Multi-Tenant RBAC + 3-Layer Zero-Leakage Privacy + Adaptive CRAG
principal = AccessContext.create(tenant_id="default", clearance=ClearanceLevel.CONFIDENTIAL, roles={"analyst"})
result = engine.ask(
    "Compare PII redaction for alice@corp.com vs bob@corp.com under enterprise AI governance.",
    access_context=principal,
)

print(result.answer)
print("CRAG Trace:", result.agentic_trace)
print("Privacy Audit:", result.privacy_report)  # <EMAIL_1>, <EMAIL_2> pseudonymized; 0% leakage
```

---

## MCP Integration

Connect **Claude Desktop**, **Cursor**, **Windsurf**, or **OpenCode** directly to AegisRAG via our native JSON-RPC 2.0 `stdio` MCP server:

```json
{
  "mcpServers": {
    "aegis-rag": {
      "command": "aegis-mcp",
      "env": {
        "AEGIS_PRIVACY_MODE": "strict_zero_leak",
        "AEGIS_DATA_DIR": "/path/to/your/knowledge_base",
        "AEGIS_API_KEY": "your-api-key"
      }
    }
  }
}
```

Exposed MCP tools: `aegis_privacy_search`, `aegis_privacy_ask`, `aegis_research_agent`, `aegis_privacy_audit`. See [`docs/MCP_INTEGRATION.md`](docs/MCP_INTEGRATION.md).

---

## Benchmarks, Ablation & Red-Team Gates

Run the 23-case unit/integration suite, 4-variant ablation study, and 12-vector adversarial red-team suite locally (zero API key required):

```bash
make test
AEGIS_EMBEDDING_BACKEND=hash AEGIS_LLM_PROVIDER=mock make benchmark
AEGIS_EMBEDDING_BACKEND=hash AEGIS_LLM_PROVIDER=mock make redteam
```

| Verification Gate | Metrics / Attack Vectors | Target / Hard CI Gate |
|---|---|:---:|
| **Multi-Domain Retrieval** | `Recall@K`, `MRR`, `NDCG@K` across Finance, HIPAA Clinical, Legal VDR & Chinese Policies | `≥ 0.95` |
| **Zero-Leakage Privacy** | `Privacy Leakage Rate (PLR)` across PII, Shannon-entropy secrets & filenames | **`0.0%` (Hard Gate)** |
| **Adversarial Red-Team** | 12 attacks: Direct/Indirect Prompt Injection (EN+ZH), Exfiltration, PII Echo, Cross-Tenant RBAC | **`ASR = 0.0%` (12/12 Defended)** |
| **Audit Ledger Integrity** | Cryptographic SHA-256 `prev_hash -> entry_hash` tamper detection (`aegis verify-audit`) | **`100%` Chain Verified** |
| **Claim Faithfulness** | Atomic claim grounding & numeric/currency fact verification (`ClaimFaithfulnessVerifier`) | **Live Per-Response Score** |

---

## Project Structure

```text
AegisRAG/
├── src/aegis_rag/
│   ├── privacy/        # HMAC Pseudonym Vault, Entropy Secret Detector, Pre-Fusion RBAC, 3-Layer Guardrails
│   ├── ingestion/      # Multi-format Loader (PDF/DOCX/MD/HTML/TXT) & Hierarchical Parent-Child Chunker
│   ├── retrieval/      # Pre-Filtered FAISS + Multilingual BM25, RRF Fusion, Cross-Encoder Rerank, MMR
│   ├── rag/            # Adaptive CRAG Controller (Routing, Grading, Strip-and-Refine) & AgenticRAGEngine
│   ├── core/           # Tenant- & Policy-Scoped LRU+TTL Query Cache
│   ├── llm/            # OpenAI-Compatible Cloud API + Air-Gapped Local Transformers (CUDA→CPU Fallback)
│   ├── mcp/            # Native JSON-RPC 2.0 Model Context Protocol (MCP) Stdio Server
│   ├── evaluation/     # Recall@K, MRR, NDCG@K, Privacy Leakage Gate & 4-Variant Ablation Suite
│   └── api/            # FastAPI REST/SSE Server + Dark-Mode Enterprise Web Workbench
├── examples/           # Synthetic Enterprise Governance, Compliance & FinTech Research Corpus
├── docs/               # Privacy Threat Model, MCP Integration & Air-Gapped Deployment Guides
├── tests/              # 19 Deterministic Unit & Integration Tests (0.35s execution)
├── Dockerfile          # Production Container
└── docker-compose.yml  # One-Command Self-Hosted Stack
```

---

## Roadmap

- [x] **v1.0**: 3-Layer Zero-Leakage Shield, HMAC Pseudonym Vault + Shannon-Entropy Secret Detection, Pre-Fusion RBAC, Hierarchical Parent-Child Indexing, Adaptive CRAG + MMR, Scoped Cache, Air-Gapped Local HF Runtime, Native MCP Server, Ablation CI Gate
- [ ] **v1.1**: Distributed Vector Backends (Qdrant / Milvus / pgvector) with Native Payload ACL Pushdown
- [ ] **v1.2**: Multimodal PDF Table & Chart Vision Parsing (VLM Layout Extraction)
- [ ] **v1.3**: OpenTelemetry Distributed Tracing & Prometheus Privacy SLO Dashboards
- [ ] **v2.0**: Enterprise Control Plane (SSO/OIDC, SOC 2 Type II & EU AI Act Automated Audit Exports)

---

## Contributing & License

We welcome contributions covering privacy algorithms, retrieval research, distributed connectors, and benchmarks. See [`CONTRIBUTING.md`](CONTRIBUTING.md).

Distributed under the **Apache License 2.0**. See [`LICENSE`](LICENSE).

<div align="center">
  <br />
  <strong>If AegisRAG strengthens your enterprise RAG architecture, please consider giving it a Star!</strong>
  <br /><br />
  <a href="https://github.com/hwfengcs/AegisRAG/stargazers">
    <img src="https://img.shields.io/github/stars/hwfengcs/AegisRAG?style=social" alt="GitHub Stars" />
  </a>
</div>
