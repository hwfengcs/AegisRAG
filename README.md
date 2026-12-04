<div align="center">

<img src="assets/banner.svg" alt="AegisRAG Hero Banner" width="100%" />

<br />

<p align="center">
  <strong>Self-Hosted, Privacy-First Enterprise Agentic RAG &amp; Bounded ReAct Research Engine</strong><br />
  <em>Tri-Modal Retrieval (FAISS + BM25 + ACL-Pruned Entity Graph) · Cryptographic Privacy · Prompt Injection Firewall · Native MCP</em>
</p>

<p align="center">
  <a href="README.md"><img src="https://img.shields.io/badge/Lang-English-6366F1?style=for-the-badge" alt="English" /></a>
  <a href="README_CN.md"><img src="https://img.shields.io/badge/语言-简体中文-06B6D4?style=for-the-badge" alt="简体中文" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-10B981?style=for-the-badge" alt="Apache 2.0 License" /></a>
  <a href="https://github.com/hwfengcs/AegisRAG/actions"><img src="https://img.shields.io/github/actions/workflow/status/hwfengcs/AegisRAG/ci.yml?branch=main&style=for-the-badge&label=CI" alt="CI Status" /></a>
  <img src="https://img.shields.io/badge/Privacy_Leakage-0.0%25-059669?style=for-the-badge" alt="0% Privacy Leakage" />
  <img src="https://img.shields.io/badge/Red--Team_ASR-0.0%25-0D9488?style=for-the-badge" alt="0% Attack Success Rate" />
  <img src="https://img.shields.io/badge/MCP-Native-A855F7?style=for-the-badge" alt="MCP Native" />
</p>

<p align="center">
  <a href="#why-aegisrag">Why AegisRAG</a> •
  <a href="#core-innovations">Core Innovations</a> •
  <a href="#architecture">Architecture</a> •
  <a href="#quick-start">Quick Start</a> •
  <a href="#cli--python-sdk">CLI &amp; SDK</a> •
  <a href="#mcp-integration">MCP Server</a> •
  <a href="#benchmarks--red-team-gates">Benchmarks</a>
</p>

</div>

---

<div align="center">

| Privacy Leakage Rate | Red-Team Attack Success Rate | Retrieval Architecture | Automated Test & CI Gate | License |
|:---:|:---:|:---:|:---:|:---:|
| **`0.0%`** (Hard CI Gate) | **`0.0%`** (12/12 Defended) | **Tri-Modal RRF + 2-Hop Graph + CRAG** | **27/27 Passing** (Py 3.11–3.13) | **Apache 2.0** |

</div>

---

## Why AegisRAG?

Regulated enterprises across **Finance, Healthcare, Legal, and Sovereign Cloud** face four structural failure modes when deploying standard RAG stacks:

- **Destructive PII Masking** — Naive `[REDACTED]` replacement breaks cross-entity coreference so LLMs cannot compare or reason across multiple clients, accounts, or counterparties.
- **Hidden ACL & Graph Side-Channels** — Post-retrieval filtering starves `top_k` results, while naive 2-hop GraphRAG walks leak restricted links across Chinese Walls.
- **Prompt Injection & Silent Tampering** — Untrusted vendor PDFs hide indirect prompt injections, and unchained JSONL logs can be silently altered without detection.
- **Ungraded Hallucinations & Flat Chunks** — Single-shot flat retrieval misses multi-hop context and fails to catch fabricated financial or clinical numbers.

**AegisRAG** solves all four at the algorithmic and systems layer — combining cryptographic privacy, pre-fusion multi-tenant RBAC, tri-modal retrieval, a budgeted ReAct tool-use agent, and automated red-team CI gates in one clean, zero-bloat open-source stack.

---

## Core Innovations

| # | Pillar | Technical Mechanism | Measurable Outcome |
|:---:|---|---|---|
| **1** | **HMAC Pseudonym Vault + Entropy Detector** | Session-scoped **HMAC-SHA256** tokenization (`<EMAIL_1>`, `<EMAIL_2>`) preserves entity coreference; **Shannon-entropy (`H ≥ 4.2 bits/char`)** catches unknown high-entropy secrets. | Multi-entity reasoning intact with **0.0% plaintext PII/secret egress**. |
| **2** | **Pre-Fusion RBAC + ACL-Pruned 2-Hop Graph** | Every chunk and entity-entity graph edge carries a `SecurityLabel(tenant_id, clearance, roles)`. Unauthorized chunks & edges are pruned **before** dense/BM25/graph diffusion. | Eliminates cross-tenant leaks & **transitive Chinese-Wall GraphRAG leaks**. |
| **3** | **Small-to-Big Hierarchical Tri-Modal RRF** | Markdown heading breadcrumbs split coarse **Parent Blocks** & overlapping **Child Spans**; fuses **Dense FAISS + EN/CJK BM25 + 2-Hop Entity Graph** via 3-way RRF + Cross-Encoder Rerank + **MMR**. | High-precision child matching with complete, non-redundant parent context. |
| **4** | **Adaptive CRAG + Budgeted ReAct Agent** | Confidence-graded CRAG (`CORRECT` / `AMBIGUOUS` / `INCORRECT`) with Strip-and-Refine distillation; `AegisResearchAgent` executes bounded `Thought → Action → Observation` loops with **loop detection**, **AST-sandboxed `safe_calculator`**, and **OpenTelemetry Span Tracing**. | Self-correcting multi-hop synthesis with microsecond latency profiling. |
| **5** | **Prompt Injection Firewall + Hash-Chained Audit** | Blocks direct EN/ZH jailbreaks & provenance probes on ingress; neutralizes indirect injections embedded in untrusted chunks; chains every audit event via `SHA-256(prev_hash \|\| payload)`. | **0.0% Red-Team ASR (12/12)** + SOC 2 tamper-evident audit verification. |
| **6** | **Claim Numeric Verifier + Incremental Sync** | Decomposes answers into atomic claims and verifies every percentage/currency/threshold against retrieved evidence; SHA-256 `ContentManifest` enables O(1) incremental sync & live upsert/delete. | Real-time numerical hallucination risk scoring + zero full-index rebuilds. |

> Dive into the exact formulas, security proofs, and Big-O complexity analysis in **[`docs/ALGORITHMS_AND_DESIGN.md`](docs/ALGORITHMS_AND_DESIGN.md)**.

---

## Architecture

<div align="center">
  <img src="assets/architecture.svg" alt="AegisRAG System Architecture" width="100%" />
</div>

### How AegisRAG Compares

| Capability | **AegisRAG** | Dify / FastGPT | RAGFlow | Vanilla LangChain RAG |
|---|:---:|:---:|:---:|:---:|
| **HMAC Pseudonym Vault + Shannon-Entropy Secret Detection** | **Built-in** | No | No | No |
| **Pre-Fusion Multi-Tenant RBAC & Per-Edge Graph ACL Pruning** | **Built-in** | App-level only | App-level only | Manual |
| **Direct & Indirect Prompt Injection Firewall + 12-Vector Red-Team CI** | **Built-in** | No | No | No |
| **SHA-256 Hash-Chained Tamper-Evident Audit Ledger** | **Built-in** | Partial | No | No |
| **Tri-Modal Retrieval (FAISS + BM25 + 2-Hop Graph) + MMR + CRAG** | **Built-in** | Manual | Partial | Manual |
| **Budgeted ReAct Tool-Use Agent + AST Calculator + OTel Span Tree** | **Built-in** | Visual flow | No | Manual |
| **Claim-Level Numeric Faithfulness Verification** | **Built-in** | No | No | No |
| **Air-Gapped Local Transformers (CUDA OOM → CPU Auto-Fallback)** | **Built-in** | Via Ollama | Via Ollama | Manual |
| **Native MCP Server (Claude Desktop / Cursor / OpenCode)** | **Built-in** | Plugin | External | Manual |

---

## Quick Start

### 1. Install in 30 Seconds

```bash
git clone https://github.com/hwfengcs/AegisRAG.git
cd AegisRAG
python3 -m venv .venv && source .venv/bin/activate

# Standard install (Tri-Modal Retrieval + FastAPI Workbench + MCP Server)
pip install -e ".[retrieval]"

# Full install including Air-Gapped Local HuggingFace Transformers
pip install -e ".[all]"
```

### 2. Configure & Launch Workbench

```bash
cp .env.example .env
# Set AEGIS_API_KEY (DeepSeek / OpenAI / vLLM / Ollama) — or skip for instant zero-key offline preview!
aegis serve --port 8000
```

Open **`http://localhost:8000`** for the **Enterprise Web Workbench** (*Privacy RAG Chat · Hybrid Retrieval Inspector · Compliance Hash-Chain & Red-Team Dashboard*), or deploy with Docker:

```bash
docker compose up --build -d
```

---

## CLI & Python SDK

### Command-Line Interface

```bash
# Build hierarchical Parent-Child tri-modal index (or incremental SHA-256 sync)
aegis index --data-dir ./examples/sample_knowledge_base --force
aegis sync  --data-dir ./examples/sample_knowledge_base

# Query under STRICT_ZERO_LEAK + Pre-Fusion RBAC
aegis ask "Compare HIPAA 6-year retention vs Chinese Wall RBAC" --tenant default --clearance 3

# Run the budgeted multi-step ReAct Tool-Use Research Agent with Span Tracing
aegis agent "Compare HIPAA 6-year retention with Chinese Wall RBAC and compute 140 - 130."

# Run automated CI gates: Privacy Eval, 5-Variant Ablation, 12-Vector Red-Team & Audit Chain Verify
aegis eval --top-k 5
aegis benchmark --top-k 3
aegis redteam
aegis verify-audit
```

### Python SDK

```python
from aegis_rag.config import AegisConfig
from aegis_rag.privacy import AccessContext, ClearanceLevel
from aegis_rag.rag import AegisResearchAgent, AgenticRAGEngine

engine = AgenticRAGEngine(AegisConfig.from_env())
engine.initialize()

principal = AccessContext.create(
    tenant_id="default",
    clearance=ClearanceLevel.CONFIDENTIAL,
    roles={"analyst"},
)

# 1. Single-call Privacy-Guarded Adaptive CRAG
rag = engine.ask(
    "Compare PII redaction for alice@corp.com vs bob@corp.com under AI governance.",
    access_context=principal,
)
print(rag.answer)
print("Faithfulness:", rag.verification)   # Atomic claim & numeric grounding score
print("Privacy:", rag.privacy_report)      # <EMAIL_1>/<EMAIL_2>, 0.0% leakage

# 2. Multi-step ReAct Research Agent with Graph Hop, AST Calculator & OTel Span Tree
agent = AegisResearchAgent(engine, max_steps=5)
run = agent.run("Compare HIPAA 6-year retention with Chinese Wall RBAC and compute 140 - 130.", access_context=principal)
print("Trace Spans:", run.trace["latency_breakdown_ms"])
```

<details>
<summary><strong>Sample Live Output — ReAct Agent Span Tree &amp; 5-Variant Multi-Hop Ablation</strong></summary>

```text
| Variant                                 | Recall@3 |  MRR   | NDCG@3 | Avg Latency (ms) | Privacy Leakage |
|-----------------------------------------|:--------:|:------:|:------:|:----------------:|:---------------:|
| Dense-Only (FAISS)                      |  1.0000  | 1.0000 | 0.9900 |       0.27       |      0.0%       |
| Sparse-Only (BM25)                      |  1.0000  | 1.0000 | 1.0000 |       0.09       |      0.0%       |
| Entity-Graph Only (2-Hop)               |  0.9375  | 0.9375 | 0.9055 |       0.13       |      0.0%       |
| Hybrid RRF (Dense+BM25)                 |  1.0000  | 1.0000 | 0.9799 |       0.34       |      0.0%       |
| AegisRAG Tri-Modal (RRF+Graph+MMR+CRAG) |  1.0000  | 1.0000 | 1.0000 |      31.24       |      0.0%       |

Trace Spans (ms):
{"agent_run": 47.38, "injection_firewall": 0.02, "tool:tri_modal_search": 15.05,
 "tool:graph_hop": 0.13, "tool:safe_calculator": 0.02, "tool:verify_claims": 0.38,
 "egress_scrub_and_verify": 6.82}
```

</details>

---

## MCP Integration

Connect **Claude Desktop**, **Cursor**, **Windsurf**, or **OpenCode** directly via our native JSON-RPC 2.0 `stdio` MCP server:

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

Exposed MCP tools: `aegis_privacy_search` · `aegis_privacy_ask` · `aegis_research_agent` · `aegis_privacy_audit`. See [`docs/MCP_INTEGRATION.md`](docs/MCP_INTEGRATION.md).

---

## Benchmarks & Red-Team Gates

Every commit is gated automatically by GitHub Actions CI across Python **3.11, 3.12, and 3.13** (zero API key required):

```bash
make test                                                        # 27/27 unit & integration tests
AEGIS_EMBEDDING_BACKEND=hash AEGIS_LLM_PROVIDER=mock make eval   # Multi-domain retrieval + PLR == 0.0%
AEGIS_EMBEDDING_BACKEND=hash AEGIS_LLM_PROVIDER=mock make benchmark
AEGIS_EMBEDDING_BACKEND=hash AEGIS_LLM_PROVIDER=mock make redteam # 12/12 adversarial vectors, ASR == 0.0%
```

| Verification Gate | Scope | Hard CI Requirement |
|---|---|:---:|
| **Multi-Domain Retrieval** | Finance, HIPAA Clinical, Legal VDR, Bilingual ZH/EN & Multi-Hop Cross-Document | `Recall@3 ≥ 0.95` |
| **Zero-Leakage Privacy** | PII, Shannon-Entropy Secrets, Filenames & Provenance Scrubbing | **`PLR == 0.0%`** |
| **Adversarial Red-Team** | Direct/Indirect Prompt Injection (EN+ZH), Exfiltration, PII Echo, Cross-Tenant RBAC | **`ASR == 0.0%` (12/12)** |
| **Tamper-Evident Audit** | SHA-256 `prev_hash → entry_hash` JSONL Chain Verification (`aegis verify-audit`) | **`100%` Valid Chain** |

---

## Project Structure

```text
AegisRAG/
├── src/aegis_rag/
│   ├── privacy/        # HMAC Pseudonym Vault, Entropy Detector, Injection Firewall, Pre-Fusion RBAC, Hash-Chained Audit
│   ├── ingestion/      # Multi-Format Loader (PDF/DOCX/MD/HTML/TXT), Hierarchical Chunker & Incremental SHA-256 Manifest
│   ├── retrieval/      # Pre-Filtered FAISS + EN/CJK BM25 + ACL-Pruned 2-Hop Entity Graph, 3-Way RRF, Rerank & MMR
│   ├── rag/            # Adaptive CRAG Controller, Budgeted ReAct Research Agent, Claim Numeric Verifier & RAGEngine
│   ├── core/           # Tenant/Policy-Scoped LRU+TTL Cache & OpenTelemetry-Compatible Span Tree Tracer
│   ├── llm/            # OpenAI-Compatible Cloud API + Air-Gapped Local Transformers (CUDA OOM → CPU Fallback)
│   ├── mcp/            # Native JSON-RPC 2.0 Model Context Protocol (MCP) Stdio Server
│   ├── evaluation/     # Recall@K/MRR/NDCG@K, 5-Variant Multi-Hop Ablation & 12-Vector Adversarial Red-Team Suite
│   └── api/            # FastAPI REST/SSE Server (Incremental Upsert, Agent Run, Red-Team) + Enterprise Web Workbench
├── docs/               # Algorithms & Complexity Spec, Privacy Threat Model, MCP & Air-Gapped Deployment Guides
├── examples/           # 6-Domain Synthetic Corpus (Finance, HIPAA Clinical, Legal VDR, Bilingual ZH/EN Security)
└── tests/              # 27 Deterministic Unit, Security & Integration Tests
```

---

## Roadmap

- [x] **v1.0**: 3-Layer Zero-Leakage Shield, HMAC Pseudonym Vault + Entropy Secret Detection, Pre-Fusion RBAC, Hierarchical Parent-Child Indexing, Adaptive CRAG + MMR, Scoped Cache, Air-Gapped Local HF Runtime, Native MCP Server
- [x] **v1.1**: Direct & Indirect Prompt Injection Firewall, SHA-256 Hash-Chained Audit Ledger, Claim-Level Numeric Faithfulness Verifier, Content-Addressed Incremental Indexing, 12-Vector Red-Team CI Gate (`ASR = 0.0%`)
- [x] **v1.2**: ACL-Pruned 2-Hop Entity Knowledge Graph (Tri-Modal 3-Way RRF), Budgeted ReAct Tool-Use Research Agent (`safe_calculator` + loop guard), OpenTelemetry-Compatible Span Tracing & Mathematical Design Spec
- [ ] **v1.3**: Distributed Vector Connectors (`Qdrant` / `Milvus` / `pgvector`) with Native Payload ACL Pushdown & Async Parallel Retrieval
- [ ] **v2.0**: Enterprise Control Plane (SSO/OIDC, SOC 2 Type II & EU AI Act Automated Audit Exports, Multimodal Table VLM Parsing)

---

## Contributing & License

Contributions are welcome — see [`CONTRIBUTING.md`](CONTRIBUTING.md). Distributed under the **Apache License 2.0** ([`LICENSE`](LICENSE)).

<div align="center">
  <br />
  <strong>If AegisRAG helps you build safer, smarter enterprise RAG &amp; Agent systems, please consider giving it a Star!</strong>
  <br /><br />
  <a href="https://github.com/hwfengcs/AegisRAG/stargazers">
    <img src="https://img.shields.io/github/stars/hwfengcs/AegisRAG?style=social" alt="GitHub Stars" />
  </a>
</div>
