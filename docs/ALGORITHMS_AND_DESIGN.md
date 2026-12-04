# AegisRAG: Algorithms, Complexity & Systems Design Deep Dive

This document outlines the mathematical formulations, security invariants, complexity tradeoffs, and failure-mode mitigations implemented in **AegisRAG**.

---

## 1. Tri-Modal Retrieval & 3-Way Reciprocal Rank Fusion (RRF)

Enterprise queries span three orthogonal relevance regimes:
1. **Semantic paraphrase queries** → Dense Vector Search (`FAISS IndexFlatIP`, cosine similarity on L2-normalized embeddings).
2. **Exact clause / regulatory code / numeric queries** (e.g., `45 CFR §164.316(b)(2)`, `C1–C5`, `140%`) → Multilingual Okapi **BM25** (Latin words + CJK unigrams/bigrams/Jieba).
3. **Cross-document relational & multi-hop queries** → **ACL-Pruned 2-Hop Entity Knowledge Graph** (`EntityGraphIndex`).

Given candidate ranks $r_d(i), r_s(i), r_g(i)$ from Dense, Sparse, and Graph indices respectively, AegisRAG computes rank-scale-invariant fusion:

$$\text{RRF}(i) = \frac{w_d}{k + r_d(i)} + \frac{w_s}{k + r_s(i)} + \frac{w_g}{k + r_g(i)}, \quad k = 60$$

### Pre-Fusion RBAC & Transitive Chinese-Wall Safety
Standard GraphRAG has a subtle security flaw: **transitive ACL leakage**. If public document $A$ mentions entity $e_1$, restricted document $B$ links $e_1 \leftrightarrow e_2$, and public document $C$ mentions $e_2$, naive 2-hop graph traversal reveals the hidden link between $e_1$ and $e_2$ to an unauthorized principal.

AegisRAG eliminates this by anchoring every entity-entity edge $(u, v)$ to its supporting chunk set $S(u, v)$ and enforcing:

$$S_{\text{permitted}}(u, v) = S(u, v) \cap \{i \mid \text{AccessContext.permits}(\text{label}_i)\}$$

If $S_{\text{permitted}}(u, v) = \emptyset$, the edge is pruned **before** personalized diffusion weight transfer:

$$W^{(2)}(v) = \max_{u \in \mathcal{N}_{\text{auth}}(v)} \left( W^{(1)}(u) \cdot \gamma \cdot \frac{\text{IDF}(v)}{1 + \ln(1 + \deg(u))} \right)$$

---

## 2. Maximal Marginal Relevance (MMR) + Small-to-Big Parent Expansion

To prevent redundant near-duplicate chunks from consuming context budget, AegisRAG applies greedy MMR over top reranked candidates:

$$d^* = \arg\max_{d_i \in R \setminus S} \left[ \lambda \cdot \hat{s}(d_i, q) - (1 - \lambda) \max_{d_j \in S} \cos(\mathbf{v}_i, \mathbf{v}_j) \right], \quad \lambda = 0.72$$

Matched fine-grained **Child Spans** ($\sim 160$ tokens) are then expanded and deduplicated into their parent **Section Blocks** ($\sim 512$ tokens with Markdown heading breadcrumbs) prior to Layer-2 context isolation.

---

## 3. Adaptive CRAG Controller & Multi-Step ReAct Research Agent

### CRAG Retrieval Confidence Calibration
For every retrieval pass, `AgenticRetrievalController` computes a composite confidence signal:

$$C(q, H) = 0.55 \cdot \text{Cov}(q, H_{1:3}) + 0.25 \cdot \text{Agree}_{\text{dense}\cap\text{bm25}}(H_{1:3}) + 0.20 \cdot \tilde{s}_1$$

- $C \ge 0.42 \Rightarrow \text{CORRECT}$: proceed directly to synthesis.
- $0.16 \le C < 0.42 \Rightarrow \text{AMBIGUOUS}$: trigger corrective sub-query expansion + sentence-level **Strip-and-Refine** distillation.
- $C < 0.16 \Rightarrow \text{INCORRECT}$: grounded abstention to prevent hallucination.

### Budgeted ReAct Tool-Use Loop (`AegisResearchAgent`)
Executes a bounded `Thought -> Action -> Observation` loop (`max_steps = 5`) with:
- **Deterministic Action-Signature Loop Guard**: halts immediately if the model proposes a duplicate `(tool, canonical_args)` pair.
- **AST-Sandboxed Arithmetic (`safe_eval_math`)**: prevents both LLM math errors and Python `eval()` RCE vulnerabilities.
- **OpenTelemetry-Compatible Span Tree (`TraceContext`)**: records nested microsecond spans across every firewall check, retrieval leg, tool call, and claim verifier.

---

## 4. Cryptographic Privacy & Tamper-Evident Auditing

1. **HMAC-SHA256 Session Pseudonymization (`PseudonymVault`)**: Maps entity values $x$ to opaque placeholders `<TYPE_k>` using $\text{HMAC}_{K_{\text{session}}}(\text{type} \parallel x)$, preserving cross-entity coreference across multi-turn prompts while preventing plaintext PII egress.
2. **Shannon-Entropy Secret Detection**: Flags unknown tokens matching $H(s) = -\sum_c p(c) \log_2 p(c) \ge 4.2$ bits/char with mixed character classes.
3. **Tamper-Evident Hash-Chained Audit Log**:
   $$h_t = \text{SHA-256}\big(h_{t-1} \parallel \text{canonical\_json}(\text{event}_t)\big), \quad h_0 = 0^{64}$$
   Any modification, insertion, or deletion of a historical JSONL line breaks the chain and is caught by `aegis verify-audit`.

---

## 5. Complexity Analysis

| Component | Time Complexity | Space Complexity | Notes |
|---|---|---|---|
| Dense Search (`IndexFlatIP`) | $O(N \cdot d)$ | $O(N \cdot d)$ | Exact cosine; swappable for IVF/HNSW |
| Multilingual BM25 | $O(|q| \cdot \bar{df})$ | $O(N \cdot \bar{L})$ | Pre-filtered by $O(1)$ set membership |
| 2-Hop Entity Graph Diffusion | $O(|E_q| \cdot \bar{\deg})$ | $O(|V| + |E|)$ | Per-edge ACL pruning during walk |
| Greedy MMR ($K$ of $M$ candidates) | $O(K \cdot M \cdot d)$ | $O(M \cdot d)$ | Bounded $M \le 30 \Rightarrow < 1\text{ ms}$ |
| Incremental Manifest Sync | $O(|D_{\text{changed}}|)$ | $O(|D|)$ | $O(1)$ SHA-256 skip on unchanged docs |
| Hash-Chain Audit Verification | $O(T)$ | $O(1)$ | Streaming single-pass verification |
