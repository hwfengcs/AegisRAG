# AegisRAG 3-Layer Privacy Threat Model

Regulated organizations (banking, insurance, legal, healthcare, defense) face a core dilemma when adopting RAG: **traditional RAG frameworks leak document provenance, internal filenames, taxonomy structure, and raw PII directly into external LLM prompts and user-facing outputs.**

AegisRAG addresses this through three independent, auditable defense boundaries:

## Defense Boundaries

| Layer | Stage | Enforcement Mechanism |
|---|---|---|
| **Layer 1: Ingress Shield** | Pre-retrieval & Ingestion | Deterministic regex & blocklist redaction of emails, phone numbers, national IDs, SSNs, payment cards, RFC-1918 internal IPs, cloud/LLM API keys, and custom confidential entities. |
| **Layer 2: Context Isolation** | Prompt Assembly | In `strict_zero_leak`, strips all filenames, filesystem paths, chunk IDs, and revision dates before LLM context construction. In `citation_safe`, replaces raw paths with opaque ephemeral tags (`[SRC-01]`). |
| **Layer 3: Egress Scrubber & Audit Ledger** | Post-generation | Scrubs accidental provenance phrasing (`According to the provided document...`, `根据文档显示...`, `*.pdf`), blocks PII echoing, and logs SHA-256 query fingerprints (never plaintext PII) to an append-only JSONL compliance ledger. |

## Policy Modes

- **`strict_zero_leak`** (Default): Maximum protection. External users receive accurate domain answers as if natively known by the model, with zero document-origin exposure (`sources: []`).
- **`citation_safe`**: Ideal for internal analysts & auditors needing verifiable grounding via opaque IDs (`[SRC-01]`) without exposing raw directory structures or unredacted PII.
- **`audit_only`**: Full citations enabled while continuing to log security telemetry for internal benchmarking.

## Automated Compliance Gate

Run the built-in compliance verifier in CI:

```bash
aegis eval --top-k 5
```

CI enforces `privacy_leakage_rate == 0.0` across all test prompts before merging.
