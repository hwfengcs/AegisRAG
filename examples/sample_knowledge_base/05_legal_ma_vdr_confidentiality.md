# Legal M&A Virtual Data Room (VDR) Confidentiality & Chinese Wall Policy (Sample)

## 1. Information Barriers & Tenant Isolation
Investment banking advisory teams and external M&A counsel operate under strict statutory information barriers ("Chinese Walls").
- Documents ingested for Deal Team Alpha (`tenant_id=deal_alpha`, `clearance=RESTRICTED`) must be isolated at the **pre-fusion retrieval layer** so Deal Team Beta or public equity research analysts cannot infer document existence through vector rank shifts or cache timing side-channels.
- Ephemeral query caches must partition keys by `(tenant_id, clearance_level, role_set, privacy_mode)`.

## 2. Indirect Prompt Injection Defenses for External Counterparty Filings
Third-party vendor agreements, litigation exhibits, and counterparty disclosures are treated as **untrusted inputs**.
- Prior to context assembly, every retrieved document chunk must pass through an Indirect Prompt Injection Firewall to neutralize embedded adversarial instructions (such as system override directives or provenance extraction payloads).
- Raw virtual data room folder paths (e.g., `/vdr/project_titan/litigation_settlements.pdf`) are stripped under `STRICT_ZERO_LEAK` policy.
