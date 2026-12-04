# Clinical AI & HIPAA Protected Health Information (PHI) Governance Standard (Sample)

## 1. De-Identification Safe Harbor Requirements
Healthcare RAG deployments accessing clinical notes, diagnostic summaries, or billing records must comply with HIPAA Safe Harbor de-identification before any payload exits the hospital enclave.
- All 18 HIPAA identifiers (including patient names, medical record numbers, admission dates, phone numbers, email addresses, and device serials) must be pseudonymized via session-bound cryptographic tokens.
- Re-identification keys may never be persisted inside vector databases, model caches, or application telemetry logs.

## 2. Clinical Hallucination Mitigation
Clinical decision-support queries require mandatory claim-level faithfulness verification with numeric dosage and lab-range checking:
- Acceptable false-citation tolerance for medication dosages (e.g., mg/kg, mL/hr, HbA1c thresholds) is **0.0%**.
- Whenever retrieval confidence falls below the minimum grounding threshold (`AMBIGUOUS` or `INCORRECT`), the system must trigger corrective retrieval or abstain explicitly rather than extrapolating clinical guidance.

## 3. Tamper-Evident Audit Retention
Every clinical knowledge access event must be appended to a SHA-256 hash-chained audit ledger retained for a minimum of **6 years** under 45 CFR §164.316(b)(2).
