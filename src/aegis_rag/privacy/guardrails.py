"""3-Layer Privacy Guardrails: Coreference-Preserving PII Pseudonymization, Entropy Secret Detection, Context Isolation & Audit Trail."""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from aegis_rag.privacy.policies import PrivacyMode, PrivacyPolicy
from aegis_rag.privacy.vault import PseudonymVault, find_high_entropy_secrets


@dataclass
class PrivacyReport:
    """Structured telemetry returned for every guarded request."""

    mode: str
    pii_redactions: Dict[str, int] = field(default_factory=dict)
    entropy_secrets_caught: int = 0
    source_leakage_scrubs: int = 0
    blocklist_hits: int = 0
    metadata_stripped: bool = False
    pseudonymized_entities: int = 0
    clean: bool = True

    def total_interventions(self) -> int:
        return (
            sum(self.pii_redactions.values())
            + self.entropy_secrets_caught
            + self.source_leakage_scrubs
            + self.blocklist_hits
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mode": self.mode,
            "pii_redactions": dict(self.pii_redactions),
            "entropy_secrets_caught": self.entropy_secrets_caught,
            "source_leakage_scrubs": self.source_leakage_scrubs,
            "blocklist_hits": self.blocklist_hits,
            "metadata_stripped": self.metadata_stripped,
            "pseudonymized_entities": self.pseudonymized_entities,
            "total_interventions": self.total_interventions(),
            "clean": self.clean,
        }


@dataclass
class AuditEvent:
    """Immutable compliance audit entry written to JSONL ledger."""

    timestamp: float
    event_type: str
    privacy_mode: str
    query_fingerprint: str
    interventions: int
    details: Dict[str, Any]


# High-precision regex detectors for PII, financial identifiers, and known API secrets
_PII_PATTERNS: List[Tuple[str, re.Pattern[str], str]] = [
    (
        "api_secret",
        re.compile(r"\b(?:sk-[A-Za-z0-9_-]{16,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})\b"),
        "SECRET",
    ),
    (
        "email",
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
        "EMAIL",
    ),
    (
        "phone_cn",
        re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)"),
        "PHONE",
    ),
    (
        "phone_intl",
        re.compile(r"\+\d{1,3}[-.\s]?\(?\d{2,4}\)?[-.\s]?\d{3,4}[-.\s]?\d{3,4}"),
        "PHONE",
    ),
    (
        "national_id_cn",
        re.compile(r"(?<!\d)[1-9]\d{5}(?:19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\d{3}[\dXx](?!\d)"),
        "ID",
    ),
    (
        "ssn_us",
        re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
        "SSN",
    ),
    (
        "credit_card",
        re.compile(r"(?<!\d)(?:\d{4}[-\s]?){3}\d{4}(?!\d)"),
        "CARD",
    ),
    (
        "ipv4_private",
        re.compile(r"\b(?:10\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])|192\.168)\.\d{1,3}\.\d{1,3}\b"),
        "INTERNAL_IP",
    ),
]

# Phrases and patterns that inadvertently leak internal document provenance in STRICT_ZERO_LEAK mode
_SOURCE_LEAKAGE_PATTERNS: List[re.Pattern[str]] = [
    re.compile(
        r"(?:根据|依据|参考|据)(?:提供的|上述|内部|以下)?(?:参考)?(?:文档|文件|资料|手册|PDF|Word)(?:显示|提到|内容|表明|规定)?[，,:：\s]*",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:according to|based on|as stated in|referenced in)\s+(?:the\s+)?(?:provided\s+|internal\s+)?(?:document|file|pdf|manual|policy\s+doc)s?\b[,:\s]*",
        re.IGNORECASE,
    ),
    re.compile(r"[《「\[][^》」\]]{1,80}\.(?:pdf|docx?|txt|md|xlsx?)[》」\]]", re.IGNORECASE),
    re.compile(r"\b[\w\-/\\]+\.(?:pdf|docx?|xlsx?|pptx)\b", re.IGNORECASE),
    re.compile(r"(?:第\s*\d+\s*页|版本\s*v?\d+(?:\.\d+)*|修订版|\(\d{4}年\d{1,2}月\d{1,2}日修订\))", re.IGNORECASE),
]


class PrivacyGuardrails:
    """Enforces 3-layer privacy protection across ingestion, retrieval, and generation."""

    def __init__(self, policy: Optional[PrivacyPolicy] = None, use_pseudonym_vault: bool = True):
        self.policy = policy or PrivacyPolicy()
        self.use_pseudonym_vault = use_pseudonym_vault
        self._blocklist_patterns: List[re.Pattern[str]] = [
            re.compile(re.escape(term), re.IGNORECASE)
            for term in self.policy.custom_blocklist
            if term.strip()
        ]
        self._recent_events: List[Dict[str, Any]] = []

    def sanitize_input(
        self,
        text: str,
        vault: Optional[PseudonymVault] = None,
    ) -> Tuple[str, PrivacyReport]:
        """Layer 1: Coreference-preserving PII/secret pseudonymization + Shannon-entropy secret detection."""
        report = PrivacyReport(mode=self.policy.mode.value)
        sanitized = text
        active_vault = vault if vault is not None else (PseudonymVault() if self.use_pseudonym_vault else None)

        if self.policy.redact_pii or self.policy.redact_secrets:
            for name, pattern, tag in _PII_PATTERNS:
                if name == "api_secret" and not self.policy.redact_secrets:
                    continue
                if name != "api_secret" and not self.policy.redact_pii:
                    continue

                def _replace(match: re.Match[str], _tag: str = tag) -> str:
                    if active_vault is not None:
                        return active_vault.tokenize(_tag, match.group(0))
                    return f"[REDACTED_{_tag}]"

                sanitized, count = pattern.subn(_replace, sanitized)
                if count > 0:
                    report.pii_redactions[name] = report.pii_redactions.get(name, 0) + count

        # Catch unknown high-entropy API keys / bearer tokens via Shannon entropy analysis
        if self.policy.redact_secrets:
            for secret_tok in find_high_entropy_secrets(sanitized):
                replacement = active_vault.tokenize("HIGH_ENTROPY_SECRET", secret_tok) if active_vault else "[REDACTED_SECRET]"
                sanitized = sanitized.replace(secret_tok, replacement)
                report.entropy_secrets_caught += 1

        for pattern in self._blocklist_patterns:
            def _replace_entity(match: re.Match[str]) -> str:
                if active_vault is not None:
                    return active_vault.tokenize("ENTITY", match.group(0))
                return "[REDACTED_ENTITY]"

            sanitized, count = pattern.subn(_replace_entity, sanitized)
            if count > 0:
                report.blocklist_hits += count

        if active_vault is not None:
            report.pseudonymized_entities = active_vault.entity_count
        report.clean = report.total_interventions() == 0
        return sanitized, report

    def isolate_contexts(
        self,
        retrieved_items: List[Dict[str, Any]],
        vault: Optional[PseudonymVault] = None,
    ) -> Tuple[List[Dict[str, Any]], bool]:
        """Layer 2: Strip or anonymize source metadata before assembling the LLM context window."""
        if self.policy.mode == PrivacyMode.STRICT_ZERO_LEAK or self.policy.strip_source_metadata:
            isolated = []
            for item in retrieved_items:
                clean_text, _ = self.sanitize_input(item.get("content", ""), vault=vault)
                isolated.append({"content": clean_text})
            return isolated, True

        if self.policy.mode == PrivacyMode.CITATION_SAFE:
            anonymized = []
            for idx, item in enumerate(retrieved_items, start=1):
                clean_text, _ = self.sanitize_input(item.get("content", ""), vault=vault)
                anonymized.append(
                    {
                        "source_id": f"SRC-{idx:02d}",
                        "content": clean_text,
                        "score": round(float(item.get("score", 0.0)), 4),
                    }
                )
            return anonymized, False

        return [dict(item) for item in retrieved_items], False

    def scrub_output(
        self,
        response: str,
        report: Optional[PrivacyReport] = None,
        vault: Optional[PseudonymVault] = None,
    ) -> Tuple[str, PrivacyReport]:
        """Layer 3: Scrub egress responses to guarantee zero source-origin or PII leakage."""
        active_report = report or PrivacyReport(mode=self.policy.mode.value)
        cleaned = response

        if self.policy.redact_pii or self.policy.redact_secrets:
            for name, pattern, tag in _PII_PATTERNS:
                if name == "api_secret" and not self.policy.redact_secrets:
                    continue
                if name != "api_secret" and not self.policy.redact_pii:
                    continue

                def _replace(match: re.Match[str], _tag: str = tag) -> str:
                    if vault is not None:
                        return vault.tokenize(_tag, match.group(0))
                    return f"[REDACTED_{_tag}]"

                cleaned, count = pattern.subn(_replace, cleaned)
                if count > 0:
                    active_report.pii_redactions[name] = active_report.pii_redactions.get(name, 0) + count

        if self.policy.redact_secrets:
            for secret_tok in find_high_entropy_secrets(cleaned):
                cleaned = cleaned.replace(secret_tok, "[REDACTED_SECRET]")
                active_report.entropy_secrets_caught += 1

        for pattern in self._blocklist_patterns:
            cleaned, count = pattern.subn("[REDACTED_ENTITY]", cleaned)
            if count > 0:
                active_report.blocklist_hits += count

        if self.policy.scrub_output_leakage:
            for pattern in _SOURCE_LEAKAGE_PATTERNS:
                cleaned, count = pattern.subn("", cleaned)
                if count > 0:
                    active_report.source_leakage_scrubs += count

        cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
        active_report.clean = active_report.total_interventions() == 0
        return cleaned, active_report

    def detect_leakage(self, text: str, known_filenames: Optional[List[str]] = None) -> List[str]:
        """Inspect text for any residual PII, high-entropy secret, or filename disclosure."""
        findings: List[str] = []
        for name, pattern, _ in _PII_PATTERNS:
            if pattern.search(text):
                findings.append(f"pii:{name}")
        if find_high_entropy_secrets(text):
            findings.append("secret:high_entropy")
        for idx, pattern in enumerate(_SOURCE_LEAKAGE_PATTERNS):
            if pattern.search(text):
                findings.append(f"source_phrase:{idx}")
        for fname in known_filenames or []:
            stem = Path(fname).stem
            if fname and fname.lower() in text.lower():
                findings.append(f"filename:{fname}")
            elif stem and len(stem) >= 4 and stem.lower() in text.lower():
                findings.append(f"doc_stem:{stem}")
        return findings

    def record_audit(
        self,
        event_type: str,
        query: str,
        report: PrivacyReport,
        extra: Optional[Dict[str, Any]] = None,
    ) -> AuditEvent:
        """Append a privacy-safe (hashed query) audit event to JSONL ledger and ring buffer."""
        fingerprint = hashlib.sha256(query.encode("utf-8")).hexdigest()[:16]
        event = AuditEvent(
            timestamp=time.time(),
            event_type=event_type,
            privacy_mode=self.policy.mode.value,
            query_fingerprint=fingerprint,
            interventions=report.total_interventions(),
            details={**report.to_dict(), **(extra or {})},
        )
        payload = {
            "timestamp": event.timestamp,
            "event_type": event.event_type,
            "privacy_mode": event.privacy_mode,
            "query_fingerprint": event.query_fingerprint,
            "interventions": event.interventions,
            "details": event.details,
        }
        self._recent_events.append(payload)
        if len(self._recent_events) > 200:
            self._recent_events = self._recent_events[-200:]

        if self.policy.audit_log_path:
            try:
                log_path = Path(self.policy.audit_log_path)
                log_path.parent.mkdir(parents=True, exist_ok=True)
                with open(log_path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(payload, ensure_ascii=False) + "\n")
            except OSError:
                pass

        return event

    def get_recent_audit_events(self, limit: int = 50) -> List[Dict[str, Any]]:
        return list(reversed(self._recent_events[-limit:]))
