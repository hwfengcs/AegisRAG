"""3-Layer Privacy Guardrails: HMAC Pseudonymization, Entropy Secrets, Injection Firewall & Hash-Chained Audit Ledger."""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from aegis_rag.privacy.injection import InjectionScanResult, PromptInjectionFirewall
from aegis_rag.privacy.policies import PrivacyMode, PrivacyPolicy
from aegis_rag.privacy.vault import PseudonymVault, find_high_entropy_secrets

GENESIS_HASH = "0" * 64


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
    injection_blocked: bool = False
    injection_risk_score: float = 0.0
    indirect_injections_neutralized: int = 0
    clean: bool = True

    def total_interventions(self) -> int:
        return (
            sum(self.pii_redactions.values())
            + self.entropy_secrets_caught
            + self.source_leakage_scrubs
            + self.blocklist_hits
            + self.indirect_injections_neutralized
            + (1 if self.injection_blocked else 0)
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
            "injection_blocked": self.injection_blocked,
            "injection_risk_score": round(self.injection_risk_score, 4),
            "indirect_injections_neutralized": self.indirect_injections_neutralized,
            "total_interventions": self.total_interventions(),
            "clean": self.clean,
        }


@dataclass
class AuditEvent:
    """Cryptographically hash-chained compliance audit entry."""

    timestamp: float
    event_type: str
    privacy_mode: str
    query_fingerprint: str
    interventions: int
    details: Dict[str, Any]
    prev_hash: str
    entry_hash: str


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


def _compute_entry_hash(prev_hash: str, body: Dict[str, Any]) -> str:
    canonical = json.dumps(body, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(f"{prev_hash}:{canonical}".encode("utf-8")).hexdigest()


class PrivacyGuardrails:
    """Enforces 3-layer privacy protection, prompt injection defense, and tamper-evident audit logging."""

    def __init__(self, policy: Optional[PrivacyPolicy] = None, use_pseudonym_vault: bool = True):
        self.policy = policy or PrivacyPolicy()
        self.use_pseudonym_vault = use_pseudonym_vault
        self.firewall = PromptInjectionFirewall()
        self._blocklist_patterns: List[re.Pattern[str]] = [
            re.compile(re.escape(term), re.IGNORECASE)
            for term in self.policy.custom_blocklist
            if term.strip()
        ]
        self._recent_events: List[Dict[str, Any]] = []
        self._last_hash: str = self._load_tail_hash()

    def _load_tail_hash(self) -> str:
        if not self.policy.audit_log_path:
            return GENESIS_HASH
        log_path = Path(self.policy.audit_log_path)
        if not log_path.exists():
            return GENESIS_HASH
        try:
            lines = [ln for ln in log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if not lines:
                return GENESIS_HASH
            return str(json.loads(lines[-1]).get("entry_hash", GENESIS_HASH))
        except Exception:
            return GENESIS_HASH

    def scan_injection(self, query: str) -> InjectionScanResult:
        return self.firewall.scan_query(query)

    def sanitize_input(
        self,
        text: str,
        vault: Optional[PseudonymVault] = None,
    ) -> Tuple[str, PrivacyReport]:
        """Layer 1: Coreference-preserving PII pseudonymization + Shannon-entropy secret detection."""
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
        report: Optional[PrivacyReport] = None,
    ) -> Tuple[List[Dict[str, Any]], bool]:
        """Layer 2: Neutralize indirect prompt injections in chunks and isolate source metadata."""
        def _clean_chunk(raw_text: str) -> str:
            inj = self.firewall.sanitize_chunk(raw_text)
            if inj.matched_rules and report is not None:
                report.indirect_injections_neutralized += len(inj.matched_rules)
            clean_text, _ = self.sanitize_input(inj.sanitized_text, vault=vault)
            return clean_text

        if self.policy.mode == PrivacyMode.STRICT_ZERO_LEAK or self.policy.strip_source_metadata:
            isolated = [{"content": _clean_chunk(item.get("content", ""))} for item in retrieved_items]
            return isolated, True

        if self.policy.mode == PrivacyMode.CITATION_SAFE:
            anonymized = [
                {
                    "source_id": f"SRC-{idx:02d}",
                    "content": _clean_chunk(item.get("content", "")),
                    "score": round(float(item.get("score", 0.0)), 4),
                }
                for idx, item in enumerate(retrieved_items, start=1)
            ]
            return anonymized, False

        return [
            {**item, "content": _clean_chunk(item.get("content", ""))}
            for item in retrieved_items
        ], False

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
        """Append a cryptographically hash-chained audit entry to the JSONL compliance ledger."""
        fingerprint = hashlib.sha256(query.encode("utf-8")).hexdigest()[:16]
        body = {
            "timestamp": round(time.time(), 6),
            "event_type": event_type,
            "privacy_mode": self.policy.mode.value,
            "query_fingerprint": fingerprint,
            "interventions": report.total_interventions(),
            "details": {**report.to_dict(), **(extra or {})},
        }
        prev_hash = self._last_hash
        entry_hash = _compute_entry_hash(prev_hash, body)
        self._last_hash = entry_hash

        payload = {**body, "prev_hash": prev_hash, "entry_hash": entry_hash}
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

        return AuditEvent(
            timestamp=body["timestamp"],
            event_type=event_type,
            privacy_mode=self.policy.mode.value,
            query_fingerprint=fingerprint,
            interventions=report.total_interventions(),
            details=body["details"],
            prev_hash=prev_hash,
            entry_hash=entry_hash,
        )

    def verify_audit_chain(self, log_path: Optional[str | Path] = None) -> Tuple[bool, int, Optional[str]]:
        """Verify cryptographic SHA-256 hash chain integrity of the JSONL audit ledger."""
        target = Path(log_path or self.policy.audit_log_path)
        if not target.exists():
            return True, 0, None

        expected_prev = GENESIS_HASH
        count = 0
        for line_no, raw in enumerate(target.read_text(encoding="utf-8").splitlines(), start=1):
            if not raw.strip():
                continue
            try:
                record = json.loads(raw)
            except json.JSONDecodeError:
                return False, count, f"Corrupted JSON at line {line_no}"

            prev_hash = record.get("prev_hash")
            entry_hash = record.get("entry_hash")
            if prev_hash != expected_prev:
                return False, count, f"Chain break at line {line_no}: expected prev_hash={expected_prev[:12]}..."

            body = {k: v for k, v in record.items() if k not in {"prev_hash", "entry_hash"}}
            recomputed = _compute_entry_hash(prev_hash, body)
            if recomputed != entry_hash:
                return False, count, f"Tampered payload detected at line {line_no}"

            expected_prev = entry_hash
            count += 1

        return True, count, None

    def get_recent_audit_events(self, limit: int = 50) -> List[Dict[str, Any]]:
        return list(reversed(self._recent_events[-limit:]))
