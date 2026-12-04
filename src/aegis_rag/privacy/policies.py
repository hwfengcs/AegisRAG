"""Privacy policy definitions for regulated enterprise deployments."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import List


class PrivacyMode(str, Enum):
    """Supported privacy enforcement tiers."""

    STRICT_ZERO_LEAK = "strict_zero_leak"
    """Strip all source metadata before LLM assembly, redact PII on ingress & egress,
    and scrub accidental file/version/document-origin disclosures from generated answers."""

    CITATION_SAFE = "citation_safe"
    """Redact PII and sensitive secrets, while allowing anonymized opaque citation IDs
    (e.g., [SRC-01]) for auditable enterprise traceability without leaking file paths."""

    AUDIT_ONLY = "audit_only"
    """Allow full source citations while logging PII/secret detections to the compliance ledger."""


@dataclass
class PrivacyPolicy:
    """Configurable rule set governing AegisRAG's 3-layer defense."""

    mode: PrivacyMode = PrivacyMode.STRICT_ZERO_LEAK
    redact_pii: bool = True
    redact_secrets: bool = True
    strip_source_metadata: bool = True
    scrub_output_leakage: bool = True
    custom_blocklist: List[str] = field(default_factory=list)
    audit_log_path: str = "./audit_logs/privacy_audit.jsonl"

    @classmethod
    def from_mode(
        cls,
        mode: str | PrivacyMode,
        *,
        redact_pii: bool = True,
        custom_blocklist: List[str] | None = None,
        audit_log_path: str = "./audit_logs/privacy_audit.jsonl",
    ) -> "PrivacyPolicy":
        resolved = PrivacyMode(mode) if isinstance(mode, str) else mode
        if resolved == PrivacyMode.STRICT_ZERO_LEAK:
            return cls(
                mode=resolved,
                redact_pii=redact_pii,
                redact_secrets=True,
                strip_source_metadata=True,
                scrub_output_leakage=True,
                custom_blocklist=list(custom_blocklist or []),
                audit_log_path=audit_log_path,
            )
        if resolved == PrivacyMode.CITATION_SAFE:
            return cls(
                mode=resolved,
                redact_pii=redact_pii,
                redact_secrets=True,
                strip_source_metadata=False,
                scrub_output_leakage=False,
                custom_blocklist=list(custom_blocklist or []),
                audit_log_path=audit_log_path,
            )
        return cls(
            mode=PrivacyMode.AUDIT_ONLY,
            redact_pii=False,
            redact_secrets=False,
            strip_source_metadata=False,
            scrub_output_leakage=False,
            custom_blocklist=list(custom_blocklist or []),
            audit_log_path=audit_log_path,
        )
