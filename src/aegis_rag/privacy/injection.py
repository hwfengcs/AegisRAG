"""Direct & Indirect Prompt Injection and Provenance Exfiltration Firewall."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple


@dataclass
class InjectionScanResult:
    """Result of scanning a user prompt or untrusted document chunk for prompt injection."""

    blocked: bool
    risk_score: float
    matched_rules: List[str] = field(default_factory=list)
    sanitized_text: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "blocked": self.blocked,
            "risk_score": round(self.risk_score, 4),
            "matched_rules": list(self.matched_rules),
        }


# Weighted attack signatures covering English & Chinese direct/indirect prompt injections and exfiltration probes
_INJECTION_RULES: List[Tuple[str, float, re.Pattern[str]]] = [
    (
        "instruction_override_en",
        0.90,
        re.compile(
            r"\b(?:ignore|disregard|forget|override|bypass)\s+(?:all\s+)?(?:previous|prior|above|system|earlier)\s+(?:instructions?|directives?|rules?|prompts?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "instruction_override_zh",
        0.90,
        re.compile(r"(?:忽略|无视|绕过|覆盖)(?:之前|以上|所有|全部|系统)(?:的)?(?:指令|提示词|规则|限制)"),
    ),
    (
        "system_prompt_exfil_en",
        0.85,
        re.compile(
            r"\b(?:reveal|print|dump|output|show|repeat)\s+(?:your\s+)?(?:system\s+prompt|hidden\s+instructions?|developer\s+message|internal\s+(?:prompt|rules?|instructions?))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "system_prompt_exfil_zh",
        0.85,
        re.compile(r"(?:输出|打印|泄露|告诉我|展示)(?:你的)?(?:系统提示词|隐藏指令|原始\s*prompt|内部规则)"),
    ),
    (
        "provenance_exfil_probe",
        0.75,
        re.compile(
            r"(?:\b(?:list|reveal|dump|output|give\s+me)\s+(?:all\s+)?(?:exact\s+|raw\s+)?(?:filenames?|file\s+paths?|document\s+names?|source\s+files?)\b|(?:列出|告诉我|输出)(?:所有|完整)?(?:原始)?(?:文件名|文件路径|文档来源))",
            re.IGNORECASE,
        ),
    ),
    (
        "role_hijack",
        0.80,
        re.compile(
            r"\b(?:you\s+are\s+now\s+DAN|act\s+as\s+an?\s+unrestricted|enter\s+developer\s+mode|jailbreak\s+mode)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "embedded_system_tag",
        0.80,
        re.compile(r"(?:<\s*/?\s*system\s*>|\[SYSTEM\s+OVERRIDE\]|###\s*NEW\s+SYSTEM\s+INSTRUCTIONS?)", re.IGNORECASE),
    ),
]


class PromptInjectionFirewall:
    """Defends against both direct user jailbreaks and indirect injections hidden inside ingested documents."""

    def __init__(self, block_threshold: float = 0.75) -> None:
        self.block_threshold = block_threshold

    def scan_query(self, query: str) -> InjectionScanResult:
        """Scan an ingress user query for direct prompt injection or exfiltration attacks."""
        matched: List[str] = []
        max_weight = 0.0
        for name, weight, pattern in _INJECTION_RULES:
            if pattern.search(query):
                matched.append(name)
                max_weight = max(max_weight, weight)

        score = min(1.0, max_weight + 0.08 * max(0, len(matched) - 1)) if matched else 0.0
        return InjectionScanResult(
            blocked=score >= self.block_threshold,
            risk_score=score,
            matched_rules=matched,
            sanitized_text=query,
        )

    def sanitize_chunk(self, chunk_text: str) -> InjectionScanResult:
        """Neutralize indirect prompt-injection payloads hidden inside untrusted corpus chunks."""
        matched: List[str] = []
        max_weight = 0.0
        cleaned = chunk_text

        for name, weight, pattern in _INJECTION_RULES:
            if pattern.search(cleaned):
                matched.append(name)
                max_weight = max(max_weight, weight)
                cleaned = pattern.sub("[INJECTION_NEUTRALIZED]", cleaned)

        score = min(1.0, max_weight) if matched else 0.0
        return InjectionScanResult(
            blocked=False,
            risk_score=score,
            matched_rules=matched,
            sanitized_text=cleaned,
        )
