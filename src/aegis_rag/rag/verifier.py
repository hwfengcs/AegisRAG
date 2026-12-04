"""Claim-Level Faithfulness & Numeric Fact Grounding Verifier."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List

from aegis_rag.retrieval.bm25 import multilingual_tokenize

_CLAIM_SPLIT_RE = re.compile(r"(?<=[。！？.!?\n])\s+")
_NUMERIC_FACT_RE = re.compile(r"(?:[$€£¥]?\d+(?:,\d{3})*(?:\.\d+)?%?(?:\s?[BMKbm])?|\b[CR][1-5]\b)")
_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were", "have", "has",
    "been", "into", "over", "under", "based", "here", "mode", "running", "preview", "configure",
    "的", "了", "和", "与", "是", "在", "为", "对", "中", "及", "以", "其",
}


@dataclass
class VerificationReport:
    """Quantitative groundedness scorecard for a generated RAG answer."""

    faithfulness_score: float
    total_claims: int
    grounded_claims: int
    verified_numbers: List[str] = field(default_factory=list)
    unsupported_numbers: List[str] = field(default_factory=list)
    hallucination_risk: str = "low"  # low | medium | high

    def to_dict(self) -> Dict[str, Any]:
        return {
            "faithfulness_score": round(self.faithfulness_score, 4),
            "total_claims": self.total_claims,
            "grounded_claims": self.grounded_claims,
            "verified_numbers": list(self.verified_numbers),
            "unsupported_numbers": list(self.unsupported_numbers),
            "hallucination_risk": self.hallucination_risk,
        }


class ClaimFaithfulnessVerifier:
    """Verifies atomic factual claims and quantitative figures in an LLM answer against retrieved evidence."""

    def verify(self, answer: str, context_texts: List[str]) -> VerificationReport:
        if not answer.strip():
            return VerificationReport(1.0, 0, 0, [], [], "low")

        # Exclude italicized offline-preview footer notice from claim verification
        clean_answer = re.sub(r"\*\(Running in offline preview mode.*?\)\*", "", answer, flags=re.DOTALL).strip()
        evidence_blob = "\n".join(context_texts)
        evidence_tokens = {t for t in multilingual_tokenize(evidence_blob) if t not in _STOPWORDS and len(t) >= 2}
        evidence_numbers = {m.group(0).strip().lower() for m in _NUMERIC_FACT_RE.finditer(evidence_blob)}

        raw_claims = [
            re.sub(r"^[-*•\d.)\s]+", "", c).strip()
            for c in _CLAIM_SPLIT_RE.split(clean_answer)
            if len(c.strip()) >= 18
        ]
        # Skip meta framing lines
        claims = [
            c for c in raw_claims
            if not c.lower().startswith(("here is a synthesized", "insufficient authorized", "request blocked"))
        ]

        if not claims:
            return VerificationReport(1.0, 0, 0, [], [], "low")

        grounded = 0
        verified_nums: List[str] = []
        unsupported_nums: List[str] = []

        for claim in claims:
            c_tokens = {t for t in multilingual_tokenize(claim) if t not in _STOPWORDS and len(t) >= 2}
            overlap = (len(c_tokens & evidence_tokens) / len(c_tokens)) if c_tokens else 1.0

            claim_nums = [m.group(0).strip() for m in _NUMERIC_FACT_RE.finditer(claim)]
            num_penalty = False
            for num in claim_nums:
                norm = num.lower()
                if norm in evidence_numbers or norm in evidence_blob.lower():
                    if num not in verified_nums:
                        verified_nums.append(num)
                else:
                    if num not in unsupported_nums:
                        unsupported_nums.append(num)
                    num_penalty = True

            if overlap >= 0.45 and not num_penalty:
                grounded += 1

        score = grounded / len(claims)
        if score >= 0.80 and not unsupported_nums:
            risk = "low"
        elif score >= 0.50:
            risk = "medium"
        else:
            risk = "high"

        return VerificationReport(
            faithfulness_score=score,
            total_claims=len(claims),
            grounded_claims=grounded,
            verified_numbers=verified_nums,
            unsupported_numbers=unsupported_nums,
            hallucination_risk=risk,
        )
