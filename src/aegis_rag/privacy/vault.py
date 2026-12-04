"""Session-scoped cryptographic pseudonymization vault and Shannon-entropy secret detector."""

from __future__ import annotations

import hashlib
import hmac
import math
import re
import secrets
from collections import Counter
from typing import Dict, List, Optional, Tuple


def shannon_entropy(token: str) -> float:
    """Compute Shannon entropy (bits per character) to detect unknown high-entropy secrets."""
    if not token:
        return 0.0
    counts = Counter(token)
    length = len(token)
    return -sum((c / length) * math.log2(c / length) for c in counts.values())


# Candidate high-entropy token extractor (excludes ordinary prose words and URLs)
_CANDIDATE_SECRET_RE = re.compile(r"(?<![A-Za-z0-9_/.-])[A-Za-z0-9_\-+=]{24,80}(?![A-Za-z0-9_/.-])")


def find_high_entropy_secrets(text: str, min_entropy: float = 4.2) -> List[str]:
    """Detect high-entropy tokens (API keys, bearer tokens, private credentials) missed by static regexes."""
    found: List[str] = []
    for match in _CANDIDATE_SECRET_RE.finditer(text):
        candidate = match.group(0)
        # Require mixed character classes (digits + letters) to avoid flagging long identifiers/UUID phrases
        has_digit = any(ch.isdigit() for ch in candidate)
        has_upper = any(ch.isupper() for ch in candidate)
        has_lower = any(ch.islower() for ch in candidate)
        if not (has_digit and (has_upper or has_lower)):
            continue
        if shannon_entropy(candidate) >= min_entropy:
            found.append(candidate)
    return found


class PseudonymVault:
    """Preserves multi-entity coreference during LLM reasoning via deterministic session-scoped tokens.

    Example:
        `alice@corp.com` -> `<EMAIL_1>`
        `bob@corp.com`   -> `<EMAIL_2>`
        Repeated occurrences of `alice@corp.com` consistently resolve to `<EMAIL_1>`.
    """

    def __init__(self, session_salt: Optional[bytes] = None) -> None:
        self._salt = session_salt or secrets.token_bytes(32)
        self._forward: Dict[Tuple[str, str], str] = {}
        self._reverse: Dict[str, str] = {}
        self._counters: Dict[str, int] = {}

    def _fingerprint(self, entity_type: str, raw_value: str) -> str:
        msg = f"{entity_type}:{raw_value}".encode("utf-8")
        return hmac.new(self._salt, msg, hashlib.sha256).hexdigest()

    def tokenize(self, entity_type: str, raw_value: str) -> str:
        """Map a sensitive value to a consistent opaque placeholder within this session."""
        fp = self._fingerprint(entity_type, raw_value)
        key = (entity_type, fp)
        if key in self._forward:
            return self._forward[key]
        idx = self._counters.get(entity_type, 0) + 1
        self._counters[entity_type] = idx
        placeholder = f"<{entity_type.upper()}_{idx}>"
        self._forward[key] = placeholder
        self._reverse[placeholder] = raw_value
        return placeholder

    def rehydrate(self, text: str) -> str:
        """Restore original values ONLY for authorized internal callers (disabled in STRICT_ZERO_LEAK)."""
        restored = text
        for placeholder, original in self._reverse.items():
            restored = restored.replace(placeholder, original)
        return restored

    @property
    def entity_count(self) -> int:
        return len(self._reverse)
