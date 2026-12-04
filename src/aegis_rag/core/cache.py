"""Tenant-, clearance-, and privacy-mode-scoped LRU + TTL query cache."""

from __future__ import annotations

import hashlib
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Dict, Optional


@dataclass
class _CacheEntry:
    value: Any
    expires_at: float


class ScopedQueryCache:
    """LRU cache strictly partitioned by security principal & privacy mode to prevent cross-tenant leakage."""

    def __init__(self, max_size: int = 256, ttl_seconds: float = 300.0) -> None:
        self.max_size = max_size
        self.ttl_seconds = ttl_seconds
        self._store: OrderedDict[str, _CacheEntry] = OrderedDict()
        self.hits: int = 0
        self.misses: int = 0

    @staticmethod
    def build_key(
        query: str,
        *,
        privacy_mode: str,
        principal_scope: str,
        model_name: str,
        top_k: int,
    ) -> str:
        normalized = " ".join(query.strip().lower().split())
        raw = f"{principal_scope}|{privacy_mode}|{model_name}|k={top_k}|{normalized}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def get(self, key: str) -> Optional[Any]:
        entry = self._store.get(key)
        if entry is None:
            self.misses += 1
            return None
        if time.time() > entry.expires_at:
            self._store.pop(key, None)
            self.misses += 1
            return None
        self._store.move_to_end(key)
        self.hits += 1
        return entry.value

    def put(self, key: str, value: Any) -> None:
        if self.max_size <= 0:
            return
        self._store[key] = _CacheEntry(value=value, expires_at=time.time() + self.ttl_seconds)
        self._store.move_to_end(key)
        while len(self._store) > self.max_size:
            self._store.popitem(last=False)

    def clear(self) -> None:
        self._store.clear()

    def stats(self) -> Dict[str, Any]:
        total = self.hits + self.misses
        return {
            "entries": len(self._store),
            "max_size": self.max_size,
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": round(self.hits / total, 4) if total else 0.0,
        }
