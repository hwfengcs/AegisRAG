"""Multilingual Okapi BM25 sparse index supporting English words, CJK unigrams/bigrams, and pre-fusion ACL filtering."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, List, Optional, Set, Tuple

try:
    import jieba  # type: ignore
except ImportError:  # pragma: no cover - optional dependency
    jieba = None


_LATIN_RE = re.compile(r"[a-z0-9_]+")
_CJK_SEQ_RE = re.compile(r"[\u4e00-\u9fff]+")


def multilingual_tokenize(text: str) -> List[str]:
    """Tokenize mixed English + Chinese text with high recall even without external segmenters."""
    lowered = text.lower()
    tokens: List[str] = _LATIN_RE.findall(lowered)

    for seq in _CJK_SEQ_RE.findall(lowered):
        if jieba is not None:
            tokens.extend(t for t in jieba.cut_for_search(seq) if t.strip())
        else:
            tokens.extend(list(seq))
            if len(seq) >= 2:
                tokens.extend(seq[i : i + 2] for i in range(len(seq) - 1))

    return tokens


class BM25Index:
    """In-memory Okapi BM25 sparse retriever with zero-leakage pre-ranking ACL mask support."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._doc_freqs: Counter[str] = Counter()
        self._term_freqs: List[Counter[str]] = []
        self._doc_lengths: List[int] = []
        self._avg_doc_len: float = 0.0
        self._num_docs: int = 0

    def fit(self, corpus: List[str]) -> None:
        self._doc_freqs = Counter()
        self._term_freqs = []
        self._doc_lengths = []
        self._num_docs = len(corpus)

        total_len = 0
        for doc in corpus:
            tokens = multilingual_tokenize(doc)
            tf = Counter(tokens)
            self._term_freqs.append(tf)
            self._doc_lengths.append(len(tokens))
            total_len += len(tokens)
            for term in tf:
                self._doc_freqs[term] += 1

        self._avg_doc_len = (total_len / self._num_docs) if self._num_docs > 0 else 0.0

    def search(
        self,
        query: str,
        top_k: int = 20,
        allowed_indices: Optional[Set[int]] = None,
    ) -> List[Tuple[int, float]]:
        if self._num_docs == 0:
            return []

        query_tokens = multilingual_tokenize(query)
        if not query_tokens:
            return []

        scores: Dict[int, float] = {}
        for term in query_tokens:
            df = self._doc_freqs.get(term, 0)
            if df == 0:
                continue
            idf = math.log(1.0 + (self._num_docs - df + 0.5) / (df + 0.5))
            for idx, tf_map in enumerate(self._term_freqs):
                if allowed_indices is not None and idx not in allowed_indices:
                    continue
                tf = tf_map.get(term, 0)
                if tf == 0:
                    continue
                doc_len = self._doc_lengths[idx]
                denom = tf + self.k1 * (1.0 - self.b + self.b * (doc_len / max(self._avg_doc_len, 1e-6)))
                scores[idx] = scores.get(idx, 0.0) + idf * (tf * (self.k1 + 1.0)) / denom

        ranked = sorted(scores.items(), key=lambda pair: pair[1], reverse=True)
        return ranked[:top_k]
