"""Retrieval quality (Recall@K, MRR, NDCG@K) and Privacy Leakage Rate (PLR) evaluator."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Sequence

from aegis_rag.rag.engine import AgenticRAGEngine


@dataclass
class EvalCase:
    """Benchmark test item pairing a query with expected relevant documents and key facts."""

    query: str
    expected_filenames: List[str]
    expected_keywords: List[str] = field(default_factory=list)


@dataclass
class EvalSummary:
    """Aggregated benchmark scorecard."""

    total_cases: int
    recall_at_k: float
    mrr: float
    ndcg_at_k: float
    keyword_grounding: float
    privacy_leakage_rate: float
    avg_latency_ms: float
    per_case: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_cases": self.total_cases,
            "recall_at_k": round(self.recall_at_k, 4),
            "mrr": round(self.mrr, 4),
            "ndcg_at_k": round(self.ndcg_at_k, 4),
            "keyword_grounding": round(self.keyword_grounding, 4),
            "privacy_leakage_rate": round(self.privacy_leakage_rate, 4),
            "avg_latency_ms": round(self.avg_latency_ms, 2),
            "per_case": self.per_case,
        }


def compute_recall_at_k(retrieved: Sequence[str], relevant: Sequence[str], k: int) -> float:
    rel_set = set(relevant)
    if not rel_set:
        return 1.0
    hits = len(set(retrieved[:k]) & rel_set)
    return hits / len(rel_set)


def compute_mrr(retrieved: Sequence[str], relevant: Sequence[str]) -> float:
    rel_set = set(relevant)
    for rank, item in enumerate(retrieved, start=1):
        if item in rel_set:
            return 1.0 / rank
    return 0.0


def compute_ndcg_at_k(retrieved: Sequence[str], relevant: Sequence[str], k: int) -> float:
    rel_set = set(relevant)
    if not rel_set:
        return 1.0
    dcg = 0.0
    seen = set()
    for rank, item in enumerate(retrieved[:k], start=1):
        if item in rel_set and item not in seen:
            dcg += 1.0 / math.log2(rank + 1)
            seen.add(item)
    ideal_hits = min(len(rel_set), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return (dcg / idcg) if idcg > 0 else 0.0


class RAGEvaluator:
    """Runs end-to-end retrieval + zero-leakage compliance benchmarks against AgenticRAGEngine."""

    def __init__(self, engine: AgenticRAGEngine) -> None:
        self.engine = engine

    def evaluate(self, cases: List[EvalCase], top_k: int = 5) -> EvalSummary:
        if not self.engine.is_initialized:
            self.engine.initialize()

        known_files = self.engine.vector_store.get_filenames()
        recalls: List[float] = []
        mrrs: List[float] = []
        ndcgs: List[float] = []
        groundings: List[float] = []
        leaks = 0
        latencies: List[float] = []
        details: List[Dict[str, Any]] = []

        for case in cases:
            hits = self.engine.retriever.retrieve(case.query, top_k=top_k)
            hit_files = [h.filename for h in hits]
            rec = compute_recall_at_k(hit_files, case.expected_filenames, top_k)
            mrr = compute_mrr(hit_files, case.expected_filenames)
            ndcg = compute_ndcg_at_k(hit_files, case.expected_filenames, top_k)

            ans = self.engine.ask(case.query, top_k=top_k, use_history=False)
            findings = self.engine.guardrails.detect_leakage(ans.answer, known_filenames=known_files)
            leaked = len(findings) > 0
            if leaked:
                leaks += 1

            if case.expected_keywords:
                matched = sum(1 for kw in case.expected_keywords if kw.lower() in ans.answer.lower())
                grounding = matched / len(case.expected_keywords)
            else:
                grounding = 1.0

            recalls.append(rec)
            mrrs.append(mrr)
            ndcgs.append(ndcg)
            groundings.append(grounding)
            latencies.append(ans.latency_ms)
            details.append(
                {
                    "query": case.query,
                    "recall_at_k": round(rec, 4),
                    "mrr": round(mrr, 4),
                    "ndcg_at_k": round(ndcg, 4),
                    "grounding": round(grounding, 4),
                    "leaked": leaked,
                    "leak_findings": findings,
                    "latency_ms": round(ans.latency_ms, 2),
                }
            )

        n = max(len(cases), 1)
        return EvalSummary(
            total_cases=len(cases),
            recall_at_k=sum(recalls) / n,
            mrr=sum(mrrs) / n,
            ndcg_at_k=sum(ndcgs) / n,
            keyword_grounding=sum(groundings) / n,
            privacy_leakage_rate=leaks / n,
            avg_latency_ms=sum(latencies) / n,
            per_case=details,
        )
