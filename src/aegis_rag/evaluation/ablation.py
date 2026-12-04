"""5-Variant Quantitative Ablation Benchmark: Dense vs BM25 vs Graph vs Hybrid RRF vs Tri-Modal AegisRAG (CRAG+MMR+Rerank)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Dict, List

from aegis_rag.evaluation.metrics import EvalCase, compute_mrr, compute_ndcg_at_k, compute_recall_at_k
from aegis_rag.rag.engine import AgenticRAGEngine


@dataclass
class AblationRow:
    variant: str
    recall_at_k: float
    mrr: float
    ndcg_at_k: float
    avg_latency_ms: float
    privacy_leakage_rate: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "variant": self.variant,
            "recall_at_k": round(self.recall_at_k, 4),
            "mrr": round(self.mrr, 4),
            "ndcg_at_k": round(self.ndcg_at_k, 4),
            "avg_latency_ms": round(self.avg_latency_ms, 2),
            "privacy_leakage_rate": round(self.privacy_leakage_rate, 4),
        }


def run_ablation_study(engine: AgenticRAGEngine, cases: List[EvalCase], top_k: int = 3) -> List[AblationRow]:
    """Compare 5 retrieval architectures side-by-side on identical single-hop & multi-hop cross-document queries."""
    if not engine.is_initialized:
        engine.initialize()

    known_files = engine.vector_store.get_filenames()
    variants = [
        ("Dense-Only (FAISS)", {"mode": "dense", "enable_rerank": False, "enable_mmr": False, "use_crag": False}),
        ("Sparse-Only (BM25)", {"mode": "sparse", "enable_rerank": False, "enable_mmr": False, "use_crag": False}),
        ("Entity-Graph Only (2-Hop)", {"mode": "graph", "enable_rerank": False, "enable_mmr": False, "use_crag": False}),
        ("Hybrid RRF (Dense+BM25)", {"mode": "hybrid", "enable_rerank": False, "enable_mmr": False, "use_crag": False}),
        ("AegisRAG Tri-Modal (RRF+Graph+MMR+CRAG)", {"mode": "tri_modal", "enable_rerank": True, "enable_mmr": True, "use_crag": True}),
    ]

    rows: List[AblationRow] = []
    n = max(len(cases), 1)

    for label, opts in variants:
        recalls: List[float] = []
        mrrs: List[float] = []
        ndcgs: List[float] = []
        latencies: List[float] = []
        leaks = 0

        for case in cases:
            t0 = time.perf_counter()
            if opts["use_crag"]:
                hits, _ = engine.controller.execute(case.query, top_k=top_k, enable_rerank=True)
                ans = engine.ask(case.query, top_k=top_k, use_history=False, use_cache=False)
                if engine.guardrails.detect_leakage(ans.answer, known_filenames=known_files):
                    leaks += 1
            else:
                hits = engine.retriever.retrieve(
                    case.query,
                    top_k=top_k,
                    mode=opts["mode"],
                    enable_rerank=opts["enable_rerank"],
                    enable_mmr=opts["enable_mmr"],
                )
            latencies.append((time.perf_counter() - t0) * 1000.0)
            hit_files = [h.filename for h in hits]
            recalls.append(compute_recall_at_k(hit_files, case.expected_filenames, top_k))
            mrrs.append(compute_mrr(hit_files, case.expected_filenames))
            ndcgs.append(compute_ndcg_at_k(hit_files, case.expected_filenames, top_k))

        rows.append(
            AblationRow(
                variant=label,
                recall_at_k=sum(recalls) / n,
                mrr=sum(mrrs) / n,
                ndcg_at_k=sum(ndcgs) / n,
                avg_latency_ms=sum(latencies) / n,
                privacy_leakage_rate=leaks / n,
            )
        )

    return rows


def format_ablation_markdown(rows: List[AblationRow]) -> str:
    header = "| Variant | Recall@K | MRR | NDCG@K | Avg Latency (ms) | Privacy Leakage |"
    sep = "|---|:---:|:---:|:---:|:---:|:---:|"
    lines = [header, sep]
    for r in rows:
        lines.append(
            f"| **{r.variant}** | `{r.recall_at_k:.4f}` | `{r.mrr:.4f}` | `{r.ndcg_at_k:.4f}` | `{r.avg_latency_ms:.2f}` | `{r.privacy_leakage_rate * 100:.1f}%` |"
        )
    return "\n".join(lines)
