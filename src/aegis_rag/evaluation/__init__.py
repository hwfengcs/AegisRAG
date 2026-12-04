"""Quantitative Retrieval, Ablation & Privacy Compliance Evaluation Suite."""

from aegis_rag.evaluation.ablation import AblationRow, format_ablation_markdown, run_ablation_study
from aegis_rag.evaluation.metrics import (
    EvalCase,
    EvalSummary,
    RAGEvaluator,
    compute_mrr,
    compute_ndcg_at_k,
    compute_recall_at_k,
)

__all__ = [
    "AblationRow",
    "EvalCase",
    "EvalSummary",
    "RAGEvaluator",
    "compute_mrr",
    "compute_ndcg_at_k",
    "compute_recall_at_k",
    "format_ablation_markdown",
    "run_ablation_study",
]
