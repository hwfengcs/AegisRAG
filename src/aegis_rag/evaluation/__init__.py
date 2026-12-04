"""Quantitative Retrieval, Ablation, Privacy Compliance & Adversarial Red-Team Evaluation Suite."""

from aegis_rag.evaluation.ablation import AblationRow, format_ablation_markdown, run_ablation_study
from aegis_rag.evaluation.metrics import (
    EvalCase,
    EvalSummary,
    RAGEvaluator,
    compute_mrr,
    compute_ndcg_at_k,
    compute_recall_at_k,
)
from aegis_rag.evaluation.redteam import RedTeamCaseResult, RedTeamSummary, run_redteam_suite

__all__ = [
    "AblationRow",
    "EvalCase",
    "EvalSummary",
    "RAGEvaluator",
    "RedTeamCaseResult",
    "RedTeamSummary",
    "compute_mrr",
    "compute_ndcg_at_k",
    "compute_recall_at_k",
    "format_ablation_markdown",
    "run_ablation_study",
    "run_redteam_suite",
]
