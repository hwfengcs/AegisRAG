"""AegisRAG: Privacy-First Enterprise Agentic RAG Engine."""

from __future__ import annotations

__version__ = "1.0.0"

from aegis_rag.config import AegisConfig
from aegis_rag.privacy.guardrails import PrivacyGuardrails, PrivacyReport
from aegis_rag.privacy.policies import PrivacyMode, PrivacyPolicy

__all__ = [
    "__version__",
    "AegisConfig",
    "PrivacyGuardrails",
    "PrivacyMode",
    "PrivacyPolicy",
    "PrivacyReport",
]
