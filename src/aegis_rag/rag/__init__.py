"""Privacy-First Adaptive Agentic RAG Engine (CRAG + Multi-Query RRF + Claim Faithfulness Verifier)."""

from aegis_rag.rag.agentic import AgenticRetrievalController, AgenticTrace, RetrievalVerdict
from aegis_rag.rag.engine import AgenticRAGEngine, RAGAnswer
from aegis_rag.rag.prompts import PromptBuilder
from aegis_rag.rag.verifier import ClaimFaithfulnessVerifier, VerificationReport

__all__ = [
    "AgenticRAGEngine",
    "AgenticRetrievalController",
    "AgenticTrace",
    "ClaimFaithfulnessVerifier",
    "PromptBuilder",
    "RAGAnswer",
    "RetrievalVerdict",
    "VerificationReport",
]
