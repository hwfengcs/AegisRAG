"""Privacy-First Adaptive Agentic RAG Engine, Multi-Step ReAct Research Agent & Claim Faithfulness Verifier."""

from aegis_rag.rag.agentic import AgenticRetrievalController, AgenticTrace, RetrievalVerdict
from aegis_rag.rag.engine import AgenticRAGEngine, RAGAnswer
from aegis_rag.rag.prompts import PromptBuilder
from aegis_rag.rag.react_agent import AegisResearchAgent, AgentRunResult, AgentStep, safe_eval_math
from aegis_rag.rag.verifier import ClaimFaithfulnessVerifier, VerificationReport

__all__ = [
    "AegisResearchAgent",
    "AgentRunResult",
    "AgentStep",
    "AgenticRAGEngine",
    "AgenticRetrievalController",
    "AgenticTrace",
    "ClaimFaithfulnessVerifier",
    "PromptBuilder",
    "RAGAnswer",
    "RetrievalVerdict",
    "VerificationReport",
    "safe_eval_math",
]
