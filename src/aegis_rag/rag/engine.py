"""AgenticRAGEngine v2: Hierarchical Indexing + Pre-Fusion RBAC + CRAG Adaptive Retrieval + 3-Layer Privacy + Scoped Cache."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional

from aegis_rag.config import AegisConfig
from aegis_rag.core.cache import ScopedQueryCache
from aegis_rag.ingestion.chunker import DocumentChunk
from aegis_rag.ingestion.hierarchical import HierarchicalChunker
from aegis_rag.ingestion.loader import DocumentLoader
from aegis_rag.llm.base import BaseLLMProvider
from aegis_rag.llm.factory import LLMFactory
from aegis_rag.privacy.guardrails import PrivacyGuardrails
from aegis_rag.privacy.policies import PrivacyMode, PrivacyPolicy
from aegis_rag.privacy.rbac import AccessContext, SecurityLabel
from aegis_rag.privacy.vault import PseudonymVault
from aegis_rag.rag.agentic import AgenticRetrievalController, RetrievalVerdict
from aegis_rag.retrieval.embeddings import BaseEmbedder, create_embedder
from aegis_rag.retrieval.hybrid import HybridRetriever, RetrievalHit
from aegis_rag.retrieval.reranker import create_reranker
from aegis_rag.retrieval.vector_store import PersistentVectorStore

logger = logging.getLogger(__name__)


@dataclass
class RAGAnswer:
    """Structured response emitted by AgenticRAGEngine."""

    answer: str
    query: str
    sanitized_query: str
    privacy_mode: str
    privacy_report: Dict[str, Any]
    num_segments_used: int
    latency_ms: float
    model: str
    sources: List[Dict[str, Any]] = field(default_factory=list)
    agentic_trace: Dict[str, Any] = field(default_factory=dict)
    cache_hit: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "answer": self.answer,
            "query": self.query,
            "sanitized_query": self.sanitized_query,
            "privacy_mode": self.privacy_mode,
            "privacy_report": self.privacy_report,
            "num_segments_used": self.num_segments_used,
            "latency_ms": round(self.latency_ms, 2),
            "model": self.model,
            "sources": self.sources,
            "agentic_trace": self.agentic_trace,
            "cache_hit": self.cache_hit,
        }


class AgenticRAGEngine:
    """Core orchestrator unifying Hierarchical Indexing, Pre-Fusion RBAC, CRAG Adaptive Retrieval, 3-Layer Privacy & Scoped Cache."""

    def __init__(
        self,
        config: Optional[AegisConfig] = None,
        *,
        embedder: Optional[BaseEmbedder] = None,
        llm: Optional[BaseLLMProvider] = None,
    ) -> None:
        self.config = config or AegisConfig.from_env()
        self.policy = PrivacyPolicy.from_mode(
            self.config.privacy.mode,
            redact_pii=self.config.privacy.enable_pii_redaction,
            custom_blocklist=self.config.privacy.custom_blocklist,
            audit_log_path=self.config.privacy.audit_log_path,
        )
        self.guardrails = PrivacyGuardrails(self.policy)
        self.embedder = embedder or create_embedder(
            backend=self.config.retrieval.embedding_backend,
            model_name=self.config.retrieval.embedding_model,
            local_model_dir=self.config.llm.local_model_dir,
            api_key=self.config.llm.api_key,
            base_url=self.config.llm.base_url,
        )
        self.vector_store = PersistentVectorStore(self.config.retrieval.vector_store_dir)
        reranker = (
            create_reranker(
                self.config.retrieval.reranker_type,
                embedder=self.embedder,
                cross_encoder_model=self.config.retrieval.cross_encoder_model,
            )
            if self.config.retrieval.enable_reranking
            else None
        )
        self.retriever = HybridRetriever(
            embedder=self.embedder,
            vector_store=self.vector_store,
            reranker=reranker,
            rrf_k=self.config.retrieval.rrf_k,
            dense_weight=self.config.retrieval.dense_weight,
            sparse_weight=self.config.retrieval.sparse_weight,
        )
        self.controller = AgenticRetrievalController(self.retriever)
        self.cache = ScopedQueryCache(max_size=256, ttl_seconds=300.0)
        self._llm: Optional[BaseLLMProvider] = llm
        self.chat_history: List[Dict[str, str]] = []
        self.is_initialized: bool = False

    @property
    def llm(self) -> BaseLLMProvider:
        if self._llm is None:
            self._llm = LLMFactory.create(self.config.llm)
        return self._llm

    def set_privacy_mode(self, mode: str) -> None:
        self.config.privacy.mode = mode
        self.policy = PrivacyPolicy.from_mode(
            mode,
            redact_pii=self.config.privacy.enable_pii_redaction,
            custom_blocklist=self.config.privacy.custom_blocklist,
            audit_log_path=self.config.privacy.audit_log_path,
        )
        self.guardrails = PrivacyGuardrails(self.policy)

    def switch_model(self, model_id: str) -> str:
        self.config.llm.model = model_id
        self._llm = LLMFactory.create(self.config.llm, model_override=model_id)
        return self._llm.model_name

    def initialize(
        self,
        force_rebuild: bool = False,
        default_label: Optional[SecurityLabel] = None,
    ) -> Dict[str, Any]:
        """Load persisted hierarchical index or ingest documents from `data_dir`."""
        if not force_rebuild and self.retriever.load_existing():
            self.is_initialized = True
            return {"status": "loaded", **self.vector_store.get_statistics()}

        loader = DocumentLoader(self.config.retrieval.data_dir)
        raw_docs = loader.load_directory()
        if not raw_docs:
            self.is_initialized = False
            return {"status": "empty", "message": f"No documents found in {self.config.retrieval.data_dir}"}

        chunker = HierarchicalChunker(
            parent_chunk_size=self.config.retrieval.chunk_size,
            parent_overlap=min(self.config.retrieval.chunk_overlap, self.config.retrieval.chunk_size // 2),
            child_chunk_size=max(96, self.config.retrieval.chunk_size // 3),
            child_overlap=min(32, max(16, self.config.retrieval.chunk_size // 12)),
        )
        chunks = chunker.chunk_documents(raw_docs, default_label=default_label)
        stats = self.retriever.index_chunks(chunks, persist=True)
        self.cache.clear()
        self.is_initialized = True
        return {"status": "rebuilt", "documents_loaded": len(raw_docs), **stats}

    def ingest_chunks(self, chunks: List[DocumentChunk], persist: bool = False) -> Dict[str, Any]:
        stats = self.retriever.index_chunks(chunks, persist=persist)
        self.cache.clear()
        self.is_initialized = True
        return stats

    def search(
        self,
        query: str,
        top_k: Optional[int] = None,
        *,
        access_context: Optional[AccessContext] = None,
    ) -> Dict[str, Any]:
        """Privacy-aware adaptive hybrid search respecting active PrivacyPolicy and Pre-Fusion RBAC."""
        if not self.is_initialized:
            self.initialize()

        vault = PseudonymVault()
        sanitized_query, report = self.guardrails.sanitize_input(query, vault=vault)
        hits, trace = self.controller.execute(
            sanitized_query,
            top_k=top_k or self.config.retrieval.top_k,
            candidate_k=self.config.retrieval.candidate_k,
            enable_rerank=self.config.retrieval.enable_reranking,
            access_context=access_context,
        )
        isolated, stripped = self.guardrails.isolate_contexts([h.to_dict() for h in hits], vault=vault)
        report.metadata_stripped = stripped
        self.guardrails.record_audit("search", query, report, {"hits": len(isolated), "crag": trace.verdict})
        return {
            "sanitized_query": sanitized_query,
            "privacy_mode": self.policy.mode.value,
            "privacy_report": report.to_dict(),
            "agentic_trace": trace.to_dict(),
            "results": isolated,
        }

    def ask(
        self,
        question: str,
        *,
        top_k: Optional[int] = None,
        temperature: Optional[float] = None,
        use_history: bool = True,
        access_context: Optional[AccessContext] = None,
        use_cache: bool = True,
    ) -> RAGAnswer:
        """Full privacy-guarded Adaptive CRAG question answering pipeline."""
        start = time.perf_counter()
        if not self.is_initialized:
            self.initialize()

        effective_top_k = top_k or self.config.retrieval.top_k
        principal_scope = access_context.cache_key_part() if access_context else "unrestricted"
        cache_key = ScopedQueryCache.build_key(
            question,
            privacy_mode=self.policy.mode.value,
            principal_scope=principal_scope,
            model_name=self.llm.model_name,
            top_k=effective_top_k,
        )
        if use_cache and not use_history:
            cached = self.cache.get(cache_key)
            if cached is not None:
                return RAGAnswer(
                    **{**cached.to_dict(), "latency_ms": (time.perf_counter() - start) * 1000.0, "cache_hit": True}
                )

        # Layer 1: Coreference-Preserving PII Pseudonymization & Entropy Secret Redaction
        vault = PseudonymVault()
        sanitized_q, report = self.guardrails.sanitize_input(question, vault=vault)

        # Adaptive Agentic CRAG Retrieval (Query Routing + Pre-Fusion RBAC + RRF + Rerank + MMR + Parent Expansion)
        hits: List[RetrievalHit]
        hits, trace = self.controller.execute(
            sanitized_q,
            top_k=effective_top_k,
            candidate_k=self.config.retrieval.candidate_k,
            enable_rerank=self.config.retrieval.enable_reranking,
            access_context=access_context,
        )

        # Layer 2: Context Metadata Isolation
        isolated, stripped = self.guardrails.isolate_contexts([h.to_dict() for h in hits], vault=vault)
        report.metadata_stripped = stripped

        # Grounded Abstention when CRAG grades evidence INCORRECT (prevents hallucination)
        if trace.verdict == RetrievalVerdict.INCORRECT.value and not isolated:
            safe_answer = (
                "Insufficient authorized knowledge was found to answer this question reliably. "
                "Please verify your query terms or security clearance scope."
            )
        else:
            from aegis_rag.rag.prompts import PromptBuilder

            messages = PromptBuilder.build_messages(
                sanitized_q,
                isolated,
                self.policy.mode,
                chat_history=self.chat_history if use_history else None,
            )
            raw_answer = self.llm.generate(
                messages,
                temperature=temperature if temperature is not None else self.config.llm.temperature,
                max_tokens=self.config.llm.max_tokens,
            )
            # Layer 3: Egress Leakage & PII Scrubbing
            safe_answer, report = self.guardrails.scrub_output(raw_answer, report, vault=vault)

        if use_history:
            self.chat_history.append({"role": "user", "content": sanitized_q})
            self.chat_history.append({"role": "assistant", "content": safe_answer})
            if len(self.chat_history) > 20:
                self.chat_history = self.chat_history[-20:]

        latency_ms = (time.perf_counter() - start) * 1000.0
        self.guardrails.record_audit(
            "ask",
            question,
            report,
            {"latency_ms": round(latency_ms, 2), "crag_verdict": trace.verdict},
        )

        exposed_sources = [] if self.policy.mode == PrivacyMode.STRICT_ZERO_LEAK else isolated
        result = RAGAnswer(
            answer=safe_answer,
            query=question,
            sanitized_query=sanitized_q,
            privacy_mode=self.policy.mode.value,
            privacy_report=report.to_dict(),
            num_segments_used=len(isolated),
            latency_ms=latency_ms,
            model=self.llm.model_name,
            sources=exposed_sources,
            agentic_trace=trace.to_dict(),
            cache_hit=False,
        )
        if use_cache and not use_history:
            self.cache.put(cache_key, result)
        return result

    def ask_stream(
        self,
        question: str,
        *,
        top_k: Optional[int] = None,
        temperature: Optional[float] = None,
        use_history: bool = True,
        access_context: Optional[AccessContext] = None,
    ) -> Iterator[Dict[str, Any]]:
        """SSE-ready streaming Adaptive CRAG generator with real-time privacy & routing telemetry."""
        start = time.perf_counter()
        if not self.is_initialized:
            self.initialize()

        vault = PseudonymVault()
        sanitized_q, report = self.guardrails.sanitize_input(question, vault=vault)
        hits, trace = self.controller.execute(
            sanitized_q,
            top_k=top_k or self.config.retrieval.top_k,
            candidate_k=self.config.retrieval.candidate_k,
            enable_rerank=self.config.retrieval.enable_reranking,
            access_context=access_context,
        )
        isolated, stripped = self.guardrails.isolate_contexts([h.to_dict() for h in hits], vault=vault)
        report.metadata_stripped = stripped

        yield {
            "type": "meta",
            "data": {
                "privacy_mode": self.policy.mode.value,
                "num_segments": len(isolated),
                "sources": [] if self.policy.mode == PrivacyMode.STRICT_ZERO_LEAK else isolated,
                "agentic_trace": trace.to_dict(),
                "model": self.llm.model_name,
            },
        }

        from aegis_rag.rag.prompts import PromptBuilder

        messages = PromptBuilder.build_messages(
            sanitized_q,
            isolated,
            self.policy.mode,
            chat_history=self.chat_history if use_history else None,
        )

        accumulated = ""
        for token in self.llm.stream(
            messages,
            temperature=temperature if temperature is not None else self.config.llm.temperature,
            max_tokens=self.config.llm.max_tokens,
        ):
            accumulated += token
            yield {"type": "token", "data": token}

        safe_final, report = self.guardrails.scrub_output(accumulated, report, vault=vault)
        if use_history:
            self.chat_history.append({"role": "user", "content": sanitized_q})
            self.chat_history.append({"role": "assistant", "content": safe_final})
            if len(self.chat_history) > 20:
                self.chat_history = self.chat_history[-20:]

        latency_ms = (time.perf_counter() - start) * 1000.0
        self.guardrails.record_audit("ask_stream", question, report, {"latency_ms": round(latency_ms, 2)})

        yield {
            "type": "done",
            "data": {
                "final_answer": safe_final,
                "privacy_report": report.to_dict(),
                "agentic_trace": trace.to_dict(),
                "latency_ms": round(latency_ms, 2),
            },
        }

    def clear_history(self) -> None:
        self.chat_history.clear()

    def status(self) -> Dict[str, Any]:
        return {
            "initialized": self.is_initialized,
            "privacy_mode": self.policy.mode.value,
            "model": self._llm.model_name if self._llm else self.config.llm.model,
            "history_turns": len(self.chat_history) // 2,
            "vector_store": self.vector_store.get_statistics(),
            "cache": self.cache.stats(),
            "recent_audit_count": len(self.guardrails.get_recent_audit_events(200)),
        }
