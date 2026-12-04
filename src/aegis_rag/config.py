"""Unified, strongly-typed configuration management with environment overrides."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional in minimal environments
    def load_dotenv(*_args, **_kwargs) -> bool:
        return False


def _env_bool(key: str, default: bool) -> bool:
    raw = os.getenv(key)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(key: str, default: int) -> int:
    raw = os.getenv(key)
    return int(raw) if raw is not None and raw.strip() else default


def _env_float(key: str, default: float) -> float:
    raw = os.getenv(key)
    return float(raw) if raw is not None and raw.strip() else default


def _env_list(key: str) -> List[str]:
    raw = os.getenv(key, "")
    return [item.strip() for item in raw.split(",") if item.strip()]


@dataclass
class LLMConfig:
    provider: str = "openai_compat"  # openai_compat | local_hf | mock
    api_key: str = ""
    base_url: str = "https://api.deepseek.com"
    model: str = "deepseek-chat"
    local_model_dir: str = "./models"
    local_model_name: str = "Qwen2.5-7B-Instruct"
    temperature: float = 0.3
    max_tokens: int = 2048


@dataclass
class PrivacyConfig:
    mode: str = "strict_zero_leak"  # strict_zero_leak | citation_safe | audit_only
    enable_pii_redaction: bool = True
    audit_log_path: str = "./audit_logs/privacy_audit.jsonl"
    custom_blocklist: List[str] = field(default_factory=list)


@dataclass
class RetrievalConfig:
    data_dir: str = "./examples/sample_knowledge_base"
    vector_store_dir: str = "./vector_store"
    embedding_backend: str = "hash"  # sentence_transformer | bge | openai | hash
    embedding_model: str = "BAAI/bge-m3"
    chunk_size: int = 512
    chunk_overlap: int = 96
    top_k: int = 8
    candidate_k: int = 30
    rrf_k: int = 60
    dense_weight: float = 0.65
    sparse_weight: float = 0.35
    enable_reranking: bool = True
    reranker_type: str = "hybrid"  # hybrid | cross_encoder | none
    cross_encoder_model: str = "BAAI/bge-reranker-v2-m3"


@dataclass
class ServerConfig:
    host: str = "0.0.0.0"
    port: int = 8000


@dataclass
class AegisConfig:
    """Root configuration object for AegisRAG."""

    llm: LLMConfig = field(default_factory=LLMConfig)
    privacy: PrivacyConfig = field(default_factory=PrivacyConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    server: ServerConfig = field(default_factory=ServerConfig)

    @classmethod
    def from_env(cls, env_file: Optional[str] = None) -> "AegisConfig":
        """Load configuration from environment variables and optional `.env` file."""
        if env_file and Path(env_file).exists():
            load_dotenv(env_file)
        else:
            load_dotenv()

        api_key = os.getenv("AEGIS_API_KEY") or os.getenv("DEEPSEEK_API_KEY") or os.getenv("OPENAI_API_KEY") or ""
        provider = os.getenv("AEGIS_LLM_PROVIDER", "openai_compat")
        if provider == "openai_compat" and not api_key:
            provider = os.getenv("AEGIS_FALLBACK_PROVIDER", "openai_compat")

        return cls(
            llm=LLMConfig(
                provider=provider,
                api_key=api_key,
                base_url=os.getenv("AEGIS_API_BASE_URL", os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")),
                model=os.getenv("AEGIS_LLM_MODEL", os.getenv("DEEPSEEK_MODEL", "deepseek-chat")),
                local_model_dir=os.getenv("AEGIS_LOCAL_MODEL_DIR", "./models"),
                local_model_name=os.getenv("AEGIS_LOCAL_LLM_NAME", "Qwen2.5-7B-Instruct"),
                temperature=_env_float("AEGIS_TEMPERATURE", 0.3),
                max_tokens=_env_int("AEGIS_MAX_TOKENS", 2048),
            ),
            privacy=PrivacyConfig(
                mode=os.getenv("AEGIS_PRIVACY_MODE", "strict_zero_leak"),
                enable_pii_redaction=_env_bool("AEGIS_PII_REDACTION", True),
                audit_log_path=os.getenv("AEGIS_AUDIT_LOG_PATH", "./audit_logs/privacy_audit.jsonl"),
                custom_blocklist=_env_list("AEGIS_CUSTOM_BLOCKLIST"),
            ),
            retrieval=RetrievalConfig(
                data_dir=os.getenv("AEGIS_DATA_DIR", "./examples/sample_knowledge_base"),
                vector_store_dir=os.getenv("AEGIS_VECTOR_STORE_DIR", "./vector_store"),
                embedding_backend=os.getenv("AEGIS_EMBEDDING_BACKEND", "sentence_transformer"),
                embedding_model=os.getenv("AEGIS_EMBEDDING_MODEL", "BAAI/bge-m3"),
                chunk_size=_env_int("AEGIS_CHUNK_SIZE", 512),
                chunk_overlap=_env_int("AEGIS_CHUNK_OVERLAP", 96),
                top_k=_env_int("AEGIS_TOP_K", 8),
                candidate_k=_env_int("AEGIS_CANDIDATE_K", 30),
                rrf_k=_env_int("AEGIS_RRF_K", 60),
                dense_weight=_env_float("AEGIS_DENSE_WEIGHT", 0.65),
                sparse_weight=_env_float("AEGIS_SPARSE_WEIGHT", 0.35),
                enable_reranking=_env_bool("AEGIS_ENABLE_RERANKING", True),
                reranker_type=os.getenv("AEGIS_RERANKER_TYPE", "hybrid"),
                cross_encoder_model=os.getenv("AEGIS_CROSS_ENCODER_MODEL", "BAAI/bge-reranker-v2-m3"),
            ),
            server=ServerConfig(
                host=os.getenv("AEGIS_HOST", "0.0.0.0"),
                port=_env_int("AEGIS_PORT", 8000),
            ),
        )

    def to_safe_dict(self) -> dict:
        """Export configuration with secrets masked for status endpoints & telemetry."""
        masked_key = f"{self.llm.api_key[:6]}...****" if len(self.llm.api_key) > 6 else ("****" if self.llm.api_key else "")
        return {
            "llm": {
                "provider": self.llm.provider,
                "model": self.llm.model,
                "base_url": self.llm.base_url,
                "api_key_configured": bool(self.llm.api_key),
                "api_key_preview": masked_key,
            },
            "privacy": {
                "mode": self.privacy.mode,
                "enable_pii_redaction": self.privacy.enable_pii_redaction,
                "custom_blocklist_count": len(self.privacy.custom_blocklist),
            },
            "retrieval": {
                "data_dir": self.retrieval.data_dir,
                "embedding_backend": self.retrieval.embedding_backend,
                "embedding_model": self.retrieval.embedding_model,
                "chunk_size": self.retrieval.chunk_size,
                "chunk_overlap": self.retrieval.chunk_overlap,
                "top_k": self.retrieval.top_k,
                "rrf_k": self.retrieval.rrf_k,
                "enable_reranking": self.retrieval.enable_reranking,
                "reranker_type": self.retrieval.reranker_type,
            },
        }
