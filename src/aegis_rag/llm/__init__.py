"""Unified cloud & air-gapped local LLM provider abstractions."""

from aegis_rag.llm.base import BaseLLMProvider, ExtractiveFallbackLLM
from aegis_rag.llm.factory import LLMFactory
from aegis_rag.llm.local_hf import LocalTransformersLLM
from aegis_rag.llm.openai_compat import OpenAICompatibleLLM

__all__ = [
    "BaseLLMProvider",
    "ExtractiveFallbackLLM",
    "LLMFactory",
    "LocalTransformersLLM",
    "OpenAICompatibleLLM",
]
