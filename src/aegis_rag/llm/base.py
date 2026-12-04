"""Abstract LLM interface and deterministic extractive fallback provider."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, Iterator, List


class BaseLLMProvider(ABC):
    """Uniform interface across cloud APIs, vLLM/Ollama servers, and air-gapped local weights."""

    model_name: str

    @abstractmethod
    def generate(
        self,
        messages: List[Dict[str, str]],
        *,
        temperature: float = 0.3,
        max_tokens: int = 2048,
    ) -> str:
        """Generate a complete response string."""

    def stream(
        self,
        messages: List[Dict[str, str]],
        *,
        temperature: float = 0.3,
        max_tokens: int = 2048,
    ) -> Iterator[str]:
        """Yield response text chunks (default wraps `generate`)."""
        yield self.generate(messages, temperature=temperature, max_tokens=max_tokens)


class ExtractiveFallbackLLM(BaseLLMProvider):
    """Zero-API-key extractive synthesizer used for offline CI, unit tests, and instant local previews."""

    def __init__(self, model_name: str = "aegis-extractive-preview") -> None:
        self.model_name = model_name

    def generate(
        self,
        messages: List[Dict[str, str]],
        *,
        temperature: float = 0.3,
        max_tokens: int = 2048,
    ) -> str:
        user_msg = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
        lines = [ln.strip() for ln in user_msg.splitlines() if ln.strip()]
        evidence = [
            ln for ln in lines
            if not ln.startswith(("Question:", "Context", "Please ", "User Question:", "【", "[Context"))
            and len(ln) > 25
        ][:5]
        if not evidence:
            return "Based on the indexed enterprise knowledge base, no directly matching policy statements were located for this query."
        bullets = "\n".join(f"- {item[:260]}" for item in evidence)
        return (
            "Here is a synthesized answer grounded in the verified knowledge base:\n\n"
            f"{bullets}\n\n"
            "*(Running in offline preview mode — configure `AEGIS_API_KEY` or a local HuggingFace model for full generative reasoning.)*"
        )

    def stream(
        self,
        messages: List[Dict[str, str]],
        *,
        temperature: float = 0.3,
        max_tokens: int = 2048,
    ) -> Iterator[str]:
        text = self.generate(messages, temperature=temperature, max_tokens=max_tokens)
        words = text.split(" ")
        for idx, word in enumerate(words):
            yield word + (" " if idx < len(words) - 1 else "")
