"""OpenAI-compatible cloud & self-hosted API provider (OpenAI, DeepSeek, vLLM, Ollama, Qwen)."""

from __future__ import annotations

from typing import Dict, Iterator, List

from aegis_rag.llm.base import BaseLLMProvider


class OpenAICompatibleLLM(BaseLLMProvider):
    """Calls any OpenAI-compatible Chat Completions endpoint with streaming support."""

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.deepseek.com",
        model: str = "deepseek-chat",
    ) -> None:
        if not api_key:
            raise ValueError("API key is required for OpenAICompatibleLLM")
        from openai import OpenAI  # type: ignore

        self.model_name = model
        self.base_url = base_url
        self._client = OpenAI(api_key=api_key, base_url=base_url)

    def generate(
        self,
        messages: List[Dict[str, str]],
        *,
        temperature: float = 0.3,
        max_tokens: int = 2048,
    ) -> str:
        resp = self._client.chat.completions.create(
            model=self.model_name,
            messages=messages,  # type: ignore[arg-type]
            temperature=temperature,
            max_tokens=max_tokens,
            stream=False,
        )
        return resp.choices[0].message.content or ""

    def stream(
        self,
        messages: List[Dict[str, str]],
        *,
        temperature: float = 0.3,
        max_tokens: int = 2048,
    ) -> Iterator[str]:
        resp = self._client.chat.completions.create(
            model=self.model_name,
            messages=messages,  # type: ignore[arg-type]
            temperature=temperature,
            max_tokens=max_tokens,
            stream=True,
        )
        for chunk in resp:
            if chunk.choices and chunk.choices[0].delta and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content
