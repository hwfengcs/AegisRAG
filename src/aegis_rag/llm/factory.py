"""Dynamic LLM factory supporting hot-swapping between cloud APIs, air-gapped local weights, and offline preview."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List

from aegis_rag.config import LLMConfig
from aegis_rag.llm.base import BaseLLMProvider, ExtractiveFallbackLLM
from aegis_rag.llm.local_hf import LocalTransformersLLM
from aegis_rag.llm.openai_compat import OpenAICompatibleLLM

logger = logging.getLogger(__name__)


class LLMFactory:
    """Discovers and instantiates LLM providers with instance caching."""

    _cache: Dict[str, BaseLLMProvider] = {}

    @classmethod
    def create(cls, config: LLMConfig, model_override: str | None = None) -> BaseLLMProvider:
        target = model_override or config.model
        cache_key = f"{config.provider}:{target}"
        if cache_key in cls._cache:
            return cls._cache[cache_key]

        if config.provider == "mock" or (config.provider == "openai_compat" and not config.api_key):
            logger.info("No external API key configured; activating ExtractiveFallbackLLM preview provider.")
            provider: BaseLLMProvider = ExtractiveFallbackLLM()
        elif target.startswith("local:") or config.provider == "local_hf":
            local_name = target.split("local:", 1)[1] if target.startswith("local:") else config.local_model_name
            model_dir = Path(config.local_model_dir) / local_name
            provider = LocalTransformersLLM(model_dir)
        else:
            provider = OpenAICompatibleLLM(
                api_key=config.api_key,
                base_url=config.base_url,
                model=target,
            )

        cls._cache[cache_key] = provider
        return provider

    @classmethod
    def list_available_models(cls, config: LLMConfig) -> List[Dict[str, str]]:
        models: List[Dict[str, str]] = []
        if config.api_key:
            models.append(
                {
                    "id": config.model,
                    "name": f"{config.model} (Cloud API)",
                    "provider": "openai_compat",
                }
            )

        local_root = Path(config.local_model_dir)
        if local_root.exists():
            for child in sorted(local_root.iterdir()):
                if child.is_dir() and cls._is_causal_lm_dir(child):
                    models.append(
                        {
                            "id": f"local:{child.name}",
                            "name": f"{child.name} (Air-Gapped Local)",
                            "provider": "local_hf",
                        }
                    )

        models.append(
            {
                "id": "aegis-extractive-preview",
                "name": "Aegis Extractive Preview (Zero-Key Offline)",
                "provider": "mock",
            }
        )
        return models

    @staticmethod
    def _is_causal_lm_dir(path: Path) -> bool:
        cfg_file = path / "config.json"
        if not cfg_file.exists():
            return False
        weight_candidates = ("model.safetensors", "pytorch_model.bin", "model.safetensors.index.json")
        if not any((path / w).exists() for w in weight_candidates):
            return False
        try:
            cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
            archs = cfg.get("architectures", [])
            return any(
                kw in arch for arch in archs for kw in ("CausalLM", "Qwen", "Llama", "Mistral", "GPT", "DeepSeek")
            )
        except Exception:
            return False

    @classmethod
    def clear_cache(cls) -> None:
        cls._cache.clear()
