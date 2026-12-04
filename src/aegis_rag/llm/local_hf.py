"""Air-gapped local HuggingFace Transformers LLM provider with GPU->CPU OOM fallback and streaming."""

from __future__ import annotations

import logging
from pathlib import Path
from threading import Thread
from typing import Dict, Iterator, List

from aegis_rag.llm.base import BaseLLMProvider

logger = logging.getLogger(__name__)


class LocalTransformersLLM(BaseLLMProvider):
    """Runs quantized or FP16 causal LLMs completely offline for zero-egress air-gapped environments."""

    def __init__(self, model_path: str | Path) -> None:
        import torch  # type: ignore
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

        self._torch = torch
        self.model_path = Path(model_path)
        self.model_name = f"local:{self.model_path.name}"
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        logger.info("Loading air-gapped local LLM from %s on %s", self.model_path, self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_path), trust_remote_code=True)
        try:
            self.model = AutoModelForCausalLM.from_pretrained(
                str(self.model_path),
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                device_map="auto" if self.device == "cuda" else None,
                trust_remote_code=True,
            )
            if self.device == "cuda":
                self.device = next(self.model.parameters()).device
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower() or "cuda" in str(exc).lower():
                logger.warning("CUDA OOM detected; falling back to CPU execution for %s", self.model_name)
                torch.cuda.empty_cache()
                self.device = "cpu"
                self.model = AutoModelForCausalLM.from_pretrained(
                    str(self.model_path),
                    torch_dtype=torch.float32,
                    device_map=None,
                    trust_remote_code=True,
                )
            else:
                raise

        if self.device == "cpu":
            self.model = self.model.to("cpu")
        self.model.eval()

    def _format_prompt(self, messages: List[Dict[str, str]]) -> str:
        if hasattr(self.tokenizer, "apply_chat_template"):
            try:
                return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            except Exception:
                pass
        parts = [f"<|{m['role']}|>\n{m['content']}" for m in messages]
        parts.append("<|assistant|>\n")
        return "\n".join(parts)

    def generate(
        self,
        messages: List[Dict[str, str]],
        *,
        temperature: float = 0.3,
        max_tokens: int = 2048,
    ) -> str:
        torch = self._torch
        prompt = self._format_prompt(messages)
        inputs = self.tokenizer(prompt, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                temperature=temperature if temperature > 0 else None,
                do_sample=temperature > 0,
                top_p=0.9,
                pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        generated = outputs[0][inputs["input_ids"].shape[1] :]
        return self.tokenizer.decode(generated, skip_special_tokens=True).strip()

    def stream(
        self,
        messages: List[Dict[str, str]],
        *,
        temperature: float = 0.3,
        max_tokens: int = 2048,
    ) -> Iterator[str]:
        from transformers import TextIteratorStreamer  # type: ignore

        prompt = self._format_prompt(messages)
        inputs = self.tokenizer(prompt, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        streamer = TextIteratorStreamer(self.tokenizer, skip_prompt=True, skip_special_tokens=True)
        kwargs = dict(
            **inputs,
            max_new_tokens=max_tokens,
            temperature=temperature if temperature > 0 else None,
            do_sample=temperature > 0,
            top_p=0.9,
            pad_token_id=self.tokenizer.eos_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
            streamer=streamer,
        )
        worker = Thread(target=self.model.generate, kwargs=kwargs, daemon=True)
        worker.start()
        for piece in streamer:
            if piece:
                yield piece
        worker.join()
