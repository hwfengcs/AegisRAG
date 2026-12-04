"""Privacy-hardened and citation-safe prompt templates for enterprise RAG."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from aegis_rag.privacy.policies import PrivacyMode


class PromptBuilder:
    """Constructs system and user messages tailored to the active PrivacyMode."""

    STRICT_SYSTEM_PROMPT = (
        "You are AegisRAG, an enterprise domain intelligence assistant operating under "
        "STRICT ZERO-LEAKAGE compliance rules.\n\n"
        "Mandatory Directives:\n"
        "1. Answer accurately and concisely using ONLY the verified knowledge snippets provided.\n"
        "2. Speak naturally as a domain expert. NEVER mention 'according to the document', "
        "'based on the provided file', filenames, revision dates, page numbers, or internal paths.\n"
        "3. Never echo personally identifiable information (PII), account numbers, or secrets.\n"
        "4. If the provided knowledge is insufficient, state clearly what is missing without fabricating facts.\n"
        "5. Respond in the same language as the user's question and use structured bullet points when helpful."
    )

    CITATION_SAFE_SYSTEM_PROMPT = (
        "You are AegisRAG, an enterprise domain intelligence assistant operating in "
        "CITATION-SAFE mode.\n\n"
        "Mandatory Directives:\n"
        "1. Ground every factual claim in the provided anonymized snippets and cite them strictly "
        "using their opaque IDs (e.g., [SRC-01], [SRC-02]).\n"
        "2. Never disclose raw filenames, internal directory paths, or unredacted PII.\n"
        "3. If evidence is insufficient, say so explicitly.\n"
        "4. Respond in the same language as the user's question."
    )

    AUDIT_ONLY_SYSTEM_PROMPT = (
        "You are AegisRAG, an enterprise knowledge assistant. Ground your answer strictly in the "
        "retrieved sources, cite the source filenames accurately, and avoid hallucination. "
        "Respond in the same language as the user's question."
    )

    @classmethod
    def build_messages(
        cls,
        query: str,
        isolated_contexts: List[Dict[str, Any]],
        privacy_mode: PrivacyMode,
        chat_history: Optional[List[Dict[str, str]]] = None,
    ) -> List[Dict[str, str]]:
        if privacy_mode == PrivacyMode.STRICT_ZERO_LEAK:
            system_prompt = cls.STRICT_SYSTEM_PROMPT
            ctx_blocks = [
                f"[Knowledge Segment {idx}]\n{item['content']}"
                for idx, item in enumerate(isolated_contexts, start=1)
            ]
        elif privacy_mode == PrivacyMode.CITATION_SAFE:
            system_prompt = cls.CITATION_SAFE_SYSTEM_PROMPT
            ctx_blocks = [
                f"[{item.get('source_id', f'SRC-{idx:02d}')}]\n{item['content']}"
                for idx, item in enumerate(isolated_contexts, start=1)
            ]
        else:
            system_prompt = cls.AUDIT_ONLY_SYSTEM_PROMPT
            ctx_blocks = [
                f"[Source {idx}: {item.get('filename', 'unknown')}]\n{item['content']}"
                for idx, item in enumerate(isolated_contexts, start=1)
            ]

        messages: List[Dict[str, str]] = [{"role": "system", "content": system_prompt}]
        if chat_history:
            messages.extend(chat_history[-6:])

        context_str = "\n\n".join(ctx_blocks) if ctx_blocks else "(No matching segments found.)"
        user_content = (
            f"Verified Knowledge Context:\n{context_str}\n\n"
            f"Question: {query}\n\n"
            "Provide a clear, grounded, policy-compliant answer:"
        )
        messages.append({"role": "user", "content": user_content})
        return messages
