"""Token-aware and structure-aware semantic document chunker with RBAC security labels and parent-child pointers."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from aegis_rag.ingestion.loader import RawDocument
from aegis_rag.privacy.rbac import SecurityLabel

try:
    import tiktoken
except ImportError:  # pragma: no cover - optional dependency
    tiktoken = None  # type: ignore


@dataclass
class DocumentChunk:
    """Atomic indexed chunk with isolated metadata, optional parent context, and pre-fusion security label."""

    chunk_id: str
    doc_id: str
    filename: str
    chunk_index: int
    content: str
    token_count: int
    metadata: Dict[str, Any] = field(default_factory=dict)
    parent_id: Optional[str] = None
    parent_content: Optional[str] = None
    section_path: str = ""
    security_label: Dict[str, Any] = field(default_factory=lambda: SecurityLabel().to_dict())

    def get_security_label(self) -> SecurityLabel:
        return SecurityLabel.from_dict(self.security_label)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "filename": self.filename,
            "chunk_index": self.chunk_index,
            "content": self.content,
            "token_count": self.token_count,
            "metadata": dict(self.metadata),
            "parent_id": self.parent_id,
            "parent_content": self.parent_content,
            "section_path": self.section_path,
            "security_label": dict(self.security_label),
        }


class TokenSemanticChunker:
    """Splits documents respecting Markdown headings, paragraphs, and sentence boundaries."""

    _SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？；.!?\n])\s*")

    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 96,
        encoding_name: str = "cl100k_base",
        min_chunk_chars: int = 20,
    ) -> None:
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_chars = min_chunk_chars
        self._encoder = None
        if tiktoken is not None:
            try:
                self._encoder = tiktoken.get_encoding(encoding_name)
            except Exception:
                self._encoder = None

    def count_tokens(self, text: str) -> int:
        if self._encoder is not None:
            return len(self._encoder.encode(text))
        cjk = len(re.findall(r"[\u4e00-\u9fff]", text))
        latin_words = len(re.findall(r"[A-Za-z0-9_]+", text))
        return max(1, cjk + int(latin_words * 1.3))

    def split_text(self, text: str) -> List[str]:
        cleaned = re.sub(r"\r\n?", "\n", text).strip()
        if not cleaned:
            return []

        paragraphs = [p.strip() for p in re.split(r"\n{2,}", cleaned) if p.strip()]
        units: List[str] = []
        for para in paragraphs:
            if self.count_tokens(para) <= self.chunk_size:
                units.append(para)
            else:
                sentences = [s.strip() for s in self._SENTENCE_SPLIT_RE.split(para) if s.strip()]
                units.extend(sentences if sentences else [para])

        chunks: List[str] = []
        buffer: List[str] = []
        buffer_tokens = 0

        for unit in units:
            unit_tokens = self.count_tokens(unit)

            if unit_tokens > self.chunk_size:
                if buffer:
                    chunks.append("\n".join(buffer))
                    buffer, buffer_tokens = [], 0
                approx_chars = max(120, int(len(unit) * (self.chunk_size / max(unit_tokens, 1))))
                step = max(60, approx_chars - max(30, int(approx_chars * (self.chunk_overlap / self.chunk_size))))
                for start in range(0, len(unit), step):
                    piece = unit[start : start + approx_chars].strip()
                    if len(piece) >= self.min_chunk_chars:
                        chunks.append(piece)
                continue

            if buffer and buffer_tokens + unit_tokens > self.chunk_size:
                chunks.append("\n".join(buffer))
                overlap_buf: List[str] = []
                overlap_toks = 0
                for prev in reversed(buffer):
                    t = self.count_tokens(prev)
                    if overlap_toks + t > self.chunk_overlap:
                        break
                    overlap_buf.insert(0, prev)
                    overlap_toks += t
                buffer = overlap_buf
                buffer_tokens = overlap_toks

            buffer.append(unit)
            buffer_tokens += unit_tokens

        if buffer:
            final_chunk = "\n".join(buffer).strip()
            if len(final_chunk) >= self.min_chunk_chars or not chunks:
                chunks.append(final_chunk)

        return chunks

    def chunk_documents(
        self,
        documents: List[RawDocument],
        default_label: Optional[SecurityLabel] = None,
    ) -> List[DocumentChunk]:
        label_dict = (default_label or SecurityLabel()).to_dict()
        all_chunks: List[DocumentChunk] = []
        for doc in documents:
            doc_label = doc.metadata.get("security_label", label_dict)
            pieces = self.split_text(doc.content)
            for idx, piece in enumerate(pieces):
                all_chunks.append(
                    DocumentChunk(
                        chunk_id=f"{doc.doc_id}_{idx:04d}",
                        doc_id=doc.doc_id,
                        filename=doc.filename,
                        chunk_index=idx,
                        content=piece,
                        token_count=self.count_tokens(piece),
                        metadata=dict(doc.metadata),
                        security_label=dict(doc_label),
                    )
                )
        return all_chunks
