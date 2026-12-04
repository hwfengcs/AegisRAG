"""Hierarchical Parent-Child (Small-to-Big) Chunker with Markdown Heading Breadcrumbs."""

from __future__ import annotations

import re
from typing import List, Optional, Tuple

from aegis_rag.ingestion.chunker import DocumentChunk, TokenSemanticChunker
from aegis_rag.ingestion.loader import RawDocument
from aegis_rag.privacy.rbac import SecurityLabel

_HEADING_RE = re.compile(r"^(#{1,4})\s+(.*)$")


def _extract_heading_sections(text: str) -> List[Tuple[str, str]]:
    """Segment Markdown/structured text into (section_breadcrumb, section_body) tuples."""
    stack: List[Tuple[int, str]] = []
    sections: List[Tuple[str, str]] = []
    buf: List[str] = []
    current_path = ""

    def _flush() -> None:
        body = "\n".join(buf).strip()
        if body:
            sections.append((current_path, body))
        buf.clear()

    for line in text.splitlines():
        m = _HEADING_RE.match(line.strip())
        if m:
            _flush()
            level = len(m.group(1))
            title = m.group(2).strip()
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
            current_path = " > ".join(t for _, t in stack)
            buf.append(line.strip())
        else:
            buf.append(line)

    _flush()
    return sections if sections else [("", text.strip())]


class HierarchicalChunker:
    """Two-tier Small-to-Big chunker: indexes fine-grained Child spans linked to rich Parent context blocks."""

    def __init__(
        self,
        parent_chunk_size: int = 512,
        parent_overlap: int = 64,
        child_chunk_size: int = 160,
        child_overlap: int = 32,
    ) -> None:
        self.parent_splitter = TokenSemanticChunker(
            chunk_size=parent_chunk_size,
            chunk_overlap=parent_overlap,
        )
        self.child_splitter = TokenSemanticChunker(
            chunk_size=child_chunk_size,
            chunk_overlap=child_overlap,
        )

    def chunk_documents(
        self,
        documents: List[RawDocument],
        default_label: Optional[SecurityLabel] = None,
    ) -> List[DocumentChunk]:
        label_dict = (default_label or SecurityLabel()).to_dict()
        all_children: List[DocumentChunk] = []

        for doc in documents:
            doc_label = doc.metadata.get("security_label", label_dict)
            sections = _extract_heading_sections(doc.content)
            child_idx = 0
            parent_idx = 0

            for section_path, section_body in sections:
                parent_blocks = self.parent_splitter.split_text(section_body)
                for p_text in parent_blocks:
                    parent_id = f"{doc.doc_id}_P{parent_idx:04d}"
                    parent_idx += 1
                    enriched_parent = f"[{section_path}]\n{p_text}" if section_path else p_text

                    child_spans = self.child_splitter.split_text(p_text)
                    for c_text in child_spans:
                        indexed_span = f"{section_path}: {c_text}" if section_path else c_text
                        all_children.append(
                            DocumentChunk(
                                chunk_id=f"{doc.doc_id}_C{child_idx:04d}",
                                doc_id=doc.doc_id,
                                filename=doc.filename,
                                chunk_index=child_idx,
                                content=indexed_span,
                                token_count=self.child_splitter.count_tokens(indexed_span),
                                metadata=dict(doc.metadata),
                                parent_id=parent_id,
                                parent_content=enriched_parent,
                                section_path=section_path,
                                security_label=dict(doc_label),
                            )
                        )
                        child_idx += 1

        return all_children
