"""Unified multi-format document loader supporting Markdown, TXT, HTML, PDF, and DOCX."""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class RawDocument:
    """Loaded source document before chunking."""

    doc_id: str
    filename: str
    content: str
    source_path: str
    metadata: Dict[str, Any] = field(default_factory=dict)


class _HTMLTextExtractor(HTMLParser):
    """Minimal stdlib HTML-to-text extractor skipping script/style blocks."""

    def __init__(self) -> None:
        super().__init__()
        self._skip = False
        self._parts: List[str] = []

    def handle_starttag(self, tag: str, attrs: List[tuple[str, Optional[str]]]) -> None:
        if tag.lower() in {"script", "style", "noscript"}:
            self._skip = True

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in {"script", "style", "noscript"}:
            self._skip = False
        elif tag.lower() in {"p", "div", "li", "h1", "h2", "h3", "h4", "br", "tr"}:
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._skip and data.strip():
            self._parts.append(data.strip())

    def get_text(self) -> str:
        return "\n".join(line.strip() for line in "".join(self._parts).splitlines() if line.strip())


class DocumentLoader:
    """Loads enterprise knowledge bases from local directories or explicit file lists."""

    SUPPORTED_EXTENSIONS = {".md", ".markdown", ".txt", ".pdf", ".docx", ".html", ".htm"}

    def __init__(self, data_dir: str | Path) -> None:
        self.data_dir = Path(data_dir)

    def load_file(self, file_path: Path) -> Optional[RawDocument]:
        ext = file_path.suffix.lower()
        if ext not in self.SUPPORTED_EXTENSIONS:
            return None

        content = ""
        if ext in {".md", ".markdown", ".txt"}:
            content = file_path.read_text(encoding="utf-8", errors="ignore").strip()
        elif ext in {".html", ".htm"}:
            parser = _HTMLTextExtractor()
            parser.feed(file_path.read_text(encoding="utf-8", errors="ignore"))
            content = parser.get_text()
        elif ext == ".pdf":
            content = self._load_pdf(file_path)
        elif ext == ".docx":
            content = self._load_docx(file_path)

        if not content:
            return None

        doc_id = hashlib.sha256(f"{file_path.name}:{len(content)}".encode("utf-8")).hexdigest()[:12]
        return RawDocument(
            doc_id=doc_id,
            filename=file_path.name,
            content=content,
            source_path=str(file_path),
            metadata={
                "extension": ext,
                "size_bytes": file_path.stat().st_size,
            },
        )

    def load_directory(self, recursive: bool = True) -> List[RawDocument]:
        if not self.data_dir.exists():
            logger.warning("Data directory does not exist: %s", self.data_dir)
            return []

        iterator: Iterable[Path] = self.data_dir.rglob("*") if recursive else self.data_dir.glob("*")
        docs: List[RawDocument] = []
        for path in sorted(iterator):
            if not path.is_file() or path.name.startswith("."):
                continue
            doc = self.load_file(path)
            if doc is not None:
                docs.append(doc)
        logger.info("Loaded %d documents from %s", len(docs), self.data_dir)
        return docs

    @staticmethod
    def _load_pdf(file_path: Path) -> str:
        try:
            from pypdf import PdfReader
        except ImportError:
            try:
                from PyPDF2 import PdfReader  # type: ignore
            except ImportError:
                logger.warning("Install `pypdf` to parse PDF files: %s", file_path.name)
                return ""
        try:
            reader = PdfReader(str(file_path))
            pages = [page.extract_text() or "" for page in reader.pages]
            return "\n\n".join(p.strip() for p in pages if p.strip())
        except Exception as exc:
            logger.error("Failed to parse PDF %s: %s", file_path.name, exc)
            return ""

    @staticmethod
    def _load_docx(file_path: Path) -> str:
        try:
            from docx import Document as DocxDocument
        except ImportError:
            logger.warning("Install `python-docx` to parse DOCX files: %s", file_path.name)
            return ""
        try:
            doc = DocxDocument(str(file_path))
            parts: List[str] = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
            for table in doc.tables:
                for row in table.rows:
                    cells = [c.text.strip() for c in row.cells if c.text.strip()]
                    if cells:
                        parts.append(" | ".join(cells))
            return "\n".join(parts)
        except Exception as exc:
            logger.error("Failed to parse DOCX %s: %s", file_path.name, exc)
            return ""
