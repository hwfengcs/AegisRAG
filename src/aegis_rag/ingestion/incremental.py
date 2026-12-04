"""Content-addressed incremental indexing manifest enabling O(1) skip for unchanged files and per-document upsert/delete."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

from aegis_rag.ingestion.loader import RawDocument


class ContentManifest:
    """Tracks SHA-256 content fingerprints per document filename to avoid redundant re-embedding."""

    def __init__(self, manifest_path: str | Path) -> None:
        self.path = Path(manifest_path)
        self.entries: Dict[str, str] = {}
        self.load()

    @staticmethod
    def fingerprint(content: str) -> str:
        return hashlib.sha256(content.encode("utf-8")).hexdigest()

    def load(self) -> None:
        if self.path.exists():
            try:
                self.entries = json.loads(self.path.read_text(encoding="utf-8"))
            except Exception:
                self.entries = {}
        else:
            self.entries = {}

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.entries, ensure_ascii=False, indent=2), encoding="utf-8")

    def diff(self, documents: List[RawDocument]) -> Tuple[List[RawDocument], List[str], List[str]]:
        """Return (docs_to_upsert, deleted_filenames, unchanged_filenames)."""
        incoming: Dict[str, RawDocument] = {d.filename: d for d in documents}
        to_upsert: List[RawDocument] = []
        unchanged: List[str] = []

        for fname, doc in incoming.items():
            fp = self.fingerprint(doc.content)
            if self.entries.get(fname) == fp:
                unchanged.append(fname)
            else:
                to_upsert.append(doc)

        deleted = [fname for fname in self.entries if fname not in incoming]
        return to_upsert, deleted, unchanged

    def mark_upserted(self, doc: RawDocument) -> None:
        self.entries[doc.filename] = self.fingerprint(doc.content)

    def mark_deleted(self, filename: str) -> None:
        self.entries.pop(filename, None)

    def summary(self) -> Dict[str, Any]:
        return {"tracked_documents": len(self.entries), "filenames": sorted(self.entries.keys())}
