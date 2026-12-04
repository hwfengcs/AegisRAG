"""Tests for multi-format DocumentLoader and TokenSemanticChunker."""

import tempfile
import unittest
from pathlib import Path

from aegis_rag.ingestion import DocumentLoader, TokenSemanticChunker


class TestIngestion(unittest.TestCase):
    def test_load_markdown_txt_and_html(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "policy.md").write_text("# Policy\n\nAll PII must be redacted.", encoding="utf-8")
            (root / "notes.txt").write_text("Hybrid search fuses BM25 and dense vectors.", encoding="utf-8")
            (root / "page.html").write_text(
                "<html><head><style>body{}</style></head><body><h1>Title</h1><p>Clean HTML text.</p></body></html>",
                encoding="utf-8",
            )
            docs = DocumentLoader(root).load_directory()
            self.assertEqual(len(docs), 3)
            html_doc = next(d for d in docs if d.filename == "page.html")
            self.assertIn("Clean HTML text.", html_doc.content)
            self.assertNotIn("body{}", html_doc.content)

    def test_semantic_chunker_overlap_and_boundaries(self) -> None:
        text = "\n\n".join(
            [f"Paragraph {i}: Enterprise retrieval accuracy improves with hybrid RRF and reranking." for i in range(20)]
        )
        chunker = TokenSemanticChunker(chunk_size=60, chunk_overlap=15)
        chunks = chunker.split_text(text)
        self.assertGreater(len(chunks), 2)
        self.assertTrue(all(len(c) >= 20 for c in chunks))


if __name__ == "__main__":
    unittest.main()
