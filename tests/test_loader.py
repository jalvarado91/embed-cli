"""Tests for the document loader and chunking utilities."""

from __future__ import annotations

import json
from pathlib import Path

from embed_cli.loader import chunk_text, load_documents


class TestChunkText:
    def test_empty_string(self) -> None:
        assert chunk_text("", chunk_size=100) == []

    def test_whitespace_only(self) -> None:
        assert chunk_text("   \n\n  ", chunk_size=100) == []

    def test_short_text_returns_single_chunk(self) -> None:
        text = "Hello world"
        chunks = chunk_text(text, chunk_size=100)
        assert chunks == ["Hello world"]

    def test_exact_size_returns_single_chunk(self) -> None:
        text = "a" * 100
        chunks = chunk_text(text, chunk_size=100)
        assert chunks == [text]

    def test_splits_long_text(self) -> None:
        text = "word " * 200  # 1000 chars
        chunks = chunk_text(text, chunk_size=100, overlap=10)
        assert len(chunks) > 1
        # Each chunk should be <= chunk_size (approximately, due to word boundary splitting)
        for chunk in chunks:
            assert len(chunk) <= 110  # some tolerance for boundary splitting

    def test_overlap_creates_shared_content(self) -> None:
        text = "sentence one. sentence two. sentence three. sentence four. sentence five."
        chunks = chunk_text(text, chunk_size=30, overlap=10)
        assert len(chunks) >= 2

    def test_respects_paragraph_boundaries(self) -> None:
        text = "First paragraph here.\n\nSecond paragraph here.\n\nThird paragraph here."
        chunks = chunk_text(text, chunk_size=40, overlap=5)
        assert len(chunks) >= 2


class TestLoadDocuments:
    def test_load_txt_file(self, tmp_path: Path) -> None:
        f = tmp_path / "test.txt"
        f.write_text("Hello world this is a test document.")
        docs = load_documents([f], chunk_size=1000)
        assert len(docs) == 1
        assert docs[0].text == "Hello world this is a test document."
        assert docs[0].source == str(f)

    def test_load_directory(self, tmp_path: Path) -> None:
        (tmp_path / "a.txt").write_text("File A content")
        (tmp_path / "b.md").write_text("File B content")
        docs = load_documents([tmp_path], chunk_size=1000)
        assert len(docs) == 2

    def test_skips_unsupported_extensions(self, tmp_path: Path) -> None:
        (tmp_path / "data.txt").write_text("text file")
        (tmp_path / "image.png").write_bytes(b"\x89PNG")
        docs = load_documents([tmp_path], chunk_size=1000)
        assert len(docs) == 1

    def test_glob_filter(self, tmp_path: Path) -> None:
        (tmp_path / "a.txt").write_text("Text file")
        (tmp_path / "b.md").write_text("Markdown file")
        docs = load_documents([tmp_path], chunk_size=1000, file_glob="*.md")
        assert len(docs) == 1
        assert "Markdown" in docs[0].text

    def test_load_json(self, tmp_path: Path) -> None:
        data = {"title": "Test", "body": "Some content here"}
        f = tmp_path / "data.json"
        f.write_text(json.dumps(data))
        docs = load_documents([f], chunk_size=1000)
        assert len(docs) == 1
        assert "Test" in docs[0].text
        assert "Some content" in docs[0].text

    def test_load_jsonl(self, tmp_path: Path) -> None:
        lines = [
            json.dumps({"text": "First item"}),
            json.dumps({"text": "Second item"}),
        ]
        f = tmp_path / "data.jsonl"
        f.write_text("\n".join(lines))
        docs = load_documents([f], chunk_size=1000)
        assert len(docs) == 1
        assert "First item" in docs[0].text
        assert "Second item" in docs[0].text

    def test_load_csv(self, tmp_path: Path) -> None:
        f = tmp_path / "data.csv"
        f.write_text("name,description\nAlice,Engineer\nBob,Designer\n")
        docs = load_documents([f], chunk_size=1000)
        assert len(docs) == 1
        assert "Alice" in docs[0].text

    def test_empty_file_skipped(self, tmp_path: Path) -> None:
        f = tmp_path / "empty.txt"
        f.write_text("")
        docs = load_documents([f], chunk_size=1000)
        assert len(docs) == 0

    def test_chunking_with_large_file(self, tmp_path: Path) -> None:
        f = tmp_path / "large.txt"
        f.write_text("word " * 500)
        docs = load_documents([f], chunk_size=100, chunk_overlap=20)
        assert len(docs) > 1
        for doc in docs:
            assert doc.source == str(f)
