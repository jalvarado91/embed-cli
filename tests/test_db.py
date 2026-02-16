"""Tests for the database layer."""

from __future__ import annotations

import json
import tempfile

import numpy as np

from embed_cli.db import EmbedDB
from embed_cli.loader import Document

DIMENSION = 4


def _make_db() -> tuple[EmbedDB, str]:
    """Create a temporary database for testing."""
    tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    tmp.close()
    db = EmbedDB(tmp.name)
    db.init(dimension=DIMENSION, model_name="test-model")
    return db, tmp.name


def _random_embedding(n: int = 1) -> np.ndarray:
    vecs = np.random.randn(n, DIMENSION).astype(np.float32)
    # Normalize like real embeddings
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    return vecs / norms


class TestEmbedDB:
    def test_init_creates_tables(self) -> None:
        db, path = _make_db()
        meta = db.metadata()
        assert meta["dimension"] == str(DIMENSION)
        assert meta["model_name"] == "test-model"
        db.close()

    def test_insert_and_search(self) -> None:
        db, path = _make_db()

        docs = [
            Document(text="The cat sat on the mat", source="a.txt", chunk_index=0),
            Document(text="Dogs are friendly animals", source="b.txt", chunk_index=0),
        ]
        embeddings = _random_embedding(2)

        db.insert(docs, embeddings)

        # Search with first embedding should return first doc as top result
        results = db.search(embeddings[0], top_k=2)
        assert len(results) == 2
        assert results[0].text == "The cat sat on the mat"
        assert results[0].distance < results[1].distance
        db.close()

    def test_stats(self) -> None:
        db, path = _make_db()

        docs = [
            Document(text="Chunk 1", source="file1.txt", chunk_index=0),
            Document(text="Chunk 2", source="file1.txt", chunk_index=1),
            Document(text="Chunk 3", source="file2.txt", chunk_index=0),
        ]
        embeddings = _random_embedding(3)
        db.insert(docs, embeddings)

        stats = db.stats()
        assert stats["total_chunks"] == 3
        assert stats["unique_sources"] == 2
        db.close()

    def test_export_metadata(self) -> None:
        db, path = _make_db()
        docs = [Document(text="test", source="test.txt", chunk_index=0)]
        db.insert(docs, _random_embedding(1))

        exported = json.loads(db.export_metadata())
        assert "model_name" in exported
        assert exported["total_chunks"] == 1
        db.close()

    def test_multiple_inserts(self) -> None:
        db, path = _make_db()

        docs1 = [Document(text="First batch", source="a.txt", chunk_index=0)]
        docs2 = [Document(text="Second batch", source="b.txt", chunk_index=0)]

        db.insert(docs1, _random_embedding(1))
        db.insert(docs2, _random_embedding(1))

        stats = db.stats()
        assert stats["total_chunks"] == 2
        db.close()

    def test_search_top_k(self) -> None:
        db, path = _make_db()

        docs = [
            Document(text=f"Document {i}", source=f"doc{i}.txt", chunk_index=0) for i in range(10)
        ]
        embeddings = _random_embedding(10)
        db.insert(docs, embeddings)

        results = db.search(embeddings[0], top_k=3)
        assert len(results) == 3
        db.close()
