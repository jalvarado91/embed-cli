"""SQLite + sqlite-vec database layer for storing and searching embeddings."""

from __future__ import annotations

import json
import sqlite3
import struct
from dataclasses import dataclass

import numpy as np
import sqlite_vec

from embed_cli.loader import Document


@dataclass
class SearchResult:
    """A single search result."""

    text: str
    source: str
    distance: float
    chunk_index: int


def _serialize_f32(vec: np.ndarray) -> bytes:
    """Serialize a float32 numpy vector to bytes for sqlite-vec."""
    return struct.pack(f"{len(vec)}f", *vec.tolist())


class EmbedDB:
    """SQLite-backed vector database using sqlite-vec."""

    def __init__(self, path: str) -> None:
        self.path = path
        self._conn = sqlite3.connect(path)
        self._conn.enable_load_extension(True)
        sqlite_vec.load(self._conn)
        self._conn.enable_load_extension(False)

    def init(self, *, dimension: int, model_name: str) -> None:
        """Initialize database schema. Safe to call multiple times."""
        cur = self._conn.cursor()

        # Metadata table
        cur.execute("""
            CREATE TABLE IF NOT EXISTS embed_meta (
                key TEXT PRIMARY KEY,
                value TEXT
            )
        """)

        # Documents table
        cur.execute("""
            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                text TEXT NOT NULL,
                source TEXT NOT NULL,
                chunk_index INTEGER NOT NULL DEFAULT 0
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_documents_source ON documents(source)
        """)

        # Vector table using sqlite-vec
        cur.execute(f"""
            CREATE VIRTUAL TABLE IF NOT EXISTS vec_chunks USING vec0(
                embedding float[{dimension}]
            )
        """)

        # Store metadata
        cur.execute(
            "INSERT OR REPLACE INTO embed_meta (key, value) VALUES (?, ?)",
            ("dimension", str(dimension)),
        )
        cur.execute(
            "INSERT OR REPLACE INTO embed_meta (key, value) VALUES (?, ?)",
            ("model_name", model_name),
        )

        self._conn.commit()

    def insert(self, documents: list[Document], embeddings: np.ndarray) -> None:
        """Insert documents and their embeddings into the database."""
        cur = self._conn.cursor()

        for doc, emb in zip(documents, embeddings):
            cur.execute(
                "INSERT INTO documents (text, source, chunk_index) VALUES (?, ?, ?)",
                (doc.text, doc.source, doc.chunk_index),
            )
            doc_id = cur.lastrowid
            cur.execute(
                "INSERT INTO vec_chunks (rowid, embedding) VALUES (?, ?)",
                (doc_id, _serialize_f32(emb)),
            )

        self._conn.commit()

    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> list[SearchResult]:
        """Search for the most similar documents to a query embedding."""
        cur = self._conn.cursor()

        rows = cur.execute(
            """
            SELECT v.rowid, v.distance, d.text, d.source, d.chunk_index
            FROM vec_chunks v
            JOIN documents d ON d.id = v.rowid
            WHERE v.embedding MATCH ? AND k = ?
            ORDER BY v.distance
            """,
            (_serialize_f32(query_embedding), top_k),
        ).fetchall()

        return [
            SearchResult(
                text=row[2],
                source=row[3],
                distance=row[1],
                chunk_index=row[4],
            )
            for row in rows
        ]

    def metadata(self) -> dict[str, str]:
        """Return database metadata as a dict."""
        cur = self._conn.cursor()
        try:
            rows = cur.execute("SELECT key, value FROM embed_meta").fetchall()
            return {row[0]: row[1] for row in rows}
        except sqlite3.OperationalError:
            return {}

    def stats(self) -> dict[str, int]:
        """Return basic stats about the database."""
        cur = self._conn.cursor()
        total = cur.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
        unique = cur.execute("SELECT COUNT(DISTINCT source) FROM documents").fetchone()[0]
        return {"total_chunks": total, "unique_sources": unique}

    def export_metadata(self) -> str:
        """Export full metadata as JSON string."""
        meta = self.metadata()
        meta.update(self.stats())
        return json.dumps(meta, indent=2)

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()
