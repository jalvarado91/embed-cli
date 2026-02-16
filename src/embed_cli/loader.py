"""Document loading and chunking utilities."""

from __future__ import annotations

import csv
import io
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Document:
    """A chunk of text with its source metadata."""

    text: str
    source: str
    chunk_index: int = 0


# File extensions we handle natively
SUPPORTED_EXTENSIONS = {".txt", ".md", ".json", ".jsonl", ".csv", ".tsv", ".html", ".htm", ".xml"}


def load_documents(
    sources: list[Path],
    *,
    chunk_size: int = 512,
    chunk_overlap: int = 64,
    file_glob: str | None = None,
) -> list[Document]:
    """Load and chunk documents from files and directories."""
    files = _collect_files(sources, file_glob)
    documents: list[Document] = []

    for filepath in files:
        text = _read_file(filepath)
        if not text or not text.strip():
            continue
        chunks = chunk_text(text, chunk_size=chunk_size, overlap=chunk_overlap)
        source_label = str(filepath)
        for i, chunk in enumerate(chunks):
            documents.append(Document(text=chunk, source=source_label, chunk_index=i))

    return documents


def _collect_files(sources: list[Path], file_glob: str | None) -> list[Path]:
    """Collect all files from source paths, applying glob filter if given."""
    files: list[Path] = []
    for source in sources:
        if source.is_file():
            files.append(source)
        elif source.is_dir():
            if file_glob:
                files.extend(sorted(source.rglob(file_glob)))
            else:
                files.extend(
                    sorted(
                        f
                        for f in source.rglob("*")
                        if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS
                    )
                )
    return files


def _read_file(filepath: Path) -> str:
    """Read a file and extract its text content."""
    suffix = filepath.suffix.lower()

    if suffix == ".pdf":
        return _read_pdf(filepath)
    if suffix in (".json",):
        return _read_json(filepath)
    if suffix in (".jsonl",):
        return _read_jsonl(filepath)
    if suffix in (".csv", ".tsv"):
        return _read_csv(filepath, delimiter="\t" if suffix == ".tsv" else ",")

    # Default: read as plain text (txt, md, html, xml, etc.)
    return filepath.read_text(encoding="utf-8", errors="replace")


def _read_json(filepath: Path) -> str:
    """Extract text from a JSON file. Handles objects and arrays."""
    data = json.loads(filepath.read_text(encoding="utf-8", errors="replace"))
    return _json_to_text(data)


def _read_jsonl(filepath: Path) -> str:
    """Extract text from a JSONL file (one JSON object per line)."""
    lines = filepath.read_text(encoding="utf-8", errors="replace").strip().splitlines()
    parts = []
    for line in lines:
        line = line.strip()
        if line:
            data = json.loads(line)
            parts.append(_json_to_text(data))
    return "\n\n".join(parts)


def _json_to_text(data: object) -> str:
    """Recursively extract string values from JSON data."""
    if isinstance(data, str):
        return data
    if isinstance(data, dict):
        return "\n".join(f"{k}: {_json_to_text(v)}" for k, v in data.items() if v)
    if isinstance(data, list):
        return "\n".join(_json_to_text(item) for item in data)
    return str(data) if data is not None else ""


def _read_csv(filepath: Path, delimiter: str = ",") -> str:
    """Read a CSV/TSV and convert rows to text."""
    text = filepath.read_text(encoding="utf-8", errors="replace")
    reader = csv.DictReader(io.StringIO(text), delimiter=delimiter)
    parts = []
    for row in reader:
        parts.append(" | ".join(f"{k}: {v}" for k, v in row.items() if v))
    return "\n".join(parts)


def _read_pdf(filepath: Path) -> str:
    """Read a PDF file using pymupdf (optional dependency)."""
    try:
        import pymupdf  # noqa: F401
    except ImportError:
        raise ImportError(
            "PDF support requires pymupdf. Install with: uv add pymupdf "
            "or: uv pip install embed-cli[pdf]"
        )

    doc = pymupdf.open(str(filepath))
    text_parts = []
    for page in doc:
        text_parts.append(page.get_text())
    doc.close()
    return "\n\n".join(text_parts)


def chunk_text(text: str, *, chunk_size: int = 512, overlap: int = 64) -> list[str]:
    """Split text into overlapping chunks.

    Tries to split on paragraph/sentence boundaries when possible.
    """
    if not text.strip():
        return []

    text = text.strip()

    if len(text) <= chunk_size:
        return [text]

    chunks: list[str] = []
    start = 0

    while start < len(text):
        end = start + chunk_size

        if end >= len(text):
            chunks.append(text[start:].strip())
            break

        # Try to break at paragraph boundary
        chunk = text[start:end]
        break_pos = chunk.rfind("\n\n")
        if break_pos == -1 or break_pos < chunk_size // 4:
            # Try sentence boundary
            for sep in (". ", ".\n", "? ", "! "):
                pos = chunk.rfind(sep)
                if pos > chunk_size // 4:
                    break_pos = pos + len(sep)
                    break
            else:
                # Try word boundary
                pos = chunk.rfind(" ")
                if pos > chunk_size // 4:
                    break_pos = pos + 1
                else:
                    break_pos = chunk_size
        else:
            break_pos += 2  # skip past the \n\n

        chunk_text_piece = text[start : start + break_pos].strip()
        if chunk_text_piece:
            chunks.append(chunk_text_piece)

        start = start + break_pos - overlap

    return chunks
