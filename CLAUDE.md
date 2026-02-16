# embed-cli

CLI tool for building semantic search databases from unstructured data.

## Quick Reference

```bash
# Install dependencies
uv sync --all-extras

# Run the CLI
uv run embed --help
uv run embed index <files-or-dirs>
uv run embed search "query"
uv run embed info

# Run tests
uv run pytest tests/ -v

# Run linter
uv run ruff check src/ tests/
uv run ruff format --check src/ tests/

# Auto-fix lint
uv run ruff check --fix src/ tests/
uv run ruff format src/ tests/
```

## Architecture

```
src/embed_cli/
├── __init__.py     # Package version
├── cli.py          # Click CLI commands (index, search, info)
├── embedder.py     # Sentence-transformers wrapper
├── loader.py       # File loading + text chunking
└── db.py           # SQLite + sqlite-vec vector database
```

### Key Design Decisions

- **Embedding model**: `all-MiniLM-L6-v2` (22M params, 384 dims) via `sentence-transformers`. Fast, free, good quality. Configurable via `--model` flag.
- **Vector storage**: `sqlite-vec` — pure C SQLite extension, single-file artifact, no server needed.
- **Chunking**: Character-based with overlap, respects paragraph/sentence boundaries.
- **Output**: Single `.db` file containing both text and vectors — portable, self-contained artifact.

### Data Flow

1. `loader.py` reads files (txt, md, json, jsonl, csv, html, pdf) and chunks text
2. `embedder.py` encodes chunks into float32 vectors (normalized for cosine similarity)
3. `db.py` stores chunks + vectors in SQLite via `sqlite-vec` virtual tables
4. Search: query → embed → KNN lookup via `sqlite-vec` → return ranked results

### Supported File Types

Native: `.txt`, `.md`, `.json`, `.jsonl`, `.csv`, `.tsv`, `.html`, `.htm`, `.xml`
Optional: `.pdf` (requires `pymupdf` — install with `uv sync --extra pdf`)

## Testing

Tests are in `tests/` and use `pytest`. The loader and DB tests are fast (no model loading).
Tests requiring the embedding model are not in the default suite — integration tests will be added later.

## Development Notes

- Python >=3.11 required
- `uv` is the package manager — use `uv run` to execute commands
- `uv.lock` is committed for reproducible installs
- sqlite-vec uses `k = ?` constraint in WHERE clause for KNN queries (not LIMIT)
- Embeddings are normalized (L2), so cosine distance = 1 - dot product
- Score displayed to users = 1 - distance (higher is better)
