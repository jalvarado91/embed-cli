"""CLI entry point for embed."""

from __future__ import annotations

import sys
from pathlib import Path

import click
from rich.console import Console
from rich.table import Table

from embed_cli import __version__
from embed_cli.db import EmbedDB
from embed_cli.embedder import Embedder
from embed_cli.loader import load_documents

console = Console(stderr=True)
output = Console()

DEFAULT_DB = "embed.db"
DEFAULT_MODEL = "all-MiniLM-L6-v2"


@click.group()
@click.version_option(version=__version__, prog_name="embed")
def main() -> None:
    """Build and query semantic search databases from unstructured data."""


@main.command()
@click.argument("sources", nargs=-1, required=True, type=click.Path(exists=True))
@click.option("-o", "--output", "db_path", default=DEFAULT_DB, help="Output database path.")
@click.option("-m", "--model", default=DEFAULT_MODEL, help="Sentence-transformer model name.")
@click.option("--chunk-size", default=512, type=int, help="Max characters per chunk.")
@click.option("--chunk-overlap", default=64, type=int, help="Overlap between chunks in characters.")
@click.option("--glob", "file_glob", default=None, help="File glob pattern to filter sources.")
def index(
    sources: tuple[str, ...],
    db_path: str,
    model: str,
    chunk_size: int,
    chunk_overlap: int,
    file_glob: str | None,
) -> None:
    """Index files or directories into a semantic search database.

    SOURCES are files or directories to index. Directories are walked recursively.
    """
    source_paths = [Path(s) for s in sources]

    console.print(f"[bold]Loading model:[/bold] {model}")
    embedder = Embedder(model_name=model)

    console.print("[bold]Scanning sources...[/bold]")
    documents = load_documents(
        source_paths, chunk_size=chunk_size, chunk_overlap=chunk_overlap, file_glob=file_glob
    )

    if not documents:
        console.print("[yellow]No documents found.[/yellow]")
        sys.exit(1)

    console.print(f"[bold]Found {len(documents)} chunks from source files.[/bold]")

    console.print("[bold]Computing embeddings...[/bold]")
    texts = [doc.text for doc in documents]
    embeddings = embedder.encode(texts)

    console.print(f"[bold]Writing to:[/bold] {db_path}")
    db = EmbedDB(db_path)
    db.init(dimension=embedder.dimension, model_name=model)
    db.insert(documents, embeddings)
    db.close()

    console.print(f"[green bold]Done.[/green bold] Indexed {len(documents)} chunks into {db_path}")


@main.command()
@click.argument("query")
@click.option("-d", "--db", "db_path", default=DEFAULT_DB, help="Database path to search.")
@click.option("-k", "--top-k", default=5, type=int, help="Number of results to return.")
@click.option("-m", "--model", default=None, help="Override embedding model.")
@click.option("--json", "as_json", is_flag=True, help="Output results as JSON.")
def search(
    query: str,
    db_path: str,
    top_k: int,
    model: str | None,
    as_json: bool,
) -> None:
    """Search the database with a natural language query."""
    db_file = Path(db_path)
    if not db_file.exists():
        console.print(f"[red]Database not found:[/red] {db_path}")
        sys.exit(1)

    db = EmbedDB(db_path)
    meta = db.metadata()
    model_name = model or meta.get("model_name", DEFAULT_MODEL)

    embedder = Embedder(model_name=model_name)
    query_embedding = embedder.encode([query])[0]

    results = db.search(query_embedding, top_k=top_k)
    db.close()

    if as_json:
        import json

        output.print(
            json.dumps(
                [
                    {
                        "score": round(1 - r.distance, 4),
                        "source": r.source,
                        "text": r.text,
                    }
                    for r in results
                ],
                indent=2,
            )
        )
    else:
        if not results:
            console.print("[yellow]No results found.[/yellow]")
            return

        table = Table(title=f"Search: {query!r}", show_lines=True)
        table.add_column("#", style="dim", width=3)
        table.add_column("Score", width=7)
        table.add_column("Source", style="cyan", max_width=40)
        table.add_column("Text", max_width=80)

        for i, r in enumerate(results, 1):
            score = round(1 - r.distance, 4)
            text_preview = r.text[:200] + "..." if len(r.text) > 200 else r.text
            table.add_row(str(i), str(score), r.source, text_preview)

        output.print(table)


@main.command()
@click.option("-d", "--db", "db_path", default=DEFAULT_DB, help="Database path.")
def info(db_path: str) -> None:
    """Show information about a semantic search database."""
    db_file = Path(db_path)
    if not db_file.exists():
        console.print(f"[red]Database not found:[/red] {db_path}")
        sys.exit(1)

    db = EmbedDB(db_path)
    meta = db.metadata()
    stats = db.stats()
    db.close()

    table = Table(title=f"Database: {db_path}")
    table.add_column("Property", style="bold")
    table.add_column("Value")

    table.add_row("Model", meta.get("model_name", "unknown"))
    table.add_row("Dimension", str(meta.get("dimension", "unknown")))
    table.add_row("Total chunks", str(stats["total_chunks"]))
    table.add_row("Unique sources", str(stats["unique_sources"]))
    table.add_row("Database size", f"{db_file.stat().st_size / 1024 / 1024:.2f} MB")

    output.print(table)
