"""Command-line entry point for the RAG pipeline."""

from pathlib import Path

import fire

from src.indexer import build_index


def index(
    max_chunk_size: int = 2000,
    raw_dir: str = "data/raw",
    output_dir: str = "data/processed",
) -> None:
    """Build the TF-IDF index from Python, Markdown and text files."""
    if type(max_chunk_size) is not int or not 1 <= max_chunk_size <= 2000:
        raise ValueError("max_chunk_size must be an integer from 1 to 2000")
    for path in (raw_dir, output_dir):
        if not isinstance(path, str) or not path.strip():
            raise ValueError("Input and output directories must be paths")
    build_index(raw_dir, output_dir, max_chunk_size)
    print(f"Ingestion complete! Indices saved under {Path(output_dir)}/")


if __name__ == "__main__":
    try:
        fire.Fire({"index": index})
    except (OSError, ValueError) as error:
        raise SystemExit(f"Error: {error}") from None
