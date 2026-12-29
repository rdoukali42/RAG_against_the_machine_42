"""Command-line entry point for the RAG pipeline."""

from pathlib import Path

import fire

from src.indexer import build_index, load_index
from src.models import (
    MinimalSearchResults, StudentSearchResults, UnansweredQuestion,
)
from src.retriever import retrieve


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


@fire.decorators.SetParseFn(str, "query", "index_dir", "save_directory")
def search(
    query: str,
    k: int = 5,
    index_dir: str = "data/processed",
    save_directory: str = "data/output/search_results",
) -> None:
    """Print ranked source spans and save one question to search.json."""
    if not index_dir.strip() or not save_directory.strip():
        raise ValueError("Index and output directories must be paths")
    question = UnansweredQuestion(question=query)
    sources = retrieve(query, load_index(index_dir), k)
    result = MinimalSearchResults(
        question_id=question.question_id,
        question=query,
        retrieved_sources=sources,
    )
    output = StudentSearchResults(search_results=[result], k=k)
    directory = Path(save_directory)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "search.json").write_text(
        output.model_dump_json(indent=2), encoding="utf-8"
    )

    if not sources:
        print("No matching sources.")
    for source in sources:
        span = f"{source.first_character_index}:{source.last_character_index}"
        print(f"{source.file_path} [{span}]")


if __name__ == "__main__":
    try:
        fire.Fire({"index": index, "search": search})
    except (OSError, ValueError) as error:
        raise SystemExit(f"Error: {error}") from None
