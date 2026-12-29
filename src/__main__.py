"""Command-line entry point for the RAG pipeline."""

from pathlib import Path

import fire

from src.evaluator import evaluate_dataset
from src.indexer import build_index, load_index
from src.models import (
    MinimalSearchResults, RagDataset, StudentSearchResults, UnansweredQuestion,
)
from src.retriever import retrieve, retrieve_dataset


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


@fire.decorators.SetParseFn(str, "dataset_path", "save_directory", "index_dir")
def search_dataset(
    dataset_path: str,
    k: int = 5,
    save_directory: str | None = None,
    index_dir: str = "data/processed",
) -> None:
    """Search a JSON dataset and keep its filename in the output directory."""
    path = Path(dataset_path)
    if save_directory is None:
        directory = Path("data/output/search_results") / path.parent.name
    elif save_directory.strip():
        directory = Path(save_directory)
    else:
        raise ValueError("Output directory cannot be empty")
    target = directory / path.name
    if target.exists() and target.samefile(path):
        raise ValueError("Choose a separate output directory for results")
    dataset = RagDataset.model_validate_json(path.read_bytes())
    output = retrieve_dataset(dataset, load_index(index_dir), k)
    directory.mkdir(parents=True, exist_ok=True)
    target.write_text(output.model_dump_json(indent=2), encoding="utf-8")
    print(f"Saved student_search_results to {target}")


@fire.decorators.SetParseFn(str, "student_search_results_path", "dataset_path")
def evaluate(student_search_results_path: str, dataset_path: str) -> None:
    """Print recall at the available cutoffs against an answered dataset."""
    results = StudentSearchResults.model_validate_json(
        Path(student_search_results_path).read_bytes()
    )
    dataset = RagDataset.model_validate_json(Path(dataset_path).read_bytes())
    for k, score in evaluate_dataset(results, dataset).items():
        print(f"Recall@{k}: {score:.3f} ({score:.1%})")


if __name__ == "__main__":
    try:
        fire.Fire({
            "index": index,
            "search": search,
            "search_dataset": search_dataset,
            "evaluate": evaluate,
        })
    except (OSError, ValueError) as error:
        raise SystemExit(f"Error: {error}") from None
