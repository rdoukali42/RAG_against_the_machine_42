"""Measure retrieval recall against reference character spans."""

from src.models import (
    AnsweredQuestion, MinimalSource, RagDataset, StudentSearchResults,
)


def calculate_iou(a: MinimalSource, b: MinimalSource) -> float:
    """Return intersection over union for two half-open source ranges."""
    if a.file_path != b.file_path:
        return 0.0
    left = max(a.first_character_index, b.first_character_index)
    right = min(a.last_character_index, b.last_character_index)
    if right <= left:
        return 0.0
    start = min(a.first_character_index, b.first_character_index)
    end = max(a.last_character_index, b.last_character_index)
    return (right - left) / (end - start)


def recall_at_k(
    references: list[MinimalSource], retrieved: list[MinimalSource], k: int
) -> float:
    """Count each reference once if any top-k hit reaches 5% overlap."""
    if k < 0:
        raise ValueError("k cannot be negative")
    if not references:
        raise ValueError("Recall requires at least one reference source")
    hits = retrieved[:k]
    found = sum(
        any(calculate_iou(ref, hit) >= 0.05 for hit in hits)
        for ref in references
    )
    return found / len(references)


def evaluate_dataset(
    results: StudentSearchResults, dataset: RagDataset
) -> dict[int, float]:
    """Match questions by ID and average their recall at each saved depth."""
    if not dataset.rag_questions:
        raise ValueError("The reference dataset is empty")
    if results.k < 0:
        raise ValueError("k cannot be negative")

    retrieved = {
        r.question_id: r.retrieved_sources for r in results.search_results
    }
    ids = {q.question_id for q in dataset.rag_questions}
    if (
        len(retrieved) != len(results.search_results)
        or len(ids) != len(dataset.rag_questions)
    ):
        raise ValueError("Question IDs must be unique in each file")
    if ids != retrieved.keys():
        raise ValueError("Question IDs differ between results and dataset")

    depths = sorted({1, 3, 5, 10, results.k})
    totals = {k: 0.0 for k in depths if k <= results.k}
    for question in dataset.rag_questions:
        if not isinstance(question, AnsweredQuestion):
            raise ValueError("Evaluation requires an answered dataset")
        hits = retrieved[question.question_id]
        for k in totals:
            totals[k] += recall_at_k(question.sources, hits, k)
    return {k: total / len(ids) for k, total in totals.items()}
