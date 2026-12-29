"""Rank indexed source locations for a search query."""

from tqdm import tqdm

from src.indexer import Index
from src.models import (
    MinimalSearchResults, MinimalSource, RagDataset, StudentSearchResults,
)


def _check_k(k: int) -> None:
    """Validate the requested count even for an empty dataset."""
    if type(k) is not int or k < 0:
        raise ValueError("k must be a non-negative integer")


def retrieve(query: str, index: Index, k: int = 5) -> list[MinimalSource]:
    """Return up to k positive cosine matches, breaking ties by row order."""
    _check_k(k)
    if k == 0 or not query.strip():
        return []

    vectorizer, matrix, sources = index
    query_vector = vectorizer.transform([query])
    if query_vector.nnz == 0:
        return []

    # Both vectors are L2-normalized. Only the score column becomes dense.
    scores = (matrix @ query_vector.T).toarray().ravel()
    ranked = (-scores).argsort(kind="stable")
    return [sources[row] for row in ranked[:k] if scores[row] > 0]


def retrieve_dataset(
    dataset: RagDataset, index: Index, k: int = 5
) -> StudentSearchResults:
    """Search in input order using only each question's text for ranking."""
    _check_k(k)
    results = []
    for item in tqdm(dataset.rag_questions, desc="Searching", disable=None):
        results.append(MinimalSearchResults(
            question_id=item.question_id,
            question=item.question,
            retrieved_sources=retrieve(item.question, index, k),
        ))
    return StudentSearchResults(search_results=results, k=k)
