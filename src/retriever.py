"""Rank indexed source locations for a search query."""

from src.indexer import Index
from src.models import MinimalSource


def retrieve(query: str, index: Index, k: int = 5) -> list[MinimalSource]:
    """Return up to k positive cosine matches, breaking ties by row order."""
    if type(k) is not int or k < 0:
        raise ValueError("k must be a non-negative integer")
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
