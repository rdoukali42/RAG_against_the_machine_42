"""Build a lexical index from source chunks."""

from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer

from src.tokenizer import tokenize


def vectorize_chunks(
    chunks: list[str],
) -> tuple[TfidfVectorizer, csr_matrix]:
    """Return the fitted vectorizer and one sparse row per chunk, in order.

    Raise ValueError if the input contains no searchable terms.
    """
    if not chunks:
        raise ValueError("No chunks to index")

    vectorizer = TfidfVectorizer(
        tokenizer=tokenize,
        token_pattern=None,
        lowercase=False,
        norm="l2",
        sublinear_tf=True,
    )
    try:
        matrix = vectorizer.fit_transform(chunks)
    except ValueError as error:
        if "empty vocabulary" in str(error):
            raise ValueError("No searchable terms in the chunks") from error
        raise
    return vectorizer, matrix
