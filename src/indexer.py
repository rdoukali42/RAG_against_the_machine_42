"""Build a lexical index from source chunks."""

from os.path import relpath
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
from scipy.sparse import csr_matrix, issparse
from sklearn.feature_extraction.text import TfidfVectorizer
from tqdm import tqdm

from src.chunking import chunk_python, chunk_text
from src.models import MinimalSource
from src.tokenizer import tokenize

Index = tuple[TfidfVectorizer, csr_matrix, list[MinimalSource]]


def load_chunks(
    raw_dir: str | Path = "data/raw", max_chunk_size: int = 2000
) -> tuple[list[str], list[MinimalSource]]:
    """Read a corpus from the project root and pair each slice with its span.

    Raise ValueError for missing directories or a corpus without content.
    """
    root = Path(raw_dir)
    if not root.is_dir():
        raise ValueError(f"Corpus directory not found: {root}")

    # Start each repository walk at its logical path, even for a symlink.
    files = []
    for entry in root.iterdir():
        paths = entry.rglob("*") if entry.is_dir() else [entry]
        for path in paths:
            if path.suffix in {".py", ".md", ".txt"} and path.is_file():
                files.append(path)

    texts: list[str] = []
    sources: list[MinimalSource] = []
    for path in tqdm(
        sorted(files), desc="Chunking", unit="file", disable=None
    ):
        text = path.read_bytes().decode("utf-8")
        split = chunk_python if path.suffix == ".py" else chunk_text
        for source in split(relpath(path), text, max_chunk_size):
            start = source.first_character_index
            end = source.last_character_index
            texts.append(text[start:end])
            sources.append(source)

    if not texts:
        raise ValueError(f"No non-empty supported files in {root}")
    return texts, sources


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


def save_index(
    index: Index, output_dir: str | Path = "data/processed"
) -> None:
    """Write all index components together, preserving any previous build."""
    vectorizer, matrix, sources = index
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory) as tmp:
        path = Path(tmp) / "index.joblib"
        joblib.dump({
            "vectorizer": vectorizer,
            "matrix": matrix,
            "sources": sources,
        }, path)
        path.replace(directory / path.name)


def load_index(index_dir: str | Path = "data/processed") -> Index:
    """Load a trusted local index and check row and vocabulary alignment."""
    path = Path(index_dir) / "index.joblib"
    if not path.is_file():
        raise ValueError(f"Index not found: {path}. Build the index first.")

    try:
        data = joblib.load(path)
        vectorizer = data["vectorizer"]
        matrix = data["matrix"]
        sources = data["sources"]
        if not isinstance(vectorizer, TfidfVectorizer):
            raise ValueError("Invalid vectorizer")
        if not isinstance(sources, list) or not all(
            isinstance(source, MinimalSource) for source in sources
        ):
            raise ValueError("Invalid sources")
        shape = (len(sources), len(vectorizer.vocabulary_))
        if not issparse(matrix) or matrix.shape != shape:
            raise ValueError("Index dimensions do not match")
    except Exception as error:
        raise ValueError(f"Cannot load {path}. Rebuild the index.") from error
    return vectorizer, matrix, sources


def build_index(
    raw_dir: str | Path = "data/raw",
    output_dir: str | Path = "data/processed",
    max_chunk_size: int = 2000,
) -> Index:
    """Chunk the corpus, fit TF-IDF and save the resulting index."""
    texts, sources = load_chunks(raw_dir, max_chunk_size)
    vectorizer, matrix = vectorize_chunks(texts)
    index = vectorizer, matrix, sources
    save_index(index, output_dir)
    return index
