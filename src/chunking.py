"""Split source text into contiguous character ranges."""

import ast
import re
from bisect import bisect_right

from src.models import MinimalSource


_HEADING = re.compile(r" {0,3}#{1,6}(?=[ \t\r\n]|$)")
_NEWLINE = re.compile(r"\n")


def _check_size(size: int) -> None:
    """Enforce the evaluator's character limit for both splitters."""
    if not 1 <= size <= 2000:
        raise ValueError("max_chunk_size must be between 1 and 2000")


def _text_boundary(text: str, start: int, limit: int) -> int:
    """Prefer the last heading, paragraph break or line break that fits."""
    heading = paragraph = line = 0
    for match in _NEWLINE.finditer(text, start, limit):
        line = match.end()
        if _HEADING.match(text, line):
            heading = line
        if text.endswith(("\n\n", "\r\n\r\n"), start, line):
            paragraph = line
    return heading or paragraph or line or limit


def chunk_text(
    file_path: str, text: str, max_chunk_size: int = 2000
) -> list[MinimalSource]:
    """Split Markdown or plain text using exclusive end offsets in text."""
    _check_size(max_chunk_size)

    chunks = []
    start = 0
    while start < len(text):
        end = min(start + max_chunk_size, len(text))
        if end < len(text):
            end = _text_boundary(text, start, end)
        chunks.append(MinimalSource(
            file_path=file_path,
            first_character_index=start,
            last_character_index=end,
        ))
        start = end
    return chunks


def _python_boundaries(text: str, size: int) -> list[int]:
    """Find definition edges, including methods of oversized classes."""
    try:
        module = ast.parse(text)
    except SyntaxError:
        return []

    # AST line numbers start at one. Slice the original text, not UTF-8 bytes.
    offsets = [0]
    offsets.extend(m.end() for m in re.finditer(r"\r\n?|\n", text))
    offsets.append(len(text))
    boundaries: set[int] = set()
    nodes = list(module.body)
    while nodes:
        node = nodes.pop()
        if not isinstance(node, (ast.ClassDef, ast.FunctionDef,
                                 ast.AsyncFunctionDef)):
            continue
        first = node.decorator_list[0] if node.decorator_list else node
        start = offsets[first.lineno - 1]
        end = offsets[node.end_lineno or node.lineno]
        boundaries.update((start, end))
        if isinstance(node, ast.ClassDef) and end - start > size:
            nodes.extend(node.body)
    return sorted(boundaries)


def chunk_python(
    file_path: str, text: str, max_chunk_size: int = 2000
) -> list[MinimalSource]:
    """Split Python at definition edges, then lines, then the hard limit."""
    _check_size(max_chunk_size)
    boundaries = _python_boundaries(text, max_chunk_size)
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + max_chunk_size, len(text))
        if end < len(text):
            index = bisect_right(boundaries, end)
            if index and boundaries[index - 1] > start:
                end = boundaries[index - 1]
            else:
                end = text.rfind("\n", start, end) + 1 or end
        chunks.append(MinimalSource(
            file_path=file_path,
            first_character_index=start,
            last_character_index=end,
        ))
        start = end
    return chunks
