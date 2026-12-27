"""Split source text into contiguous character ranges."""

import re

from src.models import MinimalSource


_HEADING = re.compile(r" {0,3}#{1,6}(?=[ \t\r\n]|$)")
_NEWLINE = re.compile(r"\n")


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
    if not 1 <= max_chunk_size <= 2000:
        raise ValueError("max_chunk_size must be between 1 and 2000")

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
