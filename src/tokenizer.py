"""Extract lexical search terms from questions and source text."""

import re


_WORD = re.compile(r"\w+")
_BOUNDARY = re.compile(
    r"_+|(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])"
)


def tokenize(text: str) -> list[str]:
    """Keep lowercase words and add the parts of compound identifiers."""
    tokens: list[str] = []
    for word in _WORD.findall(text):
        if not word.strip("_"):
            continue
        tokens.append(word.lower())
        # Split before lowercasing so that case changes remain visible.
        parts = _BOUNDARY.split(word)
        if len(parts) > 1:
            tokens.extend(part.lower() for part in parts if part)
    return tokens
