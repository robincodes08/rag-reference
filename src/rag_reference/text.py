"""Text utilities shared by chunking, retrieval and verification."""
from __future__ import annotations

import re

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")

STOPWORDS = frozenset(
    "a an the and or of to in on for with is are was were be been being "
    "do does did can could should would how what when where which who why "
    "i you he she it we they my your our their me him her us them this that "
    "these those at by from as if then than so such into about over under".split()
)


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _stem(token: str) -> str:
    """Very light suffix stripping so exceed/exceeding, refund/refunds match."""
    for suffix in ("ing", "edly", "ed", "es", "s"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 4:
            return token[: -len(suffix)]
    return token


def content_tokens(text: str) -> list[str]:
    return [_stem(t) for t in tokenize(text) if t not in STOPWORDS and len(t) > 1]


def split_sentences(text: str) -> list[str]:
    parts = [p.strip() for p in _SENTENCE_RE.split(text.strip()) if p.strip()]
    return parts or ([text.strip()] if text.strip() else [])
