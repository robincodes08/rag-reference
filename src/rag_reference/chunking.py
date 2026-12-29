"""Document model and sentence-aware chunking with overlap."""
from __future__ import annotations

from dataclasses import dataclass, field

from .text import split_sentences, tokenize


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    text: str
    metadata: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    text: str
    position: int

    @property
    def citation(self) -> str:
        return f"[{self.chunk_id}]"


def chunk_document(doc: Document, max_tokens: int = 60, overlap_sentences: int = 1) -> list[Chunk]:
    """Split a document into sentence-packed chunks.

    Sentences are never cut in half (a single over-long sentence becomes its
    own chunk). The last `overlap_sentences` sentences of a chunk repeat at
    the start of the next so facts spanning a boundary stay retrievable.
    """
    if max_tokens < 10:
        raise ValueError("max_tokens must be >= 10")
    sentences = split_sentences(doc.text)
    chunks: list[Chunk] = []
    current: list[str] = []
    current_tokens = 0

    def flush() -> None:
        nonlocal current, current_tokens
        if not current:
            return
        chunks.append(
            Chunk(
                chunk_id=f"{doc.doc_id}#{len(chunks)}",
                doc_id=doc.doc_id,
                title=doc.title,
                text=" ".join(current),
                position=len(chunks),
            )
        )
        keep = current[-overlap_sentences:] if overlap_sentences else []
        current = list(keep)
        current_tokens = sum(len(tokenize(s)) for s in current)

    for sentence in sentences:
        n = len(tokenize(sentence))
        if current and current_tokens + n > max_tokens:
            flush()
            # Overlap alone may already exceed the budget for a huge next
            # sentence; drop overlap rather than emit an empty chunk.
            if current and current_tokens + n > max_tokens:
                current, current_tokens = [], 0
        current.append(sentence)
        current_tokens += n
    if current and (not chunks or " ".join(current) != chunks[-1].text):
        chunks.append(
            Chunk(
                chunk_id=f"{doc.doc_id}#{len(chunks)}",
                doc_id=doc.doc_id,
                title=doc.title,
                text=" ".join(current),
                position=len(chunks),
            )
        )
    return chunks
