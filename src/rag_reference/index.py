"""Hybrid retrieval: BM25 + embeddings fused with RRF, then reranked."""
from __future__ import annotations

from dataclasses import dataclass

from .bm25 import BM25Index
from .chunking import Chunk, Document, chunk_document
from .embeddings import Embedder, HashingEmbedder, cosine
from .text import content_tokens


@dataclass(frozen=True)
class ScoredChunk:
    chunk: Chunk
    score: float
    bm25_rank: int | None
    vector_rank: int | None
    coverage: float  # fraction of query content terms present in the chunk


def _ranks(scores: list[float]) -> dict[int, int]:
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    return {idx: rank + 1 for rank, idx in enumerate(order) if scores[idx] > 0}


class HybridIndex:
    """In-memory hybrid index. Swap the store, keep the interface."""

    def __init__(self, embedder: Embedder | None = None, rrf_k: int = 60) -> None:
        self.embedder = embedder or HashingEmbedder()
        self.rrf_k = rrf_k
        self.chunks: list[Chunk] = []
        self._bm25 = BM25Index()
        self._vectors: list[list[float]] = []

    def add_document(self, doc: Document, **chunk_kwargs) -> list[Chunk]:
        chunks = chunk_document(doc, **chunk_kwargs)
        for chunk in chunks:
            self.add_chunk(chunk)
        return chunks

    def add_chunk(self, chunk: Chunk) -> None:
        self.chunks.append(chunk)
        self._bm25.add(f"{chunk.title}. {chunk.text}")
        self._vectors.append(self.embedder.embed(f"{chunk.title}. {chunk.text}"))

    def __len__(self) -> int:
        return len(self.chunks)

    def search(self, query: str, k: int = 5, candidates: int = 20) -> list[ScoredChunk]:
        if not self.chunks or k <= 0:
            return []
        bm25_scores = self._bm25.scores(query)
        query_vector = self.embedder.embed(query)
        vector_scores = [cosine(query_vector, v) for v in self._vectors]
        bm25_ranks = _ranks(bm25_scores)
        vector_ranks = _ranks(vector_scores)

        fused: dict[int, float] = {}
        for ranks in (bm25_ranks, vector_ranks):
            for idx, rank in ranks.items():
                fused[idx] = fused.get(idx, 0.0) + 1.0 / (self.rrf_k + rank)

        query_terms = set(content_tokens(query))
        scored: list[ScoredChunk] = []
        for idx, base in fused.items():
            chunk = self.chunks[idx]
            chunk_terms = set(content_tokens(f"{chunk.title} {chunk.text}"))
            coverage = (
                len(query_terms & chunk_terms) / len(query_terms) if query_terms else 0.0
            )
            scored.append(
                ScoredChunk(
                    chunk=chunk,
                    score=self._rerank(query, chunk, base, coverage),
                    bm25_rank=bm25_ranks.get(idx),
                    vector_rank=vector_ranks.get(idx),
                    coverage=coverage,
                )
            )
        scored.sort(key=lambda s: s.score, reverse=True)
        return scored[: min(k, candidates)]

    def _rerank(self, query: str, chunk: Chunk, base: float, coverage: float) -> float:
        """Lightweight cross-features on top of RRF fusion.

        A production system would call a cross-encoder here; these features
        (term coverage, exact phrase, title match) capture most of the win
        on support-style corpora and stay deterministic offline.
        """
        score = base * (1.0 + 0.6 * coverage)
        if query.strip().lower() in chunk.text.lower():
            score *= 1.25
        title_terms = set(content_tokens(chunk.title))
        query_terms = set(content_tokens(query))
        if query_terms & title_terms:
            score *= 1.0 + 0.1 * len(query_terms & title_terms)
        return score
