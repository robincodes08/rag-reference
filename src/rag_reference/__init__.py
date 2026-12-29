"""rag-reference: production RAG patterns with receipts.

Hybrid retrieval (BM25 + embeddings), reranking, citation verification and
abstention — runnable offline with no API key.
"""
from .answer import Answer, Claim, GroundedQA, parse_cited_answer, verify_claims
from .chunking import Chunk, Document, chunk_document
from .embeddings import HashingEmbedder
from .index import HybridIndex, ScoredChunk

__all__ = [
    "Answer",
    "Chunk",
    "Claim",
    "Document",
    "GroundedQA",
    "HashingEmbedder",
    "HybridIndex",
    "ScoredChunk",
    "chunk_document",
    "parse_cited_answer",
    "verify_claims",
]

__version__ = "0.1.0"
