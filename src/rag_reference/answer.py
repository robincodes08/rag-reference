"""Grounded answer composition, citation verification and abstention.

The composer is extractive by default: every claim sentence is lifted from
a retrieved chunk and carries that chunk's citation. An LLM composer can
replace it, but its output must pass the same verifier — a claim whose
cited chunk does not support it is dropped, and if nothing survives (or
retrieval evidence is weak) the system abstains instead of guessing.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .chunking import Chunk
from .index import HybridIndex, ScoredChunk
from .text import content_tokens, split_sentences

_CITATION_RE = re.compile(r"\[([A-Za-z0-9_\-]+#\d+)\]")


@dataclass(frozen=True)
class Claim:
    text: str
    chunk_id: str
    support: float  # fraction of claim content terms found in cited chunk


@dataclass
class Answer:
    question: str
    claims: list[Claim] = field(default_factory=list)
    abstained: bool = False
    reason: str = ""
    retrieved: list[ScoredChunk] = field(default_factory=list)

    @property
    def text(self) -> str:
        if self.abstained:
            return f"I don't have enough evidence in the docs to answer that. ({self.reason})"
        return " ".join(f"{c.text} [{c.chunk_id}]" for c in self.claims)


def support_score(claim_text: str, chunk: Chunk) -> float:
    claim_terms = set(content_tokens(claim_text))
    if not claim_terms:
        return 0.0
    chunk_terms = set(content_tokens(f"{chunk.title} {chunk.text}"))
    return len(claim_terms & chunk_terms) / len(claim_terms)


def verify_claims(claims: list[Claim], chunks: list[Chunk], min_support: float = 0.6) -> list[Claim]:
    """Keep only claims whose citation exists and supports the claim text."""
    by_id = {c.chunk_id: c for c in chunks}
    verified: list[Claim] = []
    for claim in claims:
        chunk = by_id.get(claim.chunk_id)
        if chunk is None:
            continue
        score = support_score(claim.text, chunk)
        if score >= min_support:
            verified.append(Claim(text=claim.text, chunk_id=claim.chunk_id, support=score))
    return verified


_CITED_CLAIM_RE = re.compile(r"([^.!?]+[.!?])\s*\[([A-Za-z0-9_\-]+#\d+)\]")


def parse_cited_answer(text: str) -> list[Claim]:
    """Parse 'Claim sentence. [doc#0]' style LLM output into claims."""
    return [
        Claim(text=match.group(1).strip(), chunk_id=match.group(2), support=0.0)
        for match in _CITED_CLAIM_RE.finditer(text)
        if match.group(1).strip()
    ]


class GroundedQA:
    def __init__(
        self,
        index: HybridIndex,
        min_coverage: float = 0.34,
        min_support: float = 0.6,
        max_claims: int = 3,
    ) -> None:
        self.index = index
        self.min_coverage = min_coverage
        self.min_support = min_support
        self.max_claims = max_claims

    def answer(self, question: str, k: int = 5) -> Answer:
        retrieved = self.index.search(question, k=k)
        if not retrieved:
            return Answer(question, abstained=True, reason="no chunks retrieved", retrieved=[])
        best = retrieved[0]
        if best.coverage < self.min_coverage:
            return Answer(
                question,
                abstained=True,
                reason=f"best chunk covers {best.coverage:.0%} of query terms "
                f"(< {self.min_coverage:.0%} threshold)",
                retrieved=retrieved,
            )
        claims = self._compose(question, retrieved)
        verified = verify_claims(
            claims, [s.chunk for s in retrieved], min_support=self.min_support
        )
        if not verified:
            return Answer(
                question,
                abstained=True,
                reason="no composed claim passed citation verification",
                retrieved=retrieved,
            )
        return Answer(question, claims=verified[: self.max_claims], retrieved=retrieved)

    def _compose(self, question: str, retrieved: list[ScoredChunk]) -> list[Claim]:
        """Extractive composer: best-supported sentences from top chunks."""
        query_terms = set(content_tokens(question))
        candidates: list[tuple[float, Claim]] = []
        seen: set[str] = set()
        for rank, scored in enumerate(retrieved):
            for sentence in split_sentences(scored.chunk.text):
                if sentence in seen:
                    continue
                seen.add(sentence)
                terms = set(content_tokens(sentence))
                overlap = len(query_terms & terms) / len(query_terms) if query_terms else 0.0
                if overlap >= 0.3:
                    candidates.append(
                        (
                            2 * overlap + scored.coverage + 0.1 / (rank + 1),
                            Claim(sentence, scored.chunk.chunk_id, 0.0),
                        )
                    )
        candidates.sort(key=lambda pair: pair[0], reverse=True)
        # Prefer claims from distinct chunks so citations show breadth.
        picked: list[Claim] = []
        used_chunks: set[str] = set()
        for _, claim in candidates:
            if claim.chunk_id in used_chunks and len(candidates) > self.max_claims:
                continue
            picked.append(claim)
            used_chunks.add(claim.chunk_id)
            if len(picked) >= self.max_claims:
                break
        return picked
