"""Okapi BM25 over chunks (stdlib implementation)."""
from __future__ import annotations

import math
from collections import Counter

from .text import content_tokens


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._docs: list[list[str]] = []
        self._df: Counter = Counter()
        self._avg_len = 0.0

    def add(self, text: str) -> int:
        tokens = content_tokens(text)
        self._docs.append(tokens)
        self._df.update(set(tokens))
        total = sum(len(d) for d in self._docs)
        self._avg_len = total / len(self._docs) if self._docs else 0.0
        return len(self._docs) - 1

    def _idf(self, term: str) -> float:
        n = len(self._docs)
        df = self._df.get(term, 0)
        return math.log(1 + (n - df + 0.5) / (df + 0.5))

    def scores(self, query: str) -> list[float]:
        terms = content_tokens(query)
        out: list[float] = []
        for tokens in self._docs:
            if not tokens:
                out.append(0.0)
                continue
            tf = Counter(tokens)
            length_norm = 1 - self.b + self.b * (len(tokens) / self._avg_len)
            score = 0.0
            for term in terms:
                freq = tf.get(term, 0)
                if freq:
                    score += self._idf(term) * (freq * (self.k1 + 1)) / (
                        freq + self.k1 * length_norm
                    )
            out.append(score)
        return out
