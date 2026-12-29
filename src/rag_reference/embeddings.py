"""Deterministic offline embeddings.

The default embedder is a signed feature-hashing bag-of-words model: no API
key, no model download, fully reproducible in CI. It captures lexical
overlap (with sublinear term weighting), not true semantics — swap in a
real embedding provider behind the same interface for production use.
"""
from __future__ import annotations

import hashlib
import math
from collections import Counter
from typing import Protocol

from .text import content_tokens


class Embedder(Protocol):
    def embed(self, text: str) -> list[float]:
        ...


class HashingEmbedder:
    def __init__(self, dim: int = 512) -> None:
        if dim < 32:
            raise ValueError("dim must be >= 32")
        self.dim = dim

    def _bucket(self, token: str) -> tuple[int, float]:
        digest = hashlib.md5(token.encode("utf-8")).digest()
        index = int.from_bytes(digest[:4], "little") % self.dim
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        return index, sign

    def embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        for token, count in Counter(content_tokens(text)).items():
            index, sign = self._bucket(token)
            vector[index] += sign * (1.0 + math.log(count))
            # Character trigrams give partial credit for morphological
            # variants (refund/refunds/refunding) without a stemmer.
            padded = f"#{token}#"
            for i in range(len(padded) - 2):
                tri_index, tri_sign = self._bucket(padded[i : i + 3])
                vector[tri_index] += tri_sign * 0.35
        norm = math.sqrt(sum(v * v for v in vector))
        if norm == 0:
            return vector
        return [v / norm for v in vector]


def cosine(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        raise ValueError("vector dimensions differ")
    return sum(x * y for x, y in zip(a, b))
