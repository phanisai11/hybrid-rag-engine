"""Deterministic hash-based text embedder (stdlib only).

Produces fixed-dimension sparse-ish dense vectors via signed feature
hashing over unigrams + bigrams. It is NOT a semantic model — it captures
token overlap, which is exactly what a vector arm needs to demonstrate:
index → cosine similarity → ranking. Swap `HashEmbedder` for a real model
(e.g. sentence-transformers, Titan, Cohere) without changing the pipeline —
`embed()` returns the same shape.
"""
from __future__ import annotations

import hashlib
import math
import re
from typing import Iterable

_TOKEN = re.compile(r"[a-z0-9]+")


class HashEmbedder:
    def __init__(self, dim: int = 256):
        self.dim = dim

    def _features(self, text: str) -> list[str]:
        toks = _TOKEN.findall(text.lower())
        feats = list(toks)
        feats += [f"{a}_{b}" for a, b in zip(toks, toks[1:])]
        return feats

    def embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for f in self._features(text):
            h = hashlib.blake2b(f.encode(), digest_size=8).digest()
            idx = int.from_bytes(h[:4], "little") % self.dim
            sign = 1.0 if h[4] & 1 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        return [x / norm for x in vec]


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def embed_many(embedder: HashEmbedder, texts: Iterable[str]) -> list[list[float]]:
    return [embedder.embed(t) for t in texts]
