"""Text embedders for memory retrieval and experience clustering.

:class:`HashingEmbedder` is the default: a deterministic feature-hashing embedder (word unigrams, word bigrams and
character trigrams, signed buckets, L2-normalised). It needs no model download and no network, so retrieval and
clustering are reproducible bit for bit. Its limitation is lexical: it finds items that share words and word
fragments, not paraphrases (ADR-022). A learned embedder can replace it through the :class:`Embedder` protocol;
its ``embedder_id`` differs, so its vectors live in different collections and never mix with these.
"""

from __future__ import annotations

import hashlib
import itertools
import math
import re
from collections.abc import Sequence
from typing import Protocol, runtime_checkable

TOKEN = re.compile(r"[a-z0-9]+")


@runtime_checkable
class Embedder(Protocol):
    @property
    def embedder_id(self) -> str: ...

    @property
    def dim(self) -> int: ...

    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine similarity; 0.0 when either vector is zero."""
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return 0.0 if na == 0.0 or nb == 0.0 else dot / (na * nb)


class HashingEmbedder:
    VERSION = 1
    WORD, BIGRAM, TRIGRAM = 1.0, 0.7, 0.3

    def __init__(self, dim: int = 384) -> None:
        if dim < 16:
            raise ValueError("dim must be at least 16")
        self._dim = dim

    @property
    def embedder_id(self) -> str:
        return f"hashing-v{self.VERSION}-{self._dim}"

    @property
    def dim(self) -> int:
        return self._dim

    def features(self, text: str) -> list[tuple[str, float]]:
        words = TOKEN.findall(text.lower())
        out = [(f"w:{w}", self.WORD) for w in words]
        out += [(f"b:{a} {b}", self.BIGRAM) for a, b in itertools.pairwise(words)]
        for w in words:
            padded = f"<{w}>"
            out += [(f"c:{padded[i : i + 3]}", self.TRIGRAM) for i in range(len(padded) - 2)]
        return out

    def embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self._dim
        for feature, weight in self.features(text):
            digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
            value = int.from_bytes(digest, "big")
            vec[value % self._dim] += weight if (value >> 63) & 1 else -weight
        norm = math.sqrt(sum(x * x for x in vec))
        return vec if norm == 0.0 else [x / norm for x in vec]

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [self.embed_one(t) for t in texts]
