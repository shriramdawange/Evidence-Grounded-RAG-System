"""Embedding providers. The default is a deterministic feature-hashing embedder (no model download).

Set EMBEDDING_PROVIDER=sentence-transformers and install `sentence-transformers` for a neural model.
"""
from __future__ import annotations

import array
import hashlib
import logging
import math
from typing import Protocol

from app.config import get_settings
from app.retrieval.text import all_tokens, tokens

log = logging.getLogger("embeddings")
DIM = 512


class Embedder(Protocol):
    name: str
    dim: int

    def embed(self, texts: list[str]) -> list[list[float]]: ...


def _hash(feature: str) -> int:
    return int.from_bytes(hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest(), "big")


class HashingEmbedder:
    name = "hashing-v1"

    def __init__(self, dim: int = DIM):
        self.dim = dim

    def _features(self, text: str) -> list[tuple[str, float]]:
        feats: list[tuple[str, float]] = [(f"u:{t}", 1.0) for t in tokens(text)]
        words = all_tokens(text)
        feats += [(f"b:{a}_{b}", 0.6) for a, b in zip(words, words[1:])]
        for word in tokens(text):
            padded = f"#{word}#"
            feats += [(f"c:{padded[i:i + 3]}", 0.3) for i in range(len(padded) - 2)]
        return feats

    def embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for feature, weight in self._features(text):
            h = _hash(feature)
            sign = 1.0 if (h >> 63) & 1 == 0 else -1.0
            vec[h % self.dim] += sign * weight
        norm = math.sqrt(sum(v * v for v in vec))
        return [v / norm for v in vec] if norm else vec

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_one(t) for t in texts]


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer  # optional dependency

        self._model = SentenceTransformer(model_name)
        self.name = f"st:{model_name}"
        self.dim = self._model.get_sentence_embedding_dimension()

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = self._model.encode(texts, normalize_embeddings=True)
        return [list(map(float, v)) for v in vectors]


_cached: Embedder | None = None


def get_embedder() -> Embedder:
    global _cached
    if _cached is None:
        provider = get_settings().embedding_provider
        if provider == "sentence-transformers":
            try:
                _cached = SentenceTransformerEmbedder("sentence-transformers/all-MiniLM-L6-v2")
            except ImportError:
                log.warning("sentence-transformers not installed; falling back to hashing embedder")
                _cached = HashingEmbedder()
        else:
            _cached = HashingEmbedder()
    return _cached


def reset_embedder() -> None:
    global _cached
    _cached = None


def pack_vector(vector: list[float]) -> bytes:
    return array.array("f", vector).tobytes()


def unpack_vector(blob: bytes) -> array.array:
    arr = array.array("f")
    arr.frombytes(blob)
    return arr
