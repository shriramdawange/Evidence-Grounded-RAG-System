from __future__ import annotations

from typing import Any

from app.retrieval.embeddings import Embedder, unpack_vector


def vector_rank(query_vector: list[float], chunks: list[dict[str, Any]], top_n: int,
                embedder_name: str) -> list[tuple[str, float]]:
    """Cosine similarity over stored (L2-normalised) vectors. Only chunks embedded by the same model are compared."""
    scored: list[tuple[str, float]] = []
    for chunk in chunks:
        blob = chunk.get("embedding")
        if not blob or chunk.get("embedding_model") != embedder_name:
            continue
        vec = unpack_vector(blob)
        if len(vec) != len(query_vector):
            continue
        score = sum(a * b for a, b in zip(query_vector, vec))
        scored.append((chunk["id"], float(score)))
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:top_n]


def embed_query(embedder: Embedder, question: str) -> list[float]:
    return embedder.embed([question])[0]
