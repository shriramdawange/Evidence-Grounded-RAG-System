"""BM25 keyword ranking computed over the caller's visible chunks (exact words, codes, names)."""
from __future__ import annotations

import math
from collections import Counter
from typing import Any

from app.retrieval.text import tokens

K1 = 1.5
B = 0.75


def bm25_rank(question: str, chunks: list[dict[str, Any]], top_n: int) -> list[tuple[str, float]]:
    query_terms = set(tokens(question))
    if not query_terms or not chunks:
        return []
    docs = {c["id"]: Counter(tokens(c["text"])) for c in chunks}
    lengths = {cid: sum(tf.values()) for cid, tf in docs.items()}
    avg_len = sum(lengths.values()) / max(1, len(lengths))
    n = len(docs)
    df = Counter()
    for tf in docs.values():
        for term in query_terms:
            if term in tf:
                df[term] += 1
    scored = []
    for cid, tf in docs.items():
        score = 0.0
        for term in query_terms:
            f = tf.get(term, 0)
            if not f:
                continue
            idf = math.log(1 + (n - df[term] + 0.5) / (df[term] + 0.5))
            score += idf * (f * (K1 + 1)) / (f + K1 * (1 - B + B * lengths[cid] / max(avg_len, 1e-9)))
        if score > 0:
            scored.append((cid, score))
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:top_n]
