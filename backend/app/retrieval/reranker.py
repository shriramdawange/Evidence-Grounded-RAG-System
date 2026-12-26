"""Relevance scoring for the fused candidates. Returns scores in roughly [0, 1.5]."""
from __future__ import annotations

import logging
import math
from collections import Counter
from typing import Protocol

from app.config import get_settings
from app.retrieval.text import all_tokens, tokens

log = logging.getLogger("reranker")


class Reranker(Protocol):
    name: str

    def score(self, query: str, passages: list[str]) -> list[float]: ...


class LexicalReranker:
    """IDF-weighted query-term coverage plus a bigram-match bonus. Deterministic and dependency-free."""

    name = "lexical-v1"

    def score(self, query: str, passages: list[str]) -> list[float]:
        q_terms = set(tokens(query))
        if not q_terms:
            return [0.0] * len(passages)
        passage_terms = [set(tokens(p)) for p in passages]
        n = len(passages)
        df = Counter(t for terms in passage_terms for t in terms if t in q_terms)
        idf = {t: math.log(1 + n / (1 + df[t])) + 0.1 for t in q_terms}
        total_idf = sum(idf.values())
        q_words = all_tokens(query)
        q_bigrams = {(a, b) for a, b in zip(q_words, q_words[1:]) if a not in {"the", "of"} and b not in {"the", "of"}}
        scores = []
        for passage, terms in zip(passages, passage_terms):
            coverage = sum(idf[t] for t in q_terms if t in terms) / total_idf
            p_words = all_tokens(passage)
            p_bigrams = set(zip(p_words, p_words[1:]))
            bigram = len(q_bigrams & p_bigrams) / len(q_bigrams) if q_bigrams else 0.0
            scores.append(coverage + 0.5 * bigram)
        return scores


class CrossEncoderReranker:
    def __init__(self, model_name: str):
        from sentence_transformers import CrossEncoder  # optional dependency

        self._model = CrossEncoder(model_name)
        self.name = f"ce:{model_name}"

    def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        return [float(s) for s in self._model.predict([(query, p) for p in passages])]


_cached: Reranker | None = None


def get_reranker() -> Reranker:
    global _cached
    if _cached is None:
        if get_settings().reranker_provider == "cross-encoder":
            try:
                _cached = CrossEncoderReranker("cross-encoder/ms-marco-MiniLM-L-6-v2")
            except ImportError:
                log.warning("sentence-transformers not installed; using lexical reranker")
                _cached = LexicalReranker()
        else:
            _cached = LexicalReranker()
    return _cached


def reset_reranker() -> None:
    global _cached
    _cached = None
