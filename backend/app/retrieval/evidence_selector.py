"""Hybrid retrieval orchestration: access-filtered candidates -> vector + BM25 -> RRF -> rerank -> evidence set."""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from app.config import get_settings
from app.db import repositories as repo
from app.retrieval.embeddings import get_embedder
from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.keyword_search import bm25_rank
from app.retrieval.reranker import get_reranker
from app.retrieval.text import content_set
from app.retrieval.vector_search import embed_query, vector_rank

INJECTION_PENALTY = 0.3


@dataclass
class Evidence:
    evidence_id: str            # E1, E2, ... as shown to the generator
    chunk: dict[str, Any]       # row from document_chunks joined with documents.filename
    score: float                # final relevance score used for ordering
    vector_score: float | None = None
    bm25_score: float | None = None
    flagged: bool = False


@dataclass
class RetrievalResult:
    question: str
    evidence: list[Evidence] = field(default_factory=list)
    ranked_chunk_ids: list[str] = field(default_factory=list)   # full ranking, for evaluation
    candidate_count: int = 0
    abstain_reason: str | None = None
    trace: dict[str, Any] = field(default_factory=dict)


def retrieve(owner_id: str, question: str, document_ids: list[str] | None) -> RetrievalResult:
    settings = get_settings()
    result = RetrievalResult(question=question)
    chunks = repo.get_chunks_for_documents(owner_id, document_ids)
    result.candidate_count = len(chunks)
    if not chunks:
        result.abstain_reason = "no_ready_documents"
        return result

    by_id = {c["id"]: c for c in chunks}
    embedder = get_embedder()
    top_n = settings.retrieval_top_n
    vec_ranked = vector_rank(embed_query(embedder, question), chunks, top_n, embedder.name)
    bm25_ranked = bm25_rank(question, chunks, top_n)
    fused = reciprocal_rank_fusion([[cid for cid, _ in vec_ranked], [cid for cid, _ in bm25_ranked]])
    candidates = [cid for cid, _ in fused[:top_n]]
    vec_scores = dict(vec_ranked)
    bm25_scores = dict(bm25_ranked)

    reranker = get_reranker()
    rerank_scores = reranker.score(question, [by_id[c]["text"] for c in candidates])
    scored = []
    for cid, base in zip(candidates, rerank_scores):
        chunk = by_id[cid]
        flagged = bool(chunk.get("flags") and chunk["flags"] != "[]")
        final = base - (INJECTION_PENALTY if flagged else 0.0)
        scored.append((final, cid, flagged))
    scored.sort(key=lambda x: x[0], reverse=True)
    result.ranked_chunk_ids = [cid for _, cid, _ in scored]

    selected: list[Evidence] = []
    selected_sets: list[set[str]] = []
    covered_terms: set[str] = set()
    q_terms = content_set(question)
    tokens_used = 0
    any_strong = False
    for final, cid, flagged in scored:
        if len(selected) >= settings.evidence_top_k or final < 0.5 * settings.min_evidence_score:
            break
        chunk = by_id[cid]
        words = content_set(chunk["text"])
        strong = final >= settings.min_evidence_score
        new_terms = (words & q_terms) - covered_terms
        # A weaker passage is admitted only if it adds question terms the selected passages lack.
        # This is what lets an answer combine two documents.
        if not strong and (not any_strong or not new_terms):
            continue
        if any(_jaccard(words, prev) > 0.9 for prev in selected_sets):
            continue  # near-duplicate passage adds no new evidence
        if selected and tokens_used + chunk["token_count"] > settings.max_context_tokens:
            break
        selected.append(Evidence(f"E{len(selected) + 1}", chunk, round(final, 4),
                                 vec_scores.get(cid), bm25_scores.get(cid), flagged))
        selected_sets.append(words)
        covered_terms |= words & q_terms
        tokens_used += chunk["token_count"]
        any_strong = any_strong or strong

    if not any_strong:
        selected = []

    coverage = query_coverage(question, [e.chunk["text"] for e in selected], [c["text"] for c in chunks])
    if selected and coverage < settings.min_query_coverage:
        # Passages can score well on one common word alone; require the evidence to address the question's terms.
        selected = []
        result.abstain_reason = "insufficient_query_coverage"

    result.evidence = selected
    if not selected and result.abstain_reason is None:
        result.abstain_reason = "below_relevance_threshold"
    result.trace = {
        "embedder": embedder.name,
        "reranker": reranker.name,
        "candidates": len(chunks),
        "vector_top": [[cid, round(s, 4)] for cid, s in vec_ranked[:top_n]],
        "bm25_top": [[cid, round(s, 4)] for cid, s in bm25_ranked[:top_n]],
        "fused_top": [[cid, round(s, 5)] for cid, s in fused[:top_n]],
        "reranked": [[cid, round(s, 4)] for s, cid, _ in scored],
        "selected": [{"evidence_id": e.evidence_id, "chunk_id": e.chunk["id"], "score": e.score,
                      "flagged": e.flagged} for e in selected],
        "min_evidence_score": settings.min_evidence_score,
        "query_coverage": round(coverage, 3),
    }
    return result


def query_coverage(question: str, passages: list[str], corpus: list[str]) -> float:
    """IDF-weighted share of the question's terms that the selected passages contain.

    Terms that the visible corpus never mentions get the highest weight, so a question about
    something the documents do not cover ("parental leave") is not rescued by common words ("leave").
    """
    q_terms = content_set(question)
    if not q_terms:
        return 1.0
    n = len(corpus) + 1
    df = Counter(t for text in corpus for t in (content_set(text) & q_terms))
    weight = {t: math.log(1 + n / (1 + df[t])) for t in q_terms}
    covered = set().union(*(content_set(p) for p in passages)) if passages else set()
    total = sum(weight.values())
    return sum(weight[t] for t in q_terms & covered) / total if total else 0.0


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)
