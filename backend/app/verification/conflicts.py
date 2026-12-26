"""Finds sentences from different documents that discuss the same thing but disagree.

Reported as "possible conflicts" for human review. They are not automatically treated as truth.
"""
from __future__ import annotations

from app.generation.claim_extractor import split_sentences
from app.retrieval.evidence_selector import Evidence
from app.retrieval.text import content_set, has_negation, numbers

MAX_CONFLICTS = 5


def detect_conflicts(evidence: list[Evidence]) -> list[dict]:
    sentences = []
    for ev in evidence:
        for sentence in split_sentences(ev.chunk["text"]):
            sentences.append((ev, sentence, content_set(sentence)))
    found: list[dict] = []
    for i in range(len(sentences)):
        for j in range(i + 1, len(sentences)):
            ev_a, s_a, t_a = sentences[i]
            ev_b, s_b, t_b = sentences[j]
            if ev_a.chunk["document_id"] == ev_b.chunk["document_id"]:
                continue
            shared = t_a & t_b
            union = t_a | t_b
            if len(shared) < 3 or not union or len(shared) / len(union) < 0.35:
                continue
            kind = None
            n_a, n_b = numbers(s_a), numbers(s_b)
            similarity = len(shared) / len(union)
            if n_a and n_b and n_a != n_b and similarity >= 0.6:
                kind = "numeric"
            elif has_negation(s_a) != has_negation(s_b) and similarity >= 0.6:
                kind = "negation"
            if kind:
                found.append({
                    "kind": kind,
                    "statement": "Possible conflict between sources.",
                    "sources": [
                        {"evidence_id": ev_a.evidence_id, "chunk_id": ev_a.chunk["id"],
                         "filename": ev_a.chunk["filename"], "quote": s_a[:300]},
                        {"evidence_id": ev_b.evidence_id, "chunk_id": ev_b.chunk["id"],
                         "filename": ev_b.chunk["filename"], "quote": s_b[:300]},
                    ],
                })
                if len(found) >= MAX_CONFLICTS:
                    return found
    return found
