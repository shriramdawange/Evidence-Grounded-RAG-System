"""Compares one claim with one passage at sentence level (lexical, deterministic)."""
from __future__ import annotations

from dataclasses import dataclass

from app.generation.claim_extractor import split_sentences
from app.retrieval.text import content_set, has_negation, numbers


@dataclass
class Match:
    coverage: float            # share of the claim's content terms found in the best sentence
    best_sentence: str
    missing_numbers: set[str]  # numbers the claim states that the sentence does not contain
    extra_numbers: set[str]    # numbers the sentence states that the claim does not contain
    negation_mismatch: bool
    similarity: float          # Jaccard overlap of claim and best sentence: are they about the same thing?


def match_claim(claim: str, passage: str) -> Match:
    claim_terms = content_set(claim)
    sentences = split_sentences(passage) or [passage]
    best_cov, best_overlap, best = 0.0, 0, sentences[0]
    for sentence in sentences:
        s_terms = content_set(sentence)
        overlap = len(claim_terms & s_terms)
        cov = overlap / len(claim_terms) if claim_terms else 0.0
        if (cov, overlap) > (best_cov, best_overlap):
            best_cov, best_overlap, best = cov, overlap, sentence
    claim_nums, sent_nums = numbers(claim), numbers(best)
    best_terms = content_set(best)
    union = claim_terms | best_terms
    similarity = len(claim_terms & best_terms) / len(union) if union else 0.0
    return Match(
        similarity=round(similarity, 4),
        coverage=round(best_cov, 4),
        best_sentence=best,
        missing_numbers=claim_nums - sent_nums,
        extra_numbers=sent_nums - claim_nums,
        negation_mismatch=has_negation(claim) != has_negation(best),
    )
