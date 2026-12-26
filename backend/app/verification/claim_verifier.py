"""Claim verification.

Each claim is compared with every retrieved passage, not only the cited ones. This lets the
verifier (a) detect a wrong citation and point to the passage that really supports the claim,
and (b) surface conflicting passages from other documents.

Status policy (heuristic, deterministic):
  SUPPORTED              coverage >= 0.80, every number in the claim is present, no negation mismatch
  CONTRADICTED           coverage >= 0.60, similarity >= 0.60, and a different number or a negation flip
  PARTIALLY_SUPPORTED    coverage >= 0.50 (not enough to support, not in conflict)
  NOT_ENOUGH_EVIDENCE    otherwise
Overall: supporting + contradicting passages -> PARTIALLY_SUPPORTED ("sources disagree").
"""
from __future__ import annotations

from dataclasses import dataclass, field

from app.retrieval.evidence_selector import Evidence
from app.verification.evidence_matcher import Match, match_claim

SUPPORT_MIN = 0.80
CONTRADICT_MIN = 0.60
PARTIAL_MIN = 0.50

SUPPORTED = "SUPPORTED"
PARTIAL = "PARTIALLY_SUPPORTED"
CONTRADICTED = "CONTRADICTED"
NOT_ENOUGH = "NOT_ENOUGH_EVIDENCE"


@dataclass
class Verdict:
    status: str
    reason: str
    citation_corrected: bool = False
    evidence: list[dict] = field(default_factory=list)  # {evidence_id, relationship, score, match}


SIMILAR_MIN = 0.6  # a conflict must be about the same subject, not merely share generic words


def classify(match: Match) -> str:
    if (match.coverage >= SUPPORT_MIN and not match.missing_numbers and not match.negation_mismatch):
        return SUPPORTED
    if (match.coverage >= CONTRADICT_MIN and match.similarity >= SIMILAR_MIN and (
            (match.missing_numbers and match.extra_numbers) or match.negation_mismatch)):
        return CONTRADICTED
    if match.coverage >= PARTIAL_MIN:
        return PARTIAL
    return NOT_ENOUGH


def verify_claim(claim: str, cited_ids: list[str], retrieved: list[Evidence]) -> Verdict:
    cited = set(cited_ids)
    results = []
    for ev in retrieved:
        m = match_claim(claim, ev.chunk["text"])
        if m.coverage <= 0:
            continue
        results.append((ev, m, classify(m)))

    def pick(status: str) -> list[tuple[Evidence, Match, str]]:
        hits = [r for r in results if r[2] == status]
        hits.sort(key=lambda r: (r[0].evidence_id in cited, r[1].coverage), reverse=True)
        return hits

    supporting, partial, contradicting = pick(SUPPORTED), pick(PARTIAL), pick(CONTRADICTED)
    cited_supports = any(ev.evidence_id in cited for ev, _, _ in supporting)

    if supporting and contradicting:
        status = PARTIAL
        reason = "Retrieved sources disagree on this point."
    elif contradicting:
        status = CONTRADICTED
        reason = "A retrieved passage conflicts with this claim."
    elif supporting:
        status = SUPPORTED
        reason = "Directly supported by retrieved evidence."
    elif partial:
        status = PARTIAL
        reason = "Only part of the claim is supported by the retrieved evidence."
    else:
        status = NOT_ENOUGH
        reason = "No retrieved passage adequately addresses this claim."

    corrected = bool(cited) and bool(supporting) and not cited_supports
    if corrected:
        ids = ", ".join(ev.evidence_id for ev, _, _ in supporting[:2])
        reason += f" The attached citation did not support it; it is supported by {ids} instead."
    if not cited and supporting:
        reason += " No citation was attached; it was matched to retrieved evidence."

    evidence: list[dict] = []
    for ev, m, _ in supporting[:3]:
        evidence.append({"evidence_id": ev.evidence_id, "relationship": "SUPPORTS", "match": m})
    for ev, m, _ in contradicting[:3]:
        evidence.append({"evidence_id": ev.evidence_id, "relationship": "CONTRADICTS", "match": m})
    if not supporting and not contradicting:
        for ev, m, _ in partial[:2]:
            evidence.append({"evidence_id": ev.evidence_id, "relationship": "PARTIAL", "match": m})

    if contradicting:
        ids = ", ".join(ev.evidence_id for ev, _, _ in contradicting[:2])
        reason += f" Conflicting passage(s): {ids}."
    return Verdict(status, reason, corrected, evidence)
