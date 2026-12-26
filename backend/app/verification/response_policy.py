"""Turns verified claims into the final answer, overall status and a system confidence estimate."""
from __future__ import annotations

from app.verification.claim_verifier import CONTRADICTED, NOT_ENOUGH, PARTIAL, SUPPORTED

ABSTAIN_TEXT = "I could not find enough evidence in the supplied documents to answer this question."
CONFLICT_TEXT = "The supplied documents disagree on this question. The conflicting passages are shown below."


def apply_policy(claims: list[dict], best_score: float, abstain_reason: str | None = None) -> dict:
    counts = {s: sum(1 for c in claims if c["status"] == s)
              for s in (SUPPORTED, PARTIAL, CONTRADICTED, NOT_ENOUGH)}
    total = len(claims)
    usable = counts[SUPPORTED] + counts[PARTIAL]

    if total == 0 or usable == 0:
        if counts[CONTRADICTED] and total:
            overall, text, abstained = CONTRADICTED, CONFLICT_TEXT, False
        else:
            overall, text, abstained = NOT_ENOUGH, ABSTAIN_TEXT, True
    else:
        abstained = False
        lines = []
        for c in claims:
            if c["status"] == SUPPORTED:
                lines.append(c["text"])
            elif c["status"] == PARTIAL:
                lines.append(f"[Partly supported] {c['text']}")
        text = " ".join(lines)
        if counts[SUPPORTED] == total:
            overall = SUPPORTED
        else:
            overall = PARTIAL

    base = (counts[SUPPORTED] + 0.5 * counts[PARTIAL]) / total if total else 0.0
    quality = min(1.0, max(0.0, best_score) / 0.6)
    confidence = 0.0 if abstained else round(base * quality, 2)

    return {
        "answer_text": text,
        "overall_status": overall,
        "abstained": abstained,
        "abstain_reason": abstain_reason if abstained else None,
        "confidence": confidence,
        "confidence_label": "system estimate (heuristic, not a probability)",
        "counts": counts,
    }
