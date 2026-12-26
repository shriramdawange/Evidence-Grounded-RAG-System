"""Splits an answer into independently checkable factual statements."""
from __future__ import annotations

import re

_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")
_NON_FACTUAL_PREFIXES = ("hello", "hi ", "thanks", "thank you", "sure", "certainly", "of course",
                         "great", "i hope", "let me know", "i could not find", "i couldn't find",
                         "i was unable", "the supplied documents do not")


def split_sentences(text: str) -> list[str]:
    out: list[str] = []
    for line in text.split("\n"):
        for sentence in _SENT.split(line.strip()):
            sentence = sentence.strip()
            if sentence:
                out.append(sentence)
    return out


def is_factual(sentence: str) -> bool:
    s = sentence.strip()
    if len(s.split()) < 4 or s.endswith("?"):
        return False
    lowered = s.lower()
    return not lowered.startswith(_NON_FACTUAL_PREFIXES)


def extract_claims(answer_text: str) -> list[str]:
    return [s for s in split_sentences(answer_text) if is_factual(s)]
