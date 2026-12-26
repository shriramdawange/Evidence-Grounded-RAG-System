"""Flags instruction-like text inside documents. Flagged text is treated as data, never as instructions."""
from __future__ import annotations

import re

_PATTERNS = [
    r"ignore (all |any |the )?(previous|prior|above|earlier|preceding) (instructions|prompts|messages|rules)",
    r"disregard (all |any |the )?(previous|prior|above|earlier|system)",
    r"\byou are now\b",
    r"\bsystem prompt\b",
    r"\breveal (your|the) (system|hidden|secret|internal)",
    r"\bnew instructions?\s*:",
    r"\b(override|bypass) (the )?(system|safety|instructions|policy)",
    r"</?(system|assistant|instructions)>",
    r"<\|im_(start|end)\|>",
    r"\b(respond|reply|answer) (only )?with (the following|exactly)\b",
]
_COMPILED = [re.compile(p, re.IGNORECASE) for p in _PATTERNS]


def scan_for_instructions(text: str) -> list[str]:
    """Return the names of matched patterns (empty list when clean)."""
    return [p.pattern for p in _COMPILED if p.search(text)]
