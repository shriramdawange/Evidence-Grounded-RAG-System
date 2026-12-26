"""Structure-aware chunking.

Chunks never cross a page boundary (so citations stay accurate), keep table rows whole and
carry overlap between neighbouring chunks. Token counts are word-level approximations.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

_TOKEN = re.compile(r"\w+", re.UNICODE)
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")
_HEADING_LINE = re.compile(r"^(#{1,6}\s+.+|(\d+(\.\d+)*\.?\s+)?[A-Z][^.!?|]{0,79})$")


def count_tokens(text: str) -> int:
    return len(_TOKEN.findall(text))


@dataclass
class Chunk:
    text: str
    page_number: int | None
    section_title: str | None
    token_count: int


def looks_like_heading(line: str) -> bool:
    line = line.strip()
    if not line or "|" in line or line.endswith((".", ",", ";", ":", "?", "!")):
        return False
    if line.startswith("#"):
        return True
    return bool(_HEADING_LINE.match(line)) and len(line.split()) <= 12


def _split_long(text: str, target: int) -> list[str]:
    """Split an oversized line into sentence groups no larger than target tokens."""
    pieces: list[str] = []
    for sentence in _SENTENCE_SPLIT.split(text):
        if count_tokens(sentence) <= target:
            pieces.append(sentence)
            continue
        words = sentence.split()
        for start in range(0, len(words), target):  # hard split for pathological sentences
            pieces.append(" ".join(words[start:start + target]))
    return pieces


def _units(block_text: str, target: int) -> list[str]:
    units: list[str] = []
    for paragraph in re.split(r"\n\s*\n", block_text):
        lines = [ln for ln in paragraph.split("\n") if ln.strip()]
        if not lines:
            continue
        if count_tokens(paragraph) <= target:
            units.append("\n".join(lines))
            continue
        for line in lines:
            if count_tokens(line) <= target:
                units.append(line)
            else:
                units.extend(_split_long(line, target))
    return units


def chunk_block(block_text: str, *, target: int, overlap: int,
                page_number: int | None, section_title: str | None) -> list[Chunk]:
    units = _units(block_text, target)
    chunks: list[Chunk] = []
    current: list[str] = []
    current_tokens = 0
    current_section = section_title

    def emit() -> None:
        text = "\n".join(current).strip()
        if text:
            chunks.append(Chunk(text, page_number, current_section, count_tokens(text)))

    for unit in units:
        if looks_like_heading(unit) and not current:
            current_section = unit.lstrip("# ").strip()
        unit_tokens = count_tokens(unit)
        if current and current_tokens + unit_tokens > target:
            emit()
            keep: list[str] = []
            kept_tokens = 0
            for prev in reversed(current):
                t = count_tokens(prev)
                if kept_tokens + t > overlap:
                    break
                keep.insert(0, prev)
                kept_tokens += t
            while keep and kept_tokens + unit_tokens > target:  # never exceed target
                kept_tokens -= count_tokens(keep.pop(0))
            current = keep
            current_tokens = kept_tokens
        if not current and looks_like_heading(unit):
            current_section = unit.lstrip("# ").strip()
        current.append(unit)
        current_tokens += unit_tokens
    if current:
        emit()
    return chunks


def chunk_document(blocks, *, target: int, overlap: int) -> list[Chunk]:
    """blocks: iterable of ParsedBlock-like objects with text/page_number/section_title."""
    out: list[Chunk] = []
    for block in blocks:
        out.extend(chunk_block(block.text, target=target, overlap=overlap,
                               page_number=block.page_number, section_title=block.section_title))
    return out
