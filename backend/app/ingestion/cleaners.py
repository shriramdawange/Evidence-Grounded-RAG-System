from __future__ import annotations

import re
import unicodedata
from collections import Counter

_PAGE_NUMBER_LINE = re.compile(r"^(page\s+)?\d+(\s*(of|/)\s*\d+)?$", re.I)


def clean_text(text: str) -> str:
    """Normalise whitespace and unicode while keeping paragraph and heading structure."""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    text = re.sub(r"[\u200b\u00ad\ufeff]", "", text)
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # re-join words hyphenated at line ends
    lines = [re.sub(r"[ \t\f\v]+", " ", line).strip() for line in text.split("\n")]
    out: list[str] = []
    blank = False
    for line in lines:
        if not line:
            if out and not blank:
                out.append("")
            blank = True
        else:
            out.append(line)
            blank = False
    return "\n".join(out).strip()


def strip_page_furniture(pages: list[str]) -> list[str]:
    """Remove bare page numbers and running headers/footers that repeat on most pages."""
    if len(pages) < 3:
        return [_drop_page_numbers(p) for p in pages]
    counts: Counter[str] = Counter()
    for page in pages:
        counts.update({ln.strip() for ln in page.split("\n") if 3 <= len(ln.strip()) <= 120})
    threshold = max(3, int(len(pages) * 0.5))
    repeated = {ln for ln, n in counts.items() if n >= threshold and not _PAGE_NUMBER_LINE.match(ln)}
    cleaned = []
    for page in pages:
        kept = [ln for ln in page.split("\n") if ln.strip() not in repeated]
        cleaned.append(_drop_page_numbers("\n".join(kept)))
    return cleaned


def _drop_page_numbers(page: str) -> str:
    return "\n".join(ln for ln in page.split("\n") if not _PAGE_NUMBER_LINE.match(ln.strip()))
