from __future__ import annotations

from app.errors import AppError


def citation_label(filename: str, page_number: int | None, section_title: str | None, chunk_index: int) -> str:
    where = f"page {page_number}" if page_number else (f'section "{section_title}"' if section_title else "full text")
    return f"[{filename}, {where}, chunk {chunk_index}]"


def build_citation(chunk: dict, evidence_id: str, allowed_chunk_ids: set[str], quote: str = "",
                   relationship: str = "SUPPORTS") -> dict:
    """A citation may only point at a chunk that was actually retrieved for this question."""
    if chunk["id"] not in allowed_chunk_ids:
        raise AppError("Internal error: citation references an unretrieved chunk.", 500)
    return {
        "label": citation_label(chunk["filename"], chunk["page_number"], chunk["section_title"], chunk["chunk_index"]),
        "evidence_id": evidence_id,
        "document_id": chunk["document_id"],
        "filename": chunk["filename"],
        "page_number": chunk["page_number"],
        "section_title": chunk["section_title"],
        "chunk_id": chunk["id"],
        "chunk_index": chunk["chunk_index"],
        "relationship": relationship,
        "quote": quote[:300],
    }
