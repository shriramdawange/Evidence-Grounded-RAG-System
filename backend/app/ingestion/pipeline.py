"""Background document processing: parse -> clean -> chunk -> embed -> index, with visible states."""
from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

from app.config import get_settings
from app.db import repositories as repo
from app.errors import AppError
from app.ingestion.chunker import chunk_document
from app.ingestion.cleaners import clean_text, strip_page_furniture
from app.ingestion.parsers import parse_document
from app.retrieval.embeddings import get_embedder, pack_vector
from app.security.prompt_injection import scan_for_instructions

log = logging.getLogger("ingestion")
MIN_EXTRACTED_CHARS = 20


def upload_path(storage_key: str) -> Path:
    return get_settings().data_dir / "uploads" / storage_key


def store_upload(doc_id: str, ext: str, data: bytes) -> str:
    key = f"{doc_id}.{ext}"
    upload_path(key).write_bytes(data)
    return key


def process_document(doc_id: str) -> None:
    """Runs in the background. Never raises: failures are stored on the document record."""
    doc = repo.get_document_by_id_any_owner(doc_id)
    if doc is None:
        return
    repo.update_document(doc_id, status="PROCESSING", error=None)
    try:
        data = upload_path(doc["storage_key"]).read_bytes()
        ext = doc["storage_key"].rsplit(".", 1)[-1]
        parsed = parse_document(ext, data)
        if ext == "pdf":
            pages = strip_page_furniture([clean_text(b.text) for b in parsed.blocks])
            for block, text in zip(parsed.blocks, pages):
                block.text = text
        else:
            for block in parsed.blocks:
                block.text = clean_text(block.text)
        total_chars = sum(len(b.text.strip()) for b in parsed.blocks)
        if total_chars < MIN_EXTRACTED_CHARS:
            raise AppError("No extractable text was found. This looks like a scanned PDF or an image-only "
                           "file; OCR is required before it can be searched.", 422)

        settings = get_settings()
        chunks = chunk_document(parsed.blocks, target=settings.chunk_target_tokens,
                                overlap=settings.chunk_overlap_tokens)
        if not chunks:
            raise AppError("The document produced no searchable text.", 422)

        embedder = get_embedder()
        vectors = embedder.embed([c.text for c in chunks])
        rows = []
        for index, (chunk, vector) in enumerate(zip(chunks, vectors)):
            flags = scan_for_instructions(chunk.text)
            if flags:
                log.info("instruction-like text flagged doc=%s chunk=%s patterns=%d", doc_id, index, len(flags))
            rows.append({
                "id": f"{doc_id}_c{index:04d}", "document_id": doc_id, "owner_id": doc["owner_id"],
                "chunk_index": index, "text": chunk.text, "page_number": chunk.page_number,
                "section_title": chunk.section_title, "token_count": chunk.token_count,
                "embedding": pack_vector(vector), "embedding_model": embedder.name,
                "flags": json.dumps(flags), "created_at": repo.now_iso(),
            })
        repo.insert_chunks(rows)
        repo.update_document(doc_id, status="READY", error=None, page_count=parsed.page_count,
                             chunk_count=len(rows))
        repo.audit("system", "document.ready", doc_id, {"chunks": len(rows), "embedder": embedder.name})
    except AppError as exc:
        repo.update_document(doc_id, status="FAILED", error=exc.message)
        repo.audit("system", "document.failed", doc_id, {"reason": exc.message})
    except Exception:  # unexpected: keep details in logs, not in the API response
        log.exception("processing failed doc=%s", doc_id)
        repo.update_document(doc_id, status="FAILED", error="Processing failed due to an internal error.")
        repo.audit("system", "document.failed", doc_id, {"reason": "internal_error"})


def file_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()
