from __future__ import annotations
import json

from fastapi import APIRouter, BackgroundTasks, Depends, File, UploadFile
from fastapi.responses import JSONResponse

from app import services
from app.config import get_settings
from app.db import repositories as repo
from app.errors import AppError
from app.ingestion.pipeline import process_document
from app.security.auth import Principal, current_principal

router = APIRouter(prefix="/api/documents", tags=["documents"])


def _public(doc: dict) -> dict:
    return {k: doc[k] for k in ("id", "filename", "mime_type", "size_bytes", "status", "error",
                                "page_count", "chunk_count", "created_at")}


@router.post("", status_code=202)
async def upload(background: BackgroundTasks, file: UploadFile = File(...),
                 principal: Principal = Depends(current_principal)):
    limit = get_settings().max_upload_bytes
    data = await file.read(limit + 1)
    if len(data) > limit:
        raise AppError("File exceeds the upload size limit.", 413)
    doc = services.upload_document(principal.user_id, file.filename or "", data)
    background.add_task(process_document, doc["id"])
    return JSONResponse(_public(doc), status_code=202)


@router.get("")
def list_docs(principal: Principal = Depends(current_principal)):
    return {"documents": [_public(d) for d in repo.list_documents(principal.user_id)]}


@router.get("/{doc_id}")
def get_doc(doc_id: str, principal: Principal = Depends(current_principal)):
    doc = repo.get_document(principal.user_id, doc_id)
    if doc is None:
        raise AppError("Document not found.", 404)
    return _public(doc)


@router.get("/{doc_id}/chunks")
def get_chunks(doc_id: str, principal: Principal = Depends(current_principal)):
    """Inspect how a document was split. Lets users and developers check chunking quality."""
    if repo.get_document(principal.user_id, doc_id) is None:
        raise AppError("Document not found.", 404)
    chunks = repo.list_chunks_of_document(principal.user_id, doc_id)
    return {"document_id": doc_id, "chunks": [
        {**{k: c[k] for k in ("id", "chunk_index", "page_number", "section_title", "token_count", "text")},
         "flags": json.loads(c["flags"])} for c in chunks]}


@router.delete("/{doc_id}", status_code=204)
def delete_doc(doc_id: str, principal: Principal = Depends(current_principal)):
    if not services.delete_document(principal.user_id, doc_id):
        raise AppError("Document not found.", 404)
    return JSONResponse(status_code=204, content=None)
