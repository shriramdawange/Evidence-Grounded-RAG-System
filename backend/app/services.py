"""Use-cases used by the API routes. Keeps HTTP concerns out of the RAG pipeline."""
from __future__ import annotations

import hashlib
import logging
import time
from typing import Any

from app.citations.citation_builder import build_citation
from app.config import get_settings
from app.db import repositories as repo
from app.errors import AppError
from app.generation.answer_generator import ExtractiveGenerator, GenerationError, get_generator
from app.generation.claim_extractor import extract_claims
from app.ingestion.pipeline import store_upload, upload_path
from app.ingestion.validators import MIME_BY_EXT, sanitize_filename, validate_upload
from app.retrieval.evidence_selector import Evidence, retrieve
from app.retrieval.embeddings import get_embedder
from app.retrieval.reranker import get_reranker
from app.security.rate_limit import check_rate_limit
from app.verification.claim_verifier import verify_claim
from app.verification.conflicts import detect_conflicts
from app.verification.response_policy import apply_policy

log = logging.getLogger("services")
MIN_QUESTION_CHARS = 3
MAX_QUESTION_CHARS = 1000


# ---------- documents ----------

def upload_document(user_id: str, filename: str, data: bytes) -> dict[str, Any]:
    ext = validate_upload(filename, data)
    if repo.count_documents(user_id) >= get_settings().max_docs_per_user:
        raise AppError("Document quota reached for this account.", 429)
    safe_name = sanitize_filename(filename)
    doc = repo.create_document(owner_id=user_id, filename=safe_name, storage_key="pending",
                               mime_type=MIME_BY_EXT[ext], size_bytes=len(data),
                               sha256=hashlib.sha256(data).hexdigest())
    key = store_upload(doc["id"], ext, data)
    repo.update_document(doc["id"], storage_key=key)
    doc["storage_key"] = key
    repo.audit(user_id, "document.uploaded", doc["id"], {"ext": ext, "size_bytes": len(data)})
    return doc


def delete_document(user_id: str, doc_id: str) -> bool:
    doc = repo.delete_document(user_id, doc_id)
    if doc is None:
        return False
    try:
        upload_path(doc["storage_key"]).unlink(missing_ok=True)
    except OSError:
        log.warning("could not remove stored file for %s", doc_id)
    repo.audit(user_id, "document.deleted", doc_id, {"chunks_removed": doc["chunk_count"]})
    return True


# ---------- questions ----------

def answer_question(user_id: str, question: str, document_ids: list[str] | None) -> dict[str, Any]:
    started = time.monotonic()
    check_rate_limit("questions", user_id)
    question = (question or "").strip()
    if not (MIN_QUESTION_CHARS <= len(question) <= MAX_QUESTION_CHARS):
        raise AppError(f"Question must be between {MIN_QUESTION_CHARS} and {MAX_QUESTION_CHARS} characters.", 422)

    scope = [d for d in (document_ids or []) if d]
    if scope:
        owned = repo.find_owned_ids(user_id, scope)
        if len(owned) != len(set(scope)):
            # Same response whether the document does not exist or belongs to someone else.
            repo.audit(user_id, "access.denied", None, {"requested": len(set(scope)), "owned": len(owned)})
            raise AppError("One or more documents were not found.", 404)

    retrieval = retrieve(user_id, question, scope or None)
    evidence = retrieval.evidence
    allowed_ids = {e.chunk["id"] for e in evidence}
    generator_name = "none"
    fallback_reason = None

    if evidence:
        generator = get_generator()
        try:
            draft = generator.generate(question, evidence)
        except GenerationError as exc:
            log.warning("LLM generation failed; using extractive fallback: %s", exc)
            fallback_reason = str(exc)
            draft = ExtractiveGenerator().generate(question, evidence)
        generator_name = draft.model_name
        claim_inputs = [(c.text, c.evidence_ids) for c in draft.claims if c.text.strip()]
        if not claim_inputs and draft.answer_text:
            claim_inputs = [(t, []) for t in extract_claims(draft.answer_text)]
    else:
        claim_inputs = []

    claims = _verify_all(claim_inputs, evidence, allowed_ids)
    best_score = evidence[0].score if evidence else 0.0
    conflicts = detect_conflicts(evidence) if evidence else []
    policy = apply_policy(claims, best_score, retrieval.abstain_reason or "no_supported_claims")

    latency = int((time.monotonic() - started) * 1000)
    trace = {
        **retrieval.trace,
        "generator": generator_name,
        "generator_fallback_reason": fallback_reason,
        "verdicts": [{"index": c["index"], "status": c["status"]} for c in claims],
        "answer_counts": policy["counts"],
    }
    question_id = repo.create_question(user_id, question, scope)
    answer_id = repo.save_answer(
        question_id=question_id, user_id=user_id,
        answer={**policy, "model_name": generator_name, "conflicts": conflicts, "trace": trace},
        claims=[{"index": c["index"], "text": c["text"], "status": c["status"], "reason": c["reason"],
                 "evidence": [{"chunk_id": e["chunk_id"], "relationship": e["relationship"],
                               "score": e["score"]} for e in c["citations"]]} for c in claims],
        latency_ms=latency,
    )
    repo.audit(user_id, "question.answered", answer_id, {
        "overall_status": policy["overall_status"], "abstained": policy["abstained"],
        "evidence": len(evidence), "claims": len(claims), "latency_ms": latency})

    return {
        "answer_id": answer_id,
        "question": question,
        "answer": policy["answer_text"],
        "overall_status": policy["overall_status"],
        "abstained": policy["abstained"],
        "abstain_reason": policy["abstain_reason"],
        "confidence": {"value": policy["confidence"], "label": policy["confidence_label"]},
        "claims": claims,
        "not_verified": [c for c in claims if c["status"] == "NOT_ENOUGH_EVIDENCE"],
        "contradicted": [c for c in claims if c["status"] == "CONTRADICTED"],
        "conflicts": conflicts,
        "evidence": [_evidence_view(e) for e in evidence],
        "models": {"generator": generator_name, "embedder": get_embedder().name,
                   "reranker": get_reranker().name},
        "latency_ms": latency,
    }


def _verify_all(claim_inputs, evidence: list[Evidence], allowed_ids: set[str]) -> list[dict[str, Any]]:
    by_eid = {e.evidence_id: e for e in evidence}
    out: list[dict[str, Any]] = []
    for index, (text, cited) in enumerate(claim_inputs):
        cited = [c for c in cited if c in by_eid]
        verdict = verify_claim(text, cited, evidence)
        citations, evidence_links = [], []
        for item in verdict.evidence:
            ev = by_eid[item["evidence_id"]]
            quote = item["match"].best_sentence
            citations.append({**build_citation(ev.chunk, ev.evidence_id, allowed_ids, quote,
                                               item["relationship"]), "score": ev.score})
            evidence_links.append({"chunk_id": ev.chunk["id"], "relationship": item["relationship"],
                                   "score": ev.score})
        out.append({
            "index": index,
            "text": text,
            "status": verdict.status,
            "reason": verdict.reason,
            "citation_corrected": verdict.citation_corrected,
            "citations": citations,
            "evidence": evidence_links,
        })
    return out


def _evidence_view(e: Evidence) -> dict[str, Any]:
    c = e.chunk
    return {"evidence_id": e.evidence_id, "chunk_id": c["id"], "document_id": c["document_id"],
            "filename": c["filename"], "page_number": c["page_number"], "section_title": c["section_title"],
            "chunk_index": c["chunk_index"], "score": e.score, "flagged": e.flagged,
            "text": c["text"]}


def get_answer_view(user_id: str, answer_id: str) -> dict[str, Any] | None:
    answer = repo.get_answer(user_id, answer_id)
    if answer is None:
        return None
    return answer


def record_feedback(user_id: str, answer_id: str, rating: int, comment: str | None) -> str:
    if repo.get_answer(user_id, answer_id) is None:
        raise AppError("Answer not found.", 404)
    fid = repo.insert_feedback(answer_id, user_id, rating, comment)
    repo.audit(user_id, "feedback.submitted", answer_id, {"rating": rating})
    return fid
