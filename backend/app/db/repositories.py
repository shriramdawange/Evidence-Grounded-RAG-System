"""Data access. Every document query takes owner_id so tenant/user filters are applied in SQL."""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import Any

from app.db.session import connect


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:16]}"


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ---------- documents ----------

def create_document(*, owner_id: str, filename: str, storage_key: str, mime_type: str,
                    size_bytes: int, sha256: str) -> dict[str, Any]:
    doc = {
        "id": new_id("doc"), "owner_id": owner_id, "filename": filename,
        "storage_key": storage_key, "mime_type": mime_type, "size_bytes": size_bytes,
        "sha256": sha256, "status": "UPLOADED", "error": None, "page_count": None,
        "chunk_count": 0, "created_at": now_iso(),
    }
    with connect() as c:
        c.execute(
            """INSERT INTO documents (id, owner_id, filename, storage_key, mime_type, size_bytes,
               sha256, status, error, page_count, chunk_count, created_at)
               VALUES (:id, :owner_id, :filename, :storage_key, :mime_type, :size_bytes, :sha256,
               :status, :error, :page_count, :chunk_count, :created_at)""", doc)
    return doc


def update_document(doc_id: str, **fields: Any) -> None:
    if not fields:
        return
    assignments = ", ".join(f"{k} = :{k}" for k in fields)
    with connect() as c:
        c.execute(f"UPDATE documents SET {assignments} WHERE id = :_id", {**fields, "_id": doc_id})


def get_document(owner_id: str, doc_id: str) -> dict[str, Any] | None:
    with connect() as c:
        row = c.execute("SELECT * FROM documents WHERE id = ? AND owner_id = ?",
                        (doc_id, owner_id)).fetchone()
    return dict(row) if row else None


def get_document_by_id_any_owner(doc_id: str) -> dict[str, Any] | None:
    """Internal use only (background processing). Never expose through an API route."""
    with connect() as c:
        row = c.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
    return dict(row) if row else None


def list_documents(owner_id: str) -> list[dict[str, Any]]:
    with connect() as c:
        rows = c.execute("SELECT * FROM documents WHERE owner_id = ? ORDER BY created_at DESC",
                         (owner_id,)).fetchall()
    return [dict(r) for r in rows]


def count_documents(owner_id: str) -> int:
    with connect() as c:
        return c.execute("SELECT COUNT(*) FROM documents WHERE owner_id = ?",
                         (owner_id,)).fetchone()[0]


def find_owned_ids(owner_id: str, doc_ids: list[str]) -> set[str]:
    if not doc_ids:
        return set()
    marks = ",".join("?" * len(doc_ids))
    with connect() as c:
        rows = c.execute(f"SELECT id FROM documents WHERE owner_id = ? AND id IN ({marks})",
                         [owner_id, *doc_ids]).fetchall()
    return {r["id"] for r in rows}


def delete_document(owner_id: str, doc_id: str) -> dict[str, Any] | None:
    doc = get_document(owner_id, doc_id)
    if doc is None:
        return None
    with connect() as c:
        c.execute("DELETE FROM documents WHERE id = ? AND owner_id = ?", (doc_id, owner_id))
    return doc


# ---------- chunks ----------

def insert_chunks(rows: list[dict[str, Any]]) -> None:
    with connect() as c:
        c.executemany(
            """INSERT INTO document_chunks (id, document_id, owner_id, chunk_index, text, page_number,
               section_title, token_count, embedding, embedding_model, flags, created_at)
               VALUES (:id, :document_id, :owner_id, :chunk_index, :text, :page_number, :section_title,
               :token_count, :embedding, :embedding_model, :flags, :created_at)""", rows)


def get_chunks_for_documents(owner_id: str, doc_ids: list[str] | None) -> list[dict[str, Any]]:
    """Ready chunks visible to owner_id, optionally limited to doc_ids. Access filter is in SQL."""
    sql = """SELECT c.*, d.filename, d.status FROM document_chunks c
             JOIN documents d ON d.id = c.document_id
             WHERE c.owner_id = ? AND d.owner_id = ? AND d.status = 'READY'"""
    params: list[Any] = [owner_id, owner_id]
    if doc_ids is not None:
        marks = ",".join("?" * len(doc_ids))
        sql += f" AND c.document_id IN ({marks})"
        params += doc_ids
    sql += " ORDER BY c.document_id, c.chunk_index"
    with connect() as c:
        rows = c.execute(sql, params).fetchall()
    return [dict(r) for r in rows]


def list_chunks_of_document(owner_id: str, doc_id: str) -> list[dict[str, Any]]:
    with connect() as c:
        rows = c.execute(
            """SELECT c.id, c.chunk_index, c.page_number, c.section_title, c.token_count,
               c.text, c.flags FROM document_chunks c JOIN documents d ON d.id = c.document_id
               WHERE c.document_id = ? AND d.owner_id = ? AND c.owner_id = ?
               ORDER BY c.chunk_index""", (doc_id, owner_id, owner_id)).fetchall()
    return [dict(r) for r in rows]


# ---------- questions / answers / claims ----------

def create_question(user_id: str, question_text: str, document_ids: list[str]) -> str:
    qid = new_id("q")
    with connect() as c:
        c.execute("INSERT INTO questions (id, user_id, question_text, document_ids, created_at) "
                  "VALUES (?, ?, ?, ?, ?)",
                  (qid, user_id, question_text, json.dumps(document_ids), now_iso()))
    return qid


def save_answer(*, question_id: str, user_id: str, answer: dict[str, Any],
                claims: list[dict[str, Any]], latency_ms: int) -> str:
    aid = new_id("ans")
    with connect() as c:
        c.execute(
            """INSERT INTO answers (id, question_id, user_id, answer_text, model_name,
               verification_status, confidence, abstained, abstain_reason, conflicts, trace,
               latency_ms, created_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (aid, question_id, user_id, answer["answer_text"], answer["model_name"],
             answer["overall_status"], answer["confidence"], int(answer["abstained"]),
             answer.get("abstain_reason"), json.dumps(answer.get("conflicts", [])),
             json.dumps(answer.get("trace", {})), latency_ms, now_iso()))
        for claim in claims:
            cid = new_id("clm")
            c.execute("INSERT INTO claims (id, answer_id, claim_index, claim_text, status, verifier_reason) "
                      "VALUES (?,?,?,?,?,?)",
                      (cid, aid, claim["index"], claim["text"], claim["status"], claim["reason"]))
            for ev in claim.get("evidence", []):
                c.execute("INSERT OR IGNORE INTO claim_evidence (claim_id, chunk_id, relationship, relevance_score) "
                          "VALUES (?,?,?,?)",
                          (cid, ev["chunk_id"], ev["relationship"], ev["score"]))
    return aid


def get_answer(user_id: str, answer_id: str) -> dict[str, Any] | None:
    with connect() as c:
        row = c.execute("SELECT a.*, q.question_text, q.document_ids FROM answers a "
                        "JOIN questions q ON q.id = a.question_id WHERE a.id = ? AND a.user_id = ?",
                        (answer_id, user_id)).fetchone()
        if row is None:
            return None
        answer = dict(row)
        claims = c.execute("SELECT * FROM claims WHERE answer_id = ? ORDER BY claim_index",
                           (answer_id,)).fetchall()
        answer["claims"] = []
        for cl in claims:
            ev_rows = c.execute(
                """SELECT ce.relationship, ce.relevance_score, ch.id AS chunk_id, ch.chunk_index,
                   ch.page_number, ch.section_title, ch.document_id, d.filename
                   FROM claim_evidence ce JOIN document_chunks ch ON ch.id = ce.chunk_id
                   JOIN documents d ON d.id = ch.document_id WHERE ce.claim_id = ?""", (cl["id"],)).fetchall()
            answer["claims"].append({**dict(cl), "evidence": [dict(e) for e in ev_rows]})
    answer["conflicts"] = json.loads(answer["conflicts"])
    answer["trace"] = json.loads(answer["trace"])
    return answer


def insert_feedback(answer_id: str, user_id: str, rating: int, comment: str | None) -> str:
    fid = new_id("fb")
    with connect() as c:
        c.execute("INSERT INTO feedback (id, answer_id, user_id, rating, comment, created_at) "
                  "VALUES (?,?,?,?,?,?)", (fid, answer_id, user_id, rating, comment, now_iso()))
    return fid


# ---------- audit ----------

def audit(actor_id: str, event_type: str, resource_id: str | None = None,
          details: dict[str, Any] | None = None) -> None:
    with connect() as c:
        c.execute("INSERT INTO audit_events (actor_id, event_type, resource_id, details, created_at) "
                  "VALUES (?,?,?,?,?)",
                  (actor_id, event_type, resource_id, json.dumps(details or {}), now_iso()))


def list_audit(limit: int = 200) -> list[dict[str, Any]]:
    with connect() as c:
        rows = c.execute("SELECT * FROM audit_events ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["details"] = json.loads(d["details"])
        out.append(d)
    return out
