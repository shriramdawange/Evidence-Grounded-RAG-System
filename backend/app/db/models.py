"""SQLite schema. Mirrors the relational design in the project spec (PostgreSQL-compatible types)."""

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id            TEXT PRIMARY KEY,
    owner_id      TEXT NOT NULL,
    filename      TEXT NOT NULL,
    storage_key   TEXT NOT NULL,
    mime_type     TEXT NOT NULL,
    size_bytes    INTEGER NOT NULL,
    sha256        TEXT NOT NULL,
    status        TEXT NOT NULL CHECK (status IN ('UPLOADED','PROCESSING','READY','FAILED')),
    error         TEXT,
    page_count    INTEGER,
    chunk_count   INTEGER NOT NULL DEFAULT 0,
    created_at    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_documents_owner ON documents(owner_id);

CREATE TABLE IF NOT EXISTS document_chunks (
    id            TEXT PRIMARY KEY,
    document_id   TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    owner_id      TEXT NOT NULL,
    chunk_index   INTEGER NOT NULL,
    text          TEXT NOT NULL,
    page_number   INTEGER,
    section_title TEXT,
    token_count   INTEGER NOT NULL,
    embedding     BLOB,
    embedding_model TEXT,
    flags         TEXT NOT NULL DEFAULT '[]',
    created_at    TEXT NOT NULL,
    UNIQUE (document_id, chunk_index)
);
CREATE INDEX IF NOT EXISTS idx_chunks_owner ON document_chunks(owner_id, document_id);

CREATE TABLE IF NOT EXISTS questions (
    id             TEXT PRIMARY KEY,
    user_id        TEXT NOT NULL,
    question_text  TEXT NOT NULL,
    document_ids   TEXT NOT NULL,
    created_at     TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS answers (
    id                  TEXT PRIMARY KEY,
    question_id         TEXT NOT NULL REFERENCES questions(id) ON DELETE CASCADE,
    user_id             TEXT NOT NULL,
    answer_text         TEXT NOT NULL,
    model_name          TEXT NOT NULL,
    verification_status TEXT NOT NULL,
    confidence          REAL NOT NULL,
    abstained           INTEGER NOT NULL,
    abstain_reason      TEXT,
    conflicts           TEXT NOT NULL DEFAULT '[]',
    trace               TEXT NOT NULL DEFAULT '{}',
    latency_ms          INTEGER NOT NULL,
    created_at          TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS claims (
    id              TEXT PRIMARY KEY,
    answer_id       TEXT NOT NULL REFERENCES answers(id) ON DELETE CASCADE,
    claim_index     INTEGER NOT NULL,
    claim_text      TEXT NOT NULL,
    status          TEXT NOT NULL CHECK (status IN ('SUPPORTED','PARTIALLY_SUPPORTED','CONTRADICTED','NOT_ENOUGH_EVIDENCE')),
    verifier_reason TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS claim_evidence (
    claim_id        TEXT NOT NULL REFERENCES claims(id) ON DELETE CASCADE,
    chunk_id        TEXT NOT NULL REFERENCES document_chunks(id) ON DELETE CASCADE,
    relationship    TEXT NOT NULL CHECK (relationship IN ('SUPPORTS','CONTRADICTS','PARTIAL')),
    relevance_score REAL NOT NULL,
    PRIMARY KEY (claim_id, chunk_id)
);

CREATE TABLE IF NOT EXISTS feedback (
    id          TEXT PRIMARY KEY,
    answer_id   TEXT NOT NULL REFERENCES answers(id) ON DELETE CASCADE,
    user_id     TEXT NOT NULL,
    rating      INTEGER NOT NULL CHECK (rating BETWEEN -1 AND 1),
    comment     TEXT,
    created_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS audit_events (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    actor_id    TEXT NOT NULL,
    event_type  TEXT NOT NULL,
    resource_id TEXT,
    details     TEXT NOT NULL DEFAULT '{}',
    created_at  TEXT NOT NULL
);
"""
