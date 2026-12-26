# Evidence-Grounded RAG System

A document question-answering system that searches your uploaded documents, writes an answer
from the evidence it finds, breaks the answer into claims, checks each claim against the
retrieved text, and shows citations and an evidence status for every claim.

If the documents don't contain the answer, it says so instead of guessing.

## What it does

1. **Ingest** PDF, DOCX, TXT and Markdown files. Validates type, size and magic bytes; extracts text
   with page and section metadata; cleans headers, footers and hyphenation; chunks by structure
   (never across pages, table rows kept whole, overlapping chunks); flags instruction-like text.
2. **Retrieve** with hybrid search: feature-hashing vectors and BM25, fused with reciprocal rank
   fusion, reranked, then a compact evidence set with near-duplicate removal. Access filters are
   applied in SQL before any scoring.
3. **Generate** an answer from the evidence only. The default generator is offline and extractive.
   An optional OpenAI-compatible LLM can be configured; its output is validated and falls back to
   the extractive generator on any failure.
4. **Verify** every claim against all retrieved passages. Each claim gets one of
   `SUPPORTED`, `PARTIALLY_SUPPORTED`, `CONTRADICTED` or `NOT_ENOUGH_EVIDENCE`, with a reason.
   Wrong citations are corrected to the passage that supports the claim.
5. **Report**: the final answer keeps supported claims, labels partial ones, drops contradicted and
   unverified ones into their own sections, lists possible conflicts between documents, and gives a
   confidence value labelled as a system estimate, not a probability.
6. **Audit**: every upload, processing result, access denial, question and feedback event is
   written to an audit table. Admins can read it through the UI or API.

## Quick start

Requirements: Python 3.11+. No external services are needed.

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r backend/requirements.txt
cd backend
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Open http://localhost:8000. Sign in with the key selector (alice, bob or admin). Upload
documents in `backend/eval/corpus/` to try it.

Configuration lives in environment variables; see `backend/.env.example`.

### Tests and evaluation

```bash
cd backend
python -m pytest                    # 55 unit, integration and regression tests
python scripts/evaluate.py          # labelled evaluation; writes eval/results/latest.json
```

Docker: `docker build -t rag . && docker run -p 8000:8000 -v rag-data:/data rag`

## API

| Method | Path | Purpose |
|---|---|---|
| POST | `/api/documents` | Upload a file (multipart `file`). Returns 202; processing runs in the background. |
| GET | `/api/documents` | List your documents. |
| GET | `/api/documents/{id}` | Status (`UPLOADED`, `PROCESSING`, `READY`, `FAILED`) and error message. |
| GET | `/api/documents/{id}/chunks` | Inspect how a document was chunked, with flags. |
| DELETE | `/api/documents/{id}` | Delete the document, its chunks and its stored file. |
| POST | `/api/questions` | `{"question": "...", "document_ids": [...]}` (IDs optional). Returns answer, claims and citations. |
| GET | `/api/answers/{id}` | Stored answer, claims, evidence links and trace. |
| POST | `/api/answers/{id}/feedback` | `{"rating": -1 \| 0 \| 1, "comment": "..."}` |
| GET | `/api/admin/audit` | Audit events (admin role only). |
| GET | `/api/health` | Health check. |

Authentication: send `X-API-Key`. Keys map to a user and role in `API_KEYS`. The defaults
(`dev-alice-key`, `dev-bob-key`, `dev-admin-key`) are for local development only.

Example response (abridged):

```json
{
  "answer": "Full-time employees are entitled to 12 days of paid annual leave per calendar year.",
  "overall_status": "PARTIALLY_SUPPORTED",
  "confidence": {"value": 0.7, "label": "system estimate (heuristic, not a probability)"},
  "claims": [{
    "text": "Full-time employees are entitled to 12 days of paid annual leave per calendar year.",
    "status": "PARTIALLY_SUPPORTED",
    "reason": "Retrieved sources disagree on this point. Conflicting passage(s): E2.",
    "citations": [{"label": "[employee_leave_policy_2025.md, section \"Annual leave\", chunk 1]",
                   "relationship": "SUPPORTS", "quote": "Full-time employees are entitled to 12 days..."}]
  }],
  "conflicts": [{"kind": "numeric", "sources": [{"filename": "leave_handbook_2023.txt", "quote": "..."}]}]
}
```

## Architecture

```
backend/app/
  api/             HTTP routes (documents, questions and answers, admin)
  ingestion/       validators, parsers (PyMuPDF, python-docx), cleaners, chunker, background pipeline
  retrieval/       embeddings, vector search, BM25, RRF fusion, reranker, evidence selector
  generation/      prompts, claim extractor, extractive and LLM answer generators
  verification/    evidence matcher, claim verifier, conflict detector, response policy
  citations/       citation labels; refuses to cite chunks that were not retrieved
  security/        API-key auth, rate limiting, prompt-injection scanner
  db/              SQLite schema (PostgreSQL-compatible types), repositories
  services.py      use cases that connect the pipeline to the API
frontend/index.html  single-page UI (no build step), served by the backend
backend/scripts/evaluate.py   retrieval and answer evaluation
backend/eval/                 corpus, labelled questions, latest results
```

## Verification policy

| Status | Rule (heuristic, deterministic) | Presented as |
|---|---|---|
| SUPPORTED | At least 80% of claim terms in one passage sentence, all claim numbers present, no negation flip | Claim with citation |
| PARTIALLY_SUPPORTED | At least 50% of terms present, or supporting and conflicting passages both exist | `[Partly supported]` label, with conflict shown |
| CONTRADICTED | Subject similar (Jaccard ≥ 0.6), and a different number or a negation flip | Not stated as fact; shown as conflict |
| NOT_ENOUGH_EVIDENCE | Otherwise | Excluded, listed under "Not verified" |

The verifier is lexical and deterministic, so it's predictable and cheap, but it is not a language
understanding model. It can miss paraphrases (see limitations). For high-stakes use, add an
independent LLM verifier and human review.

## Evaluation

`python scripts/evaluate.py` runs 21 labelled questions (14 answerable, 7 unanswerable, including
one restricted to the wrong document) over the six-document corpus in `backend/eval/corpus/`. The
corpus contains two leave policies that disagree and a document with embedded prompt-injection text.
The latest run is in `backend/eval/results/latest.json`.

| Metric | Result |
|---|---|
| Recall@5 | 1.00 |
| MRR | 0.94 |
| Citation precision | 1.00 |
| Claim support rate | 0.94 |
| Unsupported-claim rate | 0.00 |
| Answer correctness | 0.93 (13 of 14) |
| Abstention quality | 1.00 (7 of 7) |
| Conflict detection | 1.00 (1 of 1 expected) |
| Latency p50 | about 1 ms (extractive, offline, small corpus) |

The corpus is small and was written alongside the code, so these numbers show that the
pipeline works end to end and that the thresholds are sensible for this data. They do not show
accuracy on real documents. Add your own labelled questions to `backend/eval/dataset.jsonl` and
measure on them.

## Known limitations

- **Paraphrase and synonyms.** The default embedder and matcher are lexical. "How much notice must I
  give?" misses a passage that says "at least five working days in advance" (q02 in the eval set).
  Set `EMBEDDING_PROVIDER=sentence-transformers` and `RERANKER_PROVIDER=cross-encoder` (install the
  `ml` extra) for semantic matching. After switching, recalibrate `MIN_EVIDENCE_SCORE`.
- **Thresholds were set against the labelled set** for the lexical reranker. Treat them as starting
  values and recalibrate for your documents.
- **Extractive answers quote the source sentence**, so they are always verifiable but less
  fluent. An LLM generator produces smoother answers; its claims are then verified the same way.
- **Scanned PDFs** are detected and reported as failed. OCR is not included.
- **Authentication** is API-key based. Replace `security/auth.py` with your identity provider for
  production.
- **Storage** uses SQLite and local files. For production, move to PostgreSQL and S3-compatible
  storage, and use Qdrant or pgvector if the corpus grows large (the vector and keyword modules are
  isolated for this).
- **Rate limiting** is in-process. Use a shared store across multiple instances.
- **Conflicts** are heuristic. "Possible conflict" means a human should check. The system does not
  decide which source is authoritative.
- A citation shows where the text was found, not that the source is true.

## Security notes

- Document text is treated as data. Instruction-like passages are flagged, excluded from answer
  sentences, and labelled as untrusted in LLM prompts.
- Every document query is filtered by owner in SQL. Other users' IDs return the same 404 as missing
  IDs. Access denials are audited.
- Uploads are checked for extension, size and magic bytes, and filenames are sanitised.
- Logs contain IDs and counts only, never document text or questions.
- The frontend renders all document text with `textContent`, so document content cannot inject markup.
