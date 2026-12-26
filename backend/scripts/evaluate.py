"""Runs the labelled evaluation set end-to-end and writes eval/results/latest.json.

Usage:  python scripts/evaluate.py [--out eval/results/latest.json]
Uses a throw-away data directory so it never touches your real database.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
import tempfile
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))
os.environ.setdefault("DATA_DIR", tempfile.mkdtemp(prefix="rag-eval-"))
os.environ.setdefault("RATE_LIMIT_PER_MINUTE", "10000")

from app import services  # noqa: E402
from app.config import reset_settings  # noqa: E402
from app.db import repositories as repo  # noqa: E402
from app.db.session import init_db  # noqa: E402
from app.generation.answer_generator import get_generator  # noqa: E402
from app.ingestion.pipeline import process_document  # noqa: E402
from app.retrieval.evidence_selector import retrieve  # noqa: E402
from app.retrieval.text import normalise  # noqa: E402
from app.verification.evidence_matcher import match_claim  # noqa: E402
from app.verification.claim_verifier import SUPPORTED, CONTRADICTED, NOT_ENOUGH  # noqa: E402

EVAL_USER = "eval"
K = 5


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", normalise(s)).strip()


def load_corpus() -> dict[str, str]:
    """Upload every file in eval/corpus as the evaluation user. Returns filename -> doc id."""
    ids = {}
    for path in sorted((BACKEND / "eval" / "corpus").iterdir()):
        data = path.read_bytes()
        doc = services.upload_document(EVAL_USER, path.name, data)
        process_document(doc["id"])
        ids[path.name] = doc["id"]
    return ids


def run(out_path: Path) -> dict:
    init_db()
    doc_ids = load_corpus()
    all_chunks = repo.get_chunks_for_documents(EVAL_USER, None)
    questions = [json.loads(line) for line in (BACKEND / "eval" / "dataset.jsonl").read_text().splitlines() if line.strip()]

    rows = []
    rr_hits = {"recall": [], "precision": [], "mrr": []}
    cite_checks = []
    claim_statuses = []
    latencies = []
    answerable_correct = []
    abstain_ok = []
    conflict_expected = conflict_found = 0

    for q in questions:
        scope_ids = [doc_ids[name] for name in q.get("scope", [])] or None
        relevant_ids = {c["id"] for c in all_chunks if any(
            _norm(s) in _norm(c["text"]) for s in q.get("evidence_substrings", []))}
        retrieval = retrieve(EVAL_USER, q["question"], scope_ids)
        ranked = retrieval.ranked_chunk_ids
        if relevant_ids:
            topk = ranked[:K]
            rr_hits["recall"].append(float(any(c in relevant_ids for c in topk)))
            rr_hits["precision"].append(sum(c in relevant_ids for c in topk) / K)
            first = next((i + 1 for i, c in enumerate(ranked) if c in relevant_ids), None)
            rr_hits["mrr"].append(1 / first if first else 0.0)

        result = services.answer_question(EVAL_USER, q["question"], scope_ids)
        latencies.append(result["latency_ms"])
        answer = result["answer"]
        row = {"id": q["id"], "question": q["question"], "answerable": q["answerable"],
               "abstained": result["abstained"], "overall_status": result["overall_status"],
               "answer": answer, "claims": [(c["status"], c["text"]) for c in result["claims"]]}

        if q["answerable"]:
            facts_ok = all(f.lower() in answer.lower() for f in q.get("expected_facts", []))
            row["answer_correct"] = facts_ok
            answerable_correct.append(facts_ok)
        else:
            row["abstain_ok"] = result["abstained"]
            abstain_ok.append(result["abstained"])

        if q.get("expects_conflict"):
            conflict_expected += 1
            detected = bool(result["conflicts"]) or result["overall_status"] in {"CONTRADICTED", "PARTIALLY_SUPPORTED"}
            row["conflict_detected"] = detected
            conflict_found += int(detected)

        for claim in result["claims"]:
            claim_statuses.append(claim["status"])
            for cit in claim["citations"]:
                if cit["relationship"] != "SUPPORTS":
                    continue
                chunk = next(c for c in all_chunks if c["id"] == cit["chunk_id"])
                cite_checks.append(match_claim(claim["text"], chunk["text"]).coverage >= 0.5)
        row["latency_ms"] = result["latency_ms"]
        rows.append(row)

    total_claims = len(claim_statuses) or 1
    metrics = {
        f"recall_at_{K}": _mean(rr_hits["recall"]),
        f"precision_at_{K}": _mean(rr_hits["precision"]),
        "mrr": _mean(rr_hits["mrr"]),
        "citation_precision": _mean([float(x) for x in cite_checks]),
        "claim_support_rate": sum(s == SUPPORTED for s in claim_statuses) / total_claims,
        "unsupported_claim_rate": sum(s in {NOT_ENOUGH, CONTRADICTED} for s in claim_statuses) / total_claims,
        "answer_correctness": _mean([float(x) for x in answerable_correct]),
        "abstention_quality": _mean([float(x) for x in abstain_ok]),
        "conflict_detection_rate": conflict_found / conflict_expected if conflict_expected else None,
        "latency_ms_p50": statistics.median(latencies) if latencies else None,
        "latency_ms_mean": round(statistics.mean(latencies), 1) if latencies else None,
        "questions": len(questions),
        "answerable_questions": sum(q["answerable"] for q in questions),
        "unanswerable_questions": sum(not q["answerable"] for q in questions),
    }
    report = {"metrics": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in metrics.items()},
              "generator": get_generator().name,
              "results": rows}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    return report


def _mean(values: list[float]):
    return sum(values) / len(values) if values else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(BACKEND / "eval" / "results" / "latest.json"))
    args = parser.parse_args()
    reset_settings()
    report = run(Path(args.out))
    print(json.dumps(report["metrics"], indent=2))
    for row in report["results"]:
        flag = "ok"
        if row["answerable"] and not row.get("answer_correct"):
            flag = "MISS (answer)"
        if not row["answerable"] and not row.get("abstain_ok"):
            flag = "MISS (should abstain)"
        print(f"{row['id']:<4} {flag:<22} {row['overall_status']:<24} {row['question']}")


if __name__ == "__main__":
    main()
