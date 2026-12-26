"""Regression gate: the labelled evaluation set must keep meeting these thresholds.

Run the full report with:  python scripts/evaluate.py
"""
from pathlib import Path


def test_labelled_evaluation_meets_quality_thresholds(env):
    import importlib

    evaluate = importlib.import_module("scripts.evaluate")
    report = evaluate.run(Path(env) / "latest.json")
    m = report["metrics"]

    assert m["recall_at_5"] >= 0.9
    assert m["citation_precision"] >= 0.9
    assert m["unsupported_claim_rate"] <= 0.1
    assert m["answer_correctness"] >= 0.85
    assert m["abstention_quality"] == 1.0, "unanswerable questions must be declined"
    assert m["conflict_detection_rate"] == 1.0
    assert m["latency_ms_p50"] is not None
