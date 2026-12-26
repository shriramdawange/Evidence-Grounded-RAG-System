from __future__ import annotations

import pytest


@pytest.fixture
def env(tmp_path, monkeypatch):
    """Isolated data directory, relaxed rate limit, fresh singletons for every test."""
    from app.config import reset_settings
    from app.db.session import init_db
    from app.retrieval.embeddings import reset_embedder
    from app.retrieval.reranker import reset_reranker
    from app.security.rate_limit import reset_rate_limits

    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "1000")
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    reset_settings(); reset_embedder(); reset_reranker(); reset_rate_limits()
    init_db()
    yield tmp_path
    reset_settings(); reset_embedder(); reset_reranker(); reset_rate_limits()


@pytest.fixture
def client(env):
    from fastapi.testclient import TestClient

    from app.main import app

    with TestClient(app) as c:
        yield c
