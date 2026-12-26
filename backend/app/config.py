"""Application settings, read from environment variables (see backend/.env.example)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]

# Development-only defaults. Override API_KEYS in any real deployment.
DEFAULT_API_KEYS = "dev-alice-key:alice:user,dev-bob-key:bob:user,dev-admin-key:admin:admin"


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    max_upload_bytes: int
    max_docs_per_user: int
    allowed_extensions: tuple[str, ...]
    chunk_target_tokens: int
    chunk_overlap_tokens: int
    retrieval_top_n: int
    evidence_top_k: int
    max_context_tokens: int
    min_evidence_score: float
    min_query_coverage: float
    rate_limit_per_minute: int
    embedding_provider: str
    reranker_provider: str
    llm_base_url: str | None
    llm_api_key: str | None
    llm_model: str | None
    api_keys: dict[str, tuple[str, str]]  # api key -> (user_id, role)


def _parse_api_keys(raw: str) -> dict[str, tuple[str, str]]:
    keys: dict[str, tuple[str, str]] = {}
    for entry in raw.split(","):
        entry = entry.strip()
        if not entry:
            continue
        key, user, role = (entry.split(":") + ["user"])[:3]
        if role not in {"user", "admin"}:
            raise ValueError(f"Unknown role in API_KEYS: {role}")
        keys[key] = (user, role)
    return keys


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    env = os.environ.get
    return Settings(
        data_dir=Path(env("DATA_DIR", str(BACKEND_DIR / "data"))).resolve(),
        max_upload_bytes=int(env("MAX_UPLOAD_MB", "20")) * 1024 * 1024,
        max_docs_per_user=int(env("MAX_DOCS_PER_USER", "100")),
        allowed_extensions=("pdf", "docx", "txt", "md"),
        chunk_target_tokens=int(env("CHUNK_TARGET_TOKENS", "500")),
        chunk_overlap_tokens=int(env("CHUNK_OVERLAP_TOKENS", "100")),
        retrieval_top_n=int(env("RETRIEVAL_TOP_N", "20")),
        evidence_top_k=int(env("EVIDENCE_TOP_K", "6")),
        max_context_tokens=int(env("MAX_CONTEXT_TOKENS", "1800")),
        min_evidence_score=float(env("MIN_EVIDENCE_SCORE", "0.55")),
        min_query_coverage=float(env("MIN_QUERY_COVERAGE", "0.5")),
        rate_limit_per_minute=int(env("RATE_LIMIT_PER_MINUTE", "30")),
        embedding_provider=env("EMBEDDING_PROVIDER", "hashing"),
        reranker_provider=env("RERANKER_PROVIDER", "lexical"),
        llm_base_url=env("LLM_BASE_URL") or None,
        llm_api_key=env("LLM_API_KEY") or None,
        llm_model=env("LLM_MODEL") or None,
        api_keys=_parse_api_keys(env("API_KEYS", DEFAULT_API_KEYS)),
    )


def reset_settings() -> None:
    get_settings.cache_clear()
