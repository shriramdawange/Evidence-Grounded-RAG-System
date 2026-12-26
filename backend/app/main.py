from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from app.api import routes_admin, routes_documents, routes_questions
from app.db.session import init_db
from app.errors import AppError
from app.observability.logging import configure_logging

FRONTEND_DIR = Path(__file__).resolve().parents[2] / "frontend"
log = logging.getLogger("api")


@asynccontextmanager
async def lifespan(_: FastAPI):
    configure_logging()
    init_db()
    log.info("startup complete")
    yield


app = FastAPI(title="Evidence-Grounded RAG System", version="0.1.0", lifespan=lifespan)
# Same-origin in normal use (the UI is served by this app). CORS stays closed unless you add origins.
app.add_middleware(CORSMiddleware, allow_origins=[], allow_methods=["*"], allow_headers=["*"])


@app.exception_handler(AppError)
async def app_error_handler(_: Request, exc: AppError):
    return JSONResponse({"error": exc.message}, status_code=exc.status_code)


@app.get("/api/health")
def health():
    return {"status": "ok"}


app.include_router(routes_documents.router)
app.include_router(routes_questions.router)
app.include_router(routes_admin.router)

if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
