"""FastAPI web portal backend for the KLH Academic Rules Assistant (Phase 2).

Security invariants:
- Localhost-only CORS with allow_credentials=False.
- Hardened response headers (nosniff, SAMEORIGIN, no-referrer, localhost-safe CSP).
- Never reads, logs, stores, or returns API keys or raw tracebacks.
- Optional per-request Groq API key override (header or body) lives only in memory
  for the duration of that single request via a closure passed to `answer_question`.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from rag.answer import MAX_QUESTION_LENGTH, answer_question, validate_question
from rag.env import get_optional_env, load_project_env
from rag.ingest import DEFAULT_DATA_DIR, DEFAULT_PDF_PATH, MANIFEST_FILENAME
from rag.llm import LLMError, default_api_key_provider, sanitize_error_message

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
INDEX_HTML_PATH = STATIC_DIR / "index.html"
PDF_PATH = (
    DEFAULT_PDF_PATH
    if DEFAULT_PDF_PATH.is_absolute()
    else BASE_DIR / DEFAULT_PDF_PATH
)
DATA_DIR = (
    DEFAULT_DATA_DIR
    if DEFAULT_DATA_DIR.is_absolute()
    else BASE_DIR / DEFAULT_DATA_DIR
)

ALLOWED_ORIGINS = [
    "http://127.0.0.1:8000",
    "http://localhost:8000",
]

CONTENT_SECURITY_POLICY = (
    "default-src 'self'; "
    "script-src 'self'; "
    "style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data:; "
    "object-src 'self'; "
    "frame-src 'self'; "
    "frame-ancestors 'self'; "
    "connect-src 'self'; "
    "base-uri 'self'; "
    "form-action 'self'"
)

GENERIC_SERVER_ERROR_MESSAGE = "Unable to process the question right now."


class AskRequest(BaseModel):
    """Request payload for POST /api/ask."""

    question: str
    language: Literal["en", "hi"] = "en"
    api_key: str | None = None


class SourceItem(BaseModel):
    """Flattened, deduplicated citation entry linking directly to a PDF page."""

    section: str
    printed_page: int
    pdf_page: int


class AskResponse(BaseModel):
    """Response payload for POST /api/ask."""

    found: bool
    answer: str
    sources: list[SourceItem]
    language: str
    model_used: str | None = None
    fallback_used: bool = False
    fallback_reason: str | None = None
    latency_ms: float


app = FastAPI(title="Academic Rules Assistant", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "X-Groq-Api-Key"],
)


@app.middleware("http")
async def add_security_headers(request: Request, call_next: Any) -> Any:
    """Attach baseline security headers to every HTTP response."""
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "SAMEORIGIN"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Content-Security-Policy"] = CONTENT_SECURITY_POLICY
    return response


if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _load_manifest_summary() -> tuple[int, list[int]]:
    """Read chunk_count and pending_vision_pages from data/manifest.json safely."""
    manifest_path = DATA_DIR / MANIFEST_FILENAME
    if not manifest_path.is_file():
        return 0, []
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return 0, []
    if not isinstance(data, dict):
        return 0, []

    raw_count = data.get("chunk_count", 0)
    chunk_count = int(raw_count) if isinstance(raw_count, int) and not isinstance(raw_count, bool) else 0

    raw_pending = data.get("pending_vision_pages", [])
    pending_pages: list[int] = []
    if isinstance(raw_pending, list):
        for page in raw_pending:
            if isinstance(page, int) and not isinstance(page, bool):
                pending_pages.append(page)
    return chunk_count, pending_pages


def _flatten_sources(raw_sources: Any) -> list[dict[str, Any]]:
    """Flatten multi-page source chunks into deduplicated per-page citation dicts."""
    if not isinstance(raw_sources, list):
        return []

    flattened: list[dict[str, Any]] = []
    seen: set[tuple[str, int, int]] = set()

    for src in raw_sources:
        if not isinstance(src, dict):
            continue
        section = str(src.get("section") or "Unknown")

        if "printed_page" in src and "pdf_page" in src:
            pp = src["printed_page"]
            pdf_p = src["pdf_page"]
            if (
                isinstance(pp, int)
                and not isinstance(pp, bool)
                and isinstance(pdf_p, int)
                and not isinstance(pdf_p, bool)
            ):
                key = (section, pp, pdf_p)
                if key not in seen:
                    seen.add(key)
                    flattened.append(
                        {"section": section, "printed_page": pp, "pdf_page": pdf_p}
                    )
            continue

        printed_pages = src.get("printed_pages")
        pdf_pages = src.get("pdf_pages")
        if not isinstance(printed_pages, list) or not isinstance(pdf_pages, list):
            continue

        for pp, pdf_p in zip(printed_pages, pdf_pages):
            if (
                isinstance(pp, int)
                and not isinstance(pp, bool)
                and isinstance(pdf_p, int)
                and not isinstance(pdf_p, bool)
            ):
                key = (section, pp, pdf_p)
                if key not in seen:
                    seen.add(key)
                    flattened.append(
                        {"section": section, "printed_page": pp, "pdf_page": pdf_p}
                    )

    return flattened


def _resolve_llm_error_status(message: str, status_code: int | None) -> int:
    """Map an LLMError to an appropriate HTTP status code."""
    if status_code == 401 or "HTTP 401" in message:
        return 401
    if status_code == 429 or "429" in message:
        return 429
    return 502


@app.get("/", include_in_schema=False)
def serve_index() -> Any:
    """Serve the web portal landing page."""
    if not INDEX_HTML_PATH.is_file():
        return JSONResponse(status_code=404, content={"detail": "Portal UI not found."})
    return FileResponse(str(INDEX_HTML_PATH), media_type="text/html")


@app.get("/pdf")
def serve_pdf() -> Any:
    """Serve the academic regulations PDF inline so browsers can jump to #page=N."""
    if not PDF_PATH.is_file():
        return JSONResponse(status_code=404, content={"detail": "Regulations PDF not found."})
    return FileResponse(
        str(PDF_PATH),
        media_type="application/pdf",
        headers={"Content-Disposition": 'inline; filename="KLH_Document.pdf"'},
    )


@app.get("/api/health")
def health_check() -> dict[str, Any]:
    """Return index readiness and configured model names without any secrets."""
    load_project_env()
    chunk_count, pending_vision_pages = _load_manifest_summary()
    return {
        "status": "ok",
        "chunk_count": chunk_count,
        "models": {
            "groq_model": get_optional_env("GROQ_MODEL"),
            "groq_vision_model": get_optional_env("GROQ_VISION_MODEL"),
            "groq_fallback_model": get_optional_env("GROQ_FALLBACK_MODEL"),
            "embed_model": get_optional_env("EMBED_MODEL"),
        },
        "pending_vision_pages": pending_vision_pages,
    }


@app.post("/api/ask", response_model=AskResponse)
def ask_endpoint(
    payload: AskRequest,
    x_groq_api_key: str | None = Header(default=None, alias="X-Groq-Api-Key"),
) -> dict[str, Any]:
    """Answer a student question strictly from the academic regulations PDF."""
    override_raw = x_groq_api_key if x_groq_api_key is not None else payload.api_key
    override_key = override_raw.strip() if isinstance(override_raw, str) and override_raw.strip() else None

    try:
        cleaned_question = validate_question(payload.question)
        if len(cleaned_question) > MAX_QUESTION_LENGTH:
            raise ValueError(f"Question exceeds maximum length of {MAX_QUESTION_LENGTH} characters.")
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=sanitize_error_message(str(exc), override_key or ""),
        ) from None

    if override_key is not None:
        key_provider = lambda: override_key  # noqa: E731
    else:
        key_provider = lambda: default_api_key_provider(allow_prompt=False)  # noqa: E731

    started = time.perf_counter()
    try:
        result = answer_question(
            question=cleaned_question,
            language=payload.language,
            api_key_provider=key_provider,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=sanitize_error_message(str(exc), override_key or ""),
        ) from None
    except LLMError as exc:
        raw_msg = str(exc)
        sanitized = sanitize_error_message(raw_msg, override_key or "")
        http_status = _resolve_llm_error_status(raw_msg, exc.status_code)
        raise HTTPException(status_code=http_status, detail=sanitized) from None
    except Exception as exc:
        logger.error("Unexpected error while handling /api/ask (%s).", type(exc).__name__)
        raise HTTPException(
            status_code=500,
            detail=GENERIC_SERVER_ERROR_MESSAGE,
        ) from None

    latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
    sources = _flatten_sources(result.get("sources", []))

    return {
        "found": bool(result.get("found", False)),
        "answer": str(result.get("answer", "")),
        "sources": sources,
        "language": payload.language,
        "model_used": result.get("model_used"),
        "fallback_used": bool(result.get("fallback_used", False)),
        "fallback_reason": result.get("fallback_reason"),
        "latency_ms": latency_ms,
    }
