"""API tests for the Phase 2 FastAPI portal backend using mocked answer_question."""

from __future__ import annotations

from typing import Any
from unittest.mock import patch

from fastapi.testclient import TestClient

import app as portal_app
from rag.llm import LLMError

client = TestClient(portal_app.app)


def test_health_endpoint_no_secrets() -> None:
    response = client.get("/api/health")
    assert response.status_code == 200
    body = response.json()

    assert body["status"] == "ok"
    assert isinstance(body["chunk_count"], int)
    assert body["chunk_count"] >= 0
    assert set(body["models"].keys()) == {
        "groq_model",
        "groq_vision_model",
        "groq_fallback_model",
        "embed_model",
    }
    assert isinstance(body["pending_vision_pages"], list)

    serialized = response.text
    assert "api_key" not in serialized.lower()
    assert "gsk_" not in serialized

    assert response.headers.get("x-content-type-options") == "nosniff"
    assert response.headers.get("x-frame-options") == "SAMEORIGIN"
    assert response.headers.get("referrer-policy") == "no-referrer"
    assert "content-security-policy" in {k.lower() for k in response.headers.keys()}


def test_pdf_endpoint_inline_headers() -> None:
    response = client.get("/pdf")
    assert response.status_code == 200
    assert response.headers.get("content-type", "").startswith("application/pdf")
    disposition = response.headers.get("content-disposition", "")
    assert "inline" in disposition.lower()
    assert "KLH_Document.pdf" in disposition
    assert response.content.startswith(b"%PDF")


def test_ask_happy_path_english_and_flattened_citations() -> None:
    captured: dict[str, Any] = {}

    def fake_answer_question(
        *,
        question: str,
        language: str = "en",
        api_key_provider: Any = None,
    ) -> dict[str, Any]:
        captured["question"] = question
        captured["language"] = language
        captured["has_provider"] = callable(api_key_provider)
        return {
            "found": True,
            "answer": "Minimum attendance is 75%.",
            "sources": [
                {
                    "passage": 1,
                    "section": "Attendance",
                    "printed_pages": [10, 11],
                    "pdf_pages": [9, 10],
                },
                {
                    "passage": 2,
                    "section": "Attendance",
                    "printed_pages": [11],
                    "pdf_pages": [10],
                },
            ],
            "model_used": "mock-model",
            "fallback_used": False,
            "fallback_reason": None,
        }

    with patch.object(portal_app, "answer_question", side_effect=fake_answer_question):
        response = client.post(
            "/api/ask",
            json={"question": "What is the minimum attendance?", "language": "en"},
        )

    assert response.status_code == 200
    assert captured["question"] == "What is the minimum attendance?"
    assert captured["language"] == "en"
    assert captured["has_provider"] is True

    body = response.json()
    assert body["found"] is True
    assert body["answer"] == "Minimum attendance is 75%."
    assert body["language"] == "en"
    assert body["model_used"] == "mock-model"
    assert body["fallback_used"] is False
    assert body["fallback_reason"] is None
    assert isinstance(body["latency_ms"], (int, float))
    assert body["latency_ms"] >= 0
    assert body["sources"] == [
        {"section": "Attendance", "printed_page": 10, "pdf_page": 9},
        {"section": "Attendance", "printed_page": 11, "pdf_page": 10},
    ]


def test_ask_happy_path_hindi() -> None:
    def fake_answer_question(
        *,
        question: str,
        language: str = "en",
        api_key_provider: Any = None,
    ) -> dict[str, Any]:
        return {
            "found": True,
            "answer": "न्यूनतम उपस्थिति 75% है।",
            "sources": [
                {
                    "passage": 1,
                    "section": "Attendance",
                    "printed_pages": [10],
                    "pdf_pages": [9],
                }
            ],
            "model_used": "mock-model",
            "fallback_used": False,
            "fallback_reason": None,
        }

    with patch.object(portal_app, "answer_question", side_effect=fake_answer_question):
        response = client.post(
            "/api/ask",
            json={"question": "न्यूनतम उपस्थिति क्या है?", "language": "hi"},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["found"] is True
    assert body["language"] == "hi"
    assert body["sources"] == [
        {"section": "Attendance", "printed_page": 10, "pdf_page": 9}
    ]
    assert isinstance(body["latency_ms"], (int, float))


def test_ask_rejects_empty_and_overlong_questions() -> None:
    empty_resp = client.post("/api/ask", json={"question": "   "})
    assert empty_resp.status_code == 400

    long_resp = client.post("/api/ask", json={"question": "x" * 501})
    assert long_resp.status_code == 400


def test_ask_rejects_invalid_language() -> None:
    response = client.post(
        "/api/ask",
        json={"question": "Minimum attendance?", "language": "fr"},
    )
    assert response.status_code == 422


def test_ask_api_key_override_body_and_header_precedence() -> None:
    seen_keys: list[str] = []

    def fake_answer_question(
        *,
        question: str,
        language: str = "en",
        api_key_provider: Any = None,
    ) -> dict[str, Any]:
        seen_keys.append(api_key_provider())
        return {
            "found": True,
            "answer": "Mocked answer.",
            "sources": [],
            "model_used": "mock-model",
            "fallback_used": False,
            "fallback_reason": None,
        }

    body_key = "gsk_" + "fake_body_key_123"
    header_key = "gsk_" + "fake_header_key_456"

    with patch.object(portal_app, "answer_question", side_effect=fake_answer_question):
        resp_body = client.post(
            "/api/ask",
            json={"question": "Attendance rule?", "api_key": body_key},
        )
        resp_header = client.post(
            "/api/ask",
            json={"question": "Attendance rule?", "api_key": body_key},
            headers={"X-Groq-Api-Key": header_key},
        )

    assert resp_body.status_code == 200
    assert resp_header.status_code == 200
    assert seen_keys == [body_key, header_key]
    assert body_key not in resp_body.text
    assert header_key not in resp_header.text
    assert "gsk_" not in resp_body.text
    assert "gsk_" not in resp_header.text


def test_ask_sanitized_llm_and_server_errors() -> None:
    secret_key = "gsk_" + "secret_should_never_leak_999"

    with patch.object(
        portal_app,
        "answer_question",
        side_effect=LLMError(
            f"Groq API rejected the API key (HTTP 401) using {secret_key}",
            status_code=401,
        ),
    ):
        resp_401 = client.post(
            "/api/ask",
            json={"question": "Attendance?"},
            headers={"X-Groq-Api-Key": secret_key},
        )
    assert resp_401.status_code == 401
    assert secret_key not in resp_401.text
    assert "gsk_" not in resp_401.text
    assert "Traceback" not in resp_401.text

    with patch.object(
        portal_app,
        "answer_question",
        side_effect=LLMError(f"Groq API error (HTTP 429) for {secret_key}", status_code=429),
    ):
        resp_429 = client.post("/api/ask", json={"question": "Attendance?"})
    assert resp_429.status_code == 429
    assert secret_key not in resp_429.text

    with patch.object(
        portal_app,
        "answer_question",
        side_effect=LLMError(f"Groq API transport error with {secret_key}"),
    ):
        resp_502 = client.post("/api/ask", json={"question": "Attendance?"})
    assert resp_502.status_code == 502
    assert secret_key not in resp_502.text
    assert "Traceback" not in resp_502.text

    with patch.object(
        portal_app,
        "answer_question",
        side_effect=RuntimeError(f"boom {secret_key}"),
    ):
        resp_500 = client.post("/api/ask", json={"question": "Attendance?"})
    assert resp_500.status_code == 500
    assert resp_500.json() == {"detail": "Unable to process the question right now."}
    assert secret_key not in resp_500.text
    assert "Traceback" not in resp_500.text
