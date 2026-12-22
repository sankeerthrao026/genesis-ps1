"""Tests for evals/run.py point checking, citation checks, daily quota stop, and resume."""

from __future__ import annotations

import json
from pathlib import Path

from evals.run import (
    check_expected_points,
    evaluate_citations,
    is_daily_quota_error,
    run_full_eval,
)
from rag.llm import DailyQuotaError


def test_check_expected_points_requires_all_points() -> None:
    ans = "Minimum attendance is 85% and Principal, College of Engineering may grant condonation."
    checks = check_expected_points(ans, ["85%", "Principal, College of Engineering", "condonation fee"])
    assert checks[0]["matched"] is True
    assert checks[1]["matched"] is True
    assert checks[2]["matched"] is False
    assert "fee" in checks[2]["missing_tokens"]


def test_evaluate_citations_reports_missing_and_extra() -> None:
    res = evaluate_citations([12, 28], [12, 13])
    assert res["missing_pages"] == [13]
    assert res["extra_pages"] == [28]
    assert res["all_expected_cited"] is False
    assert res["exact_page_match"] is False


def test_daily_quota_detection() -> None:
    assert is_daily_quota_error("Groq daily quota reached (HTTP 429): requests per day (RPD)") is True
    assert is_daily_quota_error("HTTP 429: tokens per day (TPD) limit reached") is True
    assert is_daily_quota_error("HTTP 429: Rate limit per minute exceeded") is False


def test_eval_stops_on_daily_quota_and_resumes(tmp_path: Path) -> None:
    chunks = [
        {"id": "c1", "section": "Attendance", "text": "85% attendance is required.", "printed_pages": [12], "pdf_pages": [11]},
    ]
    cases = [
        {"id": "T1", "type": "required", "question": "Attendance rule?", "expected_points": ["85%"], "printed_pages": [12]},
        {"id": "T2", "type": "required", "question": "Attendance again?", "expected_points": ["85%"], "printed_pages": [12]},
        {"id": "T3", "type": "required", "question": "Third check?", "expected_points": ["85%"], "printed_pages": [12]},
    ]

    class FakeEmbed:
        embed_model = "fake-local"

        def embed_texts(self, texts: list[str]) -> list[list[float]]:
            return [[1.0, 0.0] for _ in texts]

        def embed_query(self, query: str) -> list[float]:
            return [1.0, 0.0]

    class QuotaMock:
        model = "qwen/qwen3.8-27b"

        def __init__(self, fail_on_call: int | None) -> None:
            self.fail_on_call = fail_on_call
            self.gen_calls = 0

        def generate_json(self, system_instruction: str, user_prompt: str, temperature: float = 0.0) -> str:
            self.gen_calls += 1
            if self.fail_on_call == self.gen_calls:
                raise DailyQuotaError("Groq daily quota reached (HTTP 429): RPD limit exceeded")
            return json.dumps({"found": True, "answer": "85% attendance is required.", "passages": [1]})

        def transcribe_table_image(self, png_bytes: bytes, prompt: str | None = None) -> str:
            return ""

    first = run_full_eval(
        top_k=1,
        client=QuotaMock(fail_on_call=2),
        chunks=chunks,
        cases=cases,
        delay=0.0,
        results_dir=tmp_path,
        data_dir=tmp_path / "data",
        embed_backend=FakeEmbed(),
    )
    assert first["stopped_reason"] is not None
    statuses = {r["id"]: r["status"] for r in first["records"]}
    assert statuses == {"T1": "COMPLETED", "T2": "ERROR", "T3": "NOT RUN"}

    resume_client = QuotaMock(fail_on_call=None)
    second = run_full_eval(
        top_k=1,
        resume_path=Path(first["json_path"]),
        client=resume_client,
        chunks=chunks,
        cases=cases,
        delay=0.0,
        results_dir=tmp_path,
        data_dir=tmp_path / "data",
        embed_backend=FakeEmbed(),
    )
    assert second["stopped_reason"] is None
    assert resume_client.gen_calls == 2
    statuses2 = {r["id"]: r["status"] for r in second["records"]}
    assert statuses2 == {"T1": "COMPLETED", "T2": "COMPLETED", "T3": "COMPLETED"}


def test_run_full_eval_filters_by_case_ids(tmp_path: Path) -> None:
    chunks = [
        {"id": "c1", "section": "Attendance", "text": "85% attendance is required.", "printed_pages": [12], "pdf_pages": [11]},
    ]
    cases = [
        {"id": "Q1", "type": "required", "question": "Attendance?", "expected_points": ["85%"], "printed_pages": [12]},
        {"id": "Q2", "type": "required", "question": "Condonation?", "expected_points": ["85%"], "printed_pages": [12]},
    ]

    class FakeEmbed:
        embed_model = "fake-local"

        def embed_texts(self, texts: list[str]) -> list[list[float]]:
            return [[1.0, 0.0] for _ in texts]

        def embed_query(self, query: str) -> list[float]:
            return [1.0, 0.0]

    class OkMock:
        model = "mock-primary"

        def generate_json(self, system_instruction: str, user_prompt: str, temperature: float = 0.0) -> str:
            return json.dumps({"found": True, "answer": "85% attendance is required.", "passages": [1]})

        def transcribe_table_image(self, png_bytes: bytes, prompt: str | None = None) -> str:
            return ""

    res = run_full_eval(
        top_k=1,
        client=OkMock(),
        chunks=chunks,
        cases=cases,
        delay=0.0,
        results_dir=tmp_path,
        data_dir=tmp_path / "data",
        embed_backend=FakeEmbed(),
        case_ids=["Q2"],
    )
    assert [r["id"] for r in res["records"]] == ["Q2"]
