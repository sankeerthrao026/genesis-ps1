"""Tests for strict JSON parsing, citation resolution, and refusal handling."""

from __future__ import annotations

import json

import pytest

from rag.answer import (
    NOT_AVAILABLE_MESSAGE,
    NOT_AVAILABLE_MESSAGE_HI,
    answer_question,
    answer_question_with_debug,
    parse_and_verify_response,
    strip_passage_references,
)
from rag.llm import LLMError

PASSAGES = [
    {
        "id": "chunk_0001",
        "section": "Attendance requirements leading to promotion",
        "text": "Minimum Attendance: 85% attendance is required for course promotion and appearing for the semester-end exam.",
        "printed_pages": [12],
        "pdf_pages": [11],
    },
    {
        "id": "chunk_0002",
        "section": "Credit Limits",
        "text": "The maximum credit load per semester is 30.",
        "printed_pages": [6],
        "pdf_pages": [5],
    },
]


class MockGenClient:
    model = "qwen/qwen3.8-27b"

    def __init__(self, raw_json: str) -> None:
        self.raw_json = raw_json

    def generate_json(self, system_instruction: str, user_prompt: str, temperature: float = 0.0) -> str:
        return self.raw_json

    def transcribe_table_image(self, png_bytes: bytes, prompt: str | None = None) -> str:
        return ""


def test_valid_response_maps_passages_to_metadata() -> None:
    raw = json.dumps({"found": True, "answer": "85% is required for both.", "passages": [1, 1]})
    parsed = parse_and_verify_response(raw, PASSAGES)
    assert parsed["found"] is True
    assert parsed["answer"] == "85% is required for both."
    assert len(parsed["sources"]) == 1
    assert parsed["sources"][0]["section"] == "Attendance requirements leading to promotion"
    assert parsed["sources"][0]["printed_pages"] == [12]
    assert parsed["sources"][0]["pdf_pages"] == [11]


def test_invalid_source_index_forces_refusal() -> None:
    raw = json.dumps({"found": True, "answer": "Invented rule.", "passages": [99, 0, -1, "1", True]})
    parsed = parse_and_verify_response(raw, PASSAGES)
    assert parsed["found"] is False
    assert parsed["answer"] == NOT_AVAILABLE_MESSAGE
    assert parsed["sources"] == []


def test_empty_sources_forces_refusal() -> None:
    raw = json.dumps({"found": True, "answer": "Unsupported claim.", "passages": []})
    parsed = parse_and_verify_response(raw, PASSAGES)
    assert parsed["found"] is False
    assert parsed["answer"] == NOT_AVAILABLE_MESSAGE
    assert parsed["sources"] == []


def test_malformed_json_rejected() -> None:
    with pytest.raises(ValueError):
        parse_and_verify_response("not valid json {", PASSAGES)


def test_answer_strips_think_tags_before_json_parse() -> None:
    raw = '<think>checking passage 1</think>{"found": true, "answer": "85% is required.", "passages": [1]}'
    parsed = parse_and_verify_response(raw, PASSAGES)
    assert parsed["found"] is True
    assert "<think>" not in parsed["answer"]


def test_answer_question_end_to_end_with_mock() -> None:
    mock = MockGenClient(json.dumps({"found": True, "answer": "85% attendance is required.", "passages": [1]}))
    res = answer_question(
        "What is the minimum attendance?",
        llm_client=mock,
        chunks=PASSAGES,
        use_embeddings=False,
    )
    assert res["found"] is True
    assert res["sources"][0]["printed_pages"] == [12]


class FailingGenClient:
    model = "test/primary-text-model"

    def __init__(self, error: Exception) -> None:
        self.error = error

    def generate_json(self, system_instruction: str, user_prompt: str, temperature: float = 0.0) -> str:
        raise self.error

    def transcribe_table_image(self, png_bytes: bytes, prompt: str | None = None) -> str:
        return ""


def test_http_400_json_generation_failure_returns_refusal() -> None:
    mock = FailingGenClient(
        LLMError("Groq API error (HTTP 400): Failed to generate JSON.", status_code=400)
    )
    res = answer_question(
        "What is the minimum attendance?",
        llm_client=mock,
        chunks=PASSAGES,
        use_embeddings=False,
    )
    assert res == {
        "found": False,
        "answer": NOT_AVAILABLE_MESSAGE,
        "sources": [],
        "language": "en",
        "model_used": "test/primary-text-model",
        "fallback_used": False,
        "fallback_reason": None,
    }


def test_http_400_json_generation_failure_debug_returns_refusal_with_meta() -> None:
    mock = FailingGenClient(
        LLMError("Groq API error (HTTP 400): failed to generate json.", status_code=400)
    )
    res = answer_question_with_debug(
        "What is the minimum attendance?",
        llm_client=mock,
        chunks=PASSAGES,
        use_embeddings=False,
    )
    assert res["found"] is False
    assert res["answer"] == NOT_AVAILABLE_MESSAGE
    assert res["sources"] == []
    assert res["model_used"] == "test/primary-text-model"
    assert res["fallback_used"] is False
    assert res["fallback_reason"] is None
    assert "retrieval_mode" in res
    assert "retrieval_warning" in res
    assert "vision_warnings" in res
    assert isinstance(res["retrieved_passages"], list)
    assert len(res["retrieved_passages"]) >= 1


@pytest.mark.parametrize(
    "error",
    [
        LLMError("Groq API error (HTTP 400): Invalid image format.", status_code=400),
        LLMError("Groq API rejected the API key (HTTP 401).", status_code=401),
    ],
)
def test_other_http_400_and_401_still_raise(error: LLMError) -> None:
    mock = FailingGenClient(error)
    with pytest.raises(LLMError) as exc_info:
        answer_question(
            "What is the minimum attendance?",
            llm_client=mock,
            chunks=PASSAGES,
            use_embeddings=False,
        )
    assert exc_info.value is error
    with pytest.raises(LLMError) as exc_info_debug:
        answer_question_with_debug(
            "What is the minimum attendance?",
            llm_client=mock,
            chunks=PASSAGES,
            use_embeddings=False,
        )
    assert exc_info_debug.value is error


class RetryMockGenClient:
    model = "test/primary-text-model"

    def __init__(self, json_error: Exception, retry_text: str) -> None:
        self.json_error = json_error
        self.retry_text = retry_text
        self.text_calls = 0

    def generate_json_with_meta(
        self, system_instruction: str, user_prompt: str, temperature: float = 0.0
    ) -> dict:
        raise self.json_error

    def generate_text_with_meta(
        self, system_instruction: str, user_prompt: str, temperature: float = 0.0
    ) -> dict:
        self.text_calls += 1
        return {
            "text": self.retry_text,
            "model_used": self.model,
            "fallback_used": False,
            "fallback_reason": None,
        }

    def transcribe_table_image(self, png_bytes: bytes, prompt: str | None = None) -> str:
        return ""


def test_http_400_json_validation_retries_once_and_extracts_json() -> None:
    mock = RetryMockGenClient(
        LLMError("Groq API error (HTTP 400): Failed to validate JSON.", status_code=400),
        '<think>ok</think>```json\n{"found": true, "answer": "85% is required (Passage 1).", "passages": [1]}\n```',
    )
    res = answer_question(
        "What is the minimum attendance?",
        llm_client=mock,
        chunks=PASSAGES,
        use_embeddings=False,
    )
    assert mock.text_calls == 1
    assert res["found"] is True
    assert res["answer"] == "85% is required."
    assert res["language"] == "en"
    assert res["sources"][0]["printed_pages"] == [12]


def test_http_400_json_validation_retry_falls_back_to_refusal_when_extraction_fails() -> None:
    mock = RetryMockGenClient(
        LLMError("Groq API error (HTTP 400): Failed to validate JSON.", status_code=400),
        "Sorry, I could not format that as JSON.",
    )
    res = answer_question(
        "What is the minimum attendance?",
        llm_client=mock,
        chunks=PASSAGES,
        use_embeddings=False,
    )
    assert mock.text_calls == 1
    assert res["found"] is False
    assert res["answer"] == NOT_AVAILABLE_MESSAGE
    assert res["sources"] == []
    assert res["language"] == "en"


def test_strip_passage_references_cleans_parenthetical_and_inline() -> None:
    assert strip_passage_references("Minimum attendance is 85% (Passage 1).") == "Minimum attendance is 85%."
    assert (
        strip_passage_references("Both rules apply (Passages 1 and 2).")
        == "Both rules apply."
    )
    assert (
        strip_passage_references("Fee is Rs. 1000 (as per Passage 2) for revaluation.")
        == "Fee is Rs. 1000 for revaluation."
    )
    assert (
        strip_passage_references("Details are noted (Passage 1, Passage 2) clearly.")
        == "Details are noted clearly."
    )
    assert (
        strip_passage_references("As stated in Passage 1, 85% attendance is mandatory.")
        == ", 85% attendance is mandatory."
        or "Passage" not in strip_passage_references("As stated in Passage 1, 85% attendance is mandatory.")
    )
    assert "Passage" not in strip_passage_references("Attendance is 85% per Passage 1.")


def test_unsupported_language_raises_value_error() -> None:
    mock = MockGenClient(json.dumps({"found": False, "answer": NOT_AVAILABLE_MESSAGE, "passages": []}))
    with pytest.raises(ValueError, match="Unsupported language"):
        answer_question("attendance?", llm_client=mock, chunks=PASSAGES, use_embeddings=False, language="fr")
    with pytest.raises(ValueError, match="Unsupported language"):
        answer_question_with_debug("attendance?", llm_client=mock, chunks=PASSAGES, use_embeddings=False, language="te")


class HindiMockGenClient:
    model = "test/primary-text-model"

    def __init__(self, rag_json: str, en_question: str, hi_answer: str) -> None:
        self.rag_json = rag_json
        self.en_question = en_question
        self.hi_answer = hi_answer
        self.text_prompts: list[str] = []

    def generate_json_with_meta(
        self, system_instruction: str, user_prompt: str, temperature: float = 0.0
    ) -> dict:
        return {
            "text": self.rag_json,
            "model_used": self.model,
            "fallback_used": False,
            "fallback_reason": None,
        }

    def generate_text_with_meta(
        self, system_instruction: str, user_prompt: str, temperature: float = 0.0
    ) -> dict:
        self.text_prompts.append(user_prompt)
        if "<question>" in user_prompt:
            text = self.en_question
        else:
            text = self.hi_answer
        return {
            "text": text,
            "model_used": self.model,
            "fallback_used": False,
            "fallback_reason": None,
        }

    def transcribe_table_image(self, png_bytes: bytes, prompt: str | None = None) -> str:
        return ""


def test_hindi_pipeline_found_true_preserves_tokens_and_citations() -> None:
    rag_payload = json.dumps({
        "found": True,
        "answer": "Minimum attendance is 85%, grade O requires 90%, CGPA is required, fee Rs. 1000 (Passage 1).",
        "passages": [1],
    })
    hi_translation = (
        "न्यूनतम उपस्थिति 85% है, ग्रेड O के लिए 90% आवश्यक है, CGPA अनिवार्य है, "
        "शुल्क Rs. 1000 है (Passage 1)।"
    )
    mock = HindiMockGenClient(
        rag_json=rag_payload,
        en_question="What is the minimum attendance?",
        hi_answer=hi_translation,
    )
    res = answer_question(
        "न्यूनतम उपस्थिति कितनी है?",
        llm_client=mock,
        chunks=PASSAGES,
        use_embeddings=False,
        language="hi",
    )
    assert res["found"] is True
    assert res["language"] == "hi"
    assert "85%" in res["answer"]
    assert "90%" in res["answer"]
    assert "O" in res["answer"]
    assert "CGPA" in res["answer"]
    assert "Rs. 1000" in res["answer"]
    assert "Passage 1" not in res["answer"]
    assert res["sources"][0]["printed_pages"] == [12]
    assert len(mock.text_prompts) == 2


def test_hindi_pipeline_found_false_returns_hindi_refusal() -> None:
    rag_payload = json.dumps({
        "found": False,
        "answer": NOT_AVAILABLE_MESSAGE,
        "passages": [],
    })
    mock = HindiMockGenClient(
        rag_json=rag_payload,
        en_question="What is the hostel curfew time?",
        hi_answer="SHOULD NOT BE CALLED",
    )
    res = answer_question_with_debug(
        "हॉस्टल कर्फ्यू समय क्या है?",
        llm_client=mock,
        chunks=PASSAGES,
        use_embeddings=False,
        language="hi",
    )
    assert res["found"] is False
    assert res["language"] == "hi"
    assert res["answer"] == NOT_AVAILABLE_MESSAGE_HI
    assert res["sources"] == []
    assert len(mock.text_prompts) == 1
