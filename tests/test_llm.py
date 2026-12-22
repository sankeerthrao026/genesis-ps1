"""Tests for GroqClient Bearer auth, reasoning suppression, fallback policy, vision limits, and errors."""

from __future__ import annotations

import json
import logging

import httpx
import pytest

from rag.llm import (
    DailyQuotaError,
    GroqClient,
    LLMError,
    MAX_IMAGE_BASE64_BYTES,
    extract_json_object,
    is_json_generation_error,
    strip_reasoning_tags,
)

PRIMARY_MODEL = "test/primary-text-model"
FALLBACK_MODEL = "test/fallback-text-model"
VISION_MODEL = "test/vision-model"


def _fake_key(suffix: str = "testkey1234567890") -> str:
    return "gsk_" + suffix


def _ok_json_response(content: str) -> httpx.Response:
    return httpx.Response(
        200,
        json={"choices": [{"message": {"content": content}}]},
    )


def test_key_sent_in_authorization_header_not_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GROQ_MODEL", PRIMARY_MODEL)
    monkeypatch.delenv("GROQ_FALLBACK_MODEL", raising=False)
    captured: list[httpx.Request] = []
    secret_key = _fake_key("TESTSECRETKEY_1234567890ABCDEFGH")

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return _ok_json_response('{"found": false, "answer": "no", "passages": []}')

    client = GroqClient(
        api_key_provider=lambda: secret_key,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    out = client.generate_json("sys", "usr")
    assert "found" in out
    assert client.last_call_meta == {
        "model_used": PRIMARY_MODEL,
        "fallback_used": False,
        "fallback_reason": None,
        "primary_model": PRIMARY_MODEL,
    }
    assert len(captured) == 1
    req = captured[0]
    assert req.headers.get("authorization") == f"Bearer {secret_key}"
    assert secret_key not in str(req.url)
    assert "key=" not in str(req.url).lower()

    body = json.loads(req.content.decode("utf-8"))
    assert body["model"] == PRIMARY_MODEL
    assert body["response_format"] == {"type": "json_object"}
    assert body["reasoning_format"] == "hidden"
    assert "include_reasoning" not in body


def test_missing_groq_model_raises_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GROQ_MODEL", raising=False)
    client = GroqClient(api_key_provider=lambda: _fake_key())
    with pytest.raises(LLMError, match="GROQ_MODEL"):
        client.generate_json("sys", "usr")


def test_missing_groq_vision_model_raises_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GROQ_VISION_MODEL", raising=False)
    client = GroqClient(api_key_provider=lambda: _fake_key())
    with pytest.raises(LLMError, match="GROQ_VISION_MODEL"):
        client.transcribe_table_image(b"\x89PNG\r\n\x1a\nfake")


def test_reasoning_tags_stripped_from_content() -> None:
    assert (
        strip_reasoning_tags('<think>internal thoughts</think>{"found": true}')
        == '{"found": true}'
    )


def test_429_honors_retry_after_header(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GROQ_MODEL", PRIMARY_MODEL)
    monkeypatch.delenv("GROQ_FALLBACK_MODEL", raising=False)
    calls = {"n": 0}
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(
                429,
                headers={"retry-after": "3.5"},
                json={"error": {"message": "Rate limit reached (RPM)"}},
            )
        if calls["n"] == 2:
            return httpx.Response(503, json={"error": {"message": "Temporary error"}})
        return _ok_json_response('{"found": false, "answer": "ok", "passages": []}')

    client = GroqClient(
        api_key_provider=lambda: _fake_key(),
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        sleep_fn=sleeps.append,
        max_retries=3,
    )
    client.generate_json("sys", "usr")
    assert calls["n"] == 3
    assert sleeps[0] == 3.5
    assert len(sleeps) == 2


def test_daily_quota_error_stops_immediately_without_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GROQ_MODEL", PRIMARY_MODEL)
    monkeypatch.delenv("GROQ_FALLBACK_MODEL", raising=False)
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(
            429,
            json={"error": {"message": "Rate limit reached for requests per day (RPD)"}},
        )

    client = GroqClient(
        api_key_provider=lambda: _fake_key(),
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        max_retries=3,
    )
    with pytest.raises(DailyQuotaError):
        client.generate_json("sys", "usr")
    assert calls["n"] == 1


def test_unavailable_model_fails_clearly_without_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GROQ_MODEL", PRIMARY_MODEL)
    monkeypatch.delenv("GROQ_FALLBACK_MODEL", raising=False)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            404,
            json={"error": {"message": f"The model {PRIMARY_MODEL} does not exist"}},
        )

    client = GroqClient(
        api_key_provider=lambda: _fake_key(),
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        max_retries=2,
    )
    with pytest.raises(LLMError) as exc_info:
        client.generate_json("sys", "usr")
    msg = str(exc_info.value)
    assert PRIMARY_MODEL in msg
    assert "unavailable" in msg.lower()


@pytest.mark.parametrize(
    ("status_code", "error_msg", "expected_reason_fragment"),
    [
        (429, "Rate limit reached for requests per day (RPD)", "daily quota"),
        (429, "Rate limit reached (RPM)", "rate limit"),
        (404, f"The model {PRIMARY_MODEL} does not exist", "model unavailable"),
        (503, "Service temporarily unavailable", "server error"),
    ],
)
def test_text_fallback_triggers_with_warning_and_meta(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    status_code: int,
    error_msg: str,
    expected_reason_fragment: str,
) -> None:
    monkeypatch.setenv("GROQ_MODEL", PRIMARY_MODEL)
    monkeypatch.setenv("GROQ_FALLBACK_MODEL", FALLBACK_MODEL)
    seen_models: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_models.append(body["model"])
        if body["model"] == PRIMARY_MODEL:
            return httpx.Response(status_code, json={"error": {"message": error_msg}})
        return _ok_json_response('{"found": true, "answer": "fallback ok", "passages": []}')

    client = GroqClient(
        api_key_provider=lambda: _fake_key(),
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        sleep_fn=lambda _: None,
        max_retries=1,
    )
    with caplog.at_level(logging.WARNING, logger="rag.llm"):
        result = client.generate_json_with_meta("sys", "usr")

    assert result["model_used"] == FALLBACK_MODEL
    assert result["fallback_used"] is True
    assert expected_reason_fragment in (result["fallback_reason"] or "")
    assert "fallback ok" in result["text"]
    assert client.last_call_meta == {
        "model_used": FALLBACK_MODEL,
        "fallback_used": True,
        "fallback_reason": result["fallback_reason"],
        "primary_model": PRIMARY_MODEL,
    }
    assert FALLBACK_MODEL in seen_models
    assert any(
        record.levelno == logging.WARNING and FALLBACK_MODEL in record.getMessage()
        for record in caplog.records
    )


def test_no_fallback_on_401(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GROQ_MODEL", PRIMARY_MODEL)
    monkeypatch.setenv("GROQ_FALLBACK_MODEL", FALLBACK_MODEL)
    seen_models: list[str] = []
    secret_key = _fake_key("SUPER_SECRET_REJECTED_KEY_999")

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_models.append(body["model"])
        return httpx.Response(401, json={"error": {"message": f"Invalid API Key {secret_key}"}})

    client = GroqClient(
        api_key_provider=lambda: secret_key,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        max_retries=2,
    )
    with pytest.raises(LLMError) as exc_info:
        client.generate_json("sys", "usr")
    msg = str(exc_info.value)
    assert "HTTP 401" in msg
    assert secret_key not in msg
    assert seen_models == [PRIMARY_MODEL]


def test_no_fallback_on_400(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GROQ_MODEL", PRIMARY_MODEL)
    monkeypatch.setenv("GROQ_FALLBACK_MODEL", FALLBACK_MODEL)
    seen_models: list[str] = []
    secret_key = _fake_key("SUPER_SECRET_GROQ_KEY_VALUE")

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_models.append(body["model"])
        return httpx.Response(400, json={"error": {"message": f"Bad request for {secret_key}"}})

    client = GroqClient(
        api_key_provider=lambda: secret_key,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        max_retries=0,
    )
    with pytest.raises(LLMError) as exc_info:
        client.generate_json("sys", "usr")
    msg = str(exc_info.value)
    assert secret_key not in msg
    assert "[REDACTED]" in msg
    assert "Traceback" not in msg
    assert seen_models == [PRIMARY_MODEL]


def test_timeout_raises_sanitized_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GROQ_MODEL", PRIMARY_MODEL)
    secret_key = _fake_key("secret_key_xyz")

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out")

    client = GroqClient(
        api_key_provider=lambda: secret_key,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        sleep_fn=lambda _: None,
        max_retries=1,
    )
    with pytest.raises(LLMError) as exc_info:
        client.generate_json("sys", "usr")
    msg = str(exc_info.value)
    assert "timed out" in msg.lower()
    assert secret_key not in msg
    assert "Traceback" not in msg


def test_transcribe_table_image_request_format(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GROQ_MODEL", PRIMARY_MODEL)
    monkeypatch.setenv("GROQ_VISION_MODEL", VISION_MODEL)
    monkeypatch.setenv("GROQ_FALLBACK_MODEL", FALLBACK_MODEL)
    captured: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content.decode("utf-8")))
        return _ok_json_response("| Grade | Marks |\n| --- | --- |\n| O | 90-100 |")

    client = GroqClient(
        api_key_provider=lambda: _fake_key(),
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    md = client.transcribe_table_image(b"\x89PNG\r\n\x1a\nfake")
    assert "| O | 90-100 |" in md
    body = captured[0]
    assert body["model"] == VISION_MODEL
    assert body["reasoning_format"] == "hidden"
    parts = body["messages"][0]["content"]
    image_parts = [p for p in parts if p["type"] == "image_url"]
    assert len(image_parts) == 1
    assert image_parts[0]["image_url"]["url"].startswith("data:image/png;base64,")


def test_transcribe_table_image_never_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GROQ_MODEL", PRIMARY_MODEL)
    monkeypatch.setenv("GROQ_VISION_MODEL", VISION_MODEL)
    monkeypatch.setenv("GROQ_FALLBACK_MODEL", FALLBACK_MODEL)
    seen_models: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_models.append(body["model"])
        return httpx.Response(
            429,
            json={"error": {"message": "Rate limit reached for requests per day (RPD)"}},
        )

    client = GroqClient(
        api_key_provider=lambda: _fake_key(),
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        sleep_fn=lambda _: None,
        max_retries=1,
    )
    with pytest.raises(DailyQuotaError):
        client.transcribe_table_image(b"\x89PNG\r\n\x1a\nfake")
    assert seen_models == [VISION_MODEL]


def test_transcribe_table_image_rejects_oversized_base64(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GROQ_VISION_MODEL", VISION_MODEL)
    oversized_png = b"\x00" * (MAX_IMAGE_BASE64_BYTES + 10)
    client = GroqClient(api_key_provider=lambda: _fake_key())
    with pytest.raises(LLMError, match="4 MB"):
        client.transcribe_table_image(oversized_png)


def test_is_json_generation_error_helper() -> None:
    assert is_json_generation_error(
        LLMError("Groq API error (HTTP 400): Failed to generate JSON.", status_code=400)
    )
    assert is_json_generation_error(
        LLMError("groq api error (http 400): failed to generate json: bad syntax", status_code=400)
    )
    assert is_json_generation_error(
        LLMError("Groq API error (HTTP 400): Failed to validate JSON.", status_code=400)
    )
    assert is_json_generation_error(
        LLMError("groq api error (http 400): failed to validate json: schema mismatch", status_code=400)
    )
    assert not is_json_generation_error(
        LLMError("Groq API error (HTTP 400): Invalid image URL.", status_code=400)
    )
    assert not is_json_generation_error(
        LLMError("Groq API rejected the API key (HTTP 401).", status_code=401)
    )
    assert not is_json_generation_error(
        LLMError("Failed to generate JSON", status_code=500)
    )
    assert not is_json_generation_error(ValueError("Failed to generate JSON"))


def test_extract_json_object_handles_fences_and_wrapped_text() -> None:
    fenced = '```json\n{"found": true, "answer": "85%", "passages": [1]}\n```'
    assert json.loads(extract_json_object(fenced) or "") == {
        "found": True,
        "answer": "85%",
        "passages": [1],
    }

    wrapped = (
        '<think>checking</think>Here is the result:\n'
        '{"found": true, "answer": "ok", "passages": [2]}\nHope this helps.'
    )
    assert json.loads(extract_json_object(wrapped) or "") == {
        "found": True,
        "answer": "ok",
        "passages": [2],
    }

    assert extract_json_object("no json object here") is None
    assert extract_json_object("[1, 2, 3]") is None
    assert extract_json_object("{invalid json}") is None


def test_generate_text_with_meta_omits_response_format(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GROQ_MODEL", PRIMARY_MODEL)
    monkeypatch.delenv("GROQ_FALLBACK_MODEL", raising=False)
    captured: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content.decode("utf-8")))
        return _ok_json_response("Plain text output")

    client = GroqClient(
        api_key_provider=lambda: _fake_key(),
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    result = client.generate_text_with_meta("sys", "usr", temperature=0.0)
    assert result == {
        "text": "Plain text output",
        "model_used": PRIMARY_MODEL,
        "fallback_used": False,
        "fallback_reason": None,
    }
    assert len(captured) == 1
    assert "response_format" not in captured[0]
    assert captured[0]["reasoning_format"] == "hidden"
