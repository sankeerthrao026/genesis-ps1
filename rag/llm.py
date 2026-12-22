"""Groq API REST client with Bearer header auth, timeouts, retry-after, and explicit fallback.

Security and correctness invariants:
- Groq is the ONLY LLM provider.
- API key is sent strictly in `Authorization: Bearer <key>`, never in URLs.
- Model names are read exclusively from `rag.env` (`GROQ_MODEL`, `GROQ_VISION_MODEL`,
  `GROQ_FALLBACK_MODEL`) with zero hard-coded model IDs.
- Missing/empty `GROQ_MODEL` or `GROQ_VISION_MODEL` raises a clear `LLMError`.
- Reasoning output is suppressed with `reasoning_format: "hidden"` and `<think>` tags are
  stripped defensively.
- HTTP 429 honors the `retry-after` header (bounded); daily quota raises `DailyQuotaError`.
- `generate_json` / `generate_json_with_meta` may fall back to `GROQ_FALLBACK_MODEL` ONLY on
  rate limit (429 / DailyQuotaError) or unavailability (404 / decommissioned / 5xx after retries),
  always logging a clear WARNING and recording outcome metadata. Never falls back on 401 or 400.
- `transcribe_table_image` strictly uses `GROQ_VISION_MODEL`, sends 1 image/request, enforces
  the 4 MB base64 cap, and NEVER falls back to `GROQ_FALLBACK_MODEL`.
- Errors are sanitized so API keys (`gsk_...`) and stack traces never leak.
"""

from __future__ import annotations

import base64
import getpass
import json
import logging
import random
import re
import time
from typing import Any, Callable

import httpx

from rag.env import (
    get_groq_fallback_model,
    get_groq_model,
    get_groq_vision_model,
    is_placeholder_or_empty_key,
    load_project_env,
    read_groq_api_key_from_env,
)

logger = logging.getLogger(__name__)

GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_TIMEOUT_SECONDS = 45.0
DEFAULT_MAX_RETRIES = 3
MAX_RETRY_AFTER_SECONDS = 65.0
# Groq base64 image limit: 4 MB max per image; 1 image per request.
MAX_IMAGE_BASE64_BYTES = 4 * 1024 * 1024
RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
SERVER_ERROR_STATUS_CODES = frozenset({500, 502, 503, 504})

THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
DAILY_LIMIT_RE = re.compile(
    r"(per\s*day|daily\s+limit|requests\s+per\s+day|tokens\s+per\s+day|\brpd\b|\btpd\b)",
    re.IGNORECASE,
)
MODEL_UNAVAILABLE_RE = re.compile(
    r"(model[_\s]*(not[_\s]*found|decommissioned|unavailable|does not exist)|invalid model)",
    re.IGNORECASE,
)

KeyProvider = Callable[[], str]


class LLMError(RuntimeError):
    """Sanitized exception raised on Groq API configuration or transport errors."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        fallback_reason: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.fallback_reason = fallback_reason


class DailyQuotaError(LLMError):
    """Raised when Groq reports a daily request or token limit (RPD/TPD)."""


def is_json_generation_error(exc: BaseException) -> bool:
    """Return True if an error is a Groq HTTP 400 JSON-mode generation or validation failure."""
    if not isinstance(exc, LLMError) or exc.status_code != 400:
        return False
    msg = str(exc).lower()
    return "failed to generate json" in msg or "failed to validate json" in msg


def has_configured_api_key() -> bool:
    """Return True if a non-empty, non-placeholder GROQ_API_KEY is available in env."""
    load_project_env()
    return read_groq_api_key_from_env() is not None


def default_api_key_provider(allow_prompt: bool = True) -> str:
    """Resolve GROQ_API_KEY from `.env`/env, falling back to hidden terminal input."""
    load_project_env()
    env_key = read_groq_api_key_from_env()
    if env_key:
        return env_key
    if not allow_prompt:
        raise LLMError("GROQ_API_KEY is not configured (unset or still set to placeholder).")
    prompted = getpass.getpass("Enter GROQ_API_KEY (input hidden): ").strip()
    if is_placeholder_or_empty_key(prompted):
        raise LLMError("No valid API key was provided.")
    return prompted


def sanitize_error_message(message: str, api_key: str = "") -> str:
    """Strip API keys (`gsk_...` and exact key value) and newlines from error text."""
    cleaned = message.replace("\r", " ").replace("\n", " ").strip()
    if api_key:
        cleaned = cleaned.replace(api_key, "[REDACTED]")
    cleaned = re.sub(r"gsk_[0-9A-Za-z_\-]+", "[REDACTED]", cleaned)
    if len(cleaned) > 320:
        cleaned = cleaned[:317] + "..."
    return cleaned


def strip_reasoning_tags(text: str) -> str:
    """Defensively strip any `<think>...</think>` blocks from model text output."""
    return THINK_BLOCK_RE.sub("", text).strip()


def extract_json_object(text: str) -> str | None:
    """Strip `<think>` tags and markdown fences, returning the outermost valid JSON object string."""
    cleaned = strip_reasoning_tags(text)
    if not cleaned:
        return None
    if cleaned.startswith("```"):
        cleaned = CODE_FENCE_RE.sub("", cleaned).strip()
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return cleaned
    except ValueError:
        pass
    first = cleaned.find("{")
    last = cleaned.rfind("}")
    if 0 <= first < last:
        candidate = cleaned[first : last + 1]
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return candidate
        except ValueError:
            return None
    return None


def _parse_retry_after(response: httpx.Response) -> float | None:
    """Parse numeric `retry-after` header value if present and valid."""
    raw = response.headers.get("retry-after") or response.headers.get("Retry-After")
    if not raw:
        return None
    try:
        seconds = float(raw.strip())
    except ValueError:
        return None
    if seconds < 0:
        return None
    return min(seconds, MAX_RETRY_AFTER_SECONDS)


def _is_daily_limit_error(detail: str) -> bool:
    """Return True if a Groq 429 error detail indicates a daily RPD/TPD limit."""
    return bool(DAILY_LIMIT_RE.search(detail))


def _extract_api_error_detail(response: httpx.Response, api_key: str) -> str:
    """Extract a short sanitized error message from a Groq error response."""
    try:
        body = response.json()
        if isinstance(body, dict) and isinstance(body.get("error"), dict):
            msg = str(body["error"].get("message", "Request failed."))
            return sanitize_error_message(msg, api_key)
    except ValueError:
        pass
    return sanitize_error_message(response.reason_phrase or "Request failed.", api_key)


class GroqClient:
    """Minimal synchronous Groq chat-completions REST client using httpx."""

    def __init__(
        self,
        api_key_provider: KeyProvider | None = None,
        model: str | None = None,
        vision_model: str | None = None,
        fallback_model: str | None = None,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        max_retries: int = DEFAULT_MAX_RETRIES,
        http_client: httpx.Client | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self._key_provider = api_key_provider or default_api_key_provider
        self._cached_key: str | None = None
        self._model_override = model.strip() if model is not None else None
        self._vision_model_override = vision_model.strip() if vision_model is not None else None
        self._fallback_model_override = fallback_model.strip() if fallback_model is not None else None
        self.timeout = timeout
        self.max_retries = max_retries
        self._external_client = http_client
        self._sleep = sleep_fn
        self.last_call_meta: dict[str, Any] | None = None

    @property
    def model(self) -> str:
        """Configured primary text model (override or `GROQ_MODEL` env value)."""
        if self._model_override is not None:
            return self._model_override
        try:
            return (get_groq_model() or "").strip()
        except ValueError:
            return ""

    @property
    def vision_model(self) -> str:
        """Configured vision model (override or `GROQ_VISION_MODEL` env value)."""
        if self._vision_model_override is not None:
            return self._vision_model_override
        try:
            return (get_groq_vision_model() or "").strip()
        except ValueError:
            return ""

    @property
    def fallback_model(self) -> str | None:
        """Configured text fallback model (override or `GROQ_FALLBACK_MODEL` env value)."""
        if self._fallback_model_override is not None:
            return self._fallback_model_override or None
        try:
            return (get_groq_fallback_model() or "").strip() or None
        except ValueError:
            return None

    def _resolve_model(self) -> str:
        """Return primary text model or raise a clear LLMError if unset/empty."""
        if self._model_override is not None:
            model = self._model_override
        else:
            try:
                model = (get_groq_model() or "").strip()
            except ValueError as exc:
                raise LLMError(str(exc)) from None
        if not model:
            raise LLMError(
                "GROQ_MODEL is not configured (unset or empty). Set GROQ_MODEL in .env."
            )
        return model

    def _resolve_vision_model(self) -> str:
        """Return vision model or raise a clear LLMError if unset/empty."""
        if self._vision_model_override is not None:
            vision_model = self._vision_model_override
        else:
            try:
                vision_model = (get_groq_vision_model() or "").strip()
            except ValueError as exc:
                raise LLMError(str(exc)) from None
        if not vision_model:
            raise LLMError(
                "GROQ_VISION_MODEL is not configured (unset or empty). Set GROQ_VISION_MODEL in .env."
            )
        return vision_model

    def _get_api_key(self) -> str:
        """Lazily resolve and cache the API key in memory only."""
        if self._cached_key is None:
            key = self._key_provider()
            if is_placeholder_or_empty_key(key):
                raise LLMError("API key provider returned an empty or placeholder key.")
            self._cached_key = key.strip()
        return self._cached_key

    def _post_chat(self, payload: dict[str, Any], *, model_name: str) -> dict[str, Any]:
        """POST chat completion JSON to Groq with Bearer auth, retry-after, and retries."""
        api_key = self._get_api_key()
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        client = self._external_client or httpx.Client(timeout=self.timeout)
        owns_client = self._external_client is None
        try:
            for attempt in range(self.max_retries + 1):
                try:
                    response = client.post(
                        GROQ_API_URL, headers=headers, json=payload, timeout=self.timeout
                    )
                except httpx.TimeoutException:
                    if attempt < self.max_retries:
                        self._backoff(attempt)
                        continue
                    raise LLMError("Groq API request timed out.") from None
                except httpx.TransportError as exc:
                    if attempt < self.max_retries:
                        self._backoff(attempt)
                        continue
                    msg = sanitize_error_message(str(exc), api_key)
                    raise LLMError(f"Groq API transport error: {msg}") from None

                if response.status_code == 200:
                    try:
                        data = response.json()
                    except ValueError:
                        raise LLMError("Groq API returned invalid JSON.") from None
                    if not isinstance(data, dict):
                        raise LLMError("Groq API returned unexpected JSON shape.")
                    return data

                detail = _extract_api_error_detail(response, api_key)

                if response.status_code == 401:
                    raise LLMError(
                        "Groq API rejected the API key (HTTP 401).",
                        status_code=401,
                    )

                if response.status_code == 404 or MODEL_UNAVAILABLE_RE.search(detail):
                    raise LLMError(
                        f"Configured Groq model '{model_name}' is unavailable "
                        f"(HTTP {response.status_code}): {detail}.",
                        status_code=response.status_code,
                        fallback_reason=f"model unavailable (HTTP {response.status_code})",
                    )

                if response.status_code == 429 and _is_daily_limit_error(detail):
                    raise DailyQuotaError(
                        f"Groq daily quota reached (HTTP 429): {detail}",
                        status_code=429,
                        fallback_reason="daily quota reached (HTTP 429)",
                    )

                if response.status_code in RETRYABLE_STATUS_CODES and attempt < self.max_retries:
                    retry_after = _parse_retry_after(response) if response.status_code == 429 else None
                    if retry_after is not None:
                        self._sleep(retry_after)
                    else:
                        self._backoff(attempt)
                    continue

                if response.status_code == 429:
                    raise LLMError(
                        f"Groq API error (HTTP 429): {detail}",
                        status_code=429,
                        fallback_reason="rate limit (HTTP 429)",
                    )

                if response.status_code in SERVER_ERROR_STATUS_CODES:
                    raise LLMError(
                        f"Groq API error (HTTP {response.status_code}): {detail}",
                        status_code=response.status_code,
                        fallback_reason=f"server error (HTTP {response.status_code})",
                    )

                raise LLMError(
                    f"Groq API error (HTTP {response.status_code}): {detail}",
                    status_code=response.status_code,
                )

            raise LLMError("Groq API request failed after retries.")
        finally:
            if owns_client:
                client.close()

    def _backoff(self, attempt: int) -> None:
        """Sleep with bounded exponential backoff and jitter."""
        base = min(10.0, 1.0 * (2**attempt))
        delay = base + random.uniform(0.0, 0.25 * base)
        self._sleep(delay)

    def _build_payload(
        self,
        model_name: str,
        system_instruction: str,
        user_prompt: str,
        temperature: float,
        *,
        json_mode: bool = True,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model_name,
            "messages": [
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "reasoning_format": "hidden",
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        return payload

    def _run_text_chat_with_fallback(
        self,
        system_instruction: str,
        user_prompt: str,
        temperature: float,
        *,
        json_mode: bool,
    ) -> dict[str, Any]:
        """Execute a text chat request with explicit text-only fallback on 429/404/5xx."""
        primary_model = self._resolve_model()
        fallback_model = self.fallback_model

        payload = self._build_payload(
            primary_model,
            system_instruction,
            user_prompt,
            temperature,
            json_mode=json_mode,
        )
        try:
            data = self._post_chat(payload, model_name=primary_model)
            text = _extract_message_content(data)
            self.last_call_meta = {
                "model_used": primary_model,
                "fallback_used": False,
                "fallback_reason": None,
                "primary_model": primary_model,
            }
            return {
                "text": text,
                "model_used": primary_model,
                "fallback_used": False,
                "fallback_reason": None,
            }
        except LLMError as exc:
            reason = exc.fallback_reason
            if reason is None or not fallback_model or fallback_model == primary_model:
                raise
            logger.warning(
                "Primary Groq model '%s' failed (%s); falling back to '%s'.",
                primary_model,
                reason,
                fallback_model,
            )
            fb_payload = self._build_payload(
                fallback_model,
                system_instruction,
                user_prompt,
                temperature,
                json_mode=json_mode,
            )
            data = self._post_chat(fb_payload, model_name=fallback_model)
            text = _extract_message_content(data)
            self.last_call_meta = {
                "model_used": fallback_model,
                "fallback_used": True,
                "fallback_reason": reason,
                "primary_model": primary_model,
            }
            return {
                "text": text,
                "model_used": fallback_model,
                "fallback_used": True,
                "fallback_reason": reason,
            }

    def generate_json_with_meta(
        self,
        system_instruction: str,
        user_prompt: str,
        temperature: float = 0.0,
    ) -> dict[str, Any]:
        """Request strict JSON output with hidden reasoning and return text + model metadata.

        Falls back to `GROQ_FALLBACK_MODEL` ONLY when configured (and distinct from the primary
        model) and the primary model fails due to rate limit (429 / DailyQuotaError) or
        unavailability (404 / decommissioned / 5xx after retries). Logs a WARNING on fallback.
        """
        return self._run_text_chat_with_fallback(
            system_instruction,
            user_prompt,
            temperature,
            json_mode=True,
        )

    def generate_text_with_meta(
        self,
        system_instruction: str,
        user_prompt: str,
        temperature: float = 0.0,
    ) -> dict[str, Any]:
        """Request plain text output (no response_format) with hidden reasoning and fallback metadata."""
        return self._run_text_chat_with_fallback(
            system_instruction,
            user_prompt,
            temperature,
            json_mode=False,
        )

    def generate_json(
        self,
        system_instruction: str,
        user_prompt: str,
        temperature: float = 0.0,
    ) -> str:
        """Request strict JSON output with hidden reasoning from Groq."""
        result = self.generate_json_with_meta(
            system_instruction=system_instruction,
            user_prompt=user_prompt,
            temperature=temperature,
        )
        return str(result["text"])

    def transcribe_table_image(self, png_bytes: bytes, prompt: str | None = None) -> str:
        """Transcribe a single embedded PDF table image via Groq multimodal chat.

        Strictly uses `GROQ_VISION_MODEL`, sends 1 image per request, enforces the 4 MB base64
        limit, and NEVER falls back to `GROQ_FALLBACK_MODEL`.
        """
        vision_model = self._resolve_vision_model()
        encoded = base64.b64encode(png_bytes).decode("ascii")
        if len(encoded.encode("ascii")) > MAX_IMAGE_BASE64_BYTES:
            raise LLMError("Table image exceeds Groq's 4 MB base64 image limit.")

        instruction = (
            prompt
            or "Transcribe every table, column header, cell value, symbol (including Greek letters), "
            "and footnote in this image accurately as clean Markdown tables. "
            "Do not omit single-letter grades such as O, A, B, C, P, F, or AB. "
            "Output ONLY the transcription with no commentary."
        )
        data_url = f"data:image/png;base64,{encoded}"
        payload: dict[str, Any] = {
            "model": vision_model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": instruction},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                }
            ],
            "temperature": 0.0,
            "reasoning_format": "hidden",
        }
        data = self._post_chat(payload, model_name=vision_model)
        return _extract_message_content(data)


def _extract_message_content(data: dict[str, Any]) -> str:
    """Extract assistant content from a Groq chat completion response (excluding reasoning)."""
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise LLMError("Groq API returned no choices.")
    first = choices[0]
    if not isinstance(first, dict):
        raise LLMError("Groq API returned an invalid choice object.")
    message = first.get("message")
    if not isinstance(message, dict):
        raise LLMError("Groq API choice is missing message.")
    content = message.get("content")
    if not isinstance(content, str) or not content.strip():
        raise LLMError("Groq API message content is empty.")
    return strip_reasoning_tags(content)
