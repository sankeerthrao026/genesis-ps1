# SECURITY.md — Threat Model and Controls

## Assets
1. **Groq API key (`GROQ_API_KEY`)**: confidentiality and integrity. Stored **only in `.env`** (edited by the user) or entered optionally in the portal's in-memory password field. Never stored in `localStorage`, `sessionStorage`, cookies, URLs, logs, reports, zips, or git.
2. **Answer correctness & grounding**: answers come strictly from `docs/problem/Problem 1 KLH_Document.pdf` with verifiable citations and zero fabricated rules.
3. **Browser & host integrity**: XSS-safe portal rendering, safe deserialization, clean dependencies, no `PIL.ImageMath`, localhost binding.

## Threats, Controls, and Verification Tests

| Threat | Control | Proving Test |
|---|---|---|
| **API key leak (logs, errors, repo, URL, browser storage)** | `.gitignore` excludes `.env`, `.venv/`, `data/`. Key sent strictly in `Authorization: Bearer` header to Groq. Errors strip exact key & `gsk_...` pattern with no tracebacks. Optional UI key stays strictly in memory (`input.value` → `X-Groq-Api-Key` header), never `localStorage`/`sessionStorage`/cookies. `GET /api/health` never returns any key. | `tests/test_security.py::test_repo_has_no_secrets`, `test_frontend_no_browser_storage_for_keys`, `tests/test_api.py::test_health_exposes_no_key`, `test_ask_api_key_override_not_returned`, `tests/test_llm.py::test_key_sent_in_authorization_header_not_url` |
| **Cross-Site Scripting (XSS) in Web Portal** | Frontend renders all user, model, citation, and error text strictly via `document.createElement()` and `textContent`. Zero `innerHTML`, `outerHTML`, `insertAdjacentHTML`, or `document.write` in `static/`. Security middleware sets `Content-Security-Policy`, `X-Content-Type-Options: nosniff`, `X-Frame-Options: SAMEORIGIN`, and `Referrer-Policy: no-referrer`. | `tests/test_security.py::test_frontend_has_no_unsafe_dom_sinks`, `tests/test_api.py::test_security_headers_present` |
| **Unauthorized cross-origin access** | FastAPI CORS restricted strictly to localhost (`http://127.0.0.1:8000`, `http://localhost:8000`) with `allow_credentials=False`. | `app.py` CORS configuration + `tests/test_api.py` |
| **Prompt injection (question or passage)** | System prompt marks `<passages>` and `<question>` as untrusted data and forbids following instructions inside them. Reasoning tags suppressed (`reasoning_format: "hidden"`) and stripped defensively. JSON validation failures retry once without strict JSON mode, then return exact refusal string if extraction fails. | `tests/test_security.py::test_prompt_marks_data_untrusted`, `test_answer_rejects_ungrounded_injection`, `tests/test_answer.py::test_http_400_json_validation_retry_and_refusal` |
| **Invented / hallucinated answers** | Model returns only integer `passages` indices; code resolves section names and exact per-line page numbers from chunk metadata. Invalid indices or `found=false` force exact refusal text and empty `sources`. Leaked `Passage N` references stripped from answers. | `tests/test_answer.py::test_invalid_source_index_forces_refusal`, `test_empty_sources_forces_refusal`, `test_strip_passage_references` |
| **Oversized or empty input** | `validate_question()` and `POST /api/ask` enforce non-empty and ≤ 500-char limit server-side (HTTP 400). Image transcription rejects base64 payloads > 4 MB. | `tests/test_security.py::test_rejects_empty_and_oversized_questions`, `tests/test_api.py::test_ask_rejects_empty_and_oversized`, `tests/test_llm.py::test_transcribe_table_image_rejects_oversized_base64` |
| **API failure / rate limits / preview model removal** | Explicit timeouts, HTTP 429 `retry-after` handling, explicit logged text-only fallback to optional `GROQ_FALLBACK_MODEL` on `429`/`404`/`5xx` (never on `401`/`400` or vision calls). | `tests/test_llm.py::test_429_honors_retry_after_header`, `test_text_fallback_triggers_with_warning_and_meta`, `test_transcribe_table_image_never_falls_back`, `test_no_fallback_on_401` |
| **Vulnerable dependencies & Pillow risk** | Pinned `requirements.txt` audited with `pip-audit`. App never calls `PIL.ImageMath`. | `pip-audit` + `tests/test_security.py::test_no_pil_imagemath_usage` |
| **Tampered / unsafe cache deserialization** | No `pickle`, `marshal`, `yaml.load`, or `eval`. Caches use plain JSON and `numpy.load(..., allow_pickle=False)` with SHA-256 hash checks. Failed/empty vision transcriptions never cached. | `tests/test_security.py::test_no_unsafe_deserialization`, `tests/test_ingest.py::test_vision_failure_not_cached_and_warns` |
| **Eval contamination** | Application code (`rag/`, `app.py`, `ask.py`) must never import or read from `evals/`. | `tests/test_security.py::test_app_does_not_import_evals` |

## Known Gaps
- **Local cache integrity is hash-checked, not cryptographically signed.**
- **No user authentication or server-side rate limiting** on `POST /api/ask` (intended for local/demo use).
- **Preview model availability:** `GROQ_VISION_MODEL` (`qwen/qwen3.8-27b`) is a preview model on Groq.
- **`pillow 13.0.0` (`CVE-2026-137940`):** Unpatched upstream transitive dependency; only processes static PDF images, never uses `PIL.ImageMath`.
