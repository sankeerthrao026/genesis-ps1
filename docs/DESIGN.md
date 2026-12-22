# Design Note: Chunking, Retrieval, Prompting, and Portal Architecture

## 1. Document Ingestion and Chunking (`rag/ingest.py`)
The sole knowledge source is `docs/problem/Problem 1 KLH_Document.pdf` (28 PDF pages, printed pp.2–29, exact offset `printed_page = pdf_page + 1`). A SHA-256 manifest triggers automatic rebuilds whenever the PDF changes.
- **Header/footer stripping:** Only top-margin running headers (`y < 42`) and bottom-margin footers are stripped, keeping headings near the top of pages intact.
- **Grid tables vs. layout boxes:** Multi-column grid tables are extracted with `pdfplumber` into header-linked Markdown rows; single-column bullet boxes are rejected; prose paragraphs captured inside table geometry (p.13) are separated.
- **Image tables (zero hard-coded values):** Embedded image tables (p.5 flexibilities matrix, p.16 Absolute & Relative Grading) are rendered to PNG and transcribed via `GROQ_VISION_MODEL` (1 image/req, ≤4 MB base64, `reasoning_format: "hidden"`), cached by `(image_sha256, model_name)` in `data/vision_cache.json`. Failures/empty outputs are never cached.
- **Section- & item-aware chunking with per-line pages:** Multi-page sections (`Branch Transfer`, `Malpractice`) stay grouped; **FAQs** (pp.28–29) split one Q&A pair per chunk; **Terminology** (pp.23–27) splits one term per chunk. Every chunk's `printed_pages` and `pdf_pages` reflect **only** the lines inside that chunk (172 chunks total).

## 2. Hybrid Retrieval (`rag/retrieve.py`)
- **BM25 + optional local FastEmbed (`EMBED_MODEL`):** Combined via Reciprocal Rank Fusion (`k = 60`), default `top_k = 6` to stay under Groq's free-tier TPM budget.
- **Section diversity (FAQ cap):** At most **1 FAQ chunk** is allowed in the final `top_k` results (backfilled only if fewer than `top_k` non-FAQ chunks exist), preventing tiny FAQ snippets from crowding out full policy sections.
- **Graceful fallback:** When `EMBED_MODEL` is unset or offline/unavailable, retrieval falls back cleanly to BM25-only with a warning.

## 3. Prompt Design, Fallback & Multilingual Pipeline (`rag/answer.py`, `rag/llm.py`)
- **Grounding & citations:** `<passages>` and `<question>` are delimited as untrusted data. System rules require every condition, exception, eligibility/admission requirement, zero-marks clause, deadline, and binding disclaimer. The model returns only integer `passages` indices; code resolves verified `section`/`printed_pages`/`pdf_pages` and strips leaked `Passage N` references.
- **Provider, fallback & JSON recovery:** Groq is the only LLM provider (`Authorization: Bearer`, `reasoning_format: "hidden"`). Optional `GROQ_FALLBACK_MODEL` handles text-only `429`/`404`/`5xx` with explicit warning & metadata (`model_used`, `fallback_used`, `fallback_reason`); vision calls never fall back. On HTTP 400 `"failed to generate json"` or `"failed to validate json"`, `answer.py` retries once without strict JSON mode and extracts the JSON object; only if extraction fails does it return the exact refusal message.
- **English/Hindi translation:** When `language="hi"`, the Hindi query is translated to English for grounded retrieval, answered in English with verified citations, and translated to natural Hindi preserving exact numbers, grade letters, percentages, and acronyms (or returning the Hindi refusal message when `found=False`).

## 4. Web Portal & Voice Architecture (`app.py`, `static/`)
- **FastAPI backend (`app.py`):** Serves `GET /`, `GET /pdf` (`Content-Disposition: inline` for `#page=N`), `GET /api/health` (no keys), and `POST /api/ask` (500-char limit, flattened citations, optional in-memory API key override, security headers, localhost-only CORS).
- **XSS-safe UI & browser-native voice (`static/`):** Renders all dynamic text exclusively via `createElement` + `textContent` (zero `innerHTML`). Keeps optional API keys in memory only (zero `localStorage`/cookies). Uses Web Speech API STT (`en-IN`/`hi-IN`) and `speechSynthesis` TTS with Play/Stop and optional Auto-speak.
