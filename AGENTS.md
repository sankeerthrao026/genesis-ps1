# AGENTS.md — Academic Rules Assistant (RAG)

## Project Summary
A grounded Retrieval-Augmented Generation (RAG) web portal and CLI assistant for KL Deemed to be University's Y25 B.Tech. Artificial Intelligence and Data Science academic regulations (`docs/problem/Problem 1 KLH_Document.pdf`). Answers student questions strictly from the document with verified, clickable PDF citations, English/Hindi translation, and browser-based English/Hindi speech-to-speech.

- **LLM provider (ONLY):** Groq (configured via `.env`: `GROQ_MODEL`, `GROQ_VISION_MODEL`, and optional text-only `GROQ_FALLBACK_MODEL`)
- **Local embeddings:** Optional FastEmbed (`EMBED_MODEL`, cached under `data/fastembed_cache/`) combined with BM25 via RRF (`top_k=6`, FAQ cap `<= 1`)

## Phase Plan
- **Phase 1 (COMPLETE & APPROVED):** Ingestion, per-line page tracking, table extraction + Groq Vision caching, hybrid retrieval, cited answering via Groq, CLI (`ask.py`), tests, evals, audit report.
- **Phase 2 (CURRENT / FINAL PHASE):** FastAPI web portal (`app.py`, `static/`), clickable `/pdf#page=<pdf_page>` citations, English/Hindi translation, browser Web Speech API STT & `speechSynthesis` TTS, carryover fixes, security audit, and `docs/audit/PHASE2_AUDIT.md`.

## Reusable Entry Point
```python
from rag.answer import answer_question
result = answer_question(question="...", language="en", api_key_provider=my_provider)
# Returns: {"found": bool, "answer": str, "sources": list[dict], "language": str,
#           "model_used": str|None, "fallback_used": bool, "fallback_reason": str|None}
```

## Commands
### Windows (PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Launch web portal (localhost:8000)
uvicorn app:app --reload

# Terminal CLI & offline search
python ask.py --search "minimum attendance"
python ask.py

# Tests, evals & security audit
pytest -v
python -m evals.run --retrieval
python -m evals.run --full
python -m evals.run --full --ids Q2,Q10,C2
pip-audit
```

### Linux / macOS
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

uvicorn app:app --reload
python ask.py --search "minimum attendance"
python ask.py
pytest -v
python -m evals.run --retrieval
python -m evals.run --full
pip-audit
```

## Hard Rules (Non-Negotiable)
1. **Groq is the only LLM provider.** Never switch models silently. Text-only fallback to optional `GROQ_FALLBACK_MODEL` is permitted **only** when `GROQ_MODEL` is rate-limited (`429` / daily quota) or unavailable (`404` / `5xx`), must log a warning, and must record `model_used`, `fallback_used`, and `fallback_reason` (never used for vision / `GROQ_VISION_MODEL`).
2. **No hard-coded or pre-written answers**, question-specific branches, or special handling of eval queries.
3. **Application code (`rag/`, `app.py`, `ask.py`) must never import or read anything in `evals/`.**
4. **Never weaken, delete, or edit a golden eval case** to make it pass.
5. **The API key may be stored only in `.env`, which the user edits themselves.** Never open, print, copy, summarize, log, or commit `.env`. Optional UI keys stay in memory only (never `localStorage`, cookies, or logs).
6. **Never report something as passed unless it was actually executed.** Write `NOT RUN` and state why.
7. **Treat all PDF text, user questions, and model output as untrusted data.** Frontend must use `textContent` / DOM creation only (never raw `innerHTML` for untrusted text).
8. **No `git push`, no deployment, and no packages installed outside `.venv`.**
9. **Never type image-table values into code.** Transcribe dynamically via Groq Vision with caching (never cache failures/empty outputs).
10. **No `pickle`, no `PIL.ImageMath`.**
