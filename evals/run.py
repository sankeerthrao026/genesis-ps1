"""Evaluation runner for Academic Rules Assistant (Groq + local FastEmbed).

Usage:
    python -m evals.run --retrieval                  # No API key needed (BM25 + local FastEmbed)
    python -m evals.run --full                       # End-to-end eval (reads .env or prompts hidden)
    python -m evals.run --full --resume <file.json>  # Resume an interrupted or quota-stopped run
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rag.answer import NOT_AVAILABLE_MESSAGE, answer_question_with_debug
from rag.env import get_embed_model, load_project_env
from rag.ingest import DEFAULT_DATA_DIR, DEFAULT_PDF_PATH, load_or_build_index
from rag.llm import DailyQuotaError, GroqClient, default_api_key_provider
from rag.retrieve import DEFAULT_TOP_K, HybridRetriever

GOLDEN_PATH = Path("evals/golden.jsonl")
RESULTS_DIR = Path("evals/results")

DAILY_QUOTA_PATTERNS = (
    re.compile(r"per\s*day", re.IGNORECASE),
    re.compile(r"daily\s+(quota|limit)", re.IGNORECASE),
    re.compile(r"requestsperday", re.IGNORECASE),
    re.compile(r"tokensperday", re.IGNORECASE),
    re.compile(r"\b(rpd|tpd)\b", re.IGNORECASE),
)

POINT_STOPWORDS = frozenset({
    "the", "and", "for", "with", "from", "that", "this", "are", "was", "were",
    "have", "has", "had", "not", "but", "can", "will", "must", "may", "any",
    "all", "one", "two", "per", "into", "more", "less", "than", "also", "only",
    "its", "their", "your", "our", "both", "such", "part", "case", "cases",
})


def load_golden(path: Path = GOLDEN_PATH) -> list[dict[str, Any]]:
    """Load golden eval cases from JSONL."""
    cases = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            cases.append(json.loads(line))
    return cases


def is_daily_quota_error(message: str) -> bool:
    """Return True if an API error message indicates daily quota exhaustion (RPD/TPD)."""
    return any(pat.search(message) for pat in DAILY_QUOTA_PATTERNS)


def check_expected_points(answer: str, expected_points: list[str]) -> list[dict[str, Any]]:
    """Heuristically check every expected point against the answer text.

    A point is marked `matched=True` only when ALL significant tokens (numbers,
    percentages, and content words >= 3 chars) of that point appear in the answer.
    This is strictly a review aid — human verification of full answers is still required.
    """
    ans_lower = answer.lower()
    ans_tokens = set(re.findall(r"[a-z0-9]+(?:\.[0-9]+)?%?", ans_lower))
    results: list[dict[str, Any]] = []
    for point in expected_points:
        p_tokens = [
            t for t in re.findall(r"[a-z0-9]+(?:\.[0-9]+)?%?", point.lower())
            if t not in POINT_STOPWORDS and (len(t) >= 3 or any(ch.isdigit() for ch in t))
        ]
        if not p_tokens:
            results.append({"point": point, "matched": False, "missing_tokens": ["<manual>"]})
            continue
        missing = [t for t in p_tokens if t not in ans_tokens and t not in ans_lower]
        results.append({
            "point": point,
            "matched": len(missing) == 0,
            "missing_tokens": missing,
        })
    return results


def evaluate_citations(cited_pages: list[int], expected_pages: list[int]) -> dict[str, Any]:
    """Compare cited printed pages with expected printed pages."""
    cited_set = sorted(set(int(p) for p in cited_pages))
    expected_set = sorted(set(int(p) for p in expected_pages))
    missing = [p for p in expected_set if p not in cited_set]
    extra = [p for p in cited_set if p not in expected_set]
    return {
        "cited_pages": cited_set,
        "expected_pages": expected_set,
        "missing_pages": missing,
        "extra_pages": extra,
        "all_expected_cited": len(missing) == 0,
        "exact_page_match": len(missing) == 0 and len(extra) == 0,
    }


def _pages_in_chunks(chunks: list[dict[str, Any]]) -> set[int]:
    """Collect all unique printed page numbers across retrieved chunks."""
    pages: set[int] = set()
    for chunk in chunks:
        for p in chunk.get("printed_pages", []):
            pages.add(int(p))
    return pages


def _evaluate_retrieval(top_k: int) -> int:
    """Evaluate BM25-only and hybrid (BM25 + local FastEmbed) retrieval recall."""
    load_project_env()
    cases = load_golden()
    chunks, manifest = load_or_build_index(DEFAULT_PDF_PATH, DEFAULT_DATA_DIR)
    retriever = HybridRetriever(chunks, data_dir=DEFAULT_DATA_DIR)

    embed_model = get_embed_model() or "disabled"
    print(f"=== Retrieval Evaluation (top_k={top_k}, chunks={len(chunks)}) ===")
    print(f"Local embedding model: {embed_model}")
    if manifest.get("pending_vision_pages"):
        print(f"Pending vision transcription on printed page(s): {manifest['pending_vision_pages']}")
    for warning in manifest.get("vision_warnings", []):
        print(f"Warning: {warning}")

    required = [c for c in cases if c["type"] == "required"]
    in_scope = [c for c in cases if c["printed_pages"]]

    def run_mode(use_emb: bool) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        details = []
        mode_used = "bm25"
        warning = None
        for case in in_scope:
            out = retriever.search(case["question"], top_k=top_k, use_embeddings=use_emb)
            mode_used = out["mode"]
            if out.get("warning"):
                warning = out["warning"]
            retrieved_pages = sorted(_pages_in_chunks(out["results"]))
            expected = sorted(set(int(p) for p in case["printed_pages"]))
            hit = all(p in retrieved_pages for p in expected)
            details.append({
                "id": case["id"],
                "type": case["type"],
                "expected_pages": expected,
                "retrieved_pages": retrieved_pages,
                "hit": hit,
                "missing_pages": [p for p in expected if p not in retrieved_pages],
            })
        req_hits = sum(1 for d in details if d["type"] == "required" and d["hit"])
        all_hits = sum(1 for d in details if d["hit"])
        summary = {
            "mode_requested": "hybrid" if use_emb else "bm25",
            "mode_used": mode_used,
            "warning": warning,
            "required_hits": req_hits,
            "required_total": len(required),
            "all_paged_hits": all_hits,
            "all_paged_total": len(in_scope),
        }
        return summary, details

    bm25_summary, bm25_details = run_mode(False)
    print(
        f"\n[BM25 only] Required Q1-Q10: {bm25_summary['required_hits']}/{bm25_summary['required_total']} "
        f"| All paged cases: {bm25_summary['all_paged_hits']}/{bm25_summary['all_paged_total']}"
    )
    for d in bm25_details:
        if not d["hit"]:
            print(f"  MISS {d['id']} ({d['type']}): expected={d['expected_pages']} got={d['retrieved_pages']}")

    hybrid_summary, hybrid_details = run_mode(True)
    print(
        f"\n[Hybrid]    Required Q1-Q10: {hybrid_summary['required_hits']}/{hybrid_summary['required_total']} "
        f"| All paged cases: {hybrid_summary['all_paged_hits']}/{hybrid_summary['all_paged_total']} "
        f"(mode_used={hybrid_summary['mode_used']})"
    )
    if hybrid_summary.get("warning"):
        print(f"  Note: {hybrid_summary['warning']}")
    for d in hybrid_details:
        if not d["hit"]:
            print(f"  MISS {d['id']} ({d['type']}): expected={d['expected_pages']} got={d['retrieved_pages']}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    report = {
        "timestamp_utc": ts,
        "top_k": top_k,
        "chunk_count": len(chunks),
        "embed_model": embed_model,
        "pending_vision_pages": manifest.get("pending_vision_pages", []),
        "bm25": {"summary": bm25_summary, "details": bm25_details},
        "hybrid": {"summary": hybrid_summary, "details": hybrid_details},
    }
    out_file = RESULTS_DIR / f"retrieval_{ts}.json"
    out_file.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved retrieval report to {out_file}")
    return 0


def _write_full_outputs(
    json_path: Path,
    md_path: Path,
    ts: str,
    model_name: str,
    embed_model: str,
    top_k: int,
    records: list[dict[str, Any]],
    stopped_reason: str | None,
) -> None:
    """Persist JSON checkpoint and human-review Markdown report."""
    completed = sum(1 for r in records if r["status"] == "COMPLETED")
    not_run = sum(1 for r in records if r["status"] == "NOT RUN")
    errored = sum(1 for r in records if r["status"] == "ERROR")
    fallback_count = sum(1 for r in records if r.get("fallback_used"))
    payload = {
        "timestamp_utc": ts,
        "model": model_name,
        "embed_model": embed_model,
        "top_k": top_k,
        "completed": completed,
        "errored": errored,
        "not_run": not_run,
        "fallback_count": fallback_count,
        "stopped_reason": stopped_reason,
        "human_review_required": True,
        "records": records,
    }
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    md_lines = [
        f"# Full Evaluation Output ({ts})",
        "",
        f"- Primary model (Groq): `{model_name}`",
        f"- Embedding model (local): `{embed_model}`",
        f"- Top-K: `{top_k}`",
        f"- Completed: `{completed}` | Errored: `{errored}` | NOT RUN: `{not_run}` | Fallback used: `{fallback_count}`",
    ]
    if stopped_reason:
        md_lines.append(f"- **Stopped early:** `{stopped_reason}`")
    md_lines.extend([
        "",
        "> **Review rule:** Automated point checks (`all_points_matched`) and page checks (`all_expected_cited`, `exact_page_match`) are aids only. Read every full answer below before marking any gate PASS.",
        "",
    ])
    for r in records:
        md_lines.append(f"## {r['id']} ({r['type']}) [{r['status']}] — {r['question']}")
        if r["status"] == "NOT RUN":
            md_lines.append(f"- **Reason:** NOT RUN ({stopped_reason or 'pending'})")
            md_lines.append("")
            continue
        cit = r.get("citation_check", {})
        md_lines.append(
            f"- **Found:** `{r['found']}` | **Model used:** `{r.get('model_used')}` "
            f"(fallback=`{r.get('fallback_used')}`) | **Cited:** `{cit.get('cited_pages')}` | "
            f"**Expected:** `{cit.get('expected_pages')}` | **Missing pages:** `{cit.get('missing_pages')}` | "
            f"**Extra pages:** `{cit.get('extra_pages')}` | **Latency:** `{r['latency_ms']} ms`"
        )
        md_lines.append(f"- **All points matched (heuristic):** `{r.get('all_points_matched')}`")
        for pc in r.get("point_checks", []):
            tag = "OK" if pc["matched"] else f"MISSING({', '.join(pc['missing_tokens'])})"
            md_lines.append(f"  - [{tag}] {pc['point']}")
        md_lines.append(f"- **Answer:** {r['answer'] or ('ERROR: ' + str(r['error']))}")
        md_lines.append("")
    md_path.write_text("\n".join(md_lines), encoding="utf-8")


def run_full_eval(
    top_k: int = DEFAULT_TOP_K,
    resume_path: Path | None = None,
    client: Any | None = None,
    chunks: list[dict[str, Any]] | None = None,
    cases: list[dict[str, Any]] | None = None,
    delay: float | None = None,
    results_dir: Path = RESULTS_DIR,
    data_dir: Path = DEFAULT_DATA_DIR,
    embed_backend: Any | None = None,
    case_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Execute or resume the full eval, stopping cleanly on daily quota errors or bad keys."""
    load_project_env()
    all_cases = cases if cases is not None else load_golden()
    if case_ids:
        wanted = {cid.strip().upper() for cid in case_ids if cid.strip()}
        eval_cases = [c for c in all_cases if c["id"].upper() in wanted]
    else:
        eval_cases = all_cases
    step_delay = delay if delay is not None else float(os.environ.get("EVAL_DELAY_SECONDS", "2.0"))
    active_client = client or GroqClient(api_key_provider=default_api_key_provider)

    if chunks is None:
        vision_model_name = getattr(active_client, "vision_model", None)
        if not vision_model_name and hasattr(active_client, "get_vision_model"):
            vision_model_name = active_client.get_vision_model()
        chunks, manifest = load_or_build_index(
            DEFAULT_PDF_PATH,
            data_dir,
            vision_model=vision_model_name,
            vision_transcriber=active_client.transcribe_table_image,
        )
        for warning in manifest.get("vision_warnings", []):
            print(f"Warning: {warning}")
    retriever = HybridRetriever(chunks, data_dir=data_dir)

    results_dir.mkdir(parents=True, exist_ok=True)
    completed_by_id: dict[str, dict[str, Any]] = {}
    if resume_path is not None and resume_path.exists():
        prev = json.loads(resume_path.read_text(encoding="utf-8"))
        for rec in prev.get("records", []):
            if rec.get("status") == "COMPLETED":
                completed_by_id[rec["id"]] = rec
        json_path = resume_path
        md_path = resume_path.with_suffix(".md")
        ts = prev.get("timestamp_utc") or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        print(f"Resuming from {resume_path} ({len(completed_by_id)} completed cases skipped).")
    else:
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        json_path = results_dir / f"full_{ts}.json"
        md_path = results_dir / f"full_{ts}.md"

    model_name = getattr(active_client, "model", None) or (
        active_client.get_model() if hasattr(active_client, "get_model") else "unconfigured"
    )
    embed_model = getattr(embed_backend, "embed_model", None) or (get_embed_model() or "disabled")
    print(f"=== Full Evaluation ({len(eval_cases)} cases, top_k={top_k}, delay={step_delay}s) ===")
    print(f"Groq model: {model_name} | Local embedding model: {embed_model}")

    records_by_id: dict[str, dict[str, Any]] = dict(completed_by_id)
    stopped_reason: str | None = None
    ran_any = False

    def build_ordered_records() -> list[dict[str, Any]]:
        ordered = []
        for c in eval_cases:
            if c["id"] in records_by_id:
                ordered.append(records_by_id[c["id"]])
            else:
                ordered.append({
                    "id": c["id"],
                    "type": c["type"],
                    "question": c["question"],
                    "status": "NOT RUN",
                    "expected_points": c["expected_points"],
                    "expected_pages": sorted(set(int(p) for p in c["printed_pages"])),
                    "found": None,
                    "answer": "",
                    "sources": [],
                    "citation_check": evaluate_citations([], c["printed_pages"]),
                    "point_checks": [],
                    "all_points_matched": False,
                    "latency_ms": 0.0,
                    "error": None,
                })
        return ordered

    for case in eval_cases:
        cid = case["id"]
        if cid in completed_by_id:
            continue
        if ran_any and step_delay > 0:
            time.sleep(step_delay)
        ran_any = True

        t0 = time.perf_counter()
        error: str | None = None
        is_quota = False
        is_auth_error = False
        res: dict[str, Any]
        try:
            res = answer_question_with_debug(
                case["question"],
                top_k=top_k,
                llm_client=active_client,
                chunks=chunks,
                retriever=retriever,
                embed_backend=embed_backend,
                use_embeddings=True,
            )
        except DailyQuotaError as exc:
            error = str(exc)
            is_quota = True
            res = _empty_debug_result()
        except Exception as exc:
            error = str(exc)
            is_quota = is_daily_quota_error(error)
            is_auth_error = "HTTP 401" in error or "unavailable" in error.lower()
            res = _empty_debug_result()
        latency_ms = round((time.perf_counter() - t0) * 1000, 1)

        cited_pages = sorted({int(p) for s in res["sources"] for p in s.get("printed_pages", [])})
        citation_check = evaluate_citations(cited_pages, case["printed_pages"])
        point_checks = check_expected_points(res["answer"], case["expected_points"]) if not error else []
        all_points_matched = bool(point_checks) and all(pc["matched"] for pc in point_checks)
        is_exact_refusal = res["answer"].strip() == NOT_AVAILABLE_MESSAGE

        status = "ERROR" if error else "COMPLETED"
        record = {
            "id": cid,
            "type": case["type"],
            "question": case["question"],
            "status": status,
            "expected_points": case["expected_points"],
            "expected_pages": citation_check["expected_pages"],
            "found": res["found"],
            "answer": res["answer"],
            "sources": res["sources"],
            "model_used": res.get("model_used"),
            "fallback_used": bool(res.get("fallback_used", False)),
            "fallback_reason": res.get("fallback_reason"),
            "citation_check": citation_check,
            "point_checks": point_checks,
            "all_points_matched": all_points_matched,
            "is_exact_refusal": is_exact_refusal,
            "retrieval_mode": res.get("retrieval_mode"),
            "retrieval_warning": res.get("retrieval_warning"),
            "vision_warnings": res.get("vision_warnings", []),
            "retrieved_passages": res.get("retrieved_passages", []),
            "latency_ms": latency_ms,
            "error": error,
        }
        records_by_id[cid] = record

        print(f"\n[{cid} | {case['type']} | {status}] {case['question']} ({latency_ms}ms, mode={record['retrieval_mode']})")
        if error:
            print(f"  ERROR: {error}")
        else:
            print(
                f"  found={record['found']} | model_used={record['model_used']} (fallback={record['fallback_used']}) | "
                f"cited={citation_check['cited_pages']} | expected={citation_check['expected_pages']} | "
                f"missing={citation_check['missing_pages']} | extra={citation_check['extra_pages']} | "
                f"all_points_matched={all_points_matched}"
            )
            print(f"  answer: {record['answer']}")
            for pc in point_checks:
                if not pc["matched"]:
                    print(f"    [POINT MISSING: {', '.join(pc['missing_tokens'])}] {pc['point']}")

        if error and (is_quota or is_auth_error):
            reason_label = "Daily quota reached" if is_quota else "Fatal API error"
            stopped_reason = f"{reason_label} at {cid}: {error}"
            print(f"\nSTOPPING CLEANLY: {stopped_reason}")
            _write_full_outputs(json_path, md_path, ts, model_name, embed_model, top_k, build_ordered_records(), stopped_reason)
            break

        _write_full_outputs(json_path, md_path, ts, model_name, embed_model, top_k, build_ordered_records(), None)

    final_records = build_ordered_records()
    _write_full_outputs(json_path, md_path, ts, model_name, embed_model, top_k, final_records, stopped_reason)

    not_run_ids = [r["id"] for r in final_records if r["status"] == "NOT RUN"]
    print(f"\nSaved full evaluation results to:\n  - {json_path}\n  - {md_path}")
    if not_run_ids:
        print(f"Unfinished cases marked NOT RUN ({len(not_run_ids)}): {', '.join(not_run_ids)}")
        print(f"Resume later with: python -m evals.run --full --resume {json_path}")
    print("Review every printed answer manually against expected_points before marking gates PASS.")
    return {
        "json_path": str(json_path),
        "md_path": str(md_path),
        "stopped_reason": stopped_reason,
        "records": final_records,
    }


def _empty_debug_result() -> dict[str, Any]:
    return {
        "found": False,
        "answer": "",
        "sources": [],
        "retrieval_mode": "error",
        "retrieval_warning": None,
        "vision_warnings": [],
        "retrieved_passages": [],
    }


def main(argv: list[str] | None = None) -> int:
    load_project_env()
    parser = argparse.ArgumentParser(description="Run Academic Rules Assistant evaluations.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--retrieval", action="store_true", help="Run retrieval eval (no API key required).")
    group.add_argument("--full", action="store_true", help="Run full end-to-end eval (uses .env or hidden input).")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="Number of passages to retrieve.")
    parser.add_argument("--resume", type=Path, default=None, help="Path to previous full_*.json checkpoint to resume.")
    parser.add_argument("--ids", type=str, default=None, help="Comma-separated case IDs to run (e.g., Q1,Q2,Q7,Q10,I2,C2).")
    args = parser.parse_args(argv)

    if args.retrieval:
        return _evaluate_retrieval(args.top_k)
    parsed_ids = [x.strip() for x in args.ids.split(",") if x.strip()] if args.ids else None
    result = run_full_eval(top_k=args.top_k, resume_path=args.resume, case_ids=parsed_ids)
    return 1 if result["stopped_reason"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
