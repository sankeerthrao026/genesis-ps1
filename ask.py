"""Terminal CLI for the Academic Rules Assistant (Phase 1 — Groq + local FastEmbed).

Usage:
    python ask.py                                   # interactive chat
    python ask.py "What is the minimum attendance?" # single question
    python ask.py --search "minimum attendance"     # offline hybrid search (no API key needed)
"""

from __future__ import annotations

import argparse
import sys

from rag.answer import answer_question, validate_question
from rag.env import load_project_env
from rag.ingest import DEFAULT_DATA_DIR, DEFAULT_PDF_PATH, load_or_build_index
from rag.llm import GroqClient, LLMError, default_api_key_provider
from rag.retrieve import DEFAULT_TOP_K, HybridRetriever


def _format_sources(sources: list[dict]) -> str:
    """Format verified citation sources for terminal display."""
    if not sources:
        return ""
    lines = ["Sources:"]
    for src in sources:
        printed = ", ".join(str(p) for p in src.get("printed_pages", []))
        pdf_p = ", ".join(str(p) for p in src.get("pdf_pages", []))
        lines.append(f"  - {src['section']} (Printed p.{printed}; PDF p.{pdf_p})")
    return "\n".join(lines)


def _run_search(query: str, top_k: int) -> int:
    """Run hybrid BM25 + local FastEmbed search without requiring a Groq API key."""
    load_project_env()
    try:
        cleaned = validate_question(query)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    chunks, manifest = load_or_build_index(DEFAULT_PDF_PATH, DEFAULT_DATA_DIR)
    retriever = HybridRetriever(chunks, data_dir=DEFAULT_DATA_DIR)
    outcome = retriever.search(cleaned, top_k=top_k, use_embeddings=True)

    print(f"Mode: {outcome['mode']} | Indexed chunks: {len(chunks)}")
    if manifest.get("pending_vision_pages"):
        pages = ", ".join(str(p) for p in manifest["pending_vision_pages"])
        print(f"Note: Embedded image tables on printed page(s) {pages} await GROQ_API_KEY for vision transcription.")
    for warning in manifest.get("vision_warnings", []):
        print(f"Warning: {warning}")
    if outcome.get("warning"):
        print(f"Warning: {outcome['warning']}")
    print()

    for item in outcome["results"]:
        printed = ", ".join(str(p) for p in item.get("printed_pages", []))
        pdf_p = ", ".join(str(p) for p in item.get("pdf_pages", []))
        snippet = item.get("text", "").replace("\n", " ")
        if len(snippet) > 220:
            snippet = snippet[:217] + "..."
        print(f"[{item['rank']}] {item['section']} (Printed p.{printed}; PDF p.{pdf_p}) score={item['score']:.4f}")
        print(f"    {snippet}\n")
    return 0


def _ask_once(query: str, top_k: int, client: GroqClient) -> int:
    """Answer a single question using the reusable answer_question function."""
    try:
        result = answer_question(query, top_k=top_k, llm_client=client)
    except (ValueError, LLMError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except Exception:
        print("Error: Unable to process the question right now.", file=sys.stderr)
        return 1

    print(result["answer"])
    if result.get("fallback_used"):
        print(
            f"\n[Fallback model used: {result.get('model_used')} | "
            f"reason: {result.get('fallback_reason')}]",
            file=sys.stderr,
        )
    source_text = _format_sources(result["sources"])
    if source_text:
        print(f"\n{source_text}")
    return 0


def _run_repl(top_k: int) -> int:
    """Interactive terminal chat loop; API key is prompted lazily on first question."""
    load_project_env()
    client = GroqClient(api_key_provider=default_api_key_provider)
    print("Academic Rules Assistant (Phase 1 CLI — Groq). Type 'exit' or 'quit' to stop.\n")
    while True:
        try:
            query = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            return 0
        if not query:
            continue
        if query.lower() in {"exit", "quit", "q"}:
            return 0
        print()
        _ask_once(query, top_k, client)
        print()


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    load_project_env()
    parser = argparse.ArgumentParser(description="KLH Academic Rules Assistant (Phase 1 CLI — Groq)")
    parser.add_argument("question", nargs="?", help="Single question to ask.")
    parser.add_argument("--search", metavar="QUERY", help="Hybrid search mode (no API key required).")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="Number of passages to retrieve.")
    args = parser.parse_args(argv)

    if args.search is not None:
        return _run_search(args.search, args.top_k)
    if args.question is not None:
        client = GroqClient(api_key_provider=default_api_key_provider)
        return _ask_once(args.question, args.top_k, client)
    return _run_repl(args.top_k)


if __name__ == "__main__":
    raise SystemExit(main())
