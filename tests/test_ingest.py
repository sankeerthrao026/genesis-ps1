"""Tests for PDF ingestion, table traps, heading preservation, and auto-rebuild."""

from __future__ import annotations

from pathlib import Path

from rag.ingest import (
    DEFAULT_PDF_PATH,
    _chunk_metadata_from_entries,
    _format_grid_table_markdown,
    _is_grid_table,
    _split_long_entries,
    _split_merged_prose_rows,
    build_index,
    load_or_build_index,
)


def test_single_column_box_is_rejected_as_table() -> None:
    box = [["• First bullet point"], ["• Second bullet point"], ["• Third bullet point"]]
    assert _is_grid_table(box) is False


def test_merged_prose_row_split_from_grid_table() -> None:
    rows = [
        ["The assessment in each theory subject consists of Sem In Exams and continuous assessment. Students are advised to refer to the course handout.", "", "", "", ""],
        ["College / School Name", "Semester-In Evaluation (A)", "Sem End Examination (B)", "Minimum requirement for pass percent", ""],
        ["", "", "", "(A+B)", "B"],
        ["College of Engineering", "60", "40", "40", "40"],
    ]
    leading, body, trailing = _split_merged_prose_rows(rows)
    assert len(leading) == 1
    assert "course handout" in leading[0]
    assert trailing == []
    assert len(body) == 3

    md = _format_grid_table_markdown(body)
    assert "Minimum requirement for pass percent (A+B): 40" in md
    assert "Minimum requirement for pass percent B: 40" in md
    assert "course handout" not in md


def test_real_pdf_traps_and_metadata(tmp_path: Path) -> None:
    chunks, manifest = build_index(
        pdf_path=DEFAULT_PDF_PATH,
        data_dir=tmp_path,
        vision_transcriber=None,
    )
    assert len(chunks) > 20
    # Printed page offset check: every chunk has printed_page = pdf_page + 1
    for ch in chunks:
        assert ch["printed_pages"]
        assert ch["pdf_pages"]
        for pr, pd in zip(ch["printed_pages"], ch["pdf_pages"]):
            assert pr == pd + 1

    # Exactly 3 grid tables should be accepted (PEOs, PO/PSO, College of Engineering)
    grid_tables = [t for t in manifest["extracted_tables"] if t["kind"] == "grid"]
    grid_pages = sorted(t["printed_page"] for t in grid_tables)
    assert grid_pages == [2, 3, 13]

    # Pending vision pages must include printed pages 5 and 16
    assert 5 in manifest["pending_vision_pages"]
    assert 16 in manifest["pending_vision_pages"]

    # Multi-page sections preserved intact
    branch_chunks = [c for c in chunks if "branch transfer" in c["section"].lower()]
    assert branch_chunks
    branch_pages = {p for c in branch_chunks for p in c["printed_pages"]}
    assert {10, 11}.issubset(branch_pages)

    malpractice_chunks = [c for c in chunks if "malpractice" in c["section"].lower()]
    assert malpractice_chunks
    malpractice_pages = {p for c in malpractice_chunks for p in c["printed_pages"]}
    assert {21, 22}.issubset(malpractice_pages)

    # Top-of-page heading not cut off (e.g., Course handout on p.17, Remedial Classes Policy, etc.)
    sections_lower = {c["section"].lower() for c in chunks}
    assert any("grading process" in s for s in sections_lower)
    assert any("attendance requirements" in s for s in sections_lower)
    assert any("plagiarism penalty" in s for s in sections_lower)


def test_auto_rebuild_when_pdf_hash_changes(tmp_path: Path) -> None:
    chunks1, manifest1 = build_index(DEFAULT_PDF_PATH, data_dir=tmp_path)
    assert manifest1["chunk_count"] == len(chunks1)

    # Corrupt manifest hash to simulate changed PDF.
    manifest_path = tmp_path / "manifest.json"
    text = manifest_path.read_text(encoding="utf-8").replace(manifest1["pdf_sha256"], "0" * 64)
    manifest_path.write_text(text, encoding="utf-8")

    chunks2, manifest2 = load_or_build_index(DEFAULT_PDF_PATH, data_dir=tmp_path)
    assert manifest2["pdf_sha256"] == manifest1["pdf_sha256"]
    assert len(chunks2) == len(chunks1)


def test_vision_failure_not_cached_and_warns(tmp_path: Path) -> None:
    import json
    import pytest

    calls = {"n": 0}

    def flaky_transcriber(png_bytes: bytes) -> str:
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("Simulated vision API outage")
        return "   "  # empty output must also not be cached

    with pytest.warns(RuntimeWarning):
        _, manifest = build_index(
            pdf_path=DEFAULT_PDF_PATH,
            data_dir=tmp_path,
            vision_transcriber=flaky_transcriber,
        )

    assert calls["n"] >= 2
    assert 5 in manifest["pending_vision_pages"]
    assert 16 in manifest["pending_vision_pages"]
    assert len(manifest["vision_warnings"]) >= 2
    assert all("Not cached." in w for w in manifest["vision_warnings"])

    cache_path = tmp_path / "vision_cache.json"
    if cache_path.exists():
        cache = json.loads(cache_path.read_text(encoding="utf-8"))
        assert cache == {}


def test_split_long_entries_tracks_exact_per_chunk_pages() -> None:
    entries = [
        (1, 2, "text", "First line on page two. " + "a" * 60),
        (1, 2, "text", "Second line on page two. " + "b" * 60),
        (2, 3, "text", "Third line on page three. " + "c" * 60),
        (3, 4, "text", "Fourth line on page four. " + "d" * 60),
    ]
    groups = _split_long_entries(entries, max_chars=180, overlap=20)
    assert len(groups) >= 3

    _, pp0, pd0, _, _ = _chunk_metadata_from_entries(groups[0])
    assert pp0 == [2]
    assert pd0 == [1]

    # Overlap carries the last line from page 3 into the final chunk with page 4,
    # so its pages are strictly [3, 4] — never the full [2, 3, 4] section span.
    _, pp_last, pd_last, _, _ = _chunk_metadata_from_entries(groups[-1])
    assert pp_last == [3, 4]
    assert pd_last == [2, 3]


def test_faqs_and_terminology_split_with_exact_pages(tmp_path: Path) -> None:
    chunks, _ = build_index(
        pdf_path=DEFAULT_PDF_PATH,
        data_dir=tmp_path,
        vision_transcriber=None,
    )

    faq_chunks = [c for c in chunks if "faqs" in c["section"].lower()]
    assert len(faq_chunks) >= 15
    for c in faq_chunks:
        assert c["text"].lstrip().startswith("Q:")
        assert len(c["printed_pages"]) <= 2
        assert len(c["printed_pages"]) == len(c["pdf_pages"])
        assert all(pr == pd + 1 for pr, pd in zip(c["printed_pages"], c["pdf_pages"]))

    cbcs_faqs = [c for c in faq_chunks if "choice-based credit system" in c["text"].lower()]
    assert len(cbcs_faqs) == 1
    assert cbcs_faqs[0]["printed_pages"] == [28]
    assert cbcs_faqs[0]["pdf_pages"] == [27]

    term_chunks = [c for c in chunks if "terminology" in c["section"].lower()]
    assert len(term_chunks) >= 90
    for c in term_chunks:
        assert len(c["printed_pages"]) <= 2
        assert all(pr == pd + 1 for pr, pd in zip(c["printed_pages"], c["pdf_pages"]))

    abs_grading = [c for c in term_chunks if c["text"].startswith("Absolute Grading:")]
    assert len(abs_grading) == 1
    assert abs_grading[0]["printed_pages"] == [23]
    assert abs_grading[0]["pdf_pages"] == [22]

    summer_term = [c for c in term_chunks if c["text"].startswith("Summer term:")]
    assert len(summer_term) == 1
    assert summer_term[0]["printed_pages"] == [27]
    assert summer_term[0]["pdf_pages"] == [26]
    assert "May to July" in summer_term[0]["text"]
    assert "\n" in summer_term[0]["text"]  # continuation line stayed attached

    has_term = [c for c in term_chunks if c["text"].startswith("Humanities, Arts and Social Sciences (HAS):")]
    assert len(has_term) == 1
    assert len(has_term[0]["printed_pages"]) == 1
