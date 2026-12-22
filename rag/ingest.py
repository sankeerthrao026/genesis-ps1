"""PDF ingestion, table extraction, vision-table caching, and section chunking.

Handles KLH_Document.pdf specifics without hard-coding content:
- Strips running header/footer without cutting headings near the top of pages.
- Tracks both PDF page numbers (1-based) and printed page numbers (offset +1).
- Filters false-positive single-column layout boxes from table detection.
- Separates leading/trailing prose rows accidentally captured inside grid tables.
- Converts grid tables to header-linked Markdown so every cell stays with its header.
- Detects embedded table images and transcribes them via Groq Vision (cached by SHA-256).
- Groups text by orange/navy section headings across page boundaries and splits long
  sections with small overlap.
- Auto-rebuilds index when the PDF SHA-256 changes.
"""

from __future__ import annotations

import hashlib
import json
import re
import warnings
from pathlib import Path
from typing import Any, Callable

import pdfplumber

DEFAULT_PDF_PATH = Path("docs/problem/Problem 1 KLH_Document.pdf")
DEFAULT_DATA_DIR = Path("data")
CHUNKS_FILENAME = "chunks.json"
MANIFEST_FILENAME = "manifest.json"
VISION_CACHE_FILENAME = "vision_cache.json"

MAX_CHUNK_CHARS = 2200
CHUNK_OVERLAP_CHARS = 250
HEADER_MAX_Y = 42.0
FOOTER_MIN_Y_MARGIN = 55.0
MIN_TABLE_IMAGE_WIDTH = 80.0
MIN_TABLE_IMAGE_HEIGHT = 40.0

RUNNING_HEADER_RE = re.compile(r"^Y25:\s*B\.Tech\..*\d+\s*$", re.IGNORECASE)
RUNNING_FOOTER_RE = re.compile(r"^Koneru Lakshmaiah Education Foundation", re.IGNORECASE)
PRINTED_PAGE_RE = re.compile(r"(\d+)\s*$")
FAQ_START_RE = re.compile(r"^Q\s*:", re.IGNORECASE)
TERM_START_RE = re.compile(r"^([A-Z][A-Za-z0-9\s,\-/\(\)&]+):\s+")

Entry = tuple[int, int, str, str]  # (pdf_page_num, printed_page, kind, text)
VisionTranscriber = Callable[[bytes], str]


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_bytes(data: bytes) -> str:
    """Compute SHA-256 hex digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def _is_orange_heading_color(color: Any) -> bool:
    """Return True if pdfplumber non_stroking_color matches the orange section headings."""
    if not isinstance(color, (tuple, list)) or len(color) != 3:
        return False
    r, g, b = color
    return r > 0.85 and 0.15 < g < 0.45 and b < 0.15


def _is_navy_heading_color(color: Any) -> bool:
    """Return True if pdfplumber non_stroking_color matches the navy page title."""
    if not isinstance(color, (tuple, list)) or len(color) != 3:
        return False
    r, g, b = color
    return r < 0.15 and g < 0.15 and b > 0.4


def _is_running_header_or_footer(line: dict[str, Any], page_height: float) -> bool:
    """Identify running header or footer lines without touching top-of-page headings."""
    text = line.get("text", "").strip()
    if not text:
        return True
    top = float(line.get("top", 0.0))
    if top < HEADER_MAX_Y and RUNNING_HEADER_RE.match(text):
        return True
    if top > (page_height - FOOTER_MIN_Y_MARGIN) and RUNNING_FOOTER_RE.match(text):
        return True
    return False


def _detect_printed_page(page: Any, pdf_page_num: int) -> int:
    """Extract printed page number from the running header; fall back to pdf_page + 1."""
    for line in page.extract_text_lines():
        top = float(line.get("top", 0.0))
        text = line.get("text", "").strip()
        if top < HEADER_MAX_Y and RUNNING_HEADER_RE.match(text):
            match = PRINTED_PAGE_RE.search(text)
            if match:
                return int(match.group(1))
    return pdf_page_num + 1


def _clean_cell(value: Any) -> str:
    """Normalize whitespace inside a table cell."""
    if value is None:
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def _is_grid_table(rows: list[list[Any]]) -> bool:
    """Reject single-column boxes falsely detected as tables by pdfplumber."""
    if len(rows) < 2:
        return False
    col_counts = [len([c for c in r if c is not None and _clean_cell(c)]) for r in rows]
    max_cols = max((len(r) for r in rows), default=0)
    if max_cols < 2:
        return False
    # At least two rows should actually populate multiple columns.
    multi_col_rows = sum(1 for c in col_counts if c >= 2)
    return multi_col_rows >= 2


def _split_merged_prose_rows(rows: list[list[str]]) -> tuple[list[str], list[list[str]], list[str]]:
    """Separate full-width prose paragraphs accidentally merged into top/bottom of a table."""
    leading: list[str] = []
    trailing: list[str] = []
    body = list(rows)

    def is_prose_row(row: list[str]) -> bool:
        non_empty = [c for c in row if c]
        if len(non_empty) != 1:
            return False
        return len(non_empty[0]) > 60 or "\n" in non_empty[0]

    while body and is_prose_row(body[0]):
        leading.append(next(c for c in body.pop(0) if c))
    while body and is_prose_row(body[-1]):
        trailing.insert(0, next(c for c in body.pop() if c))

    return leading, body, trailing


def _format_grid_table_markdown(table_rows: list[list[str]]) -> str:
    """Convert grid table rows (supporting 1- or 2-row headers) into Markdown with headers."""
    if not table_rows:
        return ""
    num_cols = max(len(r) for r in table_rows)
    padded = [r + [""] * (num_cols - len(r)) for r in table_rows]

    # Detect a 2-row header where row 1 contains sub-headers like "(A+B)" / "B"
    # and the leftmost columns of row 1 are empty.
    has_two_row_header = (
        len(padded) >= 3
        and not padded[1][0]
        and any(padded[1][i] for i in range(1, num_cols))
        and any(padded[0][i] for i in range(num_cols))
    )

    if has_two_row_header:
        row0 = list(padded[0])
        # Forward-fill merged group header cells across empty columns in row 0.
        last = ""
        for i, cell in enumerate(row0):
            if cell:
                last = cell
            elif last and padded[1][i]:
                row0[i] = last
        headers = [
            f"{row0[i]} {padded[1][i]}".strip() if padded[1][i] else row0[i]
            for i in range(num_cols)
        ]
        data_rows = padded[2:]
    else:
        headers = padded[0]
        data_rows = padded[1:]

    headers = [h or f"Col {i + 1}" for i, h in enumerate(headers)]
    md_lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * num_cols) + " |",
    ]
    for row in data_rows:
        if any(row):
            md_lines.append("| " + " | ".join(row) + " |")
    # Add row-wise key: value lines so keyword/embedding search binds every value to its header.
    kv_lines = []
    for row in data_rows:
        if any(row):
            pairs = [f"{headers[i]}: {row[i]}" for i in range(num_cols) if row[i]]
            if pairs:
                kv_lines.append("- " + "; ".join(pairs))
    if kv_lines:
        md_lines.append("")
        md_lines.extend(kv_lines)
    return "\n".join(md_lines)


def _line_is_inside_bbox(line: dict[str, Any], bbox: tuple[float, float, float, float]) -> bool:
    """Return True if a text line's vertical center lies inside a table bounding box."""
    x0, top, x1, bottom = bbox
    cy = (float(line.get("top", 0.0)) + float(line.get("bottom", 0.0))) / 2.0
    cx = (float(line.get("x0", 0.0)) + float(line.get("x1", 0.0))) / 2.0
    return (top - 2.0) <= cy <= (bottom + 2.0) and (x0 - 2.0) <= cx <= (x1 + 2.0)


def _extract_table_image_png(page: Any, image_info: dict[str, Any], resolution: int = 200) -> bytes:
    """Render an embedded image region on a PDF page as PNG bytes."""
    import io

    x0 = max(0.0, float(image_info["x0"]) - 4.0)
    top = max(0.0, float(image_info["top"]) - 4.0)
    x1 = min(float(page.width), float(image_info["x1"]) + 4.0)
    bottom = min(float(page.height), float(image_info["bottom"]) + 4.0)
    cropped = page.crop((x0, top, x1, bottom))
    pil_img = cropped.to_image(resolution=resolution).original
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return buf.getvalue()


def load_vision_cache(data_dir: Path = DEFAULT_DATA_DIR) -> dict[str, dict[str, Any]]:
    """Load cached vision-table transcriptions from JSON."""
    cache_path = data_dir / VISION_CACHE_FILENAME
    if not cache_path.exists():
        return {}
    try:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save_vision_cache(cache: dict[str, dict[str, Any]], data_dir: Path = DEFAULT_DATA_DIR) -> None:
    """Persist vision-table transcription cache as JSON."""
    data_dir.mkdir(parents=True, exist_ok=True)
    cache_path = data_dir / VISION_CACHE_FILENAME
    cache_path.write_text(json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf-8")


def _classify_heading(line: dict[str, Any]) -> bool:
    """Return True if a text line is a section/title heading (orange or navy colored)."""
    chars = line.get("chars") or []
    if not chars:
        return False
    text = line.get("text", "").strip()
    if not text or len(text) > 95:
        return False
    if text.startswith("•") or re.match(r"^\([a-e]\)\s", text):
        return False
    first_color = chars[0].get("non_stroking_color")
    if _is_orange_heading_color(first_color) or _is_navy_heading_color(first_color):
        # Ignore standalone punctuation or single words inside prose tables.
        return len(text) >= 3
    return False


def _split_entries_by_pattern(entries: list[Entry], start_re: re.Pattern[str]) -> list[list[Entry]]:
    """Group section entries into sub-chunks starting at lines matching start_re."""
    groups: list[list[Entry]] = []
    current: list[Entry] = []
    for entry in entries:
        _, _, kind, text = entry
        if kind == "text":
            first_line = text.splitlines()[0].strip() if text.strip() else ""
            if start_re.match(first_line):
                if current:
                    groups.append(current)
                current = [entry]
                continue
        current.append(entry)
    if current:
        groups.append(current)
    return groups


def _split_long_entries(
    entries: list[Entry],
    max_chars: int = MAX_CHUNK_CHARS,
    overlap: int = CHUNK_OVERLAP_CHARS,
) -> list[list[Entry]]:
    """Split long entry sequences on line boundaries while keeping per-line page metadata."""
    lines: list[Entry] = []
    for pdf_page_num, printed_page, kind, text in entries:
        for raw_line in re.split(r"\n{1,}", text):
            line = raw_line.strip()
            if line:
                lines.append((pdf_page_num, printed_page, kind, line))
    if not lines:
        return []

    total_len = sum(len(item[3]) for item in lines) + max(0, len(lines) - 1)
    if total_len <= max_chars:
        return [lines]

    groups: list[list[Entry]] = []
    current: list[Entry] = []
    current_len = 0

    for item in lines:
        line_len = len(item[3])
        add_len = line_len + (1 if current else 0)
        if current and current_len + add_len > max_chars:
            groups.append(current)
            # Build overlap from tail lines while preserving each line's exact page metadata.
            tail: list[Entry] = []
            tail_len = 0
            for prev in reversed(current):
                if tail and tail_len + len(prev[3]) + 1 > overlap:
                    break
                tail.insert(0, prev)
                tail_len += len(prev[3]) + 1
            current = tail
            current_len = sum(len(x[3]) for x in current) + max(0, len(current) - 1)
        current.append(item)
        current_len += line_len + (1 if len(current) > 1 else 0)

    if current:
        groups.append(current)
    return groups


def _chunk_metadata_from_entries(entries: list[Entry]) -> tuple[str, list[int], list[int], str, bool]:
    """Compute chunk text, exact page lists, source_type, and pending-vision flag from entries."""
    text = "\n".join(e[3] for e in entries).strip()
    printed_pages = sorted({e[1] for e in entries})
    pdf_pages = sorted({e[0] for e in entries})
    source_types = {e[2] for e in entries}
    has_pending = "image_table_pending" in source_types
    if "image_table" in source_types:
        source_type = "image_table"
    elif "table" in source_types:
        source_type = "table"
    elif has_pending:
        source_type = "image_table_pending"
    else:
        source_type = "text"
    return text, printed_pages, pdf_pages, source_type, has_pending


def _extract_page_events(
    page: Any,
    pdf_page_num: int,
    printed_page: int,
    vision_cache: dict[str, dict[str, Any]],
    vision_model: str,
    vision_transcriber: VisionTranscriber | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[int], list[str]]:
    """Extract ordered text/heading/table/image-table events from one PDF page."""
    events: list[dict[str, Any]] = []
    extracted_tables: list[dict[str, Any]] = []
    pending_vision_pages: list[int] = []
    vision_warnings: list[str] = []

    # 1. Detect real grid tables (reject single-column layout boxes).
    accepted_tables = []
    for table_obj in page.find_tables():
        raw_rows = table_obj.extract() or []
        if not _is_grid_table(raw_rows):
            continue
        cleaned_rows = [[_clean_cell(c) for c in row] for row in raw_rows]
        leading, body, trailing = _split_merged_prose_rows(cleaned_rows)
        if not _is_grid_table(body):
            continue
        accepted_tables.append(table_obj.bbox)
        top_y = float(table_obj.bbox[1])
        if leading:
            events.append({"y": top_y - 2.0, "kind": "text", "text": "\n".join(leading)})
        md = _format_grid_table_markdown(body)
        events.append({"y": top_y, "kind": "table", "text": md})
        extracted_tables.append({
            "kind": "grid",
            "pdf_page": pdf_page_num,
            "printed_page": printed_page,
            "rows": len(body),
            "cols": max(len(r) for r in body),
            "markdown": md,
        })
        if trailing:
            events.append({"y": float(table_obj.bbox[3]) + 1.0, "kind": "text", "text": "\n".join(trailing)})

    # 2. Extract body lines outside accepted table bounding boxes.
    raw_lines = page.extract_text_lines(extra_attrs=["fontname", "size", "non_stroking_color"])
    for line in raw_lines:
        if _is_running_header_or_footer(line, float(page.height)):
            continue
        if any(_line_is_inside_bbox(line, bbox) for bbox in accepted_tables):
            continue
        text = line.get("text", "").strip()
        if not text:
            continue
        kind = "heading" if _classify_heading(line) else "text"
        events.append({"y": float(line.get("top", 0.0)), "kind": kind, "text": text})

    # 3. Extract large embedded table images (e.g., grading tables on printed p.16).
    large_images = [
        im for im in page.images
        if float(im.get("width", 0.0)) > MIN_TABLE_IMAGE_WIDTH
        and float(im.get("height", 0.0)) > MIN_TABLE_IMAGE_HEIGHT
    ]
    for img_idx, im in enumerate(sorted(large_images, key=lambda x: float(x["top"])), 1):
        png_bytes = _extract_table_image_png(page, im)
        img_hash = sha256_bytes(png_bytes)
        cache_key = f"{img_hash}:{vision_model}"
        entry = vision_cache.get(cache_key)
        markdown = ""
        if entry and entry.get("markdown"):
            markdown = str(entry["markdown"]).strip()
        elif vision_transcriber is not None:
            try:
                raw_md = vision_transcriber(png_bytes)
                markdown = (raw_md or "").strip()
            except Exception as exc:
                markdown = ""
                msg = (
                    f"Vision transcription failed for image #{img_idx} on printed page "
                    f"{printed_page} (PDF page {pdf_page_num}): {exc}. Not cached."
                )
                vision_warnings.append(msg)
                warnings.warn(msg, RuntimeWarning, stacklevel=2)
            else:
                if markdown:
                    vision_cache[cache_key] = {
                        "markdown": markdown,
                        "model": vision_model,
                        "pdf_page": pdf_page_num,
                        "printed_page": printed_page,
                        "image_sha256": img_hash,
                    }
                else:
                    msg = (
                        f"Vision transcription returned empty text for image #{img_idx} on "
                        f"printed page {printed_page} (PDF page {pdf_page_num}). Not cached."
                    )
                    vision_warnings.append(msg)
                    warnings.warn(msg, RuntimeWarning, stacklevel=2)
        if markdown:
            events.append({
                "y": float(im["top"]),
                "kind": "image_table",
                "text": markdown,
            })
            extracted_tables.append({
                "kind": "image_vision",
                "pdf_page": pdf_page_num,
                "printed_page": printed_page,
                "image_index": img_idx,
                "image_sha256": img_hash,
                "model": vision_model,
                "markdown": markdown,
            })
        else:
            pending_vision_pages.append(printed_page)
            events.append({
                "y": float(im["top"]),
                "kind": "image_table_pending",
                "text": (
                    f"[Embedded image table #{img_idx} on printed page {printed_page} "
                    f"(PDF page {pdf_page_num}) awaiting Groq Vision transcription. "
                    f"Run with GROQ_API_KEY configured in .env to transcribe and cache it.]"
                ),
            })

    events.sort(key=lambda e: e["y"])
    return events, extracted_tables, pending_vision_pages, vision_warnings


def _merge_page_events_into_sections(page_results: list[tuple[int, int, list[dict[str, Any]]]]) -> list[dict[str, Any]]:
    """Group events across pages by section heading with per-entry page metadata."""
    sections: list[dict[str, Any]] = []
    current: dict[str, Any] = {
        "section": "Overview",
        "entries": [],
    }

    def flush() -> None:
        if current["entries"]:
            sections.append(current.copy())

    for pdf_page_num, printed_page, events in page_results:
        for ev in events:
            if ev["kind"] == "heading":
                heading_text = ev["text"].strip()
                # Skip duplicate sub-title immediately before another heading with zero body.
                if current["entries"]:
                    flush()
                    current = {
                        "section": heading_text,
                        "entries": [],
                    }
                else:
                    current["section"] = (
                        f"{current['section']} — {heading_text}"
                        if current["section"] not in ("Overview", heading_text)
                        else heading_text
                    )
                continue

            current["entries"].append((pdf_page_num, printed_page, ev["kind"], ev["text"]))

    flush()
    return sections


def build_index(
    pdf_path: Path = DEFAULT_PDF_PATH,
    data_dir: Path = DEFAULT_DATA_DIR,
    vision_model: str | None = None,
    vision_transcriber: VisionTranscriber | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Parse PDF, extract tables & image tables, chunk by section, and save to data/."""
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    resolved_vision_model = (vision_model or "").strip() or "unconfigured"
    data_dir.mkdir(parents=True, exist_ok=True)
    pdf_hash = sha256_file(pdf_path)
    vision_cache = load_vision_cache(data_dir)
    cache_before = len(vision_cache)

    page_results: list[tuple[int, int, list[dict[str, Any]]]] = []
    all_tables: list[dict[str, Any]] = []
    pending_pages: list[int] = []
    all_vision_warnings: list[str] = []

    with pdfplumber.open(str(pdf_path)) as pdf:
        for pdf_page_num, page in enumerate(pdf.pages, 1):
            printed_page = _detect_printed_page(page, pdf_page_num)
            events, tables, pending, v_warnings = _extract_page_events(
                page=page,
                pdf_page_num=pdf_page_num,
                printed_page=printed_page,
                vision_cache=vision_cache,
                vision_model=resolved_vision_model,
                vision_transcriber=vision_transcriber,
            )
            page_results.append((pdf_page_num, printed_page, events))
            all_tables.extend(tables)
            pending_pages.extend(pending)
            all_vision_warnings.extend(v_warnings)

    if len(vision_cache) != cache_before:
        save_vision_cache(vision_cache, data_dir)

    sections = _merge_page_events_into_sections(page_results)
    chunks: list[dict[str, Any]] = []
    chunk_id = 0

    for sec in sections:
        section_name = sec["section"]
        section_lower = section_name.lower()
        entries: list[Entry] = sec["entries"]
        if not entries:
            continue

        if "faqs" in section_lower:
            raw_groups = _split_entries_by_pattern(entries, FAQ_START_RE)
        elif "terminology" in section_lower:
            raw_groups = _split_entries_by_pattern(entries, TERM_START_RE)
        else:
            raw_groups = [entries]

        for group in raw_groups:
            for part_entries in _split_long_entries(group):
                part_text, printed_pages, pdf_pages, source_type, has_pending = (
                    _chunk_metadata_from_entries(part_entries)
                )
                if not part_text:
                    continue
                chunk_id += 1
                chunks.append({
                    "id": f"chunk_{chunk_id:04d}",
                    "section": section_name,
                    "text": part_text,
                    "printed_pages": printed_pages,
                    "pdf_pages": pdf_pages,
                    "source_type": source_type,
                    "has_pending_vision": has_pending,
                })

    manifest = {
        "pdf_path": str(pdf_path),
        "pdf_sha256": pdf_hash,
        "chunk_count": len(chunks),
        "printed_page_offset": 1,
        "vision_model": resolved_vision_model,
        "pending_vision_pages": sorted(set(pending_pages)),
        "vision_warnings": all_vision_warnings,
        "extracted_tables": all_tables,
    }

    (data_dir / CHUNKS_FILENAME).write_text(
        json.dumps(chunks, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (data_dir / MANIFEST_FILENAME).write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return chunks, manifest


def load_or_build_index(
    pdf_path: Path = DEFAULT_PDF_PATH,
    data_dir: Path = DEFAULT_DATA_DIR,
    vision_model: str | None = None,
    vision_transcriber: VisionTranscriber | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load cached chunks if PDF SHA-256 matches (and no new vision transcriber is needed)."""
    chunks_path = data_dir / CHUNKS_FILENAME
    manifest_path = data_dir / MANIFEST_FILENAME
    current_hash = sha256_file(pdf_path)

    if chunks_path.exists() and manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
            hash_matches = manifest.get("pdf_sha256") == current_hash
            pending = bool(manifest.get("pending_vision_pages"))
            if hash_matches and isinstance(chunks, list) and (not pending or vision_transcriber is None):
                return chunks, manifest
        except (OSError, ValueError):
            pass

    return build_index(
        pdf_path=pdf_path,
        data_dir=data_dir,
        vision_model=vision_model,
        vision_transcriber=vision_transcriber,
    )
