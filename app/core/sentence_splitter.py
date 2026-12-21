"""EN/PL abbreviation-aware sentence splitter that preserves exact character & bbox mappings."""

from __future__ import annotations

import re

from app.core.models import BoundingBox, SentenceSpan, WordSpan

# Common English and Polish abbreviations ending with a period that do NOT end a sentence.
# (Sentence-final abbreviations like 'o.o.', 'r.', 'etc.', 'ltd.' are intentionally excluded
# so sentences ending with them split cleanly when followed by a new capitalized sentence.)
_NON_BREAKING_ABBREVS: set[str] = {
    # English
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "ave", "rd", "blvd", "ln", "ct", "sq",
    "apt", "ste", "vs", "co", "corp", "no", "fig", "vol", "rev", "est", "dept", "approx", "e.g", "i.e",
    # Polish
    "ul", "al", "os", "pl", "lok", "m", "św", "sw", "ur", "sygn", "rej",
    "nr", "art", "ust", "pkt", "lit", "par", "poz",
    "np", "tj", "tzw", "m.in", "w", "dn", "zam", "tel", "kom",
    "sp", "k.c", "k.p", "k.p.c", "k.p.k", "k.s.h", "dz", "u", "mgr", "inż", "p.p.h.u", "f.h.u", "p.h.u",
    "hab", "lek", "mec", "adw", "r.pr", "zł", "tys", "mln", "mld", "godz",
    # Polish court & prosecutor register abbreviations (never end a sentence)
    "ds", "ko", "oz", "pa", "pc", "pn", "po", "dsn", "wz", "ns-rej", "dz.kw", "str", "m.st",
}

_SENTENCE_BOUNDARY_RE = re.compile(
    r"([.!?]+)(?:\s+|$)"
    r"|(\n\s*\n+)"
    r"|(\n)(?=\s*(?:[A-ZĄĆĘŁŃÓŚŹŻ][\wĄĆĘŁŃÓŚŹŻąćęłńóśźż /.\-]{1,28}:\s|\d+\.\s|[^\n]*\|))"
)


def _ends_with_abbreviation(text_before_punct: str) -> bool:
    """Check whether the token immediately preceding '.' is a known EN/PL abbreviation."""
    stripped = text_before_punct.rstrip()
    if not stripped:
        return False
    m = re.search(r"([\w\.]+)$", stripped, flags=re.UNICODE)
    if not m:
        return False
    token = m.group(1).lower().strip(".")
    if token in _NON_BREAKING_ABBREVS:
        return True
    # Single uppercase letter initial (e.g. "J. Kowalski" or "A. Smith").
    if len(token) == 1 and m.group(1)[-1].isupper():
        return True
    return False


def collect_bboxes_for_span(
    words: list[WordSpan],
    start_char: int,
    end_char: int,
) -> list[BoundingBox]:
    """Return all word bounding boxes overlapping [start_char, end_char), merged per line."""
    raw_boxes: list[BoundingBox] = []
    for w in words:
        if w.end_char <= start_char:
            continue
        if w.start_char >= end_char:
            break
        raw_boxes.append(w.bbox)
    return merge_line_bboxes(raw_boxes)


def merge_line_bboxes(boxes: list[BoundingBox], y_tolerance: float = 5.0, x_gap_max: float = 28.0) -> list[BoundingBox]:
    """Merge adjacent word bounding boxes on the same visual line into clean redaction rects."""
    if not boxes:
        return []
    merged: list[BoundingBox] = [boxes[0].model_copy()]
    for b in boxes[1:]:
        prev = merged[-1]
        prev_cy = (prev.y0 + prev.y1) * 0.5
        curr_cy = (b.y0 + b.y1) * 0.5
        same_line = abs(prev_cy - curr_cy) <= max(y_tolerance, (prev.y1 - prev.y0) * 0.55)
        close_horizontally = (b.x0 - prev.x1) <= x_gap_max and b.x0 >= prev.x0 - 4.0
        if same_line and close_horizontally:
            prev.x0 = min(prev.x0, b.x0)
            prev.y0 = min(prev.y0, b.y0)
            prev.x1 = max(prev.x1, b.x1)
            prev.y1 = max(prev.y1, b.y1)
        else:
            merged.append(b.model_copy())
    return merged


def split_sentences(
    text: str,
    page_index: int = 0,
    words: list[WordSpan] | None = None,
) -> list[SentenceSpan]:
    """Split text into sentences with exact character offsets and optional word bboxes."""
    if not text or not text.strip():
        return []

    spans: list[tuple[int, int]] = []
    seg_start = 0
    length = len(text)

    for match in _SENTENCE_BOUNDARY_RE.finditer(text):
        punct = match.group(1)
        blank_line = match.group(2)
        field_break = match.group(3)

        if blank_line or field_break:
            seg_end = match.start()
            if seg_end > seg_start:
                spans.append((seg_start, seg_end))
            seg_start = match.end()
            continue

        if punct == ".":
            before = text[seg_start : match.start()]
            # Skip decimal numbers like 12.50 or numbered dates like 12.05.2026.
            after_pos = match.start() + 1
            if after_pos < length and text[after_pos].isdigit():
                continue
            # Keep Polish prosecutor case codes intact (e.g. '4102-1. Ds. 55.2021')
            if re.search(r"\b\d{4}-\d{1,2}$", before.rstrip()):
                continue
            # Keep Polish court dotted Roman divisions intact (e.g. 'I. C. 123/24', 'III. 2. GC 45/25')
            if re.search(r"\b[IVXLCDM]{1,5}$", before.rstrip()) and re.match(
                r"\s+(?:\d{1,2}\.?|[A-Z]{1,4}\.?)\s+\d", text[after_pos : after_pos + 24]
            ):
                continue
            if _ends_with_abbreviation(before):
                continue

        seg_end = match.start() + len(punct)
        if seg_end > seg_start:
            spans.append((seg_start, seg_end))
        seg_start = match.end()

    if seg_start < length:
        spans.append((seg_start, length))

    result: list[SentenceSpan] = []
    word_list = words or []
    for raw_s, raw_e in spans:
        segment = text[raw_s:raw_e]
        lstrip_len = len(segment) - len(segment.lstrip())
        rstrip_len = len(segment) - len(segment.rstrip())
        s = raw_s + lstrip_len
        e = raw_e - rstrip_len
        if e <= s:
            continue
        clean_text = text[s:e]
        bboxes = collect_bboxes_for_span(word_list, s, e) if word_list else []
        result.append(
            SentenceSpan(
                text=clean_text,
                start_char=s,
                end_char=e,
                page_index=page_index,
                bboxes=bboxes,
            )
        )
    return result
