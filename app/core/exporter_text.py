"""Optional LLM-ready anonymized Markdown/text exporter with deterministic pseudonym tokens."""

from __future__ import annotations

import re
from pathlib import Path

from app.core.models import ActionType, DetectionMatch, PageContent


def anonymize_text_with_tokens(
    text: str,
    matches: list[DetectionMatch],
    token_map: dict[tuple[str, str], str] | None = None,
    type_counters: dict[str, int] | None = None,
) -> str:
    """Apply REDACT_SPAN (deterministic [ENTITY_N]) and DROP_SENTENCE to a single page's text."""
    if not matches:
        return text

    tmap = token_map if token_map is not None else {}
    counters = type_counters if type_counters is not None else {}

    # Filter approved text-backed matches and pre-assign tokens left-to-right so numbering is intuitive.
    actionable = [
        m
        for m in sorted(matches, key=lambda x: x.start_char)
        if m.approved
        and m.end_char > m.start_char
        and m.action in (ActionType.REDACT_SPAN, ActionType.DROP_SENTENCE)
    ]

    # Guard against overlapping approved spans (e.g. if user manually drew over an existing match).
    deduped: list[DetectionMatch] = []
    for m in actionable:
        if deduped and m.start_char < deduped[-1].end_char:
            prev = deduped[-1]
            if m.action == ActionType.DROP_SENTENCE or (m.end_char - m.start_char) > (prev.end_char - prev.start_char):
                deduped[-1] = m
            continue
        deduped.append(m)

    replacements: list[tuple[int, int, str]] = []
    for m in deduped:
        if m.action == ActionType.DROP_SENTENCE:
            replacements.append((m.start_char, m.end_char, "[REDACTED SENTENCE]"))
        else:
            raw_val = re.sub(r"\s+", " ", text[m.start_char : m.end_char].strip()).casefold()
            ent = m.entity_type.upper()
            key = (ent, raw_val)
            if key not in tmap:
                counters[ent] = counters.get(ent, 0) + 1
                tmap[key] = f"[{ent}_{counters[ent]}]"
            replacements.append((m.start_char, m.end_char, tmap[key]))

    # Apply right-to-left so earlier character offsets stay valid.
    out = text
    for start, end, repl in sorted(replacements, key=lambda r: r[0], reverse=True):
        out = out[:start] + repl + out[end:]
    return out


def build_anonymized_markdown(
    source_name: str,
    pages: list[PageContent],
    matches: list[DetectionMatch],
) -> str:
    """Produce a clean multi-page Markdown document ready to feed into downstream LLMs."""
    by_page: dict[int, list[DetectionMatch]] = {}
    for m in matches:
        by_page.setdefault(m.page_index, []).append(m)

    # Share token map across all pages so [PERSON_1] stays consistent throughout the document.
    token_map: dict[tuple[str, str], str] = {}
    type_counters: dict[str, int] = {}

    sections: list[str] = [f"# Anonymized Document: {source_name}\n"]
    for page in pages:
        page_matches = by_page.get(page.page_index, [])
        clean_page_text = anonymize_text_with_tokens(
            page.text,
            page_matches,
            token_map=token_map,
            type_counters=type_counters,
        )
        sections.append(f"## Page {page.page_index + 1}\n\n{clean_page_text.strip()}\n")

    return "\n".join(sections).strip() + "\n"


def export_anonymized_markdown(
    source_name: str,
    pages: list[PageContent],
    matches: list[DetectionMatch],
    output_md_path: Path,
) -> Path:
    """Write anonymized Markdown file to disk."""
    output_md_path.parent.mkdir(parents=True, exist_ok=True)
    md_content = build_anonymized_markdown(source_name, pages, matches)
    output_md_path.write_text(md_content, encoding="utf-8")
    return output_md_path
