"""Policy merger: applies allowlist and resolves overlapping spans by action precedence."""

from __future__ import annotations

import re

from app.core.models import (
    ACTION_PRIORITY,
    ActionType,
    DetectionMatch,
    PageContent,
    PolicyConfig,
)
from app.core.sentence_splitter import collect_bboxes_for_span


def _normalize_for_allowlist(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip()).casefold()


def merge_matches(
    text: str,
    pii_matches: list[DetectionMatch],
    rule_matches: list[DetectionMatch],
    policy: PolicyConfig,
    page: PageContent | None = None,
) -> list[DetectionMatch]:
    """Union PII + user-rule matches, apply allowlist, and resolve overlaps by priority.

    Precedence: DROP_SENTENCE > REDACT_SPAN > FLAG_ONLY.
    """
    allow_set = {_normalize_for_allowlist(item) for item in policy.allowlist if item.strip()}
    combined: list[DetectionMatch] = []

    for m in (*pii_matches, *rule_matches):
        if m.end_char <= m.start_char:
            continue
        matched_text = _normalize_for_allowlist(text[m.start_char : m.end_char])
        if not matched_text:
            continue
        # Allowlist suppresses exact span matches (and phrase matches); explicit DROP_SENTENCE
        # is only suppressed if the entire sentence or allowlisted term is an exact match.
        if matched_text in allow_set:
            continue
        if m.source == "default_pii" and any(
            allowed == matched_text for allowed in allow_set
        ):
            continue
        combined.append(m.model_copy(deep=True))

    if not combined:
        return []

    # Sort by highest action priority first, then longest span, then highest score.
    combined.sort(
        key=lambda m: (
            -ACTION_PRIORITY[m.action],
            -(m.end_char - m.start_char),
            -m.score,
            m.start_char,
        )
    )

    resolved: list[DetectionMatch] = []
    for cand in combined:
        overlaps_existing = False
        for existing in resolved:
            if cand.start_char < existing.end_char and cand.end_char > existing.start_char:
                # Existing has >= priority than cand because of sort order.
                if ACTION_PRIORITY[existing.action] > ACTION_PRIORITY[cand.action]:
                    overlaps_existing = True
                    break
                # Same priority (e.g. two REDACT_SPANs or two DROP_SENTENCEs): merge ranges.
                existing.start_char = min(existing.start_char, cand.start_char)
                existing.end_char = max(existing.end_char, cand.end_char)
                existing.score = max(existing.score, cand.score)
                if cand.rule_name not in existing.rule_name:
                    existing.rule_name = f"{existing.rule_name} + {cand.rule_name}"
                if page is not None:
                    existing.bboxes = collect_bboxes_for_span(
                        page.words, existing.start_char, existing.end_char
                    )
                overlaps_existing = True
                break
        if not overlaps_existing:
            if page is not None and not cand.bboxes:
                cand.bboxes = collect_bboxes_for_span(page.words, cand.start_char, cand.end_char)
            if cand.end_char > cand.start_char:
                cand.matched_text = text[cand.start_char : cand.end_char]
            cand.approved = cand.action != ActionType.FLAG_ONLY
            resolved.append(cand)

    for item in resolved:
        if item.end_char > item.start_char:
            item.matched_text = text[item.start_char : item.end_char]

    resolved.sort(key=lambda m: (m.page_index, m.start_char))
    return resolved
