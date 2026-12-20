"""Local offline reinforcement-learning feedback store with structural pattern generalization.

Learns from human-in-the-loop approvals, rejections, and manual redactions:
- Negative feedback suppresses repeated false positives across the current & future documents.
- Positive feedback on structured data (phone numbers, IDs, case numbers, postal/account codes)
  infers a REUSABLE REGEX PATTERN (not just the literal string!) so ALL similar numbers/codes
  are caught across this document and future documents.
- Positive feedback on plain phrases teaches diacritic-tolerant terms.
- Positive & negative sentence feedback trains an offline contrastive semantic policy using
  the vendored multilingual EN/PL ONNX embedding model.
"""

from __future__ import annotations

import json
import os
import re
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field

from app.core.models import ActionType, DetectionMatch, PageContent
from app.core.paths import get_feedback_store_path
from app.core.semantic_matcher import SemanticMatcher
from app.core.sentence_rules import _fold_diacritics_same_length
from app.core.sentence_splitter import collect_bboxes_for_span


def normalize_feedback_key(text: str) -> str:
    """Normalize text for stable cross-document matching (whitespace + case + diacritics)."""
    collapsed = re.sub(r"\s+", " ", text.strip())
    return _fold_diacritics_same_length(collapsed).casefold()


@dataclass
class InferredPattern:
    """A human-readable generalized pattern inferred from a user-selected span."""

    label: str
    regex: str
    entity_type: str
    human_shape: str


def infer_generalized_pattern(raw_text: str) -> Optional[InferredPattern]:
    """Infer a safe, reusable structural regex pattern from a manually redacted example.

    Examples:
    - '+44 20 7946 0958'  -> Phone pattern '+XX XX XXXX XXXX'
    - '(555) 234-5678'    -> Phone pattern '(XXX) XXX-XXXX'
    - 'MSA-2026-0041'     -> Code pattern 'AAA-XXXX-XXXX'
    - 'FV/2026/08/112'    -> Code pattern 'AA/XXXX/XX/XXX'
    - '123-456-32-18'     -> Numeric ID pattern 'XXX-XXX-XX-XX'
    - 'user@sub.domain.eu'-> Email pattern
    Returns None for ordinary prose/names that should NOT be generalized by character shape.
    """
    text = re.sub(r"\s+", " ", raw_text.strip())
    if not text or len(text) < 4 or len(text) > 64:
        return None

    # 1. Email-like span
    if re.fullmatch(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}", text):
        return InferredPattern(
            label="Email address pattern",
            regex=r"(?<![A-Za-z0-9._%+\-])[A-Za-z0-9._%+\-]+@[A-Za-z0-9][A-Za-z0-9.\-]*\.[A-Za-z]{2,}(?![A-Za-z0-9])",
            entity_type="EMAIL_ADDRESS",
            human_shape="name@domain.tld",
        )

    digits_only = re.sub(r"\D", "", text)
    letters_only = re.sub(r"[^A-Za-zĄĆĘŁŃÓŚŹŻąćęłńóśźż]", "", text)

    # Pure words with no digits (e.g. "Jan Kowalski" or "confidential clause") -> do not shape-regex.
    if not digits_only:
        return None

    # 2. Phone-like sequence: only digits, +, spaces, hyphens, parentheses, dots, 7..15 digits.
    if re.fullmatch(r"[\+\d\(\)\s\-\.]+", text) and 7 <= len(digits_only) <= 15:
        regex, shape = _build_digit_shape_regex(text, flexible_seps=True)
        # Ensure we don't accidentally match tiny plain integers inside larger numbers.
        return InferredPattern(
            label=f"Phone / Number pattern ({shape})",
            regex=regex,
            entity_type="PHONE_NUMBER",
            human_shape=shape,
        )

    # 3. Formatted numeric ID / account / postal / reference number (no letters, has separators or >= 5 digits)
    if re.fullmatch(r"[\d\s\-\./]+", text) and (len(digits_only) >= 5 or "-" in text or "/" in text):
        regex, shape = _build_digit_shape_regex(text, flexible_seps=False)
        return InferredPattern(
            label=f"Numeric ID pattern ({shape})",
            regex=regex,
            entity_type="LEARNED_NUMBER_PATTERN",
            human_shape=shape,
        )

    # 4. Structured alphanumeric identifier / case / contract / IBAN-like code
    # e.g. 'MSA-2026-0041', 'FV/2026/08/112', 'DE89 3704 0044 0532 0130 00', 'CASE#12345'
    tokens = text.split(" ")
    if len(tokens) <= 7 and len(digits_only) >= 3 and len(letters_only) >= 1:
        # Avoid generalizing full sentences that just happen to contain a year/number.
        if len(tokens) >= 4 and not re.fullmatch(r"[A-Z0-9\s\-/_\.#]+", text):
            return None
        regex, shape = _build_alnum_shape_regex(text)
        if regex:
            return InferredPattern(
                label=f"Structured ID pattern ({shape})",
                regex=regex,
                entity_type="LEARNED_ID_PATTERN",
                human_shape=shape,
            )

    return None


def _build_digit_shape_regex(text: str, flexible_seps: bool = True) -> tuple[str, str]:
    """Turn '+44 20 7946 0958' into regex matching any number with that grouping/shape."""
    parts: list[str] = []
    shape_parts: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch.isdigit():
            j = i
            while j < n and text[j].isdigit():
                j += 1
            run_len = j - i
            parts.append(rf"\d{{{run_len}}}")
            shape_parts.append("X" * run_len)
            i = j
        elif ch == "+":
            parts.append(r"\+")
            shape_parts.append("+")
            i += 1
        elif ch in " -." and flexible_seps:
            j = i
            while j < n and text[j] in " -.":
                j += 1
            parts.append(r"[\s\-\.]?")
            shape_parts.append(ch)
            i = j
        elif ch.isspace():
            j = i
            while j < n and text[j].isspace():
                j += 1
            parts.append(r"\s+")
            shape_parts.append(" ")
            i = j
        else:
            parts.append(re.escape(ch))
            shape_parts.append(ch)
            i += 1

    body = "".join(parts)
    # Use clean non-digit boundaries so we never match a slice inside a longer number.
    prefix = r"(?<![\dA-Za-z])" if text[0].isalnum() else r"(?<!\d)"
    suffix = r"(?![\dA-Za-z])" if text[-1].isalnum() else r"(?!\d)"
    return f"{prefix}{body}{suffix}", "".join(shape_parts)


def _build_alnum_shape_regex(text: str) -> tuple[Optional[str], str]:
    """Turn 'MSA-2026-0041' or 'AB 123456' into a reusable structural regex."""
    parts: list[str] = []
    shape_parts: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch.isdigit():
            j = i
            while j < n and text[j].isdigit():
                j += 1
            run_len = j - i
            parts.append(rf"\d{{{run_len}}}")
            shape_parts.append("X" * run_len)
            i = j
        elif ch.isalpha():
            j = i
            while j < n and text[j].isalpha():
                j += 1
            run_len = j - i
            segment = text[i:j]
            if segment.isupper():
                parts.append(rf"[A-Z]{{{run_len}}}")
                shape_parts.append("A" * run_len)
            elif segment.islower():
                parts.append(rf"[a-z]{{{run_len}}}")
                shape_parts.append("a" * run_len)
            else:
                parts.append(rf"[A-Za-z]{{{run_len}}}")
                shape_parts.append("A" * run_len)
            i = j
        elif ch.isspace():
            j = i
            while j < n and text[j].isspace():
                j += 1
            parts.append(r"\s+")
            shape_parts.append(" ")
            i = j
        else:
            parts.append(re.escape(ch))
            shape_parts.append(ch)
            i += 1

    body = "".join(parts)
    try:
        re.compile(body)
    except re.error:
        return None, ""
    return rf"(?<![A-Za-z0-9]){body}(?![A-Za-z0-9])", "".join(shape_parts)


class TermFeedback(BaseModel):
    """Cumulative RL reward record for a specific text span or phrase."""

    key: str
    display_text: str
    entity_type: str = "LEARNED_TERM"
    action: ActionType = ActionType.REDACT_SPAN
    approvals: int = 0
    rejections: int = 0
    reward: float = 0.0  # > 0 => prefer redact; < 0 => suppress


class LearnedPattern(BaseModel):
    """A reusable structural regex pattern generalized from user redactions."""

    id: str = Field(default_factory=lambda: f"pat-{uuid.uuid4().hex[:8]}")
    label: str
    human_shape: str
    example: str
    regex: str
    entity_type: str = "LEARNED_PATTERN"
    action: ActionType = ActionType.REDACT_SPAN
    enabled: bool = True
    approvals: int = 1
    rejections: int = 0
    reward: float = 1.0


class FeedbackMemory(BaseModel):
    """Serializable local RL memory saved to learned_feedback.json."""

    enabled: bool = True
    semantic_threshold: float = Field(default=0.62, ge=0.40, le=0.95)
    terms: dict[str, TermFeedback] = Field(default_factory=dict)
    learned_patterns: list[LearnedPattern] = Field(default_factory=list)
    semantic_positives: list[str] = Field(default_factory=list)
    semantic_negatives: list[str] = Field(default_factory=list)


class FeedbackLearner:
    """Online local preference learner that updates immediately on every user decision."""

    def __init__(
        self,
        store_path: Optional[Path] = None,
        semantic_matcher: Optional[SemanticMatcher] = None,
    ) -> None:
        self.store_path = store_path or get_feedback_store_path()
        self.semantic_matcher = semantic_matcher or SemanticMatcher()
        self.version: int = 0
        self.memory = self.load()

    def load(self) -> FeedbackMemory:
        if self.store_path.exists():
            try:
                data = json.loads(self.store_path.read_text(encoding="utf-8"))
                return FeedbackMemory.model_validate(data)
            except Exception:
                return FeedbackMemory()
        return FeedbackMemory()

    def save(self) -> None:
        self.version += 1
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.store_path.with_suffix(self.store_path.suffix + ".tmp")
        tmp.write_text(
            self.memory.model_dump_json(indent=2),
            encoding="utf-8",
        )
        os.replace(tmp, self.store_path)

    def clear_all(self) -> None:
        self.memory = FeedbackMemory(enabled=self.memory.enabled)
        self.save()

    def remove_term(self, key: str) -> None:
        if key in self.memory.terms:
            del self.memory.terms[key]
            self.save()

    def remove_pattern(self, pattern_id: str) -> None:
        self.memory.learned_patterns = [p for p in self.memory.learned_patterns if p.id != pattern_id]
        self.save()

    def remove_semantic_positive(self, sentence: str) -> None:
        self.memory.semantic_positives = [s for s in self.memory.semantic_positives if s != sentence]
        self.save()

    def remove_semantic_negative(self, sentence: str) -> None:
        self.memory.semantic_negatives = [s for s in self.memory.semantic_negatives if s != sentence]
        self.save()

    # ------------------------------------------------------------------
    # Recording RL rewards from human-in-the-loop actions
    # ------------------------------------------------------------------

    def record_rejection(
        self,
        text: str,
        entity_type: str = "PII",
        action: ActionType = ActionType.REDACT_SPAN,
        is_sentence: bool = False,
        source_rule_name: str = "",
    ) -> None:
        """Record negative reward when the user disapproves a machine or learned detection."""
        clean = re.sub(r"\s+", " ", text.strip())
        if not clean:
            return

        # Penalize a learned pattern if the user rejected one of its matches!
        for pat in self.memory.learned_patterns:
            if pat.label and pat.label in source_rule_name:
                pat.rejections += 1
                pat.reward -= 1.0
                if pat.reward <= -1.0:
                    pat.enabled = False

        key = normalize_feedback_key(clean)
        rec = self.memory.terms.get(key)
        if rec is None:
            rec = TermFeedback(
                key=key,
                display_text=clean[:120],
                entity_type=entity_type,
                action=action,
            )
            self.memory.terms[key] = rec
        rec.rejections += 1
        rec.reward = min(-1.0, rec.reward - 1.0)

        if is_sentence or len(clean.split()) >= 5:
            if clean in self.memory.semantic_positives:
                self.memory.semantic_positives.remove(clean)
            if clean not in self.memory.semantic_negatives:
                self.memory.semantic_negatives.append(clean)

        self.save()

    def record_positive_pattern(
        self,
        text: str,
        inferred: Optional[InferredPattern] = None,
        action: ActionType = ActionType.REDACT_SPAN,
    ) -> Optional[LearnedPattern]:
        """Teach a generalized structural regex pattern from an example string."""
        clean = re.sub(r"\s+", " ", text.strip())
        pat_info = inferred or infer_generalized_pattern(clean)
        if pat_info is None:
            return None

        # Reinforce existing identical regex pattern instead of duplicating it.
        for existing in self.memory.learned_patterns:
            if existing.regex == pat_info.regex:
                existing.approvals += 1
                existing.reward = max(1.0, existing.reward + 1.0)
                existing.enabled = True
                self.save()
                return existing

        new_pat = LearnedPattern(
            label=pat_info.label,
            human_shape=pat_info.human_shape,
            example=clean[:80],
            regex=pat_info.regex,
            entity_type=pat_info.entity_type,
            action=action,
        )
        self.memory.learned_patterns.append(new_pat)
        self.save()
        return new_pat

    def record_positive_addition(
        self,
        text: str,
        entity_type: str = "LEARNED_TERM",
        action: ActionType = ActionType.REDACT_SPAN,
        learn_semantic: bool = False,
        learn_as_pattern: bool = False,
    ) -> Optional[LearnedPattern]:
        """Record positive reward when user manually adds a missed redaction.

        If `learn_as_pattern=True` and a structural pattern can be inferred (phone, ID, code),
        learns the reusable pattern instead of only memorizing the single literal string.
        """
        clean = re.sub(r"\s+", " ", text.strip())
        if not clean:
            return None

        if learn_as_pattern:
            pat = self.record_positive_pattern(clean, action=action)
            if pat is not None:
                return pat

        key = normalize_feedback_key(clean)
        rec = self.memory.terms.get(key)
        if rec is None:
            rec = TermFeedback(
                key=key,
                display_text=clean[:120],
                entity_type=entity_type,
                action=action,
            )
            self.memory.terms[key] = rec
        rec.approvals += 1
        rec.action = action
        rec.entity_type = entity_type
        rec.reward = max(1.0, rec.reward + 1.0)

        word_count = len(clean.split())
        if learn_semantic or action == ActionType.DROP_SENTENCE or word_count >= 6:
            if clean in self.memory.semantic_negatives:
                self.memory.semantic_negatives.remove(clean)
            if clean not in self.memory.semantic_positives:
                self.memory.semantic_positives.append(clean)

        self.save()
        return None

    def record_confirmation(self, text: str, entity_type: str, action: ActionType) -> None:
        """Record gentle positive reinforcement when user explicitly re-approves a detection."""
        clean = re.sub(r"\s+", " ", text.strip())
        if not clean:
            return
        key = normalize_feedback_key(clean)
        rec = self.memory.terms.get(key)
        if rec is not None:
            rec.approvals += 1
            rec.reward += 1.0
            if rec.reward >= 0 and clean in self.memory.semantic_negatives:
                self.memory.semantic_negatives.remove(clean)
            self.save()

    # ------------------------------------------------------------------
    # Applying learned RL preferences to pages & detections
    # ------------------------------------------------------------------

    def is_suppressed(self, text: str) -> bool:
        """Return True if user previously gave net negative feedback for this term."""
        if not self.memory.enabled or not text.strip():
            return False
        key = normalize_feedback_key(text)
        rec = self.memory.terms.get(key)
        return rec is not None and rec.reward <= -1.0

    def filter_machine_matches(
        self,
        text: str,
        matches: list[DetectionMatch],
    ) -> list[DetectionMatch]:
        """Suppress detections the user previously rejected (exact or contrastive semantic)."""
        if not self.memory.enabled or not matches:
            return matches

        kept: list[DetectionMatch] = []
        semantic_negs = [s for s in self.memory.semantic_negatives if s.strip()]
        semantic_poss = [s for s in self.memory.semantic_positives if s.strip()]
        can_score_sem = bool(semantic_negs) and self.semantic_matcher.is_model_available

        for m in matches:
            snippet = m.matched_text or (
                text[m.start_char : m.end_char] if m.end_char > m.start_char else ""
            )
            if snippet and self.is_suppressed(snippet):
                continue

            if (
                can_score_sem
                and m.entity_type in ("USER_RULE_SEMANTIC", "LEARNED_SEMANTIC")
                and snippet
            ):
                neg_sim = self.semantic_matcher.score_sentences([snippet], semantic_negs)[0]
                pos_sim = (
                    self.semantic_matcher.score_sentences([snippet], semantic_poss)[0]
                    if semantic_poss
                    else 0.0
                )
                if neg_sim >= 0.72 and neg_sim > pos_sim:
                    continue

            kept.append(m)
        return kept

    def find_learned_matches_on_page(self, page: PageContent) -> list[DetectionMatch]:
        """Apply learned structural patterns, exact terms, and contrastive semantic rules."""
        if not self.memory.enabled or not page.text.strip():
            return []

        hits: list[DetectionMatch] = []
        folded_page = _fold_diacritics_same_length(page.text)

        # 1. Learned structural regex patterns (phones, IDs, case numbers, formatted codes)
        for pat in self.memory.learned_patterns:
            if not pat.enabled or pat.reward < 1.0:
                continue
            try:
                rx = re.compile(pat.regex)
            except re.error:
                continue
            for m in rx.finditer(page.text):
                start, end = m.start(), m.end()
                snippet = page.text[start:end]
                if self.is_suppressed(snippet):
                    continue
                boxes = collect_bboxes_for_span(page.words, start, end)
                hits.append(
                    DetectionMatch(
                        page_index=page.page_index,
                        start_char=start,
                        end_char=end,
                        entity_type=pat.entity_type,
                        source="learned_rl",
                        rule_name=f"Learned Pattern: {pat.label}",
                        action=pat.action,
                        score=min(0.99, 0.90 + 0.03 * pat.approvals),
                        bboxes=boxes,
                        approved=True,
                        matched_text=snippet,
                    )
                )

        # 2. Positively learned exact/phrase spans (diacritic-tolerant, case-insensitive).
        for rec in self.memory.terms.values():
            if rec.reward < 1.0:
                continue
            tokens = [re.escape(t) for t in rec.key.split() if t]
            if not tokens:
                continue
            expr = r"\s+".join(tokens)
            if rec.key[0].isalnum():
                expr = r"(?<!\w)" + expr
            if rec.key[-1].isalnum():
                expr = expr + r"(?!\w)"
            rx = re.compile(expr, flags=re.IGNORECASE)

            for m in rx.finditer(folded_page):
                start, end = m.start(), m.end()
                if rec.action == ActionType.DROP_SENTENCE:
                    sent = _find_enclosing_sentence(page, start, end)
                    if sent is not None:
                        start, end = sent.start_char, sent.end_char
                        boxes = list(sent.bboxes)
                    else:
                        boxes = collect_bboxes_for_span(page.words, start, end)
                else:
                    boxes = collect_bboxes_for_span(page.words, start, end)

                hits.append(
                    DetectionMatch(
                        page_index=page.page_index,
                        start_char=start,
                        end_char=end,
                        entity_type=rec.entity_type,
                        source="learned_rl",
                        rule_name=f"Learned term ({rec.display_text[:30]})",
                        action=rec.action,
                        score=min(0.99, 0.85 + 0.05 * rec.approvals),
                        bboxes=boxes,
                        approved=True,
                        matched_text=page.text[start:end],
                    )
                )

        # 3. Contrastive semantic positive/negative sentence policy (EN+PL offline embeddings).
        pos_examples = [s for s in self.memory.semantic_positives if s.strip()]
        neg_examples = [s for s in self.memory.semantic_negatives if s.strip()]
        if pos_examples and page.sentences and self.semantic_matcher.is_model_available:
            sent_texts = [s.text for s in page.sentences]
            pos_scores = self.semantic_matcher.score_sentences(sent_texts, pos_examples)
            neg_scores = (
                self.semantic_matcher.score_sentences(sent_texts, neg_examples)
                if neg_examples
                else [0.0] * len(sent_texts)
            )
            for sent, p_sim, n_sim in zip(page.sentences, pos_scores, neg_scores):
                penalty = 0.35 * max(0.0, n_sim - 0.45)
                effective = p_sim - penalty
                if effective >= self.memory.semantic_threshold and not self.is_suppressed(sent.text):
                    hits.append(
                        DetectionMatch(
                            page_index=page.page_index,
                            start_char=sent.start_char,
                            end_char=sent.end_char,
                            entity_type="LEARNED_SEMANTIC",
                            source="learned_rl",
                            rule_name="Learned from your feedback (AI Semantic)",
                            action=ActionType.DROP_SENTENCE,
                            score=round(float(effective), 4),
                            bboxes=list(sent.bboxes),
                            approved=True,
                            matched_text=sent.text,
                        )
                    )

        return hits

    def find_learned_matches_on_text(self, text: str, page_index: int = 0) -> list[DetectionMatch]:
        """Apply learned RL preferences on raw text (for Sample Tester)."""
        from app.core.sentence_splitter import split_sentences

        fake_page = PageContent(
            page_index=page_index,
            width=0.0,
            height=0.0,
            text=text,
            is_scanned=False,
            words=[],
            sentences=split_sentences(text, page_index=page_index, words=[]),
        )
        return self.find_learned_matches_on_page(fake_page)


def _find_enclosing_sentence(page: PageContent, start: int, end: int):
    for s in page.sentences:
        if s.start_char <= start and end <= s.end_char:
            return s
    return None
