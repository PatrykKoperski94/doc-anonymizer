"""User-defined sentence rule engine supporting Phrase, Wildcard, and offline Semantic matching."""

from __future__ import annotations

import re
import unicodedata
from typing import Optional

from app.core.models import (
    ActionType,
    DetectionMatch,
    PageContent,
    PolicyConfig,
    RuleMatchMode,
    SentenceRule,
    SentenceSpan,
)
from app.core.semantic_matcher import SemanticMatcher
from app.core.sentence_splitter import collect_bboxes_for_span, split_sentences

_SLOT_ALIASES = ("<NAME>", "<PERSON>", "<AMOUNT>", "<DATE>", "<ORG>", "<ANY>")


def _fold_diacritics_same_length(text: str) -> str:
    """Fold Polish and Latin diacritics 1-to-1 per character so string offsets stay identical."""
    out: list[str] = []
    for ch in text:
        if ch == "ł":
            out.append("l")
        elif ch == "Ł":
            out.append("L")
        else:
            decomp = unicodedata.normalize("NFD", ch)
            base = "".join(c for c in decomp if unicodedata.category(c) != "Mn")
            out.append(base[0] if base else ch)
    return "".join(out)


def _compile_wildcard_regex(pattern: str, case_sensitive: bool) -> re.Pattern[str]:
    """Safely compile a non-technical wildcard/slot template (*, ?, <NAME>, etc.) into regex."""
    normalized = pattern.strip()
    for alias in _SLOT_ALIASES:
        normalized = re.sub(re.escape(alias), "*", normalized, flags=re.IGNORECASE)

    # Collapse spaces in template into flexible whitespace match.
    parts: list[str] = []
    i = 0
    while i < len(normalized):
        ch = normalized[i]
        if ch == "*":
            parts.append(r".*?")
        elif ch == "?":
            parts.append(r".")
        elif ch.isspace():
            while i + 1 < len(normalized) and normalized[i + 1].isspace():
                i += 1
            parts.append(r"\s+")
        else:
            parts.append(re.escape(ch))
        i += 1

    flags = 0 if case_sensitive else re.IGNORECASE
    return re.compile("".join(parts), flags=flags | re.DOTALL)


def _compile_phrase_regex(phrase: str, case_sensitive: bool) -> re.Pattern[str]:
    """Compile a whitespace-normalized exact phrase pattern."""
    tokens = [re.escape(t) for t in phrase.strip().split() if t]
    if not tokens:
        return re.compile(r"(?!x)x")
    expr = r"\s+".join(tokens)
    flags = 0 if case_sensitive else re.IGNORECASE
    return re.compile(expr, flags=flags)


class SentenceRuleEngine:
    """Evaluates user-configured sentence rules against PageContent or raw text."""

    def __init__(self, semantic_matcher: Optional[SemanticMatcher] = None) -> None:
        self.semantic_matcher = semantic_matcher or SemanticMatcher()

    def evaluate_page(self, page: PageContent, policy: PolicyConfig) -> list[DetectionMatch]:
        """Evaluate all enabled SentenceRules on a PageContent."""
        return self._evaluate_sentences(
            sentences=page.sentences,
            policy=policy,
            page=page,
        )

    def evaluate_text(self, text: str, policy: PolicyConfig, page_index: int = 0) -> list[DetectionMatch]:
        """Evaluate all enabled SentenceRules on raw text (used in Rules tab live tester)."""
        sentences = split_sentences(text, page_index=page_index, words=None)
        return self._evaluate_sentences(
            sentences=sentences,
            policy=policy,
            page=None,
        )

    def _evaluate_sentences(
        self,
        sentences: list[SentenceSpan],
        policy: PolicyConfig,
        page: Optional[PageContent],
    ) -> list[DetectionMatch]:
        if not sentences:
            return []

        matches: list[DetectionMatch] = []
        sent_texts = [s.text for s in sentences]

        for rule in policy.sentence_rules:
            if not rule.enabled:
                continue
            clean_patterns = [p.strip() for p in rule.patterns if p.strip()]
            if not clean_patterns:
                continue

            if rule.mode == RuleMatchMode.PHRASE:
                matches.extend(self._run_regex_rule(rule, clean_patterns, sentences, page, wildcard=False))
            elif rule.mode == RuleMatchMode.WILDCARD:
                matches.extend(self._run_regex_rule(rule, clean_patterns, sentences, page, wildcard=True))
            elif rule.mode == RuleMatchMode.SEMANTIC:
                if not policy.semantic_enabled:
                    continue
                if not self.semantic_matcher.is_model_available:
                    continue
                scores = self.semantic_matcher.score_sentences(sent_texts, clean_patterns)
                for sent, sim in zip(sentences, scores):
                    if sim >= rule.threshold:
                        matches.append(
                            DetectionMatch(
                                page_index=sent.page_index,
                                start_char=sent.start_char,
                                end_char=sent.end_char,
                                entity_type="USER_RULE_SEMANTIC",
                                source="user_rule",
                                rule_name=rule.name,
                                action=rule.action,
                                score=round(sim, 4),
                                bboxes=list(sent.bboxes),
                            )
                        )
        return matches

    def _run_regex_rule(
        self,
        rule: SentenceRule,
        patterns: list[str],
        sentences: list[SentenceSpan],
        page: Optional[PageContent],
        wildcard: bool,
    ) -> list[DetectionMatch]:
        fold = not rule.case_sensitive
        norm_patterns = [_fold_diacritics_same_length(p) if fold else p for p in patterns]
        compiled = [
            _compile_wildcard_regex(p, rule.case_sensitive)
            if wildcard
            else _compile_phrase_regex(p, rule.case_sensitive)
            for p in norm_patterns
        ]
        entity_label = "USER_RULE_WILDCARD" if wildcard else "USER_RULE_PHRASE"
        hits: list[DetectionMatch] = []

        for sent in sentences:
            search_text = _fold_diacritics_same_length(sent.text) if fold else sent.text
            sentence_matched = False
            for rx in compiled:
                for m in rx.finditer(search_text):
                    if rule.action in (ActionType.DROP_SENTENCE, ActionType.FLAG_ONLY):
                        if not sentence_matched:
                            hits.append(
                                DetectionMatch(
                                    page_index=sent.page_index,
                                    start_char=sent.start_char,
                                    end_char=sent.end_char,
                                    entity_type=entity_label,
                                    source="user_rule",
                                    rule_name=rule.name,
                                    action=rule.action,
                                    score=1.0,
                                    bboxes=list(sent.bboxes),
                                )
                            )
                            sentence_matched = True
                        break
                    else:
                        # REDACT_SPAN: mask only the matched phrase/template inside the sentence.
                        abs_start = sent.start_char + m.start()
                        abs_end = sent.start_char + m.end()
                        boxes = (
                            collect_bboxes_for_span(page.words, abs_start, abs_end)
                            if page is not None
                            else []
                        )
                        hits.append(
                            DetectionMatch(
                                page_index=sent.page_index,
                                start_char=abs_start,
                                end_char=abs_end,
                                entity_type=entity_label,
                                source="user_rule",
                                rule_name=rule.name,
                                action=ActionType.REDACT_SPAN,
                                score=1.0,
                                bboxes=boxes,
                            )
                        )
                if sentence_matched:
                    break
        return hits
