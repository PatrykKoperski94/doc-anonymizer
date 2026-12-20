"""Unit tests for EN/PL sentence splitting, phrase/wildcard/semantic rules, allowlist, and precedence."""

from app.core.models import (
    ActionType,
    DetectionMatch,
    PolicyConfig,
    RuleMatchMode,
    SentenceRule,
)
from app.core.policy_engine import merge_matches
from app.core.sentence_rules import SentenceRuleEngine
from app.core.sentence_splitter import split_sentences


def test_abbreviation_aware_en_pl_sentence_splitting() -> None:
    text = (
        "Dr. Jan Kowalski zam. ul. Marszałkowska 10 w Warszawie reprezentuje Acme sp. z o.o. "
        "Umowa weszła w życie dnia 12.05.2026 r. "
        "Standard terms apply."
    )
    sents = split_sentences(text)
    assert len(sents) == 3
    assert sents[0].text.startswith("Dr. Jan Kowalski")
    assert sents[0].text.endswith("sp. z o.o.")
    assert "12.05.2026" in sents[1].text
    assert sents[2].text == "Standard terms apply."


def test_phrase_and_wildcard_rules() -> None:
    text = (
        "This section is strictly confidential and must not be shared. "
        "Approved by John Smith for 50000 EUR yesterday. "
        "Regular delivery schedule applies."
    )
    policy = PolicyConfig(
        default_pii_enabled=False,
        sentence_rules=[
            SentenceRule(
                id="r1",
                name="Confidential phrase",
                mode=RuleMatchMode.PHRASE,
                action=ActionType.DROP_SENTENCE,
                patterns=["strictly confidential"],
            ),
            SentenceRule(
                id="r2",
                name="Approval line",
                mode=RuleMatchMode.WILDCARD,
                action=ActionType.REDACT_SPAN,
                patterns=["approved by * for * EUR"],
            ),
        ],
    )
    engine = SentenceRuleEngine()
    hits = engine.evaluate_text(text, policy)
    assert len(hits) == 2
    drop_hit = [h for h in hits if h.action == ActionType.DROP_SENTENCE][0]
    span_hit = [h for h in hits if h.action == ActionType.REDACT_SPAN][0]
    assert text[drop_hit.start_char : drop_hit.end_char].startswith("This section is strictly confidential")
    assert text[span_hit.start_char : span_hit.end_char] == "Approved by John Smith for 50000 EUR"


def test_precedence_and_allowlist() -> None:
    text = "Acme Public Corp signed a confidential settlement with Jan Kowalski."
    pii_hits = [
        DetectionMatch(
            page_index=0,
            start_char=0,
            end_char=16,
            entity_type="ORGANIZATION",
            source="default_pii",
            rule_name="Default PII (ORGANIZATION)",
            action=ActionType.REDACT_SPAN,
            score=0.9,
        ),
        DetectionMatch(
            page_index=0,
            start_char=55,
            end_char=67,
            entity_type="PERSON",
            source="default_pii",
            rule_name="Default PII (PERSON)",
            action=ActionType.REDACT_SPAN,
            score=0.9,
        ),
    ]
    rule_hits = [
        DetectionMatch(
            page_index=0,
            start_char=0,
            end_char=len(text),
            entity_type="USER_RULE_PHRASE",
            source="user_rule",
            rule_name="Confidential settlement",
            action=ActionType.DROP_SENTENCE,
            score=1.0,
        ),
    ]
    # 1. DROP_SENTENCE wins over overlapping REDACT_SPAN.
    policy_drop = PolicyConfig(allowlist=["Acme Public Corp"])
    merged = merge_matches(text, pii_hits, rule_hits, policy_drop)
    assert len(merged) == 1
    assert merged[0].action == ActionType.DROP_SENTENCE

    # 2. Without DROP_SENTENCE, allowlist suppresses Acme Public Corp but keeps Jan Kowalski.
    merged_allow = merge_matches(text, pii_hits, [], policy_drop)
    assert len(merged_allow) == 1
    assert text[merged_allow[0].start_char : merged_allow[0].end_char] == "Jan Kowalski"


def test_offline_semantic_en_pl_matching() -> None:
    text = (
        "The customer warned they will report our company to the financial supervisory authority. "
        "Obie strony osiągnęły prywatne porozumienie poza sądem. "
        "The printer paper will be delivered to the office on Tuesday morning."
    )
    policy = PolicyConfig(
        default_pii_enabled=False,
        semantic_enabled=True,
        sentence_rules=[
            SentenceRule(
                id="sem1",
                name="Dispute or settlement",
                mode=RuleMatchMode.SEMANTIC,
                action=ActionType.DROP_SENTENCE,
                patterns=[
                    "The client threatened to file a formal complaint with the regulator.",
                    "Strony zawarły poufną ugodę pozasądową.",
                ],
                threshold=0.50,
            )
        ],
    )
    engine = SentenceRuleEngine()
    assert engine.semantic_matcher.is_model_available, "Vendored offline embedding model missing!"
    hits = engine.evaluate_text(text, policy)
    matched_texts = [text[h.start_char : h.end_char] for h in hits]
    assert any("financial supervisory authority" in s for s in matched_texts)
    assert any("poza sądem" in s for s in matched_texts)
    assert not any("printer paper" in s for s in matched_texts)
