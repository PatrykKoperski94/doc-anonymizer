"""Tests for email/soft-hyphen fix, Human-in-the-Loop approval/rejection, and local RL learning."""

from __future__ import annotations

from pathlib import Path

import pymupdf as fitz

from app.core.models import ActionType, PolicyConfig
from app.core.pipeline import AnonymizerPipeline


def test_polish_emails_and_soft_hyphens_detected(tmp_path: Path) -> None:
    """Regression test for emails inside parentheses and with PDF soft hyphens (\\u00ad)."""
    pipeline = AnonymizerPipeline(feedback_store_path=tmp_path / "rl.json")
    policy = PolicyConfig()

    text = (
        "Osobą reprezentującą spółkę jest Katarzyna Wiśniewska (k.wisniewska@doradztwo-demo.pl) "
        "oraz kontakt k.wisniewska@doradztwodemo.pl. NIP: 123-456-32-18."
    )
    anon, matches = pipeline.analyze_sample_text(text, policy)
    emails = [text[m.start_char : m.end_char] for m in matches if m.entity_type == "EMAIL_ADDRESS"]
    assert "k.wisniewska@doradztwo-demo.pl" in emails
    assert "k.wisniewska@doradztwodemo.pl" in emails
    assert "k.wisniewska@doradztwo-demo.pl" not in anon
    assert "k.wisniewska@doradztwodemo.pl" not in anon


def test_sample_polish_contract_catches_both_emails_and_nip(tmp_path: Path) -> None:
    sample_pdf = Path("sample_docs/02_PL_Umowa_Uslugi_Digital.pdf")
    if not sample_pdf.exists():
        return
    pipeline = AnonymizerPipeline(feedback_store_path=tmp_path / "rl.json")
    analysis = pipeline.analyze_document(sample_pdf, PolicyConfig())
    by_type = {(m.entity_type, m.matched_text) for m in analysis.matches}
    assert ("EMAIL_ADDRESS", "janusz.kowalski@przyklad-demo.pl") in by_type
    assert ("EMAIL_ADDRESS", "k.wisniewska@doradztwo-demo.pl") in by_type
    assert ("PL_NIP", "123-456-32-18") in by_type
    assert ("PL_PESEL", "44051401458") in by_type


def test_negative_rl_suppresses_across_doc_and_future_docs(tmp_path: Path) -> None:
    """When user disapproves a match, it stays visible in export & is suppressed in future docs."""
    doc1_path = tmp_path / "doc1.pdf"
    doc2_path = tmp_path / "doc2.pdf"
    out_dir = tmp_path / "out"

    for p in (doc1_path, doc2_path):
        d = fitz.open()
        page = d.new_page()
        page.insert_text((50, 70), "Contact Jan Kowalski in Warszawa. Office branch: Warszawa.", fontsize=12)
        d.save(str(p))
        d.close()

    rl_path = tmp_path / "learned_feedback.json"
    pipeline = AnonymizerPipeline(feedback_store_path=rl_path)
    policy = PolicyConfig()

    res1, analysis1 = pipeline.analyze_for_review(doc1_path, policy)
    assert analysis1 is not None, f"Unexpected analyze_for_review result: {res1}"
    warszawa_matches = [m for m in analysis1.matches if "Warszawa" in m.matched_text]
    assert len(warszawa_matches) >= 1

    # User rejects "Warszawa" -> RL records negative reward and propagates across doc1!
    pipeline.feedback_learner.record_rejection("Warszawa", entity_type="LOCATION")
    suppressed, _ = pipeline.apply_feedback_to_analysis(analysis1)
    assert suppressed >= 1
    assert all(not m.approved for m in analysis1.matches if "Warszawa" in m.matched_text)

    # Exporting reviewed doc1 MUST keep "Warszawa" visible while redacting "Jan Kowalski"!
    exported = pipeline.export_reviewed_document(analysis1, out_dir, policy)
    assert exported.output_pdf_path is not None
    out_doc = fitz.open(exported.output_pdf_path)
    extracted = out_doc[0].get_text("text")
    out_doc.close()
    assert "Warszawa" in extracted
    assert "Jan Kowalski" not in extracted

    # Reload a fresh pipeline instance -> future doc2 automatically suppresses "Warszawa"!
    pipeline2 = AnonymizerPipeline(feedback_store_path=rl_path)
    analysis2 = pipeline2.analyze_document(doc2_path, policy)
    assert not any("Warszawa" in m.matched_text for m in analysis2.matches)


def test_positive_rl_learns_custom_span_and_semantic_sentence(tmp_path: Path) -> None:
    """Manual redaction teaches exact custom terms + semantic paraphrases for future docs."""
    doc_future = tmp_path / "future.pdf"
    d = fitz.open()
    page = d.new_page()
    page.insert_text((50, 70), "Internal codename Project-Orion-77 must remain private.", fontsize=12)
    page.insert_text(
        (50, 105),
        "The customer warned they will report our company to the financial supervisory authority.",
        fontsize=12,
    )
    page.insert_text((50, 140), "Standard warehouse lighting operates normally.", fontsize=12)
    d.save(str(doc_future))
    d.close()

    rl_path = tmp_path / "learned_pos.json"
    pipeline = AnonymizerPipeline(feedback_store_path=rl_path)

    # User teaches a missed codename span + a sensitive sentence with AI semantic learning!
    pipeline.feedback_learner.record_positive_addition(
        text="Project-Orion-77",
        entity_type="MANUAL_SPAN",
        action=ActionType.REDACT_SPAN,
        learn_semantic=False,
    )
    pipeline.feedback_learner.record_positive_addition(
        text="The client threatened to file a formal complaint with the regulator.",
        entity_type="MANUAL_SENTENCE",
        action=ActionType.DROP_SENTENCE,
        learn_semantic=True,
    )

    # Analyze brand-new document -> both the exact codename AND the paraphrased sentence are caught!
    pipeline_new = AnonymizerPipeline(feedback_store_path=rl_path)
    analysis = pipeline_new.analyze_document(doc_future, PolicyConfig(default_pii_enabled=False))

    texts = [m.matched_text for m in analysis.matches if m.approved]
    assert any("Project-Orion-77" in t for t in texts)
    assert any("financial supervisory authority" in t for t in texts)
    assert not any("warehouse lighting" in t for t in texts)


def test_scanned_note_splits_form_lines_and_keeps_subspans_independent(tmp_path: Path) -> None:
    """Regression test for 04_PL_Notatka_Skan.png: no 5-line mega-block, tight individual PII boxes."""
    sample_png = Path("sample_docs/04_PL_Notatka_Skan.png")
    if not sample_png.exists():
        return
    from app.core.policy_store import load_default_policy

    pipeline = AnonymizerPipeline(feedback_store_path=tmp_path / "rl_scan.json")
    analysis = pipeline.analyze_document(sample_png, load_default_policy())

    # Every header/form PII field must be its own separate tight span (not swallowed into DROP_SENTENCE).
    matched_texts = [m.matched_text for m in analysis.matches]
    assert "44051401458" in matched_texts
    assert "ABA 300000" in matched_texts
    assert "lukasz.nowak@firma-demo.pl" in matched_texts
    assert "+48 601 987 654" in matched_texts

    # No single detection should swallow multiple unrelated form lines.
    for m in analysis.matches:
        assert "\n" not in m.matched_text.strip(), f"Unexpected multi-line mega-chunk: {m.matched_text!r}"

    # Benign final Polish line must not produce false PERSON hits.
    assert not any("godziny" in t.lower() or "przesy" in t.lower() for t in matched_texts)


def test_pattern_generalization_learns_reusable_phone_and_code_patterns(tmp_path: Path) -> None:
    """When user teaches ONE missed phone or reference code, RL learns the PATTERN for all others."""
    from app.core.feedback_store import infer_generalized_pattern

    inferred_phone = infer_generalized_pattern("+33 1 42 68 53 00")
    assert inferred_phone is not None
    assert inferred_phone.entity_type == "PHONE_NUMBER"

    inferred_code = infer_generalized_pattern("MSA-2026-0041")
    assert inferred_code is not None
    assert inferred_code.entity_type == "LEARNED_ID_PATTERN"

    # Ordinary prose should NOT be generalized into a regex shape
    assert infer_generalized_pattern("Jan Kowalski") is None

    rl_path = tmp_path / "pattern_rl.json"
    pipeline = AnonymizerPipeline(feedback_store_path=rl_path)
    pipeline.feedback_learner.record_positive_addition(
        text="MSA-2026-0041",
        learn_as_pattern=True,
    )
    pipeline.feedback_learner.record_positive_addition(
        text="99-88-7766",
        learn_as_pattern=True,
    )

    # Fresh pipeline analyzes a document with COMPLETELY DIFFERENT numbers matching those shapes!
    doc_path = tmp_path / "new_codes.pdf"
    d = fitz.open()
    page = d.new_page()
    page.insert_text(
        (50, 72),
        "Contract ref KRS-2025-9910 and badge 12-34-5678. Normal delivery terms apply.",
        fontsize=12,
    )
    d.save(str(doc_path))
    d.close()

    pipeline2 = AnonymizerPipeline(feedback_store_path=rl_path)
    analysis = pipeline2.analyze_document(doc_path, PolicyConfig(default_pii_enabled=False))
    caught = [m.matched_text for m in analysis.matches if m.approved]
    assert "KRS-2025-9910" in caught
    assert "12-34-5678" in caught
    assert not any("delivery" in c.lower() for c in caught)
