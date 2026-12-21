"""Regression tests for Tier 1 EN/PL precision filters, Tier 2 pure-ONNX GLiNER, and Polish UI localization."""

from __future__ import annotations

import sys

from app.core.gliner_engine import GlinerPiiEngine
from app.core.i18n import (
    get_language,
    localize_matched_text,
    localize_pattern_label,
    localize_review_reason,
    localize_rule_name,
    set_language,
)
from app.core.models import ActionType, DetectionMatch, PageContent
from app.core.pii_detector import PiiDetector, apply_document_coreference, dehyphenate_with_map
from app.core.policy_store import load_default_policy


def test_gliner_offline_pure_onnx_no_pytorch() -> None:
    """Offline weight-only Q8 GLiNER runs via onnxruntime + tokenizers with zero PyTorch."""
    engine = GlinerPiiEngine()
    assert engine.is_available, "Expected vendored models/gliner/model_q8w.onnx + tokenizer.json"

    text = (
        "FAKTURA VAT nr FV/2026/04/112. Sprzedawca: Kancelaria Nowak Sp. z o.o. "
        "Nabywca: Jan Kowalski, tel. +48 601 234 567, e-mail: k.wisniewska@doradztwo-demo.pl. "
        "Razem Netto Brutto Uwagi ZUS NFZ."
    )
    spans = engine.predict_entities(text, threshold=0.40)
    found = {(s.entity_type, s.text) for s in spans}

    assert "torch" not in sys.modules, "PyTorch must never be imported by pure-ONNX GLiNER"
    assert any("Jan Kowalski" in txt and et == "PERSON" for et, txt in found)
    assert any("Kancelaria Nowak" in txt and et == "ORGANIZATION" for et, txt in found)
    assert any("601 234 567" in txt for _et, txt in found)
    assert any("k.wisniewska@doradztwo-demo.pl" in txt for _et, txt in found)
    # Boilerplate headers must NOT be flagged
    flagged_joined = " | ".join(txt.lower() for _et, txt in found)
    for noise in ("faktura", "sprzedawca", "nabywca", "razem", "netto", "brutto", "uwagi", "zus", "nfz"):
        assert noise not in flagged_joined, f"Unexpected noise flagged by GLiNER: {noise}"


def test_tier1_and_tier2_rejects_noisy_invoice_and_contract_words() -> None:
    """Hybrid Presidio + spaCy + GLiNER catches real EN/PL PII and ignores boilerplate headings."""
    policy = load_default_policy()
    detector = PiiDetector()

    pl_doc = (
        "FAKTURA VAT nr FV/2026/05/009\n"
        "Sprzedawca: Biuro Rachunkowe Kancelaria Nowak Sp. z o.o., ul. Marszałkowska 84/12, 00-514 Warszawa\n"
        "Nabywca: Katarzyna Wiśniewska, tel. +48 512 345 678\n"
        "Razem do zapłaty: 4 500,00 PLN Netto / 5 535,00 PLN Brutto.\n"
        "Uwagi: Przelew w terminie 14 dni. Zgodnie z przepisami ZUS, NFZ oraz Kodeksu cywilnego.\n"
        "Załącznik nr 1: Protokół odbioru. Podpis wystawcy.\n"
    )
    hits_pl = detector.analyze_text(pl_doc, policy=policy, page_index=0)
    snips_pl = [pl_doc[m.start_char : m.end_char] for m in hits_pl]
    joined_pl = " | ".join(snips_pl)

    assert "Katarzyna Wiśniewska" in joined_pl
    assert "Kancelaria Nowak" in joined_pl
    assert "512 345 678" in joined_pl
    for forbidden in (
        "FAKTURA", "Sprzedawca", "Nabywca", "Razem", "Netto", "Brutto",
        "Uwagi", "Przelew", "ZUS", "NFZ", "Kodeksu cywilnego", "Załącznik", "Protokół", "Podpis",
    ):
        assert forbidden.lower() not in joined_pl.lower(), f"Over-flagged PL boilerplate: {forbidden!r} in {snips_pl}"

    en_doc = (
        "MASTER SERVICES AGREEMENT\n"
        "Section 1. Summary and Parties\n"
        "Between Northbridge Logistics Ltd. and Sarah Jenkins (+44 20 7946 0958, s.jenkins@northbridge-demo.example).\n"
        "Subtotal: 12,000 USD. Total due within 30 days. Appendix A: Standard Terms and Notes.\n"
    )
    hits_en = detector.analyze_text(en_doc, policy=policy, page_index=0)
    snips_en = [en_doc[m.start_char : m.end_char] for m in hits_en]
    joined_en = " | ".join(snips_en)

    assert "Northbridge Logistics" in joined_en
    assert "Sarah Jenkins" in joined_en
    assert "7946 0958" in joined_en
    assert "s.jenkins@northbridge-demo.example" in joined_en
    for forbidden in ("MASTER SERVICES AGREEMENT", "Section", "Summary", "Parties", "Subtotal", "Appendix", "Standard Terms", "Notes"):
        assert forbidden.lower() not in joined_en.lower(), f"Over-flagged EN boilerplate: {forbidden!r} in {snips_en}"


def test_ocr_dehyphenation_preserves_exact_original_offsets() -> None:
    """Line-break hyphens and soft hyphens are repaired for NER while keeping original char indices."""
    raw = "Kontakt: k.wisniewska@doradztwo\u00addemo.pl oraz Jan Kowal-\nski."
    norm, idx_map = dehyphenate_with_map(raw)
    assert "k.wisniewska@doradztwodemo.pl" in norm
    assert "Jan Kowalski." in norm
    assert len(norm) == len(idx_map)

    policy = load_default_policy()
    detector = PiiDetector()
    hits = detector.analyze_text(raw, policy=policy, page_index=0)
    snips = [raw[m.start_char : m.end_char] for m in hits]
    assert any("k.wisniewska@doradztwo" in s and "demo.pl" in s for s in snips)
    assert any("Jan Kowal" in s and "ski" in s for s in snips)


def test_document_level_coreference_rescues_multipage_surname_without_noise() -> None:
    """Confirmed surname from Page 1 propagates cleanly to Page 2 without touching boilerplate words."""
    policy = load_default_policy()
    p1 = PageContent(page_index=0, width=595, height=842, text="Klient: Jan Kowalski podpisał umowę.", is_scanned=False)
    p2 = PageContent(page_index=1, width=595, height=842, text="Uwagi: Kowalski zobowiązuje się do płatności. Załącznik nr 1.", is_scanned=False)

    seed_matches = [
        DetectionMatch(
            page_index=0,
            start_char=8,
            end_char=20,
            entity_type="PERSON",
            source="default_pii",
            rule_name="Default PII (PERSON)",
            action=ActionType.REDACT_SPAN,
            score=0.99,
            matched_text="Jan Kowalski",
        )
    ]
    out = apply_document_coreference([p1, p2], seed_matches, policy=policy)
    p2_hits = [m for m in out if m.page_index == 1]
    assert len(p2_hits) == 1
    assert p2.text[p2_hits[0].start_char : p2_hits[0].end_char] == "Kowalski"


def test_polish_display_localization_has_no_english_leaks(tmp_path, monkeypatch) -> None:
    """Every stored rule name, manual label, learned pattern, and review reason renders in Polish in PL mode."""
    monkeypatch.setenv("AUTO_ANONYMIZER_DATA_DIR", str(tmp_path))
    prev = get_language()
    try:
        set_language("pl")

        rule_cases = [
            ("Default PII (PERSON)", "Dane osobowe (Osoba)"),
            ("Default PII (ORGANIZATION)", "Dane osobowe (Firma / Organizacja)"),
            ("Default PII (PHONE_NUMBER)", "Dane osobowe (Numer telefonu)"),
            ("Default PII (EMAIL_ADDRESS)", "Dane osobowe (Adres e-mail)"),
            ("Default PII (PL_PESEL)", "Dane osobowe (PESEL)"),
            ("Default PII (PERSON) + Default PII (ORGANIZATION)", "Dane osobowe (Osoba) + Dane osobowe (Firma / Organizacja)"),
            ("Added by You", "Dodane przez Ciebie"),
            ("Added Sentence", "Dodane zdanie"),
            ("Trimmed Selection", "Przycięte zaznaczenie"),
            ("Split Line", "Rozdzielony wiersz"),
            ("Drawn Box", "Narysowana ramka"),
            ("Search Redaction", "Ukryte z wyszukiwania"),
            ("Learned term (Kowalski)", "Zapamiętane słowo (Kowalski)"),
            ("Learned Pattern: Phone / Number pattern (+XX XXX XXX XXX)", "Wyuczony wzorzec: Wzorzec telefonu / numeru (+XX XXX XXX XXX)"),
            ("Learned from your feedback (AI Semantic)", "Zapamiętane z Twoich decyzji (AI)"),
            ("Local: Poufny projekt", "Sesja: Poufny projekt"),
        ]
        for raw, expected in rule_cases:
            assert localize_rule_name(raw) == expected

        assert localize_matched_text("") == "(Narysowana ramka)"
        assert localize_matched_text("(Drawn Box)") == "(Narysowana ramka)"
        assert localize_matched_text("(Line Box)") == "(Ramka wiersza)"
        assert localize_pattern_label("Email address pattern") == "Wzorzec adresu e-mail"
        assert localize_pattern_label("Structured ID pattern (AAA-XXXX)") == "Wzorzec kodu / identyfikatora (AAA-XXXX)"

        reason_cases = [
            "2 page(s) failed (p. 2, 5): PDF is password-protected / encrypted.",
            "Low OCR confidence (52% < 65%)",
            "3 flagged sentence(s) awaiting approval",
            "No text detected on any page (blank or unreadable scan)",
            "PDF is password-protected / encrypted.",
            "Source file not found: umowa.pdf",
            "File is empty (0 bytes): pusta.pdf",
        ]
        for raw in reason_cases:
            pl = localize_review_reason(raw)
            assert pl != raw, f"Review reason was not translated to Polish: {raw!r}"
            for leaked in ("page(s)", "Low OCR", "flagged", "No text detected", "password-protected", "not found", "empty"):
                assert leaked not in pl, f"Leaked English phrase {leaked!r} in {pl!r}"
    finally:
        set_language(prev)
