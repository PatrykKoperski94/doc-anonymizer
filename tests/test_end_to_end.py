"""End-to-end offline tests for digital PDFs, scanned PNG OCR, destructive redaction, and encryption."""

from __future__ import annotations

from pathlib import Path

import pymupdf as fitz  # PyMuPDF
from PIL import Image, ImageDraw, ImageFont

from app.core.models import ActionType, PolicyConfig, RuleMatchMode, SentenceRule
from app.core.pipeline import AnonymizerPipeline, verify_models_manifest, write_audit_reports


def _create_digital_bilingual_pdf(path: Path) -> None:
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    lines = [
        "Contract Agreement / Umowa Poufna",
        "Client: Jan Kowalski, PESEL: 44051401458, NIP: 123-456-32-18.",
        "Contact email: jan.kowalski@example.pl, phone: +48 600 123 456.",
        "Ta sekcja zawiera scisle poufne warunki ugody finansowej.",
        "The customer warned they will report us to the financial regulator.",
        "Standard equipment delivery is included in the agreement.",
    ]
    y = 72
    for line in lines:
        page.insert_text((50, y), line, fontsize=12)
        y += 28
    doc.save(str(path))
    doc.close()


def _create_scanned_polish_image(path: Path) -> None:
    img = Image.new("RGB", (1400, 700), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    # Try Windows Arial/Segoe UI font so Polish diacritics render crisply on the scan.
    font = None
    for candidate in (
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\calibri.ttf",
    ):
        if Path(candidate).exists():
            font = ImageFont.truetype(candidate, 34)
            break
    if font is None:
        font = ImageFont.load_default()

    lines = [
        "Dokument testowy - Skan PNG",
        "Klient: Łukasz Nowak, PESEL 44051401458",
        "Email: lukasz.nowak@firma.pl",
        "To zdanie zawiera ściśle poufne ustalenia stron.",
        "Zwykłe godziny otwarcia biura to 9 do 17.",
    ]
    y = 60
    for line in lines:
        draw.text((60, y), line, fill=(0, 0, 0), font=font)
        y += 85
    img.save(str(path))


def test_offline_models_manifest_integrity() -> None:
    ok, errors = verify_models_manifest()
    assert ok, f"Offline model manifest failed: {errors}"


def test_digital_pdf_destructive_redaction_and_markdown(tmp_path: Path) -> None:
    in_pdf = tmp_path / "bilingual_contract.pdf"
    out_dir = tmp_path / "out"
    _create_digital_bilingual_pdf(in_pdf)

    policy = PolicyConfig(
        export_markdown=True,
        semantic_enabled=True,
        sentence_rules=[
            SentenceRule(
                id="r-phrase",
                name="Confidential phrase",
                mode=RuleMatchMode.PHRASE,
                action=ActionType.DROP_SENTENCE,
                patterns=["scisle poufne", "ściśle poufne"],
            ),
            SentenceRule(
                id="r-sem",
                name="Regulator complaint",
                mode=RuleMatchMode.SEMANTIC,
                action=ActionType.DROP_SENTENCE,
                patterns=["The client threatened to file a formal complaint with the regulator."],
                threshold=0.58,
            ),
        ],
    )

    pipeline = AnonymizerPipeline()
    res, analysis = pipeline.process_file(in_pdf, out_dir, policy)

    assert res.status == "redacted"
    assert res.output_pdf_path is not None
    assert res.output_md_path is not None
    assert analysis is not None
    assert res.redacted_spans_count >= 3
    assert res.dropped_sentences_count >= 2

    # CRITICAL SECURITY CHECK: Verify raw PII & dropped sentences are COMPLETELY gone from PDF text!
    red_doc = fitz.open(res.output_pdf_path)
    try:
        extracted = "\n".join(p.get_text("text") for p in red_doc)
    finally:
        red_doc.close()

    assert "44051401458" not in extracted
    assert "123-456-32-18" not in extracted
    assert "jan.kowalski@example.pl" not in extracted
    assert "600 123 456" not in extracted
    assert "scisle poufne" not in extracted
    assert "financial regulator" not in extracted
    # Benign business text must still be intact!
    assert "equipment delivery is included" in extracted

    # Verify Markdown export has deterministic tokens & zero raw PII.
    md_text = Path(res.output_md_path).read_text(encoding="utf-8")
    assert "44051401458" not in md_text
    assert "jan.kowalski@example.pl" not in md_text
    assert "[PL_PESEL_1]" in md_text
    assert "[REDACTED SENTENCE]" in md_text
    assert "equipment delivery is included" in md_text

    # Verify audit report contains zero raw PII.
    json_rep, csv_rep = write_audit_reports([res], out_dir)
    for report_file in (json_rep, csv_rep):
        content = report_file.read_text(encoding="utf-8")
        assert "44051401458" not in content
        assert "jan.kowalski@example.pl" not in content
        assert "Jan Kowalski" not in content


def test_scanned_polish_png_ocr_and_pixel_redaction(tmp_path: Path) -> None:
    in_png = tmp_path / "polish_scan.png"
    out_dir = tmp_path / "out_scan"
    _create_scanned_polish_image(in_png)

    policy = PolicyConfig(
        export_markdown=True,
        sentence_rules=[
            SentenceRule(
                id="r-pl",
                name="Polish confidential",
                mode=RuleMatchMode.PHRASE,
                action=ActionType.DROP_SENTENCE,
                patterns=["poufne ustalenia", "ściśle poufne"],
            )
        ],
    )

    pipeline = AnonymizerPipeline()
    assert pipeline.ocr_engine.using_latin_model, "Expected vendored Latin EN+PL OCR model!"
    res, analysis = pipeline.process_file(in_png, out_dir, policy)

    assert res.status in ("redacted", "needs_review")
    assert res.scanned_pages == 1
    assert res.output_pdf_path is not None
    assert analysis is not None

    ocr_text = analysis.pages[0].text
    assert "44051401458" in ocr_text
    assert "lukasz.nowak@firma.pl" in ocr_text.lower()
    assert res.redacted_spans_count >= 2
    assert res.dropped_sentences_count >= 1

    # Flattened scanned output PDF must have ZERO hidden text layer!
    red_doc = fitz.open(res.output_pdf_path)
    try:
        assert red_doc[0].get_text("text").strip() == ""
        # Also verify black pixels were actually burned into the image!
        import numpy as np

        pix = red_doc[0].get_pixmap(dpi=100, alpha=False)
        arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
        black_pixels = int(np.sum((arr[:, :, 0] < 15) & (arr[:, :, 1] < 15) & (arr[:, :, 2] < 15)))
        assert black_pixels > 500
    finally:
        red_doc.close()


def test_encrypted_pdf_routed_to_needs_review(tmp_path: Path) -> None:
    enc_pdf = tmp_path / "locked.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Secret content 44051401458")
    doc.save(
        str(enc_pdf),
        encryption=fitz.PDF_ENCRYPT_AES_256,
        user_pw="secret123",
        owner_pw="owner123",
    )
    doc.close()

    pipeline = AnonymizerPipeline()
    res, analysis = pipeline.process_file(enc_pdf, tmp_path / "out_locked", PolicyConfig())
    assert res.status == "needs_review"
    assert analysis is None
    assert any("password" in r.lower() or "encrypted" in r.lower() for r in res.review_reasons)
