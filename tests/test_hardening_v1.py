"""v1.0 release hardening tests: corrupt inputs, Unicode filenames, zero-PII leaks, metadata scrubbing, and new detectors."""

from __future__ import annotations

import zipfile
from pathlib import Path

import pymupdf as fitz

from app.core.exporter_bundle import export_session_to_zip
from app.core.models import PolicyConfig
from app.core.pii_detector import PiiDetector
from app.core.pipeline import AnonymizerPipeline
from app.core.policy_store import load_policy, save_policy


def test_corrupt_and_empty_files_handled_gracefully(tmp_path: Path) -> None:
    pipeline = AnonymizerPipeline(feedback_store_path=tmp_path / "rl.json")
    policy = PolicyConfig()

    empty_pdf = tmp_path / "empty.pdf"
    empty_pdf.write_bytes(b"")
    res_empty, an_empty = pipeline.analyze_for_review(empty_pdf, policy)
    assert an_empty is None
    assert res_empty.status == "needs_review"

    bad_pdf = tmp_path / "corrupt.pdf"
    bad_pdf.write_bytes(b"NOT A REAL PDF FILE CONTENT")
    res_bad, an_bad = pipeline.analyze_for_review(bad_pdf, policy)
    assert an_bad is None
    assert res_bad.status == "needs_review"

    bad_png = tmp_path / "broken.png"
    bad_png.write_bytes(b"\x89PNG\r\n\x1a\nCORRUPT")
    res_png, an_png = pipeline.analyze_for_review(bad_png, policy)
    assert an_png is None
    assert res_png.status == "needs_review"

    missing = tmp_path / "does_not_exist.pdf"
    res_miss, an_miss = pipeline.analyze_for_review(missing, policy)
    assert an_miss is None
    assert res_miss.status == "needs_review"


def test_corrupt_policy_json_falls_back_to_defaults(tmp_path: Path) -> None:
    corrupt_path = tmp_path / "policy.json"
    corrupt_path.write_text("{broken json!!!", encoding="utf-8")
    loaded = load_policy(corrupt_path)
    assert loaded.default_pii_enabled is True
    assert "PL_PESEL" in loaded.enabled_pii_entities

    # Atomic save round-trips cleanly
    save_policy(loaded, corrupt_path)
    reloaded = load_policy(corrupt_path)
    assert reloaded.enabled_pii_entities == loaded.enabled_pii_entities


def test_polish_unicode_filename_metadata_scrubbing_and_zero_pii_reports(tmp_path: Path) -> None:
    pdf_path = tmp_path / "Załącznik_Śląsk_Żółć.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text(
        (50, 72),
        "Client: Jan Kowalski, email jan.kowalski@secret-corp.pl, PESEL: 44051401458, ul. Marszalkowska 142/18",
        fontsize=11,
    )
    doc.set_metadata({"author": "Secret Real Author Name", "title": "Confidential Client File", "subject": "PESEL 44051401458"})
    doc.save(str(pdf_path))
    doc.close()

    pipeline = AnonymizerPipeline(feedback_store_path=tmp_path / "rl.json")
    policy = PolicyConfig()
    res, analysis = pipeline.analyze_for_review(pdf_path, policy)
    assert analysis is not None

    # Special Windows characters & trailing dots in session name must sanitize safely
    zip_path, updated = export_session_to_zip(
        session_name='Audit: 2026 / Q4 * "Confidential"...',
        documents=[(pdf_path, analysis.pages, analysis.matches, res)],
        output_dir=tmp_path / "exports",
        policy=policy,
        include_markdown=True,
        include_docx_for_images=True,
    )
    assert zip_path.exists()
    assert updated[0].status == "redacted"

    # Verify PDF metadata & underlying text are truly scrubbed
    red_pdf = Path(updated[0].output_pdf_path)
    with fitz.open(str(red_pdf)) as out_doc:
        meta = out_doc.metadata or {}
        assert "Secret Real Author" not in (meta.get("author") or "")
        assert "Confidential Client" not in (meta.get("title") or "")
        extracted = out_doc[0].get_text()
        assert "jan.kowalski@secret-corp.pl" not in extracted
        assert "44051401458" not in extracted

    # Verify zero raw PII leaked into audit reports or LLM_INSTRUCTIONS.txt
    with zipfile.ZipFile(zip_path) as zf:
        for report_name in ("redaction_report.json", "redaction_report.csv", "LLM_INSTRUCTIONS.txt"):
            body = zf.read(report_name).decode("utf-8")
            assert "jan.kowalski@secret-corp.pl" not in body
            assert "44051401458" not in body
            assert "Jan Kowalski" not in body


def test_missing_source_during_zip_export_does_not_crash(tmp_path: Path) -> None:
    pdf_path = tmp_path / "temp_doc.pdf"
    doc = fitz.open()
    doc.new_page().insert_text((50, 72), "Contact: anna.nowak@demo.pl", fontsize=12)
    doc.save(str(pdf_path))
    doc.close()

    pipeline = AnonymizerPipeline(feedback_store_path=tmp_path / "rl.json")
    policy = PolicyConfig()
    res, analysis = pipeline.analyze_for_review(pdf_path, policy)
    assert analysis is not None

    # Simulate user deleting the source file after scanning
    pdf_path.unlink()

    zip_path, updated = export_session_to_zip(
        session_name="Missing Source Test",
        documents=[(pdf_path, analysis.pages, analysis.matches, res)],
        output_dir=tmp_path / "out",
        policy=policy,
    )
    assert zip_path.exists()
    assert updated[0].status == "error"
    assert "not found" in (updated[0].error_message or "").lower()


def test_v1_enhanced_recognizers_addresses_postcodes_and_date_noise() -> None:
    det = PiiDetector()
    policy = PolicyConfig()
    sample = (
        "Property at 221B Baker Street, NW1 6XE and os. Przyjaźni 12 lok. 4, 61-805 Poznań. "
        "US Desk: 212-555-0194. PESEL: 81021903354. "
        "Annual maintenance fee and Quarterly schedule apply during business hours."
    )
    matches = det.analyze_text(sample, policy)
    spans = {sample[m.start_char:m.end_char] for m in matches}
    joined = " || ".join(spans)
    assert "221B Baker Street" in joined
    assert "NW1 6XE" in joined
    assert "os. Przyjaźni 12 lok. 4" in joined
    assert "212-555-0194" in joined
    assert "81021903354" in joined
    # Generic frequency/schedule words must NOT be falsely flagged as DATE_TIME
    for noise in ("Annual", "Quarterly", "schedule", "business hours"):
        assert not any(m.entity_type == "DATE_TIME" and noise.lower() in sample[m.start_char:m.end_char].lower() for m in matches)


def test_dates_excluded_by_default_and_toggleable_plus_v2_migration(tmp_path: Path) -> None:
    from app.core.models import DEFAULT_PII_ENTITIES
    from app.core.policy_store import load_default_policy, load_policy

    # 1. Fresh default policy excludes DATE_TIME and includes STREET_ADDRESS + UK_POSTCODE
    assert "DATE_TIME" not in DEFAULT_PII_ENTITIES
    assert "STREET_ADDRESS" in DEFAULT_PII_ENTITIES
    assert "UK_POSTCODE" in DEFAULT_PII_ENTITIES
    default_pol = load_default_policy()
    assert "DATE_TIME" not in default_pol.enabled_pii_entities

    det = PiiDetector()
    sample = "Invoice dated May 14, 2026 (14.05.2026) for Jan Kowalski, email jan@demo.pl."
    default_hits = det.analyze_text(sample, default_pol)
    assert not any(m.entity_type == "DATE_TIME" for m in default_hits)
    assert any(m.entity_type == "EMAIL_ADDRESS" for m in default_hits)

    # 2. Explicitly enabling DATE_TIME detects dates cleanly
    pol_with_dates = default_pol.model_copy(deep=True)
    pol_with_dates.enabled_pii_entities.append("DATE_TIME")
    date_hits = det.analyze_text(sample, pol_with_dates)
    assert any(m.entity_type == "DATE_TIME" for m in date_hits)

    # 3. Empty enabled_pii_entities produces zero detections (no fallback to all entities)
    empty_pol = default_pol.model_copy(deep=True)
    empty_pol.enabled_pii_entities = []
    assert det.analyze_text(sample, empty_pol) == []

    # 4. Legacy v1 policy.json migrates DATE_TIME out once, while explicit v2 opt-in is respected
    legacy_path = tmp_path / "legacy_policy.json"
    legacy_path.write_text(
        '{"languages":["en","pl"],"default_pii_enabled":true,"enabled_pii_entities":["PERSON","LOCATION","DATE_TIME"]}',
        encoding="utf-8",
    )
    migrated = load_policy(legacy_path)
    assert migrated.policy_version >= 2
    assert "DATE_TIME" not in migrated.enabled_pii_entities
    assert "STREET_ADDRESS" in migrated.enabled_pii_entities
    assert "UK_POSTCODE" in migrated.enabled_pii_entities

    # Re-enabling DATE_TIME on v2 persists cleanly
    migrated.enabled_pii_entities.append("DATE_TIME")
    from app.core.policy_store import save_policy

    save_policy(migrated, legacy_path)
    reloaded = load_policy(legacy_path)
    assert "DATE_TIME" in reloaded.enabled_pii_entities


def test_companies_people_phones_and_krs_high_recall_without_noise() -> None:
    from app.core.policy_store import load_default_policy

    det = PiiDetector()
    pol = load_default_policy()
    sample = (
        "UMOWA ZLECENIE\n"
        "Between Northbridge Logistics Ltd. and Kowalski Budownictwo Sp. z o.o. (KRS: 0000482910).\n"
        "Supplier: P.P.H.U. Pol-Trans and Vanguard Holdings LLC.\n"
        "Imię i nazwisko: JAN KOWALSKI, tel. 601234567, kom. 501.234.567, biuro: 22/654-32-10.\n"
        "Signed by: Dr. Emily Carter, Phone: 48 609 112 233.\n"
        "Compliance: GDPR, RODO, ISO 9001:2015, VAT 23%, 12 450,00 PLN."
    )
    matches = det.analyze_text(sample, pol)
    spans = {sample[m.start_char:m.end_char] for m in matches}
    joined = " || ".join(spans)

    for must_catch in (
        "Northbridge Logistics Ltd.",
        "Kowalski Budownictwo Sp. z o.o.",
        "0000482910",
        "P.P.H.U. Pol-Trans",
        "Vanguard Holdings LLC",
        "JAN KOWALSKI",
        "601234567",
        "501.234.567",
        "22/654-32-10",
        "Emily Carter",
        "48 609 112 233",
    ):
        assert must_catch in joined, f"Missed {must_catch!r} in {spans}"

    for must_not_org in ("GDPR", "RODO", "ISO 9001:2015", "VAT 23%", "UMOWA ZLECENIE"):
        assert not any(
            m.entity_type == "ORGANIZATION" and must_not_org.lower() in sample[m.start_char:m.end_char].lower()
            for m in matches
        ), f"False ORG on {must_not_org!r}: {spans}"
