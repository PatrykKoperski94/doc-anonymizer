"""Tests for persistent Sessions, Scoped-vs-Global rule promotion, and ZIP + DOCX + LLM_INSTRUCTIONS export."""

from __future__ import annotations

import zipfile
from pathlib import Path

from docx import Document

from app.core.exporter_bundle import export_session_to_zip
from app.core.models import ActionType, PolicyConfig, RuleMatchMode, SentenceRule
from app.core.pipeline import AnonymizerPipeline
from app.core.session_store import (
    SessionDocument,
    SessionStore,
    build_effective_policy,
    promote_rule_to_global,
)


def test_session_persistence_scoped_rules_and_promote_to_global(tmp_path: Path) -> None:
    store = SessionStore(sessions_dir=tmp_path / "sessions")
    sess = store.create_session(name="Client Audit Q4")

    local_rule = SentenceRule(
        id="local-1",
        name="Secret codename",
        mode=RuleMatchMode.PHRASE,
        action=ActionType.DROP_SENTENCE,
        patterns=["Project Silverfox"],
    )
    sess.local_rules.append(local_rule)
    sess.local_allowlist.append("Public Statute 2026")
    store.save_session(sess)

    # Reopen from disk -> exact state preserved!
    reloaded = store.load_session(sess.id)
    assert reloaded is not None
    assert reloaded.name == "Client Audit Q4"
    assert len(reloaded.local_rules) == 1
    assert reloaded.local_allowlist == ["Public Statute 2026"]

    # Effective policy merges global + local WITHOUT mutating global!
    global_pol = PolicyConfig()
    eff = build_effective_policy(global_pol, reloaded)
    assert any("Secret codename" in r.name for r in eff.sentence_rules)
    assert "Public Statute 2026" in eff.allowlist
    assert not any("Secret codename" in r.name for r in global_pol.sentence_rules)

    # Promoting rule copies it cleanly into Global Policy Registry!
    promoted = promote_rule_to_global(reloaded, "local-1", global_pol)
    assert promoted is not None
    assert any(r.name == "Secret codename" for r in global_pol.sentence_rules)


def test_zip_export_includes_llm_instructions_markdown_pdfs_and_image_docx(tmp_path: Path) -> None:
    sample_pdf = Path("sample_docs/02_PL_Umowa_Uslugi_Digital.pdf")
    sample_png = Path("sample_docs/04_PL_Notatka_Skan.png")
    if not sample_pdf.exists() or not sample_png.exists():
        return

    pipeline = AnonymizerPipeline(feedback_store_path=tmp_path / "rl.json")
    policy = PolicyConfig()

    res_pdf, an_pdf = pipeline.analyze_for_review(sample_pdf, policy)
    res_png, an_png = pipeline.analyze_for_review(sample_png, policy)
    assert an_pdf is not None and an_png is not None

    # Save session with cached pages & reload before exporting (simulates reopening session later!)
    store = SessionStore(sessions_dir=tmp_path / "sessions")
    sess = store.create_session(name="Q4_Polish_Review")
    sess.documents = [
        SessionDocument(input_path=str(sample_pdf), result=res_pdf, pages=an_pdf.pages, matches=an_pdf.matches),
        SessionDocument(input_path=str(sample_png), result=res_png, pages=an_png.pages, matches=an_png.matches),
    ]
    store.save_session(sess)
    reopened = store.load_session(sess.id)
    assert reopened is not None
    assert len(reopened.documents) == 2
    assert len(reopened.documents[1].pages) == 1  # Cached OCR page survived reload!

    out_dir = tmp_path / "export_out"
    payload = [(Path(d.input_path), d.pages, d.matches, d.result) for d in reopened.documents]
    zip_path, updated_results = export_session_to_zip(
        session_name=reopened.name,
        documents=payload,
        output_dir=out_dir,
        policy=policy,
        include_markdown=True,
        include_docx_for_images=True,
        include_docx_for_all=False,
    )

    assert zip_path.exists()
    assert len(updated_results) == 2

    with zipfile.ZipFile(zip_path, "r") as zf:
        names = set(zf.namelist())
        assert "LLM_INSTRUCTIONS.txt" in names
        assert "redaction_report.json" in names
        assert "redaction_report.csv" in names
        assert "pdfs/02_PL_Umowa_Uslugi_Digital_redacted.pdf" in names
        assert "pdfs/04_PL_Notatka_Skan_redacted.pdf" in names
        assert "markdown/02_PL_Umowa_Uslugi_Digital_anonymized.md" in names
        assert "markdown/04_PL_Notatka_Skan_anonymized.md" in names
        # PNG image MUST be transcribed to Word (.docx) + redacted PDF!
        assert "docx/04_PL_Notatka_Skan_anonymized.docx" in names

        llm_txt = zf.read("LLM_INSTRUCTIONS.txt").decode("utf-8")
        assert "markdown/04_PL_Notatka_Skan_anonymized.md" in llm_txt
        assert "docx/04_PL_Notatka_Skan_anonymized.docx" in llm_txt
        assert "[PERSON_1]" in llm_txt
        # Zero raw PII in LLM_INSTRUCTIONS.txt!
        assert "44051401458" not in llm_txt
        assert "lukasz.nowak@firma-demo.pl" not in llm_txt

        # Verify the Word .docx transcription opens cleanly and contains zero raw PII!
        extracted_docx = tmp_path / "check.docx"
        extracted_docx.write_bytes(zf.read("docx/04_PL_Notatka_Skan_anonymized.docx"))
        wdoc = Document(str(extracted_docx))
        full_docx_text = "\n".join(p.text for p in wdoc.paragraphs)
        assert "44051401458" not in full_docx_text
        assert "lukasz.nowak@firma-demo.pl" not in full_docx_text
        assert "[PL_PESEL_1]" in full_docx_text
