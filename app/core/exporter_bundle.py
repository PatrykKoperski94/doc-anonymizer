"""Session bundle exporter: visually redacted PDFs, post-OCR Markdown, Word (.docx) for images,
LLM_INSTRUCTIONS.txt, audit reports, all packaged cleanly into a single .zip archive.
"""

from __future__ import annotations

import re
import zipfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

from app.core.exporter_text import anonymize_text_with_tokens, build_anonymized_markdown
from app.core.ingestion import PYMUPDF_LOCK, SUPPORTED_IMAGE_EXTENSIONS, open_as_pdf_document
from app.core.models import DetectionMatch, FileProcessResult, PageContent, PolicyConfig
from app.core.redactor_pdf import redact_document_to_pdf


@dataclass
class ExportedDocFiles:
    source_name: str
    source_ext: str
    pdf_rel: Optional[str] = None
    md_rel: Optional[str] = None
    docx_rel: Optional[str] = None
    status: str = "redacted"


def export_anonymized_docx(
    source_name: str,
    pages: list[PageContent],
    matches: list[DetectionMatch],
    output_docx_path: Path,
) -> Path:
    """Write a clean post-OCR redacted & anonymized Microsoft Word (.docx) document."""
    from docx import Document

    by_page: dict[int, list[DetectionMatch]] = {}
    for m in matches:
        by_page.setdefault(m.page_index, []).append(m)

    token_map: dict[tuple[str, str], str] = {}
    type_counters: dict[str, int] = {}

    doc = Document()
    doc.add_heading(f"Anonymized Transcription: {source_name}", level=1)
    note = doc.add_paragraph(
        "Generated offline by Auto OCR Anonymizer. Personal identifiers have been replaced with "
        "consistent placeholders (e.g. [PERSON_1], [PL_PESEL_1]) and sensitive sentences redacted."
    )
    note.italic = True

    for page in pages:
        doc.add_heading(f"Page {page.page_index + 1}", level=2)
        clean_text = anonymize_text_with_tokens(
            page.text,
            by_page.get(page.page_index, []),
            token_map=token_map,
            type_counters=type_counters,
        )
        # Preserve paragraph structure cleanly in Word.
        for block in re.split(r"\n\s*\n", clean_text.strip()):
            para_text = block.strip()
            if para_text:
                doc.add_paragraph(para_text)

    # Scrub Word core properties metadata so no author PII leaks.
    doc.core_properties.author = "Auto OCR Anonymizer"
    doc.core_properties.title = f"Anonymized: {source_name}"
    doc.core_properties.comments = ""

    output_docx_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(output_docx_path))
    return output_docx_path


def build_llm_instructions_txt(
    session_name: str,
    exported_docs: list[ExportedDocFiles],
) -> str:
    """Generate clear LLM instructions explaining the archive layout, OCR Markdown pairings, and placeholders."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    lines: list[str] = [
        "========================================================================",
        "LLM INSTRUCTIONS — ANONYMIZED POST-OCR DOCUMENT ARCHIVE",
        "========================================================================",
        f"Session:   {session_name}",
        f"Exported:  {timestamp}",
        "Tool:      Auto OCR Anonymizer (100% Offline EN/PL)",
        "",
        "PURPOSE & CONTEXT FOR THE AI ASSISTANT",
        "------------------------------------------------------------------------",
        "Every document in this archive has been OCR'd, visually redacted, and",
        "anonymized before upload. Please follow these rules when analyzing them:",
        "",
        "1. USE THE MARKDOWN (.md) FILES AS YOUR PRIMARY TEXT SOURCE:",
        "   Each original document has a matching post-OCR Markdown file inside",
        "   the 'markdown/' folder containing the exact extracted, redacted, and",
        "   anonymized text (alongside its visually redacted PDF in 'pdfs/').",
        "   For image-based inputs (PNG/JPG/TIFF), a clean Word transcription",
        "   (.docx) is also provided in 'docx/' plus a redacted PDF in 'pdfs/'.",
        "",
        "2. PLACEHOLDER TOKENS & REDACTED SENTENCES:",
        "   - Tokens such as [PERSON_1], [PERSON_2], [EMAIL_ADDRESS_1],",
        "     [PHONE_NUMBER_1], [PL_PESEL_1], [PL_NIP_1], [IBAN_CODE_1]",
        "     replace sensitive personal or confidential identifiers.",
        "   - Numbered tokens are consistent WITHIN each document (for example,",
        "     [PERSON_1] always refers to the same individual throughout that",
        "     document so you can track roles and obligations accurately).",
        "   - [REDACTED SENTENCE] marks a full sentence removed by privacy policy.",
        "   - Do NOT attempt to guess, infer, or reconstruct redacted real names,",
        "     IDs, contact details, or dropped sentences. Refer to entities using",
        "     their exact placeholder tokens (e.g., [PERSON_1]).",
        "",
        "3. DOCUMENT FILE MAPPING IN THIS ZIP ARCHIVE",
        "------------------------------------------------------------------------",
    ]

    for idx, item in enumerate(exported_docs, start=1):
        lines.append(f"{idx}. Source: {item.source_name}  [{item.status}]")
        if item.md_rel:
            lines.append(f"   - Post-OCR Anonymized Markdown (for LLM): {item.md_rel}")
        if item.pdf_rel:
            lines.append(f"   - Visually Redacted PDF:                  {item.pdf_rel}")
        if item.docx_rel:
            lines.append(f"   - Anonymized Word Transcription (.docx):  {item.docx_rel}")

    lines.extend(
        [
            "",
            "4. AUDIT REPORT",
            "------------------------------------------------------------------------",
            "See 'redaction_report.csv' and 'redaction_report.json' for per-document",
            "page counts, OCR confidence scores, and redaction counts (contains zero",
            "raw personal data).",
            "",
        ]
    )
    return "\n".join(lines)


def _safe_zip_stem(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9ĄĆĘŁŃÓŚŹŻąćęłńóśźż._\- ]+", "_", name).strip().rstrip(". ")
    cleaned = cleaned[:80].rstrip(". ")
    return cleaned or "anonymized_session"


def export_session_to_zip(
    session_name: str,
    documents: list[tuple[Path, list[PageContent], list[DetectionMatch], FileProcessResult]],
    output_dir: Path,
    policy: PolicyConfig,
    include_markdown: bool = True,
    include_docx_for_images: bool = True,
    include_docx_for_all: bool = False,
) -> tuple[Path, list[FileProcessResult]]:
    """Export all reviewed session documents into a structured ZIP archive + LLM_INSTRUCTIONS.txt.

    Also writes the individual files into a clean staging folder inside output_dir and bundles
    everything into `<session_name>_anonymized.zip`:
      - LLM_INSTRUCTIONS.txt
      - pdfs/<stem>_redacted.pdf
      - markdown/<stem>_anonymized.md
      - docx/<stem>_anonymized.docx (for PNG/JPG/TIFF images, or all docs if enabled)
      - redaction_report.json & redaction_report.csv
    """
    from app.core.pipeline import write_audit_reports

    output_dir.mkdir(parents=True, exist_ok=True)
    safe_name = _safe_zip_stem(session_name)
    stage_dir = output_dir / f"{safe_name}_files"
    pdfs_dir = stage_dir / "pdfs"
    md_dir = stage_dir / "markdown"
    docx_dir = stage_dir / "docx"
    pdfs_dir.mkdir(parents=True, exist_ok=True)
    if include_markdown:
        md_dir.mkdir(parents=True, exist_ok=True)
    if include_docx_for_images or include_docx_for_all:
        docx_dir.mkdir(parents=True, exist_ok=True)

    exported_meta: list[ExportedDocFiles] = []
    updated_results: list[FileProcessResult] = []
    used_stems: dict[str, int] = {}

    for input_path, pages, matches, orig_res in documents:
        res = orig_res.model_copy(deep=True)
        base_stem = input_path.stem
        used_stems[base_stem] = used_stems.get(base_stem, 0) + 1
        stem = base_stem if used_stems[base_stem] == 1 else f"{base_stem}_{used_stems[base_stem]}"

        if not pages:
            exported_meta.append(
                ExportedDocFiles(
                    source_name=input_path.name,
                    source_ext=input_path.suffix.lower(),
                    status=res.status,
                )
            )
            updated_results.append(res)
            continue

        doc_files = ExportedDocFiles(
            source_name=input_path.name,
            source_ext=input_path.suffix.lower(),
            status="redacted",
        )

        # 1. Visually Redacted PDF (also transcribes PNG/JPG/TIFF images into redacted PDF!)
        if not input_path.exists():
            res.status = "error"
            res.error_message = f"Original file not found on disk: {input_path.name}"
            doc_files.status = "error"
            exported_meta.append(doc_files)
            updated_results.append(res)
            continue

        src_doc = open_as_pdf_document(input_path)
        try:
            pdf_out = pdfs_dir / f"{stem}_redacted.pdf"
            redact_document_to_pdf(
                src_doc=src_doc,
                pages=pages,
                matches=matches,
                output_pdf_path=pdf_out,
                ocr_dpi=policy.ocr_dpi,
            )
            res.output_pdf_path = str(pdf_out)
            doc_files.pdf_rel = f"pdfs/{pdf_out.name}"
        finally:
            with PYMUPDF_LOCK:
                src_doc.close()

        # 2. Post-OCR Redacted & Anonymized Markdown (for LLMs)
        if include_markdown:
            md_out = md_dir / f"{stem}_anonymized.md"
            md_content = build_anonymized_markdown(input_path.name, pages, matches)
            md_out.write_text(md_content, encoding="utf-8")
            res.output_md_path = str(md_out)
            doc_files.md_rel = f"markdown/{md_out.name}"

        # 3. Word (.docx) transcription for image files (PNG/JPG/TIFF) or all docs
        is_image = input_path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
        if include_docx_for_all or (include_docx_for_images and is_image):
            docx_out = docx_dir / f"{stem}_anonymized.docx"
            export_anonymized_docx(
                source_name=input_path.name,
                pages=pages,
                matches=matches,
                output_docx_path=docx_out,
            )
            doc_files.docx_rel = f"docx/{docx_out.name}"

        res.status = "needs_review" if res.review_reasons else "redacted"
        doc_files.status = res.status
        exported_meta.append(doc_files)
        updated_results.append(res)

    # 4. Zero-PII Audit Reports + LLM_INSTRUCTIONS.txt
    json_rep, csv_rep = write_audit_reports(updated_results, output_dir=stage_dir)
    llm_txt_path = stage_dir / "LLM_INSTRUCTIONS.txt"
    llm_txt_path.write_text(
        build_llm_instructions_txt(session_name=session_name, exported_docs=exported_meta),
        encoding="utf-8",
    )

    # 5. Package everything cleanly into <session_name>_anonymized.zip
    zip_path = output_dir / f"{safe_name}_anonymized.zip"
    with zipfile.ZipFile(zip_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(stage_dir.rglob("*")):
            if file_path.is_file():
                arcname = file_path.relative_to(stage_dir).as_posix()
                zf.write(file_path, arcname=arcname)

    return zip_path, updated_results
