"""True destructive PDF visual redactor for both digital and scanned/image pages."""

from __future__ import annotations

import io
from pathlib import Path

import pymupdf as fitz  # PyMuPDF
from PIL import Image, ImageDraw

from app.core.ingestion import PYMUPDF_LOCK
from app.core.models import ActionType, BoundingBox, DetectionMatch, PageContent


def collect_redaction_boxes_by_page(
    matches: list[DetectionMatch],
) -> dict[int, list[BoundingBox]]:
    """Group bounding boxes for APPROVED REDACT_SPAN and DROP_SENTENCE matches by page index."""
    by_page: dict[int, list[BoundingBox]] = {}
    for m in matches:
        if not m.approved:
            continue
        if m.action not in (ActionType.REDACT_SPAN, ActionType.DROP_SENTENCE):
            continue
        if not m.bboxes:
            continue
        by_page.setdefault(m.page_index, []).extend(m.bboxes)
    return by_page


def redact_document_to_pdf(
    src_doc: fitz.Document,
    pages: list[PageContent],
    matches: list[DetectionMatch],
    output_pdf_path: Path,
    ocr_dpi: int = 200,
    fill_color: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> Path:
    """Apply destructive visual redactions and write a scrubbed, non-recoverable PDF.

    - Digital pages: PyMuPDF true redactions strip underlying text/vector/image content.
    - Scanned/image pages: Pixels under every redaction box are overwritten directly on
      a flattened raster image and rebuilt with zero hidden OCR text behind the boxes.
    """
    boxes_by_page = collect_redaction_boxes_by_page(matches)
    output_pdf_path.parent.mkdir(parents=True, exist_ok=True)

    with PYMUPDF_LOCK:
        out_doc = fitz.open()
        try:
            for page_info in pages:
                p_idx = page_info.page_index
                page_boxes = boxes_by_page.get(p_idx, [])

                if not page_info.is_scanned:
                    # Copy single page into output doc and apply true PyMuPDF redactions.
                    out_doc.insert_pdf(src_doc, from_page=p_idx, to_page=p_idx)
                    out_page = out_doc[-1]
                    extra_rot = int(getattr(page_info, "rotation", 0)) % 360
                    if extra_rot:
                        out_page.set_rotation((out_page.rotation + extra_rot) % 360)
                    for box in page_boxes:
                        padded = box.expanded(pad=1.5, max_w=page_info.width, max_h=page_info.height)
                        rect = fitz.Rect(padded.x0, padded.y0, padded.x1, padded.y1)
                        out_page.add_redact_annot(rect, fill=fill_color)
                    if page_boxes:
                        out_page.apply_redactions(
                            images=fitz.PDF_REDACT_IMAGE_PIXELS,
                            graphics=fitz.PDF_REDACT_LINE_ART_NONE,
                        )
                else:
                    # Scanned or image-origin page: flatten to pixels and burn opaque black boxes.
                    src_page = src_doc[p_idx]
                    extra_rot = int(getattr(page_info, "rotation", 0)) % 360
                    orig_rot = int(src_page.rotation)
                    if extra_rot:
                        src_page.set_rotation((orig_rot + extra_rot) % 360)
                    try:
                        pix = src_page.get_pixmap(dpi=ocr_dpi, alpha=False)
                    finally:
                        if extra_rot:
                            src_page.set_rotation(orig_rot)
                    pil_img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)

                    if page_boxes:
                        draw = ImageDraw.Draw(pil_img)
                        scale_x = pix.width / page_info.width if page_info.width > 0 else 1.0
                        scale_y = pix.height / page_info.height if page_info.height > 0 else 1.0
                        rgb_fill = tuple(int(round(c * 255)) for c in fill_color)
                        for box in page_boxes:
                            padded = box.expanded(pad=1.8, max_w=page_info.width, max_h=page_info.height)
                            px0 = max(0, int(padded.x0 * scale_x))
                            py0 = max(0, int(padded.y0 * scale_y))
                            px1 = min(pix.width, int(padded.x1 * scale_x))
                            py1 = min(pix.height, int(padded.y1 * scale_y))
                            draw.rectangle([px0, py0, px1, py1], fill=rgb_fill)

                    buf = io.BytesIO()
                    # JPEG quality 92 keeps redacted scanned PDFs compact while crisp on text.
                    pil_img.save(buf, format="JPEG", quality=92, optimize=True)
                    new_page = out_doc.new_page(width=page_info.width, height=page_info.height)
                    new_page.insert_image(
                        fitz.Rect(0, 0, page_info.width, page_info.height),
                        stream=buf.getvalue(),
                    )

            # Scrub identifying document metadata AND XMP XML metadata before saving.
            try:
                out_doc.del_xml_metadata()
            except Exception:
                pass
            out_doc.set_metadata(
                {
                    "title": "",
                    "author": "",
                    "subject": "",
                    "keywords": "",
                    "creator": "Doc Anonymizer",
                    "producer": "Doc Anonymizer",
                }
            )
            # garbage=4 permanently purges deleted objects/streams from the PDF.
            out_doc.save(
                str(output_pdf_path),
                garbage=4,
                deflate=True,
                clean=True,
            )
        finally:
            out_doc.close()

    return output_pdf_path
