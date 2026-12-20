"""Automated tests for offline multi-scale logo / screenshot visual template matching."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pymupdf as fitz
from PIL import Image, ImageDraw

from app.core.logo_matcher import (
    crop_pdf_box_to_logo_template,
    file_to_logo_template,
)
from app.core.models import BoundingBox, PolicyConfig
from app.core.pipeline import AnonymizerPipeline
from app.core.redactor_pdf import redact_document_to_pdf
from app.core.session_store import SessionData, build_effective_policy, promote_logo_to_global


def _create_sample_logo(path: Path) -> Path:
    """Create a distinctive colored corporate logo PNG (emblem + diagonal accent + brand bars)."""
    img = Image.new("RGB", (180, 72), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    # Navy rounded square emblem with emerald diamond inside
    draw.rounded_rectangle([6, 8, 62, 64], radius=10, fill=(15, 42, 96))
    draw.polygon([(34, 16), (52, 36), (34, 56), (16, 36)], fill=(16, 185, 129))
    draw.ellipse([26, 28, 42, 44], fill=(255, 255, 255))
    # Geometric brand bars beside emblem
    draw.rectangle([74, 16, 168, 28], fill=(15, 42, 96))
    draw.rectangle([74, 36, 146, 46], fill=(37, 99, 235))
    draw.rectangle([74, 52, 124, 58], fill=(16, 185, 129))
    img.save(str(path), format="PNG")
    return path


def _build_pdf_with_logos(pdf_path: Path, logo_path: Path) -> Path:
    """Create a 3-page PDF: Page 1 has normal logo, Page 2 has 80%-scaled logo, Page 3 has no logo."""
    logo_bytes = logo_path.read_bytes()
    doc = fitz.open()

    # Page 1: logo in top-left header
    p1 = doc.new_page(width=595, height=842)
    p1.insert_image(fitz.Rect(48, 40, 174, 90), stream=logo_bytes)
    p1.insert_text((48, 130), "Commercial Proposal — Standard Operating Terms.", fontsize=12)

    # Page 2: logo scaled down ~80% in bottom-right footer
    p2 = doc.new_page(width=595, height=842)
    p2.insert_text((48, 90), "Page 2: Delivery schedule and technical acceptance notes.", fontsize=12)
    p2.insert_image(fitz.Rect(420, 740, 521, 780), stream=logo_bytes)

    # Page 3: clean page with text only (no logo!)
    p3 = doc.new_page(width=595, height=842)
    p3.insert_text((48, 90), "Page 3: General terms without any company graphic.", fontsize=12)

    doc.save(str(pdf_path))
    doc.close()
    return pdf_path


def test_logo_screenshot_matching_multiscale_and_destructive_redaction(tmp_path: Path) -> None:
    logo_path = _create_sample_logo(tmp_path / "acme_logo.png")
    pdf_path = _build_pdf_with_logos(tmp_path / "proposal.pdf", logo_path)

    tmpl = file_to_logo_template(logo_path, name="Acme Emblem", threshold=0.75)
    policy = PolicyConfig(
        default_pii_enabled=False,
        semantic_enabled=False,
        logo_templates=[tmpl],
    )
    pipeline = AnonymizerPipeline(feedback_store_path=tmp_path / "fb.json")
    analysis = pipeline.analyze_document(pdf_path, policy)

    p0_logos = [m for m in analysis.matches if m.page_index == 0 and m.source == "logo_template"]
    p1_logos = [m for m in analysis.matches if m.page_index == 1 and m.source == "logo_template"]
    p2_logos = [m for m in analysis.matches if m.page_index == 2 and m.source == "logo_template"]

    assert len(p0_logos) == 1, f"Expected 1 logo on page 1, got {p0_logos}"
    assert len(p1_logos) == 1, f"Expected 1 scaled logo on page 2, got {p1_logos}"
    assert len(p2_logos) == 0, f"Expected 0 false positives on page 3, got {p2_logos}"

    # Verify destructive PDF redaction blacks out the logo pixels on Page 1 & Page 2
    out_pdf = tmp_path / "proposal_redacted.pdf"
    src = fitz.open(str(pdf_path))
    try:
        redact_document_to_pdf(src, analysis.pages, analysis.matches, out_pdf)
    finally:
        src.close()

    red_doc = fitz.open(str(out_pdf))
    try:
        # Sample center of Page 1 logo area (48..174, 40..90) -> must now be solid black!
        pix1 = red_doc[0].get_pixmap(dpi=150, clip=fitz.Rect(70, 55, 130, 75), alpha=False)
        arr1 = np.frombuffer(pix1.samples, dtype=np.uint8)
        assert float(arr1.mean()) < 10.0, f"Logo pixels were not blacked out! mean={arr1.mean()}"
    finally:
        red_doc.close()


def test_crop_from_pdf_box_and_session_promote_to_global(tmp_path: Path) -> None:
    logo_path = _create_sample_logo(tmp_path / "corp_logo.png")
    pdf_path = _build_pdf_with_logos(tmp_path / "doc_crop.pdf", logo_path)

    doc = fitz.open(str(pdf_path))
    try:
        cropped = crop_pdf_box_to_logo_template(
            doc=doc,
            page_index=0,
            pdf_box=BoundingBox(x0=48, y0=40, x1=174, y1=90),
            name="Cropped Header Logo",
            threshold=0.75,
        )
    finally:
        doc.close()

    assert cropped.width_px > 20 and cropped.height_px > 20

    # Session-scoped logo merges cleanly into effective policy & promotes to global
    global_pol = PolicyConfig(default_pii_enabled=False, semantic_enabled=False)
    sess = SessionData(name="Logo Session", local_logo_templates=[cropped])
    eff = build_effective_policy(global_pol, sess)
    assert len(eff.logo_templates) == 1
    assert eff.logo_templates[0].name.startswith("[Session] ")

    pipeline = AnonymizerPipeline(feedback_store_path=tmp_path / "fb2.json")
    an = pipeline.analyze_document(pdf_path, PolicyConfig(default_pii_enabled=False, semantic_enabled=False))
    added = pipeline.apply_logo_templates_to_analysis(an, [cropped])
    assert added >= 2  # Matched on both Page 1 and scaled Page 2!

    promoted = promote_logo_to_global(sess, cropped.id, global_pol)
    assert promoted is not None
    assert len(global_pol.logo_templates) == 1
    assert global_pol.logo_templates[0].name == "Cropped Header Logo"
