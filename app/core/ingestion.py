"""Document ingestion: routes digital PDFs, scanned PDFs, and image formats into PageContent."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pymupdf as fitz  # PyMuPDF
from PIL import Image, ImageSequence

from app.core.models import BoundingBox, PageContent, WordSpan
from app.core.ocr_engine import OcrEngine
from app.core.sentence_splitter import split_sentences

SUPPORTED_PDF_EXTENSIONS = {".pdf"}
SUPPORTED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
SUPPORTED_EXTENSIONS = SUPPORTED_PDF_EXTENSIONS | SUPPORTED_IMAGE_EXTENSIONS


class DocumentNeedsReviewError(Exception):
    """Raised when a document is encrypted, unreadable, or unsupported."""


def is_supported_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS


def open_as_pdf_document(input_path: Path) -> fitz.Document:
    """Open a PDF or convert a single/multi-frame image into an in-memory PyMuPDF Document."""
    if not input_path.exists() or not input_path.is_file():
        raise DocumentNeedsReviewError(f"Source file not found: {input_path.name}")
    if input_path.stat().st_size == 0:
        raise DocumentNeedsReviewError(f"File is empty (0 bytes): {input_path.name}")
    suffix = input_path.suffix.lower()
    if suffix in SUPPORTED_PDF_EXTENSIONS:
        try:
            doc = fitz.open(str(input_path))
        except Exception as exc:
            raise DocumentNeedsReviewError(f"Failed to open PDF: {exc}") from exc
        if doc.is_encrypted:
            doc.close()
            raise DocumentNeedsReviewError("PDF is password-protected / encrypted.")
        if doc.page_count == 0:
            doc.close()
            raise DocumentNeedsReviewError("PDF contains 0 pages.")
        return doc

    if suffix in SUPPORTED_IMAGE_EXTENSIONS:
        try:
            doc = fitz.open()
            with Image.open(input_path) as img:
                for frame in ImageSequence.Iterator(img):
                    rgb = frame.convert("RGB")
                    dpi_info = frame.info.get("dpi", (150, 150))
                    dpi_x = float(dpi_info[0]) if dpi_info and dpi_info[0] >= 50 else 150.0
                    dpi_y = float(dpi_info[1]) if dpi_info and dpi_info[1] >= 50 else 150.0
                    width_pts = rgb.width * 72.0 / dpi_x
                    height_pts = rgb.height * 72.0 / dpi_y

                    import io

                    buf = io.BytesIO()
                    rgb.save(buf, format="PNG")
                    page = doc.new_page(width=width_pts, height=height_pts)
                    page.insert_image(fitz.Rect(0, 0, width_pts, height_pts), stream=buf.getvalue())
            if doc.page_count == 0:
                doc.close()
                raise DocumentNeedsReviewError("Image file contains no readable frames.")
            return doc
        except DocumentNeedsReviewError:
            raise
        except Exception as exc:
            raise DocumentNeedsReviewError(f"Failed to read image: {exc}") from exc

    raise DocumentNeedsReviewError(f"Unsupported file format: {suffix}")


def extract_single_page(
    doc: fitz.Document,
    page_idx: int,
    ocr_engine: OcrEngine,
    ocr_dpi: int = 200,
    force_ocr: bool = False,
    extra_rotation: int = 0,
) -> PageContent:
    """Extract normalized PageContent for a single page, optionally applying extra_rotation (0/90/180/270)."""
    page = doc[page_idx]
    norm_rot = int(extra_rotation) % 360
    orig_rot = int(page.rotation)
    if norm_rot:
        page.set_rotation((orig_rot + norm_rot) % 360)
    try:
        rect = page.rect
        width_pts, height_pts = float(rect.width), float(rect.height)

        digital_words = [] if force_ocr else page.get_text("words", sort=True)
        # Treat as digital if we extracted enough non-empty words (and no replacement-char garbage).
        joined_preview = "".join(w[4] for w in digital_words)
        has_garbled_glyphs = joined_preview.count("\ufffd") > max(3, len(joined_preview) * 0.05)

        if not force_ocr and len(joined_preview.strip()) >= 15 and not has_garbled_glyphs:
            text, words = _build_digital_page_text(digital_words)
            sentences = split_sentences(text, page_index=page_idx, words=words)
            return PageContent(
                page_index=page_idx,
                width=width_pts,
                height=height_pts,
                text=text,
                is_scanned=False,
                ocr_confidence=1.0,
                rotation=norm_rot,
                words=words,
                sentences=sentences,
            )

        # Render page to RGB image and run offline RapidOCR.
        pix = page.get_pixmap(dpi=ocr_dpi, alpha=False)
        pil_img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        text, words, mean_conf = ocr_engine.recognize_image(
            pil_img,
            page_width_pts=width_pts,
            page_height_pts=height_pts,
        )
        sentences = split_sentences(text, page_index=page_idx, words=words)
        return PageContent(
            page_index=page_idx,
            width=width_pts,
            height=height_pts,
            text=text,
            is_scanned=True,
            ocr_confidence=mean_conf,
            rotation=norm_rot,
            words=words,
            sentences=sentences,
        )
    finally:
        if norm_rot:
            page.set_rotation(orig_rot)


def extract_pages(
    doc: fitz.Document,
    ocr_engine: OcrEngine,
    ocr_dpi: int = 200,
    force_ocr: bool = False,
    on_page_progress: Optional[Callable[[int, int, str], None]] = None,
    max_workers: Optional[int] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> list[PageContent]:
    """Extract normalized PageContent (text + exact word boxes + sentences) for every page.

    Digital pages are extracted immediately on the PyMuPDF handle; scanned pages are rasterized
    in bounded RAM-safe chunks and OCR'd in parallel across `ocr_engine`'s thread-safe ONNX pool.
    """
    total = doc.page_count
    if total == 0:
        return []

    workers = max(1, int(max_workers if max_workers is not None else getattr(ocr_engine, "max_workers", 2)))
    if total == 1 or workers == 1:
        pages_out: list[PageContent] = []
        for page_idx in range(total):
            if cancel_check is not None and cancel_check():
                break
            p = extract_single_page(
                doc,
                page_idx=page_idx,
                ocr_engine=ocr_engine,
                ocr_dpi=ocr_dpi,
                force_ocr=force_ocr,
                extra_rotation=0,
            )
            pages_out.append(p)
            if on_page_progress is not None:
                on_page_progress(len(pages_out), total, "ocr" if p.is_scanned else "extract")
        return pages_out

    results: list[Optional[PageContent]] = [None] * total
    completed_count = 0
    chunk_size = max(4, workers * 3)
    pending_ocr: list[tuple[int, float, float, np.ndarray]] = []

    def _run_ocr_task(task: tuple[int, float, float, np.ndarray]) -> PageContent:
        p_idx, w_pts, h_pts, img_arr = task
        text, words, mean_conf = ocr_engine.recognize_image(
            img_arr,
            page_width_pts=w_pts,
            page_height_pts=h_pts,
        )
        sentences = split_sentences(text, page_index=p_idx, words=words)
        return PageContent(
            page_index=p_idx,
            width=w_pts,
            height=h_pts,
            text=text,
            is_scanned=True,
            ocr_confidence=mean_conf,
            rotation=0,
            words=words,
            sentences=sentences,
        )

    def _flush_ocr_chunk() -> None:
        nonlocal completed_count
        if not pending_ocr:
            return
        chunk = list(pending_ocr)
        pending_ocr.clear()
        n_threads = min(workers, len(chunk))
        with ThreadPoolExecutor(max_workers=n_threads) as pool:
            futures = {pool.submit(_run_ocr_task, task): task[0] for task in chunk}
            for fut in as_completed(futures):
                page_obj = fut.result()
                results[page_obj.page_index] = page_obj
                completed_count += 1
                if on_page_progress is not None:
                    on_page_progress(completed_count, total, "ocr")

    for page_idx in range(total):
        if cancel_check is not None and cancel_check():
            break
        page = doc[page_idx]
        rect = page.rect
        width_pts, height_pts = float(rect.width), float(rect.height)

        digital_words = [] if force_ocr else page.get_text("words", sort=True)
        joined_preview = "".join(w[4] for w in digital_words)
        has_garbled_glyphs = joined_preview.count("\ufffd") > max(3, len(joined_preview) * 0.05)

        if not force_ocr and len(joined_preview.strip()) >= 15 and not has_garbled_glyphs:
            text, words = _build_digital_page_text(digital_words)
            sentences = split_sentences(text, page_index=page_idx, words=words)
            results[page_idx] = PageContent(
                page_index=page_idx,
                width=width_pts,
                height=height_pts,
                text=text,
                is_scanned=False,
                ocr_confidence=1.0,
                rotation=0,
                words=words,
                sentences=sentences,
            )
            completed_count += 1
            if on_page_progress is not None:
                on_page_progress(completed_count, total, "extract")
        else:
            # Render strictly on the PyMuPDF handle; copy RGB buffer so worker threads own it safely.
            pix = page.get_pixmap(dpi=ocr_dpi, alpha=False)
            rgb_arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3).copy()
            pending_ocr.append((page_idx, width_pts, height_pts, rgb_arr))
            if len(pending_ocr) >= chunk_size:
                _flush_ocr_chunk()

    if not (cancel_check is not None and cancel_check()):
        _flush_ocr_chunk()

    return [p for p in results if p is not None]


# Normalize PDF soft hyphens / Unicode dashes & NBSP 1-to-1 so regexes & offsets stay intact.
_UNICODE_CHAR_MAP = str.maketrans(
    {
        "\u00ad": "-",  # Soft hyphen (common in Windows TTF PDFs!)
        "\u2010": "-",  # Hyphen
        "\u2011": "-",  # Non-breaking hyphen
        "\u2012": "-",  # Figure dash
        "\u2013": "-",  # En dash
        "\u2014": "-",  # Em dash
        "\u2212": "-",  # Minus sign
        "\u00a0": " ",  # Non-breaking space
        "\u2009": " ",  # Thin space
    }
)


def normalize_extracted_token(token: str) -> str:
    return token.translate(_UNICODE_CHAR_MAP)


def _build_digital_page_text(
    raw_words: list[tuple],
) -> tuple[str, list[WordSpan]]:
    """Convert PyMuPDF page.get_text('words', sort=True) tuples into normalized text + WordSpans."""
    parts: list[str] = []
    spans: list[WordSpan] = []
    cursor = 0
    prev_block: Optional[int] = None
    prev_line: Optional[int] = None

    for w in raw_words:
        x0, y0, x1, y1, token, block_no, line_no, _word_no = w
        token = normalize_extracted_token(str(token))
        if not token:
            continue

        if parts:
            if prev_block is not None and block_no != prev_block:
                sep = "\n\n"
            elif prev_line is not None and line_no != prev_line:
                sep = "\n"
            else:
                sep = " "
            parts.append(sep)
            cursor += len(sep)

        start = cursor
        end = cursor + len(token)
        spans.append(
            WordSpan(
                text=token,
                start_char=start,
                end_char=end,
                bbox=BoundingBox(x0=float(x0), y0=float(y0), x1=float(x1), y1=float(y1)),
                confidence=1.0,
            )
        )
        parts.append(token)
        cursor = end
        prev_block = block_no
        prev_line = line_no

    return "".join(parts), spans
