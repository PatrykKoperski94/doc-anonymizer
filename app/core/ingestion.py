"""Document ingestion: routes digital PDFs, scanned PDFs, and image formats into PageContent."""

from __future__ import annotations

import gc
import queue
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np
import pymupdf as fitz  # PyMuPDF
from PIL import Image, ImageSequence

from app.core.models import BoundingBox, PageContent, WordSpan
from app.core.ocr_engine import OcrEngine
from app.core.sentence_splitter import split_sentences

# Global re-entrant lock protecting ALL PyMuPDF (libmupdf C library) calls across threads.
# MuPDF maintains shared global glyph/font/image C stores that are NOT thread-safe even across
# distinct fitz.Document handles; guarding these ~2-15ms C calls eliminates 0xC0000005 segfaults
# while OCR (250-1000ms) and OpenCV continue running fully in parallel outside this lock!
PYMUPDF_LOCK = threading.RLock()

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
        with PYMUPDF_LOCK:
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
            with PYMUPDF_LOCK:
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


def summarize_exception(exc: Exception, max_len: int = 180) -> str:
    """Turn a raw Python/ONNX/PyMuPDF exception (which may contain a multi-line traceback) into a concise 1-line reason."""
    raw = str(exc).strip()
    if not raw:
        return exc.__class__.__name__
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    # Prefer the last non-traceback line (usually the real root cause from RapidOCR/ONNXRuntimeError).
    chosen = lines[-1] if lines else raw
    for ln in reversed(lines):
        if not ln.startswith("File ") and not ln.startswith("^"):
            chosen = ln
            break
    if len(chosen) > max_len:
        chosen = chosen[: max_len - 1].rstrip() + "…"
    return chosen


def _render_page_rgb_safe(
    page: fitz.Page,
    dpi: int = 200,
    max_side_px: int = 3600,
) -> np.ndarray:
    """Render a PDF page to an owned RGB uint8 numpy array, capping extreme dimensions to prevent OOM."""
    with PYMUPDF_LOCK:
        rect = page.rect
        w_pts = max(1.0, float(rect.width))
        h_pts = max(1.0, float(rect.height))
        eff_dpi = float(max(72, dpi))
        est_max_px = max(w_pts, h_pts) * (eff_dpi / 72.0)
        if est_max_px > max_side_px:
            eff_dpi = max(72.0, float(max_side_px) * 72.0 / max(w_pts, h_pts))
        pix = page.get_pixmap(dpi=int(round(eff_dpi)), alpha=False)
        return np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3).copy()


def _recognize_with_safe_fallback(
    ocr_engine: OcrEngine,
    rgb_arr: np.ndarray,
    width_pts: float,
    height_pts: float,
    force_cpu: bool = False,
    prefer_gpu_only: bool = False,
) -> tuple[str, list[WordSpan], float]:
    """Run OCR, automatically retrying once on CPU + downscaled image if the first attempt fails."""
    try:
        if prefer_gpu_only:
            try:
                return ocr_engine.recognize_image(
                    rgb_arr,
                    page_width_pts=width_pts,
                    page_height_pts=height_pts,
                    force_cpu=force_cpu,
                    prefer_gpu_only=True,
                )
            except TypeError:
                pass
        return ocr_engine.recognize_image(
            rgb_arr,
            page_width_pts=width_pts,
            page_height_pts=height_pts,
            force_cpu=force_cpu,
        )
    except Exception:
        # Automatic safe retry: downscale if large and force CPU mode
        h, w = rgb_arr.shape[:2]
        retry_arr = rgb_arr
        if max(h, w) > 2200:
            scale = 2200.0 / float(max(h, w))
            pil_small = Image.fromarray(rgb_arr).resize(
                (max(16, int(round(w * scale))), max(16, int(round(h * scale)))),
                Image.Resampling.LANCZOS,
            )
            retry_arr = np.array(pil_small)
        return ocr_engine.recognize_image(
            retry_arr,
            page_width_pts=width_pts,
            page_height_pts=height_pts,
            force_cpu=True,
        )


_VOWELS = frozenset("aeiouyąęóAEIOUYĄĘÓ")


def _rotate_rgb_clockwise(rgb_arr: np.ndarray, deg_cw: int) -> np.ndarray:
    """Rotate an RGB image clockwise by 0, 90, 180, or 270 degrees (matching PyMuPDF rotation)."""
    rot = int(deg_cw) % 360
    if rot == 90:
        return cv2.rotate(rgb_arr, cv2.ROTATE_90_CLOCKWISE)
    if rot == 180:
        return cv2.rotate(rgb_arr, cv2.ROTATE_180)
    if rot == 270:
        return cv2.rotate(rgb_arr, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return rgb_arr


def _is_clean_word(txt: str) -> bool:
    """True for natural EN/PL alphabetic words (all-lower, Title-Case, or ALL-CAPS), False for upside-down gibberish."""
    stripped = txt.strip(".,;:!?()\"'„”–—-")
    if len(stripped) < 3:
        return False
    if not stripped.isalpha():
        return False
    return stripped.islower() or stripped.isupper() or (stripped[0].isupper() and stripped[1:].islower())


def _ocr_orientation_stats(words: list[WordSpan], mean_conf: float) -> tuple[float, int, int, float, float]:
    """Score how readable & upright an OCR result is.

    Returns `(score, horiz_word_count, clean_word_count, horiz_ratio, vowel_ratio)`.
    Upright EN/PL pages have mostly horizontal boxes, high confidence, clean natural-case words,
    and natural vowel ratios (~0.25-0.55); sideways or upside-down scans score far lower.
    """
    if not words:
        return 0.0, 0, 0, 0.0, 0.0

    horiz_words = 0
    clean_words = 0
    total_chars = 0
    alpha_chars = 0
    vowel_chars = 0
    score = 0.0

    for w in words:
        bw = max(0.5, w.bbox.x1 - w.bbox.x0)
        bh = max(0.5, w.bbox.y1 - w.bbox.y0)
        txt = w.text.strip()
        if not txt:
            continue
        is_horiz = (bw >= bh * 0.82) or (len(txt) <= 2)
        if is_horiz:
            horiz_words += 1
        t_len = len(txt)
        a_cnt = sum(1 for c in txt if c.isalpha())
        v_cnt = sum(1 for c in txt if c in _VOWELS)
        total_chars += t_len
        alpha_chars += a_cnt
        vowel_chars += v_cnt

        clean = is_horiz and _is_clean_word(txt)
        if clean:
            clean_words += 1
            score += float(t_len) * 1.4 * (float(w.confidence) ** 2)
        elif is_horiz and a_cnt >= 2:
            score += float(t_len) * 0.45 * (float(w.confidence) ** 2)
        elif is_horiz and t_len >= 2 and any(c.isdigit() for c in txt):
            score += float(t_len) * 0.35 * (float(w.confidence) ** 2)

    horiz_ratio = horiz_words / float(len(words))
    vowel_ratio = vowel_chars / float(max(1, alpha_chars))
    alpha_ratio = alpha_chars / float(max(1, total_chars))

    # Bonus for natural EN/PL vowel density & horizontal layout
    if 0.18 <= vowel_ratio <= 0.65 and alpha_ratio >= 0.40:
        score *= 1.15
    elif alpha_chars >= 6 and vowel_ratio < 0.12:
        score *= 0.55
    if horiz_ratio < 0.55:
        score *= 0.45

    return score, horiz_words, clean_words, horiz_ratio, vowel_ratio


def _recognize_with_auto_orientation(
    ocr_engine: OcrEngine,
    rgb_arr: np.ndarray,
    width_pts: float,
    height_pts: float,
    force_cpu: bool = False,
    prefer_gpu_only: bool = False,
    allow_auto_rotate: bool = True,
) -> tuple[str, list[WordSpan], float, int, float, float, np.ndarray]:
    """Run OCR with automatic 0/90/180/270 clockwise orientation correction for sideways/upside-down scans.

    Zero extra overhead on normal upright pages (exits immediately when 0° OCR already looks clean).
    Returns `(text, words, mean_conf, applied_rot_cw, final_w_pts, final_h_pts, final_rgb)`.
    """
    text, words, mean_conf = _recognize_with_safe_fallback(
        ocr_engine,
        rgb_arr,
        width_pts=width_pts,
        height_pts=height_pts,
        force_cpu=force_cpu,
        prefer_gpu_only=prefer_gpu_only,
    )
    if not allow_auto_rotate:
        return text, words, mean_conf, 0, width_pts, height_pts, rgb_arr

    orig_score, horiz_cnt, clean_cnt, horiz_ratio, vowel_ratio = _ocr_orientation_stats(words, mean_conf)

    # Fast path: upright page already produced clean horizontal natural-case words -> 0 ms overhead!
    if clean_cnt >= 5 and horiz_cnt >= 5 and horiz_ratio >= 0.70 and mean_conf >= 0.84 and vowel_ratio >= 0.22:
        return text, words, mean_conf, 0, width_pts, height_pts, rgb_arr

    # Skip blank/uniform pages immediately so we never waste cycles rotating empty scans.
    if float(np.std(rgb_arr[::4, ::4])) < 5.0:
        return text, words, mean_conf, 0, width_pts, height_pts, rgb_arr

    # Downscale for ultra-fast orientation probing (~40-60 ms per angle).
    h, w = rgb_arr.shape[:2]
    max_side = max(h, w)
    if max_side > 1100:
        scale = 1100.0 / float(max_side)
        probe_base = cv2.resize(
            rgb_arr,
            (max(32, int(round(w * scale))), max(32, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        probe_base = rgb_arr

    best_rot = 0
    best_score = orig_score

    # Probe sideways (90°, 270°) first when 0° produced little/vertical text, then 180°.
    for cand_rot in (90, 270, 180):
        rot_probe = _rotate_rgb_clockwise(probe_base, cand_rot)
        cw = height_pts if cand_rot in (90, 270) else width_pts
        ch = width_pts if cand_rot in (90, 270) else height_pts
        try:
            _ct, c_words, c_conf = _recognize_with_safe_fallback(
                ocr_engine,
                rot_probe,
                width_pts=cw,
                height_pts=ch,
                force_cpu=force_cpu,
                prefer_gpu_only=prefer_gpu_only,
            )
        except Exception:
            continue
        c_score, c_horiz, c_clean, c_hratio, c_vratio = _ocr_orientation_stats(c_words, c_conf)
        if c_score > best_score:
            best_score = c_score
            best_rot = cand_rot
            # Early exit if this orientation is unmistakably upright and strongly beats 0°!
            if (
                c_clean >= 5
                and c_horiz >= 5
                and c_hratio >= 0.75
                and c_conf >= 0.85
                and c_vratio >= 0.22
                and c_score >= max(orig_score * 2.2, 35.0)
            ):
                break

    # Apply the winning rotation at full resolution only when it clearly improves readability.
    if best_rot != 0 and best_score > max(orig_score * 1.35, 10.0):
        rot_full = _rotate_rgb_clockwise(rgb_arr, best_rot)
        fw = height_pts if best_rot in (90, 270) else width_pts
        fh = width_pts if best_rot in (90, 270) else height_pts
        r_text, r_words, r_conf = _recognize_with_safe_fallback(
            ocr_engine,
            rot_full,
            width_pts=fw,
            height_pts=fh,
            force_cpu=force_cpu,
            prefer_gpu_only=prefer_gpu_only,
        )
        return r_text, r_words, r_conf, best_rot, fw, fh, rot_full

    return text, words, mean_conf, 0, width_pts, height_pts, rgb_arr


def extract_single_page(
    doc: fitz.Document,
    page_idx: int,
    ocr_engine: OcrEngine,
    ocr_dpi: int = 200,
    force_ocr: bool = False,
    extra_rotation: int = 0,
    force_cpu: bool = False,
    isolate_errors: bool = False,
) -> PageContent:
    """Extract normalized PageContent for a single page, optionally applying extra_rotation (0/90/180/270)."""
    width_pts, height_pts = 595.0, 842.0
    norm_rot = int(extra_rotation) % 360
    try:
        digital_result: Optional[PageContent] = None
        rgb_arr: Optional[np.ndarray] = None
        with PYMUPDF_LOCK:
            page = doc[page_idx]
            orig_rot = int(page.rotation)
            if norm_rot:
                page.set_rotation((orig_rot + norm_rot) % 360)
            try:
                rect = page.rect
                width_pts, height_pts = float(rect.width), float(rect.height)

                digital_words = [] if force_ocr else page.get_text("words", sort=True)
                joined_preview = "".join(w[4] for w in digital_words)
                has_garbled_glyphs = joined_preview.count("\ufffd") > max(3, len(joined_preview) * 0.05)

                if not force_ocr and len(joined_preview.strip()) >= 15 and not has_garbled_glyphs:
                    text, words = _build_digital_page_text(digital_words)
                    sentences = split_sentences(text, page_index=page_idx, words=words)
                    digital_result = PageContent(
                        page_index=page_idx,
                        width=width_pts,
                        height=height_pts,
                        text=text,
                        is_scanned=False,
                        ocr_confidence=1.0,
                        rotation=norm_rot,
                        error_message=None,
                        words=words,
                        sentences=sentences,
                    )
                else:
                    rgb_arr = _render_page_rgb_safe(page, dpi=ocr_dpi)
            finally:
                if norm_rot:
                    try:
                        page.set_rotation(orig_rot)
                    except Exception:
                        pass

        if digital_result is not None:
            return digital_result

        assert rgb_arr is not None
        # OCR runs completely OUTSIDE PYMUPDF_LOCK so other threads can still read/render PDFs!
        # Auto-detect 90/180/270 orientation when the caller didn't specify a manual extra_rotation.
        text, words, mean_conf, auto_rot, final_w, final_h, _final_rgb = _recognize_with_auto_orientation(
            ocr_engine,
            rgb_arr,
            width_pts=width_pts,
            height_pts=height_pts,
            force_cpu=force_cpu,
            allow_auto_rotate=(norm_rot == 0),
        )
        applied_rot = (norm_rot + auto_rot) % 360
        sentences = split_sentences(text, page_index=page_idx, words=words)
        return PageContent(
            page_index=page_idx,
            width=final_w,
            height=final_h,
            text=text,
            is_scanned=True,
            ocr_confidence=mean_conf,
            rotation=applied_rot,
            error_message=None,
            words=words,
            sentences=sentences,
        )
    except Exception as exc:
        if not isolate_errors:
            raise
        return PageContent(
            page_index=page_idx,
            width=width_pts,
            height=height_pts,
            text="",
            is_scanned=True,
            ocr_confidence=0.0,
            rotation=norm_rot,
            error_message=summarize_exception(exc),
            words=[],
            sentences=[],
        )


def stream_extract_pages(
    doc: fitz.Document,
    ocr_engine: OcrEngine,
    ocr_dpi: int = 200,
    force_ocr: bool = False,
    on_page_ready: Optional[Callable[[PageContent], None]] = None,
    on_page_progress: Optional[Callable[[int, int, str], None]] = None,
    max_workers: Optional[int] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> list[PageContent]:
    """Continuous streaming page extractor with ZERO chunk barriers.

    - Producer (caller thread, sole owner of `fitz.Document`) extracts digital pages instantly and
      pre-renders scanned pages continuously into a RAM-bounded queue (`maxsize = workers * 2`).
    - Consumer pool pulls scanned pages nonstop (no chunk-tail stalls!) with adaptive GPU-first
      scheduling on the final tail page so the fast DirectML GPU never idles waiting for CPU.
    - Immediately calls `on_page_ready(page)` as each page completes so downstream PII/NER can
      overlap in parallel with ongoing OCR!
    """
    with PYMUPDF_LOCK:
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
                isolate_errors=True,
            )
            pages_out.append(p)
            if on_page_ready is not None:
                on_page_ready(p)
            if on_page_progress is not None:
                on_page_progress(len(pages_out), total, "ocr" if p.is_scanned else "extract")
        return pages_out

    results: list[Optional[PageContent]] = [None] * total
    done_lock = threading.Lock()
    completed_count = 0

    # Bounded queue keeps peak rasterization RAM modest (~workers*2 pages) while keeping GPU 100% fed!
    work_q: queue.Queue[Optional[tuple[int, float, float, np.ndarray, bool]]] = queue.Queue(
        maxsize=max(4, workers * 2)
    )

    def _emit_ready(page_obj: PageContent, stage: str) -> None:
        nonlocal completed_count
        with done_lock:
            results[page_obj.page_index] = page_obj
            completed_count += 1
            cur_done = completed_count
        if on_page_ready is not None:
            on_page_ready(page_obj)
        if on_page_progress is not None:
            on_page_progress(cur_done, total, stage)

    def _ocr_worker_loop() -> None:
        while True:
            item = work_q.get()
            if item is None:
                work_q.task_done()
                return
            p_idx, w_pts, h_pts, img_arr, is_tail = item
            try:
                if cancel_check is not None and cancel_check():
                    continue
                text, words, mean_conf, auto_rot, final_w, final_h, _final_rgb = _recognize_with_auto_orientation(
                    ocr_engine,
                    img_arr,
                    width_pts=w_pts,
                    height_pts=h_pts,
                    prefer_gpu_only=is_tail,
                    allow_auto_rotate=True,
                )
                sentences = split_sentences(text, page_index=p_idx, words=words)
                page_obj = PageContent(
                    page_index=p_idx,
                    width=final_w,
                    height=final_h,
                    text=text,
                    is_scanned=True,
                    ocr_confidence=mean_conf,
                    rotation=auto_rot,
                    error_message=None,
                    words=words,
                    sentences=sentences,
                )
            except Exception as exc:
                page_obj = PageContent(
                    page_index=p_idx,
                    width=w_pts,
                    height=h_pts,
                    text="",
                    is_scanned=True,
                    ocr_confidence=0.0,
                    rotation=0,
                    error_message=summarize_exception(exc),
                    words=[],
                    sentences=[],
                )
            finally:
                del img_arr
                work_q.task_done()
            _emit_ready(page_obj, "ocr")
            if (p_idx + 1) % 25 == 0:
                gc.collect()

    n_threads = min(workers, total)
    with ThreadPoolExecutor(max_workers=n_threads) as pool:
        worker_futs = [pool.submit(_ocr_worker_loop) for _ in range(n_threads)]
        try:
            for page_idx in range(total):
                if cancel_check is not None and cancel_check():
                    break
                width_pts, height_pts = 595.0, 842.0
                try:
                    digital_page: Optional[PageContent] = None
                    rgb_arr: Optional[np.ndarray] = None
                    with PYMUPDF_LOCK:
                        page = doc[page_idx]
                        rect = page.rect
                        width_pts, height_pts = float(rect.width), float(rect.height)

                        digital_words = [] if force_ocr else page.get_text("words", sort=True)
                        joined_preview = "".join(w[4] for w in digital_words)
                        has_garbled_glyphs = joined_preview.count("\ufffd") > max(3, len(joined_preview) * 0.05)

                        if not force_ocr and len(joined_preview.strip()) >= 15 and not has_garbled_glyphs:
                            text, words = _build_digital_page_text(digital_words)
                            sentences = split_sentences(text, page_index=page_idx, words=words)
                            digital_page = PageContent(
                                page_index=page_idx,
                                width=width_pts,
                                height=height_pts,
                                text=text,
                                is_scanned=False,
                                ocr_confidence=1.0,
                                rotation=0,
                                error_message=None,
                                words=words,
                                sentences=sentences,
                            )
                        else:
                            rgb_arr = _render_page_rgb_safe(page, dpi=ocr_dpi)

                    if digital_page is not None:
                        _emit_ready(digital_page, "extract")
                    else:
                        assert rgb_arr is not None
                        # Mark the final page of a multi-page doc as tail so GPU grabs it first
                        is_tail = (page_idx >= total - 1) and (total >= 3)
                        work_q.put((page_idx, width_pts, height_pts, rgb_arr, is_tail))
                except Exception as exc:
                    _emit_ready(
                        PageContent(
                            page_index=page_idx,
                            width=width_pts,
                            height=height_pts,
                            text="",
                            is_scanned=True,
                            ocr_confidence=0.0,
                            rotation=0,
                            error_message=summarize_exception(exc),
                            words=[],
                            sentences=[],
                        ),
                        "ocr",
                    )
        finally:
            for _ in range(n_threads):
                work_q.put(None)
            for fut in worker_futs:
                fut.result()

    return [p for p in results if p is not None]


def extract_pages(
    doc: fitz.Document,
    ocr_engine: OcrEngine,
    ocr_dpi: int = 200,
    force_ocr: bool = False,
    on_page_progress: Optional[Callable[[int, int, str], None]] = None,
    max_workers: Optional[int] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> list[PageContent]:
    """Extract normalized PageContent (text + exact word boxes + sentences) for every page."""
    return stream_extract_pages(
        doc=doc,
        ocr_engine=ocr_engine,
        ocr_dpi=ocr_dpi,
        force_ocr=force_ocr,
        on_page_ready=None,
        on_page_progress=on_page_progress,
        max_workers=max_workers,
        cancel_check=cancel_check,
    )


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
