"""Offline multi-scale visual template matcher for hiding logos, stamps, and letterheads."""

from __future__ import annotations

import base64
import io
import os
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np
import pymupdf as fitz
from PIL import Image

from app.core.ingestion import PYMUPDF_LOCK
from app.core.models import (
    ActionType,
    BoundingBox,
    DetectionMatch,
    LogoTemplate,
    PageContent,
)

# Normalized DPI for visual template matching (fast & crisp across digital PDFs and scans).
MATCH_DPI = 150
_DEFAULT_SCALES: tuple[float, ...] = (0.55, 0.65, 0.75, 0.85, 0.93, 1.0, 1.08, 1.18, 1.32, 1.50)
_OPENCL_LOCK = threading.Lock()


def pil_image_to_logo_template(
    img: Image.Image,
    name: str,
    threshold: float = 0.78,
    max_side: int = 420,
) -> LogoTemplate:
    """Normalize a PIL image (uploaded file, clipboard snip, or PDF crop) into a LogoTemplate."""
    rgb = img.convert("RGB")
    if max(rgb.width, rgb.height) > max_side:
        scale = max_side / float(max(rgb.width, rgb.height))
        rgb = rgb.resize(
            (max(8, int(round(rgb.width * scale))), max(8, int(round(rgb.height * scale)))),
            Image.Resampling.LANCZOS,
        )
    buf = io.BytesIO()
    rgb.save(buf, format="PNG", optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return LogoTemplate(
        name=name.strip() or "Logo",
        image_b64=b64,
        enabled=True,
        threshold=threshold,
        width_px=rgb.width,
        height_px=rgb.height,
    )


def file_to_logo_template(path: Path, name: Optional[str] = None, threshold: float = 0.78) -> LogoTemplate:
    """Load an image screenshot from disk into a LogoTemplate."""
    with Image.open(path) as img:
        return pil_image_to_logo_template(img, name=name or path.stem, threshold=threshold)


def crop_pdf_box_to_logo_template(
    doc: fitz.Document,
    page_index: int,
    pdf_box: BoundingBox,
    name: str,
    extra_rotation: int = 0,
    threshold: float = 0.78,
) -> LogoTemplate:
    """Render a PDF page region at MATCH_DPI and turn it directly into a LogoTemplate."""
    with PYMUPDF_LOCK:
        page = doc[page_index]
        norm_rot = int(extra_rotation) % 360
        orig_rot = int(page.rotation)
        if norm_rot:
            page.set_rotation((orig_rot + norm_rot) % 360)
        try:
            clip = fitz.Rect(pdf_box.x0, pdf_box.y0, pdf_box.x1, pdf_box.y1) & page.rect
            if clip.is_empty or clip.width < 2 or clip.height < 2:
                clip = page.rect
            pix = page.get_pixmap(dpi=MATCH_DPI, clip=clip, alpha=False)
            pil_img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        finally:
            if norm_rot:
                page.set_rotation(orig_rot)
    return pil_image_to_logo_template(pil_img, name=name, threshold=threshold)


def decode_logo_template_bgr(tmpl: LogoTemplate) -> Optional[np.ndarray]:
    """Decode LogoTemplate.image_b64 into an OpenCV BGR uint8 image."""
    try:
        raw = base64.b64decode(tmpl.image_b64)
        arr = np.frombuffer(raw, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None or bgr.shape[0] < 8 or bgr.shape[1] < 8:
            return None
        return bgr
    except Exception:
        return None


def _is_color_image(bgr: np.ndarray) -> bool:
    """Return True if an image has meaningful color saturation (not near-grayscale)."""
    diff_bg = np.mean(np.abs(bgr[:, :, 0].astype(np.int16) - bgr[:, :, 1].astype(np.int16)))
    diff_gr = np.mean(np.abs(bgr[:, :, 1].astype(np.int16) - bgr[:, :, 2].astype(np.int16)))
    return (diff_bg + diff_gr) > 10.0


def _iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2])
    iy1 = min(a[3], b[3])
    iw = max(0, ix1 - ix0)
    ih = max(0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / float(area_a + area_b - inter)


def _nms_boxes(
    candidates: list[tuple[float, int, int, int, int]],
    iou_threshold: float = 0.28,
) -> list[tuple[float, int, int, int, int]]:
    """Greedy non-maximum suppression keeping highest-confidence boxes."""
    ordered = sorted(candidates, key=lambda c: c[0], reverse=True)
    kept: list[tuple[float, int, int, int, int]] = []
    for cand in ordered:
        cbox = (cand[1], cand[2], cand[3], cand[4])
        if any(_iou(cbox, (k[1], k[2], k[3], k[4])) >= iou_threshold for k in kept):
            continue
        kept.append(cand)
    return kept


class LogoMatcher:
    """Multi-scale OpenCV template matcher with coarse-to-fine pyramid + optional OpenCL GPU acceleration."""

    def __init__(
        self,
        dpi: int = MATCH_DPI,
        scales: tuple[float, ...] = _DEFAULT_SCALES,
        use_gpu: bool = True,
    ) -> None:
        self.dpi = dpi
        self.scales = scales
        self._use_gpu = bool(use_gpu)
        self._opencl_failed = False

    def configure(self, use_gpu: bool = True) -> None:
        self._use_gpu = bool(use_gpu)
        if use_gpu:
            self._opencl_failed = False

    def _can_use_opencl(self) -> bool:
        if not self._use_gpu or self._opencl_failed:
            return False
        try:
            return bool(cv2.ocl.haveOpenCL() and cv2.ocl.useOpenCL())
        except Exception:
            self._opencl_failed = True
            return False

    def _match_template_fast(self, page_img: np.ndarray, scaled_tmpl: np.ndarray) -> np.ndarray:
        """Run TM_CCOEFF_NORMED on OpenCL GPU (cv2.UMat) when enabled, serialized for Windows iGPU driver safety."""
        if self._can_use_opencl():
            try:
                with _OPENCL_LOCK:
                    res_u = cv2.matchTemplate(cv2.UMat(page_img), cv2.UMat(scaled_tmpl), cv2.TM_CCOEFF_NORMED)
                    return res_u.get()
            except Exception:
                self._opencl_failed = True
        return cv2.matchTemplate(page_img, scaled_tmpl, cv2.TM_CCOEFF_NORMED)

    def match_template_on_image(
        self,
        page_bgr: np.ndarray,
        page_gray: np.ndarray,
        tmpl_bgr: np.ndarray,
        threshold: float = 0.78,
        max_hits_per_page: int = 12,
    ) -> list[tuple[float, int, int, int, int]]:
        """Find all non-overlapping matches of tmpl_bgr inside page_bgr.

        Uses a 2-stage coarse-to-fine pyramid (screens all scales at 0.5x resolution first
        for ~5-10x speedup, then runs exact full-resolution verification on candidate scales
        with optional OpenCL GPU acceleration).
        Returns list of (score, x0_px, y0_px, x1_px, y1_px).
        """
        ph, pw = page_gray.shape[:2]
        th, tw = tmpl_bgr.shape[:2]
        tmpl_gray = cv2.cvtColor(tmpl_bgr, cv2.COLOR_BGR2GRAY)

        # Reject near-uniform blank templates (e.g. a solid white/black box) so they never match everything
        if float(np.std(tmpl_gray)) < 8.0:
            return []

        use_color = _is_color_image(tmpl_bgr) and _is_color_image(page_bgr)

        # Stage 1: Coarse 0.5x pyramid screening for templates large enough to halve cleanly.
        candidate_scales: list[float] = list(self.scales)
        if tw >= 36 and th >= 36 and pw >= 200 and ph >= 200:
            c_page = cv2.resize(page_gray, (pw // 2, ph // 2), interpolation=cv2.INTER_AREA)
            c_tmpl = cv2.resize(tmpl_gray, (max(12, tw // 2), max(12, th // 2)), interpolation=cv2.INTER_AREA)
            c_ph, c_pw = c_page.shape[:2]
            c_th, c_tw = c_tmpl.shape[:2]
            coarse_thresh = max(0.50, threshold - 0.16)
            hit_indices: set[int] = set()
            for s_idx, scale in enumerate(self.scales):
                sw = int(round(c_tw * scale))
                sh = int(round(c_th * scale))
                if sw < 10 or sh < 10 or sw > c_pw - 2 or sh > c_ph - 2:
                    continue
                interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
                st = cv2.resize(c_tmpl, (sw, sh), interpolation=interp)
                c_res = cv2.matchTemplate(c_page, st, cv2.TM_CCOEFF_NORMED)
                if float(np.max(c_res)) >= coarse_thresh:
                    hit_indices.add(s_idx)
                    if s_idx > 0:
                        hit_indices.add(s_idx - 1)
                    if s_idx + 1 < len(self.scales):
                        hit_indices.add(s_idx + 1)
            if not hit_indices:
                return []
            candidate_scales = [self.scales[i] for i in sorted(hit_indices)]

        # Stage 2: Exact full-resolution matching on surviving candidate scales (OpenCL GPU if enabled).
        candidates: list[tuple[float, int, int, int, int]] = []
        target_page = page_bgr if use_color else page_gray
        target_tmpl = tmpl_bgr if use_color else tmpl_gray

        for scale in candidate_scales:
            sw = int(round(tw * scale))
            sh = int(round(th * scale))
            if sw < 14 or sh < 14 or sw > pw - 2 or sh > ph - 2:
                continue

            interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
            scaled_tmpl = cv2.resize(target_tmpl, (sw, sh), interpolation=interp)
            res = self._match_template_fast(target_page, scaled_tmpl)

            ys, xs = np.where(res >= threshold)
            if len(xs) == 0:
                continue

            # Keep top local peaks per scale before global NMS to stay fast on dense correlation peaks
            scores = res[ys, xs]
            order = np.argsort(scores)[::-1][:40]
            scale_cands: list[tuple[float, int, int, int, int]] = []
            for idx in order:
                sc = float(scores[idx])
                x0 = int(xs[idx])
                y0 = int(ys[idx])
                # Verify local patch variance so solid regions never slip through
                patch = page_gray[y0 : y0 + sh, x0 : x0 + sw]
                if float(np.std(patch)) < 6.0:
                    continue
                scale_cands.append((sc, x0, y0, x0 + sw, y0 + sh))

            candidates.extend(_nms_boxes(scale_cands, iou_threshold=0.35))

        if not candidates:
            return []

        return _nms_boxes(candidates, iou_threshold=0.28)[:max_hits_per_page]

    def _match_decoded_on_rgb(
        self,
        rgb: np.ndarray,
        page_info: PageContent,
        decoded: list[tuple[LogoTemplate, np.ndarray]],
    ) -> list[DetectionMatch]:
        page_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        page_gray = cv2.cvtColor(page_bgr, cv2.COLOR_BGR2GRAY)

        h, w = rgb.shape[:2]
        scale_x = page_info.width / float(max(1, w))
        scale_y = page_info.height / float(max(1, h))

        matches: list[DetectionMatch] = []
        for tmpl, tmpl_bgr in decoded:
            hits = self.match_template_on_image(
                page_bgr=page_bgr,
                page_gray=page_gray,
                tmpl_bgr=tmpl_bgr,
                threshold=tmpl.threshold,
            )
            for sc, x0, y0, x1, y1 in hits:
                pdf_box = BoundingBox(
                    x0=max(0.0, x0 * scale_x),
                    y0=max(0.0, y0 * scale_y),
                    x1=min(page_info.width, x1 * scale_x),
                    y1=min(page_info.height, y1 * scale_y),
                )
                matches.append(
                    DetectionMatch(
                        page_index=page_info.page_index,
                        start_char=0,
                        end_char=0,
                        entity_type="LOGO_MATCH",
                        source="logo_template",
                        rule_name=f"Logo: {tmpl.name}",
                        action=ActionType.REDACT_SPAN,
                        score=round(float(sc), 4),
                        bboxes=[pdf_box],
                        approved=True,
                        manual=False,
                        matched_text=f"[Logo: {tmpl.name}]",
                    )
                )
        return matches

    def _render_page_rgb(self, doc: fitz.Document, page_info: PageContent) -> np.ndarray:
        with PYMUPDF_LOCK:
            pdf_page = doc[page_info.page_index]
            extra_rot = int(getattr(page_info, "rotation", 0)) % 360
            orig_rot = int(pdf_page.rotation)
            if extra_rot:
                pdf_page.set_rotation((orig_rot + extra_rot) % 360)
            try:
                pix = pdf_page.get_pixmap(dpi=self.dpi, alpha=False)
            finally:
                if extra_rot:
                    pdf_page.set_rotation(orig_rot)
            return np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3).copy()

    def find_matches_on_page(
        self,
        doc: fitz.Document,
        page_info: PageContent,
        templates: list[LogoTemplate],
    ) -> list[DetectionMatch]:
        """Run all enabled LogoTemplates against a single rendered PDF page."""
        active = [t for t in templates if t.enabled and t.image_b64]
        if not active:
            return []

        decoded: list[tuple[LogoTemplate, np.ndarray]] = []
        for t in active:
            bgr = decode_logo_template_bgr(t)
            if bgr is not None:
                decoded.append((t, bgr))
        if not decoded:
            return []

        rgb = self._render_page_rgb(doc, page_info)
        return self._match_decoded_on_rgb(rgb, page_info, decoded)

    def find_matches_in_doc(
        self,
        doc: fitz.Document,
        pages: list[PageContent],
        templates: list[LogoTemplate],
        on_page_progress: Optional[Callable[[int, int, str], None]] = None,
        max_workers: Optional[int] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> list[DetectionMatch]:
        """Run all enabled LogoTemplates across every page in doc (parallelized across CPU cores)."""
        active = [t for t in templates if t.enabled and t.image_b64]
        if not active or not pages:
            return []

        decoded: list[tuple[LogoTemplate, np.ndarray]] = []
        for t in active:
            bgr = decode_logo_template_bgr(t)
            if bgr is not None:
                decoded.append((t, bgr))
        if not decoded:
            return []

        total = len(pages)
        workers = max(1, min(4, int(max_workers if max_workers is not None else (os.cpu_count() or 4) // 2 or 2)))
        all_hits: list[DetectionMatch] = []

        if total == 1 or workers == 1:
            for idx, page_info in enumerate(pages, start=1):
                if cancel_check is not None and cancel_check():
                    break
                rgb = self._render_page_rgb(doc, page_info)
                all_hits.extend(self._match_decoded_on_rgb(rgb, page_info, decoded))
                if on_page_progress is not None:
                    on_page_progress(idx, total, "logos")
            return all_hits

        done = 0
        chunk_size = max(4, workers * 3)
        for start in range(0, total, chunk_size):
            if cancel_check is not None and cancel_check():
                break
            chunk_pages = pages[start : start + chunk_size]
            rendered = [(p, self._render_page_rgb(doc, p)) for p in chunk_pages]
            with ThreadPoolExecutor(max_workers=min(workers, len(rendered))) as pool:
                futs = [pool.submit(self._match_decoded_on_rgb, rgb, p, decoded) for p, rgb in rendered]
                for fut in as_completed(futs):
                    all_hits.extend(fut.result())
                    done += 1
                    if on_page_progress is not None:
                        on_page_progress(done, total, "logos")

        all_hits.sort(key=lambda m: (m.page_index, m.start_char))
        return all_hits
