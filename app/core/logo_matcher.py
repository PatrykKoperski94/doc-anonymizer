"""Offline scan-resilient multi-scale visual matcher for logos, stamps, and law-firm letterheads.

Combines:
1. Header/Footer zone scoping ('header', 'footer', 'header_footer', 'full') — ~4x faster & fewer false positives.
2. Multi-variant logo templates (color + grayscale + header/footer crops under one rule).
3. 3-signal matching:
   - Coarse-to-fine color/grayscale normalized cross-correlation (OpenCL GPU when available).
   - Gradient/edge-normalized fallback (handles B&W photocopies, fax contrast shifts, inverted paper tint).
   - ORB keypoint + Lowe's ratio + RANSAC homography fallback (handles ±8° scan skew & scaling).
4. PDF-native embedded XObject inspection (pixel-exact boxes on digital PDFs via dHash + correlation).
5. Optional multi-page repeating letterhead detector (with safe court-title & page-number allowlist).
"""

from __future__ import annotations

import base64
import io
import os
import re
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
_DEFAULT_SCALES: tuple[float, ...] = (0.48, 0.58, 0.68, 0.78, 0.88, 0.96, 1.0, 1.08, 1.18, 1.32, 1.50)
_OPENCL_LOCK = threading.Lock()
_HEADER_FRAC = 0.22
_FOOTER_FRAC = 0.22

# IMPORTANT: Never mix OpenCV OpenCL (cv2.UMat) with ONNX Runtime DirectML (DX12) in the same
# process on Windows Intel integrated GPUs — Intel's driver can deadlock on cross-API GPU fences
# (0% CPU, 0% GPU forever). CPU AVX2 cv2.matchTemplate on 150-DPI header/footer strips runs in
# ~2-4 ms with zero driver contention!
try:
    cv2.ocl.setUseOpenCL(False)
except Exception:
    pass

_SAFE_HEADER_FOOTER_RE = re.compile(
    r"(?i)(?:sąd\s+(?:rejonowy|okręgowy|apelacyjny|najwyższy|administracyjny)|"
    r"wojewódzki\s+sąd|naczelny\s+sąd|trybunał|prokuratura|"
    r"\bstr(?:ona)?\.?\s*\d+(?:\s*(?:z|/)\s*\d+)?\b|\bpage\s*\d+(?:\s*(?:of|/)\s*\d+)?\b)"
)
_FIRM_HEADER_SIGNAL_RE = re.compile(
    r"(?i)(?:kancelaria|radca\s+prawny|radcowie\s+prawni|adwokat|adwokaci|"
    r"\bnip\b|\bkrs\b|\bregon\b|www\.|https?://|@[a-z0-9.\-]+\.[a-z]{2,}|sp\.\s*z\s*o\.o\.|s\.a\.)"
)


def pil_image_to_b64_png(img: Image.Image, max_side: int = 420) -> tuple[str, int, int]:
    """Normalize a PIL image to a compact base64 PNG and return (b64, width_px, height_px)."""
    rgb = img.convert("RGB")
    if max(rgb.width, rgb.height) > max_side:
        scale = max_side / float(max(rgb.width, rgb.height))
        rgb = rgb.resize(
            (max(8, int(round(rgb.width * scale))), max(8, int(round(rgb.height * scale)))),
            Image.Resampling.LANCZOS,
        )
    buf = io.BytesIO()
    rgb.save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii"), rgb.width, rgb.height


def pil_image_to_logo_template(
    img: Image.Image,
    name: str,
    threshold: float = 0.78,
    max_side: int = 420,
    zone: str = "full",
) -> LogoTemplate:
    """Normalize a PIL image (uploaded file, clipboard snip, or PDF crop) into a LogoTemplate."""
    b64, w_px, h_px = pil_image_to_b64_png(img, max_side=max_side)
    return LogoTemplate(
        name=name.strip() or "Logo",
        image_b64=b64,
        zone=zone if zone in ("full", "header", "footer", "header_footer") else "full",
        enabled=True,
        threshold=threshold,
        width_px=w_px,
        height_px=h_px,
    )


def file_to_logo_template(
    path: Path,
    name: Optional[str] = None,
    threshold: float = 0.78,
    zone: str = "full",
) -> LogoTemplate:
    """Load an image screenshot from disk into a LogoTemplate."""
    with Image.open(path) as img:
        return pil_image_to_logo_template(img, name=name or path.stem, threshold=threshold, zone=zone)


def crop_pdf_box_to_logo_template(
    doc: fitz.Document,
    page_index: int,
    pdf_box: BoundingBox,
    name: str,
    extra_rotation: int = 0,
    threshold: float = 0.78,
    zone: str = "full",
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
    return pil_image_to_logo_template(pil_img, name=name, threshold=threshold, zone=zone)


def _decode_b64_to_bgr(b64_str: str) -> Optional[np.ndarray]:
    if not b64_str:
        return None
    try:
        raw = base64.b64decode(b64_str)
        arr = np.frombuffer(raw, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None or bgr.shape[0] < 8 or bgr.shape[1] < 8:
            return None
        return bgr
    except Exception:
        return None


def decode_logo_template_bgr(tmpl: LogoTemplate) -> Optional[np.ndarray]:
    """Decode LogoTemplate.image_b64 into an OpenCV BGR uint8 image."""
    return _decode_b64_to_bgr(tmpl.image_b64)


def decode_logo_variants_bgr(tmpl: LogoTemplate) -> list[np.ndarray]:
    """Decode primary image + any multi-variant crops attached to a LogoTemplate."""
    out: list[np.ndarray] = []
    primary = _decode_b64_to_bgr(tmpl.image_b64)
    if primary is not None:
        out.append(primary)
    for vb64 in getattr(tmpl, "variant_images_b64", []) or []:
        vbgr = _decode_b64_to_bgr(vb64)
        if vbgr is not None:
            out.append(vbgr)
    return out


def _is_color_image(bgr: np.ndarray) -> bool:
    """Return True if an image has meaningful color saturation (not near-grayscale)."""
    diff_bg = np.mean(np.abs(bgr[:, :, 0].astype(np.int16) - bgr[:, :, 1].astype(np.int16)))
    diff_gr = np.mean(np.abs(bgr[:, :, 1].astype(np.int16) - bgr[:, :, 2].astype(np.int16)))
    return (diff_bg + diff_gr) > 10.0


def _compute_gradient_map(gray: np.ndarray) -> np.ndarray:
    """Compute contrast-invariant smoothed Sobel gradient magnitude (uint8) for B&W/fax resilience."""
    blurred = cv2.GaussianBlur(gray, (3, 3), 0.6)
    gx = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    max_val = float(np.max(mag))
    if max_val < 1e-3:
        return np.zeros_like(gray, dtype=np.uint8)
    norm = np.clip((mag / max_val) * 255.0, 0, 255).astype(np.uint8)
    return cv2.GaussianBlur(norm, (3, 3), 0.8)


def _compute_dhash(gray: np.ndarray, hash_size: int = 8) -> np.ndarray:
    """Compute a 64-bit difference hash (dHash) robust to scaling, brightness, and compression."""
    resized = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    return resized[:, 1:] > resized[:, :-1]


def _dhash_similarity(h1: np.ndarray, h2: np.ndarray) -> float:
    return float(np.mean(h1 == h2))


def _zone_y_bands(ph: int, zone: str) -> list[tuple[int, int]]:
    """Return vertical pixel slices `(y_start, y_end)` corresponding to a LogoTemplate.zone."""
    z = (zone or "full").strip().lower()
    if z == "header":
        return [(0, max(24, int(round(ph * _HEADER_FRAC))))]
    if z == "footer":
        return [(max(0, int(round(ph * (1.0 - _FOOTER_FRAC)))), ph)]
    if z == "header_footer":
        h_end = max(24, int(round(ph * _HEADER_FRAC)))
        f_start = max(0, int(round(ph * (1.0 - _FOOTER_FRAC))))
        if f_start <= h_end:
            return [(0, ph)]
        return [(0, h_end), (f_start, ph)]
    return [(0, ph)]


def _box_in_zone(y0: float, y1: float, page_h: float, zone: str) -> bool:
    z = (zone or "full").strip().lower()
    if z == "full" or page_h <= 0:
        return True
    cy = 0.5 * (y0 + y1) / page_h
    if z == "header":
        return cy <= _HEADER_FRAC + 0.03
    if z == "footer":
        return cy >= (1.0 - _FOOTER_FRAC - 0.03)
    if z == "header_footer":
        return cy <= _HEADER_FRAC + 0.03 or cy >= (1.0 - _FOOTER_FRAC - 0.03)
    return True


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


def _pdf_box_iou(a: BoundingBox, b: BoundingBox) -> float:
    ix0 = max(a.x0, b.x0)
    iy0 = max(a.y0, b.y0)
    ix1 = min(a.x1, b.x1)
    iy1 = min(a.y1, b.y1)
    iw = max(0.0, ix1 - ix0)
    ih = max(0.0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(1.0, (a.x1 - a.x0) * (a.y1 - a.y0))
    area_b = max(1.0, (b.x1 - b.x0) * (b.y1 - b.y0))
    return inter / (area_a + area_b - inter)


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
    """Scan-resilient multi-scale visual matcher (zone-scoped + edge + ORB + PDF XObject + OpenCL)."""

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
        # OpenCL is intentionally kept off to prevent Windows Intel iGPU DirectML + OpenCL deadlocks.
        return False

    def _match_template_fast(self, page_img: np.ndarray, scaled_tmpl: np.ndarray) -> np.ndarray:
        """Run fast AVX2 CPU TM_CCOEFF_NORMED without contending with DirectML GPU OCR."""
        return cv2.matchTemplate(page_img, scaled_tmpl, cv2.TM_CCOEFF_NORMED)

    def _run_pyramid_correlation(
        self,
        page_target: np.ndarray,
        page_gray: np.ndarray,
        tmpl_target: np.ndarray,
        tmpl_gray: np.ndarray,
        threshold: float,
        max_hits: int,
    ) -> list[tuple[float, int, int, int, int]]:
        ph, pw = page_gray.shape[:2]
        th, tw = tmpl_gray.shape[:2]

        # Stage 1: Coarse 0.5x pyramid screening for templates large enough to halve cleanly.
        candidate_scales: list[float] = list(self.scales)
        if tw >= 36 and th >= 36 and pw >= 200 and ph >= 140:
            c_page = cv2.resize(page_gray, (pw // 2, ph // 2), interpolation=cv2.INTER_AREA)
            c_tmpl = cv2.resize(tmpl_gray, (max(12, tw // 2), max(12, th // 2)), interpolation=cv2.INTER_AREA)
            c_ph, c_pw = c_page.shape[:2]
            c_th, c_tw = c_tmpl.shape[:2]
            coarse_thresh = max(0.46, threshold - 0.16)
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

        # Stage 2: Exact full-resolution matching on surviving candidate scales.
        candidates: list[tuple[float, int, int, int, int]] = []
        for scale in candidate_scales:
            sw = int(round(tw * scale))
            sh = int(round(th * scale))
            if sw < 14 or sh < 14 or sw > pw - 2 or sh > ph - 2:
                continue

            interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
            scaled_tmpl = cv2.resize(tmpl_target, (sw, sh), interpolation=interp)
            res = self._match_template_fast(page_target, scaled_tmpl)

            ys, xs = np.where(res >= threshold)
            if len(xs) == 0:
                continue

            scores = res[ys, xs]
            order = np.argsort(scores)[::-1][:40]
            scale_cands: list[tuple[float, int, int, int, int]] = []
            for idx in order:
                sc = float(scores[idx])
                x0 = int(xs[idx])
                y0 = int(ys[idx])
                patch = page_gray[y0 : y0 + sh, x0 : x0 + sw]
                if float(np.std(patch)) < 6.0:
                    continue
                scale_cands.append((sc, x0, y0, x0 + sw, y0 + sh))

            candidates.extend(_nms_boxes(scale_cands, iou_threshold=0.35))

        if not candidates:
            return []
        return _nms_boxes(candidates, iou_threshold=0.28)[:max_hits]

    def _match_orb_ransac(
        self,
        page_gray: np.ndarray,
        tmpl_gray: np.ndarray,
    ) -> list[tuple[float, int, int, int, int]]:
        """Rotation- and skew-resilient ORB + Lowe's ratio + RANSAC homography matcher (±8° scans)."""
        ph, pw = page_gray.shape[:2]
        th, tw = tmpl_gray.shape[:2]
        if min(tw, th) < 28 or min(pw, ph) < 60:
            return []

        try:
            orb = cv2.ORB_create(nfeatures=600, scaleFactor=1.2, nlevels=6, edgeThreshold=12, patchSize=21)
            kp1, des1 = orb.detectAndCompute(tmpl_gray, None)
            if des1 is None or len(kp1) < 12:
                return []
            kp2, des2 = orb.detectAndCompute(page_gray, None)
            if des2 is None or len(kp2) < 12:
                return []

            bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
            knn = bf.knnMatch(des1, des2, k=2)
            good = []
            for pair in knn:
                if len(pair) == 2 and pair[0].distance < 0.74 * pair[1].distance:
                    good.append(pair[0])
            if len(good) < 10:
                return []

            src_pts = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
            dst_pts = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
            H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 4.0)
            if H is None or mask is None:
                return []
            inliers = int(mask.ravel().sum())
            if inliers < 10:
                return []

            corners = np.float32([[0, 0], [tw, 0], [tw, th], [0, th]]).reshape(-1, 1, 2)
            proj = cv2.perspectiveTransform(corners, H).reshape(4, 2)
            x0 = int(max(0, np.floor(np.min(proj[:, 0]))))
            y0 = int(max(0, np.floor(np.min(proj[:, 1]))))
            x1 = int(min(pw, np.ceil(np.max(proj[:, 0]))))
            y1 = int(min(ph, np.ceil(np.max(proj[:, 1]))))
            bw, bh = x1 - x0, y1 - y0
            if bw < 16 or bh < 16 or bw > pw or bh > ph:
                return []

            # Reject degenerate homographies: check scale ratio & aspect consistency
            scale_w = bw / float(tw)
            scale_h = bh / float(th)
            if not (0.40 <= scale_w <= 2.1 and 0.40 <= scale_h <= 2.1):
                return []
            if abs(scale_w - scale_h) / max(scale_w, scale_h) > 0.35:
                return []

            # Verify patch actually has content
            patch = page_gray[y0:y1, x0:x1]
            if float(np.std(patch)) < 7.0:
                return []

            inlier_ratio = inliers / float(max(len(good), 1))
            conf = min(0.95, 0.65 + 0.30 * min(1.0, inliers / 24.0) * inlier_ratio)
            return [(conf, x0, y0, x1, y1)]
        except Exception:
            return []

    def match_template_on_image(
        self,
        page_bgr: np.ndarray,
        page_gray: np.ndarray,
        tmpl_bgr: np.ndarray,
        threshold: float = 0.78,
        max_hits_per_page: int = 12,
        zone: str = "full",
    ) -> list[tuple[float, int, int, int, int]]:
        """Find all non-overlapping matches of tmpl_bgr inside the target zone of page_bgr.

        Uses a 3-signal scan-resilient pipeline:
        1. Coarse-to-fine color/grayscale template correlation.
        2. Contrast/B&W-invariant Sobel gradient correlation fallback.
        3. Skew/rotation-resilient ORB + RANSAC homography fallback.
        Returns list of (score, x0_px, y0_px, x1_px, y1_px) in full-page pixel coordinates.
        """
        ph, pw = page_gray.shape[:2]
        tmpl_gray = cv2.cvtColor(tmpl_bgr, cv2.COLOR_BGR2GRAY)

        # Reject near-uniform blank templates (e.g. a solid white/black box) so they never match everything
        if float(np.std(tmpl_gray)) < 8.0:
            return []

        use_color = _is_color_image(tmpl_bgr) and _is_color_image(page_bgr)
        bands = _zone_y_bands(ph, zone)
        all_hits: list[tuple[float, int, int, int, int]] = []

        for y_off, y_end in bands:
            sub_bgr = page_bgr[y_off:y_end, :]
            sub_gray = page_gray[y_off:y_end, :]
            if sub_gray.shape[0] < 16 or sub_gray.shape[1] < 16:
                continue
            # Fast-skip blank/empty header or footer margins (0 ms wasted!)
            if float(np.std(sub_gray[::2, ::2])) < 5.0:
                continue

            # Signal 1: Fast color/grayscale pyramid correlation
            hits = self._run_pyramid_correlation(
                page_target=sub_bgr if use_color else sub_gray,
                page_gray=sub_gray,
                tmpl_target=tmpl_bgr if use_color else tmpl_gray,
                tmpl_gray=tmpl_gray,
                threshold=threshold,
                max_hits=max_hits_per_page,
            )

            # Signal 2: Edge/gradient-normalized fallback (handles color-to-B&W scans & contrast/fax drift)
            if not hits:
                tmpl_grad = _compute_gradient_map(tmpl_gray)
                if float(np.std(tmpl_grad)) >= 14.0:
                    sub_grad = _compute_gradient_map(sub_gray)
                    edge_thr = max(0.64, min(0.84, threshold - 0.10))
                    edge_hits = self._run_pyramid_correlation(
                        page_target=sub_grad,
                        page_gray=sub_grad,
                        tmpl_target=tmpl_grad,
                        tmpl_gray=tmpl_grad,
                        threshold=edge_thr,
                        max_hits=max_hits_per_page,
                    )
                    # Secondary dHash verification on gradient hits prevents accidental text-line matches
                    t_hash = _compute_dhash(tmpl_gray)
                    for sc, x0, y0, x1, y1 in edge_hits:
                        patch_g = sub_gray[y0:y1, x0:x1]
                        if patch_g.size == 0:
                            continue
                        d_sim = _dhash_similarity(t_hash, _compute_dhash(patch_g))
                        if d_sim >= 0.72 or sc >= edge_thr + 0.08:
                            hits.append((max(sc, d_sim), x0, y0, x1, y1))

            # Signal 3: Skew/rotation-resilient ORB + RANSAC homography fallback
            if not hits:
                hits = self._match_orb_ransac(sub_gray, tmpl_gray)

            for sc, x0, y0, x1, y1 in hits:
                all_hits.append((sc, x0, y0 + y_off, x1, y1 + y_off))

        if not all_hits:
            return []
        return _nms_boxes(all_hits, iou_threshold=0.28)[:max_hits_per_page]

    def match_pdf_embedded_images(
        self,
        doc: fitz.Document,
        page_info: PageContent,
        templates: list[LogoTemplate],
    ) -> list[DetectionMatch]:
        """Fast PDF-native XObject image inspection on digital PDFs for pixel-exact logo boxes."""
        if page_info.is_scanned or not templates:
            return []

        decoded_groups: list[tuple[LogoTemplate, list[tuple[np.ndarray, np.ndarray]]]] = []
        for t in templates:
            if not t.enabled or not t.image_b64:
                continue
            vars_bgr = decode_logo_variants_bgr(t)
            if not vars_bgr:
                continue
            pairs = []
            for vbgr in vars_bgr:
                vg = cv2.cvtColor(vbgr, cv2.COLOR_BGR2GRAY)
                if float(np.std(vg)) >= 8.0:
                    pairs.append((vg, _compute_dhash(vg)))
            if pairs:
                decoded_groups.append((t, pairs))
        if not decoded_groups:
            return []

        matches: list[DetectionMatch] = []
        extracted_cache: dict[int, Optional[np.ndarray]] = {}
        try:
            with PYMUPDF_LOCK:
                pdf_page = doc[page_info.page_index]
                img_infos = pdf_page.get_image_info(xrefs=True)
                for info in img_infos:
                    xref = int(info.get("xref", 0) or 0)
                    bbox = info.get("bbox")
                    if xref <= 0 or not bbox or len(bbox) != 4:
                        continue
                    x0, y0, x1, y1 = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
                    bw, bh = x1 - x0, y1 - y0
                    # Ignore full-page background scans or tiny 1px spacer images
                    if bw < 12 or bh < 10 or (bw > page_info.width * 0.90 and bh > page_info.height * 0.70):
                        continue
                    if xref not in extracted_cache:
                        raw_dict = doc.extract_image(xref)
                        img_bytes = raw_dict.get("image") if raw_dict else None
                        if img_bytes:
                            arr = np.frombuffer(img_bytes, dtype=np.uint8)
                            bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                            extracted_cache[xref] = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr is not None else None
                        else:
                            extracted_cache[xref] = None
                    xobj_gray = extracted_cache.get(xref)
                    if xobj_gray is None or float(np.std(xobj_gray)) < 8.0:
                        continue
                    xobj_hash = _compute_dhash(xobj_gray)
                    xobj_ar = xobj_gray.shape[1] / float(max(1, xobj_gray.shape[0]))

                    for tmpl, pairs in decoded_groups:
                        if not _box_in_zone(y0, y1, page_info.height, getattr(tmpl, "zone", "full")):
                            continue
                        best_sc = 0.0
                        for vg, vh in pairs:
                            v_ar = vg.shape[1] / float(max(1, vg.shape[0]))
                            if abs(v_ar - xobj_ar) / max(v_ar, xobj_ar) > 0.38:
                                continue
                            d_sim = _dhash_similarity(vh, xobj_hash)
                            if d_sim < 0.74:
                                continue
                            # Confirm with resized normalized correlation
                            resized_x = cv2.resize(xobj_gray, (vg.shape[1], vg.shape[0]), interpolation=cv2.INTER_AREA)
                            corr = float(cv2.matchTemplate(resized_x, vg, cv2.TM_CCOEFF_NORMED)[0, 0])
                            if corr >= max(0.68, tmpl.threshold - 0.08):
                                best_sc = max(best_sc, corr, d_sim)
                        if best_sc > 0.0:
                            matches.append(
                                DetectionMatch(
                                    page_index=page_info.page_index,
                                    start_char=0,
                                    end_char=0,
                                    entity_type="LOGO_MATCH",
                                    source="logo_template",
                                    rule_name=f"Logo: {tmpl.name}",
                                    action=ActionType.REDACT_SPAN,
                                    score=round(best_sc, 4),
                                    bboxes=[
                                        BoundingBox(
                                            x0=max(0.0, x0),
                                            y0=max(0.0, y0),
                                            x1=min(page_info.width, x1),
                                            y1=min(page_info.height, y1),
                                        )
                                    ],
                                    approved=True,
                                    manual=False,
                                    matched_text=f"[Logo: {tmpl.name}]",
                                )
                            )
        except Exception:
            return []
        return matches

    def detect_repeating_letterhead_boxes(
        self,
        doc: fitz.Document,
        pages: list[PageContent],
    ) -> list[DetectionMatch]:
        """Auto-detect unknown-firm repeating header/footer embedded graphics while protecting court headers."""
        if len(pages) < 2:
            return []

        # Collect embedded graphic boxes in header/footer bands across pages
        per_page_graphics: list[tuple[int, BoundingBox, str]] = []  # (page_idx, box, band)
        band_texts: dict[tuple[int, str], str] = {}

        for page_info in pages:
            if page_info.error_message:
                continue
            h_lim = page_info.height * 0.18
            f_lim = page_info.height * 0.82
            h_words = [w.text for w in page_info.words if w.bbox.y1 <= h_lim]
            f_words = [w.text for w in page_info.words if w.bbox.y0 >= f_lim]
            band_texts[(page_info.page_index, "header")] = " ".join(h_words)
            band_texts[(page_info.page_index, "footer")] = " ".join(f_words)

            try:
                with PYMUPDF_LOCK:
                    pdf_page = doc[page_info.page_index]
                    for info in pdf_page.get_image_info(xrefs=True):
                        bbox = info.get("bbox")
                        if not bbox or len(bbox) != 4:
                            continue
                        x0, y0, x1, y1 = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
                        bw, bh = x1 - x0, y1 - y0
                        if bw < 18 or bh < 12 or (bw > page_info.width * 0.90 and bh > page_info.height * 0.50):
                            continue
                        cy = 0.5 * (y0 + y1)
                        band = "header" if cy <= h_lim else ("footer" if cy >= f_lim else "")
                        if not band:
                            continue
                        per_page_graphics.append(
                            (
                                page_info.page_index,
                                BoundingBox(
                                    x0=max(0.0, x0),
                                    y0=max(0.0, y0),
                                    x1=min(page_info.width, x1),
                                    y1=min(page_info.height, y1),
                                ),
                                band,
                            )
                        )
            except Exception:
                continue

        if not per_page_graphics:
            return []

        # Group boxes that repeat at the same position across >= 2 distinct pages
        matches: list[DetectionMatch] = []
        for idx, (p_idx, box, band) in enumerate(per_page_graphics):
            band_txt = band_texts.get((p_idx, band), "")
            if _SAFE_HEADER_FOOTER_RE.search(band_txt) and not _FIRM_HEADER_SIGNAL_RE.search(band_txt):
                continue
            same_pos_pages = {
                other_p
                for j, (other_p, other_box, other_band) in enumerate(per_page_graphics)
                if other_band == band and _pdf_box_iou(box, other_box) >= 0.55
            }
            has_firm_signal = bool(_FIRM_HEADER_SIGNAL_RE.search(band_txt))
            if len(same_pos_pages) >= 2 or has_firm_signal:
                matches.append(
                    DetectionMatch(
                        page_index=p_idx,
                        start_char=0,
                        end_char=0,
                        entity_type="LOGO_MATCH",
                        source="logo_template",
                        rule_name="Repeating Letterhead",
                        action=ActionType.REDACT_SPAN,
                        score=0.90 if len(same_pos_pages) >= 2 else 0.80,
                        bboxes=[box],
                        approved=True,
                        manual=False,
                        matched_text="[Repeating Letterhead]",
                    )
                )
        return matches

    def _match_decoded_on_rgb(
        self,
        rgb: np.ndarray,
        page_info: PageContent,
        decoded: list[tuple[LogoTemplate, np.ndarray]],
    ) -> list[DetectionMatch]:
        # Normalize 200/300 DPI scanned pages down to MATCH_DPI (~1240px wide) so visual matching
        # runs at full speed (~2-4x faster on scans) with identical coordinate mapping.
        h0, w0 = rgb.shape[:2]
        target_w = int(round(max(1.0, page_info.width) * (self.dpi / 72.0)))
        if w0 > max(target_w + 80, 1320):
            scale_down = float(target_w) / float(w0)
            rgb_work = cv2.resize(
                rgb,
                (max(32, target_w), max(32, int(round(h0 * scale_down)))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            rgb_work = rgb

        page_bgr = cv2.cvtColor(rgb_work, cv2.COLOR_RGB2BGR)
        page_gray = cv2.cvtColor(page_bgr, cv2.COLOR_BGR2GRAY)

        h, w = rgb_work.shape[:2]
        scale_x = page_info.width / float(max(1, w))
        scale_y = page_info.height / float(max(1, h))

        matches: list[DetectionMatch] = []
        for tmpl, primary_bgr in decoded:
            zone = getattr(tmpl, "zone", "full") or "full"
            # Deduplicate near-identical grayscale copies of color variants (Signal 1/2 already handle B&W!)
            variants: list[np.ndarray] = [primary_bgr]
            seen_hashes: list[tuple[tuple[int, int], np.ndarray]] = [
                (primary_bgr.shape[:2], _compute_dhash(cv2.cvtColor(primary_bgr, cv2.COLOR_BGR2GRAY)))
            ]
            for vb64 in getattr(tmpl, "variant_images_b64", []) or []:
                vbgr = _decode_b64_to_bgr(vb64)
                if vbgr is None:
                    continue
                vh = _compute_dhash(cv2.cvtColor(vbgr, cv2.COLOR_BGR2GRAY))
                is_dup = any(
                    sh == vbgr.shape[:2] and _dhash_similarity(old_h, vh) >= 0.94
                    for sh, old_h in seen_hashes
                )
                if not is_dup:
                    variants.append(vbgr)
                    seen_hashes.append((vbgr.shape[:2], vh))

            raw_hits: list[tuple[float, int, int, int, int]] = []
            for vbgr in variants:
                raw_hits.extend(
                    self.match_template_on_image(
                        page_bgr=page_bgr,
                        page_gray=page_gray,
                        tmpl_bgr=vbgr,
                        threshold=tmpl.threshold,
                        zone=zone,
                    )
                )
            deduped = _nms_boxes(raw_hits, iou_threshold=0.28)[:12]
            for sc, x0, y0, x1, y1 in deduped:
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

    @staticmethod
    def _merge_logo_matches(hits: list[DetectionMatch]) -> list[DetectionMatch]:
        """Deduplicate overlapping logo hits on the same page (e.g. XObject + rendered match)."""
        if len(hits) <= 1:
            return hits
        ordered = sorted(hits, key=lambda m: (m.page_index, -m.score))
        kept: list[DetectionMatch] = []
        for cand in ordered:
            if not cand.bboxes:
                continue
            cb = cand.bboxes[0]
            if any(
                ex.page_index == cand.page_index and ex.bboxes and _pdf_box_iou(cb, ex.bboxes[0]) >= 0.35
                for ex in kept
            ):
                continue
            kept.append(cand)
        kept.sort(key=lambda m: (m.page_index, m.start_char))
        return kept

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
        """Run all enabled LogoTemplates against a single PDF page (XObject + visual multi-signal)."""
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

        xobj_hits = self.match_pdf_embedded_images(doc, page_info, active)
        rgb = self._render_page_rgb(doc, page_info)
        vis_hits = self._match_decoded_on_rgb(rgb, page_info, decoded)
        return self._merge_logo_matches([*xobj_hits, *vis_hits])

    def find_matches_in_doc(
        self,
        doc: fitz.Document,
        pages: list[PageContent],
        templates: list[LogoTemplate],
        on_page_progress: Optional[Callable[[int, int, str], None]] = None,
        max_workers: Optional[int] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
        auto_detect_repeating_letterheads: bool = False,
    ) -> list[DetectionMatch]:
        """Run all enabled LogoTemplates across every page in doc (parallelized across CPU cores)."""
        active = [t for t in templates if t.enabled and t.image_b64]
        if not pages or (not active and not auto_detect_repeating_letterheads):
            return []

        decoded: list[tuple[LogoTemplate, np.ndarray]] = []
        for t in active:
            bgr = decode_logo_template_bgr(t)
            if bgr is not None:
                decoded.append((t, bgr))

        all_hits: list[DetectionMatch] = []
        if auto_detect_repeating_letterheads:
            all_hits.extend(self.detect_repeating_letterhead_boxes(doc, pages))

        if not decoded:
            return self._merge_logo_matches(all_hits)

        # Fast PDF-native XObject pass for digital pages
        for p in pages:
            if not p.is_scanned:
                all_hits.extend(self.match_pdf_embedded_images(doc, p, active))

        total = len(pages)
        workers = max(1, min(4, int(max_workers if max_workers is not None else (os.cpu_count() or 4) // 2 or 2)))

        if total == 1 or workers == 1:
            for idx, page_info in enumerate(pages, start=1):
                if cancel_check is not None and cancel_check():
                    break
                rgb = self._render_page_rgb(doc, page_info)
                all_hits.extend(self._match_decoded_on_rgb(rgb, page_info, decoded))
                if on_page_progress is not None:
                    on_page_progress(idx, total, "logos")
            return self._merge_logo_matches(all_hits)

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

        return self._merge_logo_matches(all_hits)
