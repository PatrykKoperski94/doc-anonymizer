"""Offline ONNX OCR engine (RapidOCR) with EN+PL Latin model support and word-box interpolation."""

from __future__ import annotations

import os
import queue
import re
import threading
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

from app.core.models import BoundingBox, WordSpan
from app.core.paths import enforce_offline_env, get_models_dir


def _compute_ocr_threading(max_workers_override: Optional[int] = None) -> tuple[int, int]:
    """Choose a RAM-safe worker count and ONNX intra-op thread count tuned for CPU laptops.

    Benchmark on 8 scanned pages:
      - Default ONNX (-1 threads, sequential): 15.0s (severe thread oversubscription)
      - 4 parallel workers x 4 intra-op threads: 6.3s (~2.4x faster, ~160 MB RAM cap)
    """
    cpus = max(1, int(os.cpu_count() or 4))
    if max_workers_override is not None and max_workers_override >= 1:
        workers = min(4, int(max_workers_override))
    elif cpus >= 12:
        workers = 4
    elif cpus >= 8:
        workers = 3
    elif cpus >= 4:
        workers = 2
    else:
        workers = 1
    intra = max(1, min(4, cpus // workers))
    return workers, intra


class OcrEngine:
    """Thread-safe, parallelized offline OCR engine backed by a bounded RapidOCR ONNX pool."""

    def __init__(
        self,
        models_dir: Optional[Path] = None,
        max_workers: Optional[int] = None,
    ) -> None:
        enforce_offline_env()
        self._models_dir = models_dir or (get_models_dir() / "ocr")
        self._max_workers, self._intra_threads = _compute_ocr_threading(max_workers)
        self._pool: queue.Queue = queue.Queue()
        self._created_count: int = 0
        self._pool_lock = threading.Lock()

    @property
    def max_workers(self) -> int:
        return self._max_workers

    @property
    def is_loaded(self) -> bool:
        return self._created_count > 0

    def _create_instance(self):
        from rapidocr_onnxruntime import RapidOCR

        kwargs: dict[str, object] = {
            "intra_op_num_threads": self._intra_threads,
            "inter_op_num_threads": 1,
        }
        det_path = self._models_dir / "ch_PP-OCRv4_det_infer.onnx"
        cls_path = self._models_dir / "ch_ppocr_mobile_v2.0_cls_infer.onnx"
        latin_rec_path = self._models_dir / "latin_PP-OCRv3_rec_infer.onnx"
        latin_dict_path = self._models_dir / "latin_dict.txt"

        if det_path.exists():
            kwargs["det_model_path"] = str(det_path)
        if cls_path.exists():
            kwargs["cls_model_path"] = str(cls_path)
        if latin_rec_path.exists() and latin_dict_path.exists():
            kwargs["rec_model_path"] = str(latin_rec_path)
            kwargs["rec_keys_path"] = str(latin_dict_path)

        return RapidOCR(**kwargs)

    def _acquire_engine(self):
        try:
            return self._pool.get_nowait()
        except queue.Empty:
            pass

        should_create = False
        with self._pool_lock:
            if self._created_count < self._max_workers:
                self._created_count += 1
                should_create = True

        if should_create:
            try:
                return self._create_instance()
            except Exception:
                with self._pool_lock:
                    self._created_count = max(0, self._created_count - 1)
                raise

        # Pool is at capacity — wait for another worker to finish its page.
        return self._pool.get()

    def _release_engine(self, engine) -> None:
        self._pool.put(engine)

    def _ensure_loaded(self) -> None:
        if self._created_count > 0:
            return
        eng = self._acquire_engine()
        self._release_engine(eng)

    @property
    def using_latin_model(self) -> bool:
        return (self._models_dir / "latin_PP-OCRv3_rec_infer.onnx").exists() and (
            self._models_dir / "latin_dict.txt"
        ).exists()

    def recognize_image(
        self,
        image: Image.Image | np.ndarray,
        page_width_pts: float,
        page_height_pts: float,
    ) -> tuple[str, list[WordSpan], float]:
        """Run OCR on a rasterized page and return (full_text, word_spans_in_pdf_pts, mean_conf)."""
        if isinstance(image, Image.Image):
            rgb = image.convert("RGB")
            img_arr = np.array(rgb)
        else:
            img_arr = image

        img_h, img_w = img_arr.shape[:2]
        scale_x = page_width_pts / float(img_w) if img_w > 0 else 1.0
        scale_y = page_height_pts / float(img_h) if img_h > 0 else 1.0

        engine = self._acquire_engine()
        try:
            result, _ = engine(img_arr)
        finally:
            self._release_engine(engine)
        if not result:
            return "", [], 1.0

        # Extract (bbox_px, text, conf) and sort in natural reading order.
        _ocr_norm = str.maketrans(
            {
                "\u00ad": "-",
                "\u2010": "-",
                "\u2011": "-",
                "\u2012": "-",
                "\u2013": "-",
                "\u2212": "-",
                "\u00a0": " ",
            }
        )
        lines: list[tuple[float, float, float, float, str, float]] = []
        for item in result:
            poly, text, score = item[0], str(item[1]).translate(_ocr_norm).strip(), float(item[2])
            if not text:
                continue
            xs = [float(p[0]) for p in poly]
            ys = [float(p[1]) for p in poly]
            lines.append((min(xs), min(ys), max(xs), max(ys), text, score))

        if not lines:
            return "", [], 1.0

        # Sort lines top-to-bottom, grouping elements within a similar vertical band left-to-right.
        lines.sort(key=lambda r: (r[1], r[0]))
        ordered_lines = _sort_reading_order(lines)

        full_parts: list[str] = []
        words: list[WordSpan] = []
        confidences: list[float] = []
        cursor = 0

        for idx, (x0, y0, x1, y1, line_text, conf) in enumerate(ordered_lines):
            if idx > 0:
                prev = ordered_lines[idx - 1]
                prev_h = max(8.0, prev[3] - prev[1])
                # Decide whether to join with space (same row), newline, or blank line (paragraph gap).
                same_row = abs(((prev[1] + prev[3]) * 0.5) - ((y0 + y1) * 0.5)) <= prev_h * 0.55
                vertical_gap = y0 - prev[3]
                if same_row:
                    sep = " "
                elif vertical_gap > prev_h * 0.85:
                    sep = "\n\n"
                else:
                    sep = "\n"
                full_parts.append(sep)
                cursor += len(sep)

            line_len = max(1, len(line_text))
            line_w = max(1.0, x1 - x0)

            for m in re.finditer(r"\S+", line_text):
                token = m.group(0)
                rel_start = m.start() / line_len
                rel_end = m.end() / line_len
                wx0 = (x0 + rel_start * line_w) * scale_x
                wx1 = (x0 + rel_end * line_w) * scale_x
                wy0 = y0 * scale_y
                wy1 = y1 * scale_y

                words.append(
                    WordSpan(
                        text=token,
                        start_char=cursor + m.start(),
                        end_char=cursor + m.end(),
                        bbox=BoundingBox(x0=wx0, y0=wy0, x1=wx1, y1=wy1),
                        confidence=conf,
                    )
                )

            full_parts.append(line_text)
            cursor += len(line_text)
            confidences.append(conf)

        mean_conf = sum(confidences) / len(confidences) if confidences else 1.0
        return "".join(full_parts), words, mean_conf


def _sort_reading_order(
    lines: list[tuple[float, float, float, float, str, float]],
) -> list[tuple[float, float, float, float, str, float]]:
    """Cluster detections into horizontal rows and order left-to-right within each row."""
    rows: list[list[tuple[float, float, float, float, str, float]]] = []
    for item in lines:
        _, y0, _, y1, _, _ = item
        cy = (y0 + y1) * 0.5
        h = max(8.0, y1 - y0)
        placed = False
        for row in rows:
            ref_y0, ref_y1 = row[0][1], row[0][3]
            ref_cy = (ref_y0 + ref_y1) * 0.5
            ref_h = max(8.0, ref_y1 - ref_y0)
            if abs(cy - ref_cy) <= max(h, ref_h) * 0.5:
                row.append(item)
                placed = True
                break
        if not placed:
            rows.append([item])

    rows.sort(key=lambda r: min(x[1] for x in r))
    ordered: list[tuple[float, float, float, float, str, float]] = []
    for row in rows:
        row.sort(key=lambda x: x[0])
        ordered.extend(row)
    return ordered
