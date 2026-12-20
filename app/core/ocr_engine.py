"""Offline ONNX OCR engine (RapidOCR) with EN+PL Latin model support and word-box interpolation."""

from __future__ import annotations

import os
import platform
import queue
import re
import threading
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

from app.core.crash_reporter import (
    mark_gpu_ocr_enter,
    mark_gpu_ocr_exit,
    record_breadcrumb,
)
from app.core.models import BoundingBox, WordSpan
from app.core.paths import enforce_offline_env, get_models_dir

_DML_AVAILABLE_CACHE: Optional[bool] = None
_RUNTIME_PATCHED = False
_CREATE_LOCK = threading.Lock()
_DML_INFER_LOCK = threading.Lock()


def _harden_native_ocr_runtime() -> None:
    """Apply mandatory Windows DirectML & OpenCV thread-safety fixes once per process.

    1. Cap OpenCV's internal thread pool (`cv2.setNumThreads(2)`) so parallel OCR workers
       never explode into 64-128 OS threads fighting over locks.
    2. Patch `rapidocr_onnxruntime.utils.infer_engine.OrtInferSession` so DirectML sessions
       ALWAYS set `enable_mem_pattern = False` and `execution_mode = ORT_SEQUENTIAL` (required
       by Microsoft's ONNX Runtime DirectML backend to prevent GPU buffer corruption on
       variable-size OCR inputs!) and pass valid `{"device_id": 0}` DirectML provider options.
    """
    global _RUNTIME_PATCHED
    if _RUNTIME_PATCHED:
        return
    with _CREATE_LOCK:
        if _RUNTIME_PATCHED:
            return
        try:
            import cv2

            cv2.setNumThreads(2)
        except Exception:
            pass
        try:
            from onnxruntime import ExecutionMode
            from rapidocr_onnxruntime.utils.infer_engine import EP, OrtInferSession

            _orig_init_opts = OrtInferSession._init_sess_opts

            @staticmethod
            def _hardened_init_sess_opts(config):
                sess_opt = _orig_init_opts(config)
                if config.get("use_dml"):
                    sess_opt.enable_mem_pattern = False
                    sess_opt.execution_mode = ExecutionMode.ORT_SEQUENTIAL
                return sess_opt

            _orig_get_ep_list = OrtInferSession._get_ep_list

            def _hardened_get_ep_list(self):
                ep_list = _orig_get_ep_list(self)
                fixed = []
                for name, opts in ep_list:
                    if name == EP.DIRECTML_EP.value:
                        fixed.append((name, {"device_id": 0}))
                    else:
                        fixed.append((name, opts))
                return fixed

            OrtInferSession._init_sess_opts = _hardened_init_sess_opts
            OrtInferSession._get_ep_list = _hardened_get_ep_list
        except Exception:
            pass
        _RUNTIME_PATCHED = True


def has_directml_support() -> bool:
    """Return True if Windows DirectML GPU execution provider is available in onnxruntime."""
    global _DML_AVAILABLE_CACHE
    if _DML_AVAILABLE_CACHE is not None:
        return _DML_AVAILABLE_CACHE
    if platform.system() != "Windows":
        _DML_AVAILABLE_CACHE = False
        return False
    try:
        import onnxruntime as ort

        _DML_AVAILABLE_CACHE = "DmlExecutionProvider" in ort.get_available_providers()
    except Exception:
        _DML_AVAILABLE_CACHE = False
    return _DML_AVAILABLE_CACHE


def compute_auto_worker_count() -> int:
    """Return the empirically optimal default worker count for this laptop's CPU."""
    cpus = max(1, int(os.cpu_count() or 4))
    if cpus >= 12:
        return 4
    if cpus >= 8:
        return 3
    if cpus >= 4:
        return 2
    return 1


def _compute_ocr_threading(max_workers_override: Optional[int] = None) -> tuple[int, int]:
    """Choose a RAM-safe worker count and ONNX intra-op thread count tuned for CPU laptops."""
    cpus = max(1, int(os.cpu_count() or 4))
    if max_workers_override is not None and max_workers_override >= 1:
        workers = min(8, int(max_workers_override))
    else:
        workers = compute_auto_worker_count()
    intra = max(1, min(4, cpus // max(1, workers)))
    return workers, intra


class _OcrSlot:
    """One reusable RapidOCR engine instance inside the priority worker pool."""

    __slots__ = ("priority", "slot_id", "is_gpu", "engine")

    def __init__(self, priority: int, slot_id: int, is_gpu: bool, engine) -> None:
        self.priority = priority
        self.slot_id = slot_id
        self.is_gpu = is_gpu
        self.engine = engine

    def __lt__(self, other: "_OcrSlot") -> bool:
        return (self.priority, self.slot_id) < (other.priority, other.slot_id)


class OcrEngine:
    """Thread-safe, parallelized offline OCR engine with hybrid DirectML GPU + CPU worker pool.

    When GPU acceleration is enabled and DirectML is available (Intel Iris Xe/Arc, AMD Radeon,
    or NVIDIA on Windows 10/11), slot 0 runs on the DirectML GPU (priority #0, always grabbed
    first) while remaining slots run on tuned CPU threads in parallel. Only ONE DirectML session
    is ever created so DX12 command queues never collide; if any GPU driver raises an error,
    the engine silently disables DirectML and retries seamlessly on CPU.
    """

    def __init__(
        self,
        models_dir: Optional[Path] = None,
        max_workers: Optional[int] = None,
        use_gpu: bool = True,
    ) -> None:
        enforce_offline_env()
        self._models_dir = models_dir or (get_models_dir() / "ocr")
        self._requested_workers: int = int(max_workers or 0)
        self._use_gpu: bool = bool(use_gpu)
        self._dml_failed: bool = False
        self._max_workers, self._intra_threads = _compute_ocr_threading(
            max_workers if (max_workers and max_workers > 0) else None
        )
        self._pool: queue.PriorityQueue[_OcrSlot] = queue.PriorityQueue()
        self._gpu_ready_event = threading.Event()
        self._created_count: int = 0
        self._gpu_slot_created: bool = False
        self._pool_lock = threading.Lock()
        self._generation: int = 0

    @property
    def max_workers(self) -> int:
        return self._max_workers

    @property
    def use_gpu(self) -> bool:
        return self._use_gpu and not self._dml_failed and has_directml_support()

    @property
    def is_loaded(self) -> bool:
        return self._created_count > 0

    def configure(self, max_workers: int = 0, use_gpu: bool = True) -> None:
        """Apply updated user settings (worker count / GPU toggle) cleanly between scans."""
        req_w = max(0, min(8, int(max_workers)))
        req_gpu = bool(use_gpu)
        with self._pool_lock:
            if req_w == self._requested_workers and req_gpu == self._use_gpu:
                return
            self._requested_workers = req_w
            self._use_gpu = req_gpu
            if req_gpu:
                self._dml_failed = False
            self._max_workers, self._intra_threads = _compute_ocr_threading(req_w if req_w > 0 else None)
            # Drain idle pool so fresh instances reflect new worker/GPU configuration.
            self._generation += 1
            self._pool = queue.PriorityQueue()
            self._gpu_ready_event.clear()
            self._created_count = 0
            self._gpu_slot_created = False

    def _create_instance(self, use_dml: bool):
        _harden_native_ocr_runtime()
        from rapidocr_onnxruntime import RapidOCR

        kwargs: dict[str, object] = {
            "intra_op_num_threads": self._intra_threads,
            "inter_op_num_threads": 1,
            "use_cls": False,
            "det_use_dml": bool(use_dml),
            "rec_use_dml": bool(use_dml),
            "cls_use_dml": False,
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

        # Serialize RapidOCR ONNX/DirectML session creation so two threads never race inside DX12 init.
        with _CREATE_LOCK:
            if use_dml:
                mark_gpu_ocr_enter()
                try:
                    return RapidOCR(**kwargs)
                finally:
                    mark_gpu_ocr_exit()
            return RapidOCR(**kwargs)

    def _acquire_slot(self, prefer_gpu_only: bool = False) -> tuple[_OcrSlot, int]:
        with self._pool_lock:
            gen = self._generation
            pool = self._pool
            gpu_active = self._use_gpu and not self._dml_failed and has_directml_support()

        # Adaptive GPU-first tail scheduling: on the final 1-2 pages of a document, briefly wait for
        # the fast DirectML GPU slot (~0.2s) instead of handing the tail page to a 2s CPU worker.
        if prefer_gpu_only and gpu_active:
            if self._gpu_slot_created:
                self._gpu_ready_event.wait(timeout=1.5)
            try:
                slot = pool.get_nowait()
                if slot.is_gpu:
                    self._gpu_ready_event.clear()
                    return slot, gen
                # Put CPU slot back if GPU wasn't at the front yet, wait briefly for GPU, else fall through
                pool.put(slot)
                if self._gpu_slot_created and self._gpu_ready_event.wait(timeout=1.0):
                    slot2 = pool.get_nowait()
                    if slot2.is_gpu:
                        self._gpu_ready_event.clear()
                    return slot2, gen
            except queue.Empty:
                pass

        try:
            slot = pool.get_nowait()
            if slot.is_gpu:
                self._gpu_ready_event.clear()
            return slot, gen
        except queue.Empty:
            pass

        should_create = False
        want_gpu = False
        slot_id = 0
        with self._pool_lock:
            gen = self._generation
            pool = self._pool
            if self._created_count < self._max_workers:
                slot_id = self._created_count
                self._created_count += 1
                should_create = True
                if self._use_gpu and not self._dml_failed and not self._gpu_slot_created and has_directml_support():
                    self._gpu_slot_created = True
                    want_gpu = True

        if should_create:
            try:
                if want_gpu:
                    try:
                        eng = self._create_instance(use_dml=True)
                        return _OcrSlot(priority=0, slot_id=slot_id, is_gpu=True, engine=eng), gen
                    except Exception:
                        with self._pool_lock:
                            self._dml_failed = True
                            self._gpu_slot_created = False
                        eng = self._create_instance(use_dml=False)
                        return _OcrSlot(priority=1, slot_id=slot_id, is_gpu=False, engine=eng), gen
                eng = self._create_instance(use_dml=False)
                return _OcrSlot(priority=1, slot_id=slot_id, is_gpu=False, engine=eng), gen
            except Exception:
                with self._pool_lock:
                    if self._generation == gen:
                        self._created_count = max(0, self._created_count - 1)
                raise

        # Pool is at capacity — wait for the highest-priority idle worker (GPU returned with prio 0).
        slot = pool.get()
        if slot.is_gpu:
            self._gpu_ready_event.clear()
        return slot, gen

    def _release_slot(self, slot: _OcrSlot, gen: int) -> None:
        with self._pool_lock:
            if self._generation != gen:
                return
            self._pool.put(slot)
            if slot.is_gpu:
                self._gpu_ready_event.set()

    def _ensure_loaded(self) -> None:
        if self._created_count > 0:
            return
        slot, gen = self._acquire_slot()
        self._release_slot(slot, gen)

    def prewarm(self) -> None:
        """Warm up the primary OCR slot silently (used during app startup pre-warming)."""
        self._ensure_loaded()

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
        force_cpu: bool = False,
        prefer_gpu_only: bool = False,
    ) -> tuple[str, list[WordSpan], float]:
        """Run OCR on a rasterized page and return (full_text, word_spans_in_pdf_pts, mean_conf)."""
        if isinstance(image, Image.Image):
            rgb = image.convert("RGB")
            img_arr = np.ascontiguousarray(np.array(rgb), dtype=np.uint8)
        else:
            img_arr = np.ascontiguousarray(image, dtype=np.uint8)
            if img_arr.ndim == 2:
                img_arr = np.stack([img_arr, img_arr, img_arr], axis=-1)
            elif img_arr.ndim == 3 and img_arr.shape[2] == 4:
                img_arr = np.ascontiguousarray(img_arr[:, :, :3], dtype=np.uint8)

        img_h, img_w = img_arr.shape[:2]
        if img_h < 8 or img_w < 8:
            return "", [], 1.0
        # Guard extreme dimensions to prevent OpenCV/DirectML allocation overflows
        if max(img_h, img_w) > 4096:
            scale = 4096.0 / float(max(img_h, img_w))
            pil_capped = Image.fromarray(img_arr).resize(
                (max(16, int(round(img_w * scale))), max(16, int(round(img_h * scale)))),
                Image.Resampling.LANCZOS,
            )
            img_arr = np.ascontiguousarray(np.array(pil_capped), dtype=np.uint8)
            img_h, img_w = img_arr.shape[:2]

        scale_x = page_width_pts / float(img_w) if img_w > 0 else 1.0
        scale_y = page_height_pts / float(img_h) if img_h > 0 else 1.0

        if force_cpu:
            cpu_eng = self._create_instance(use_dml=False)
            result, _ = cpu_eng(img_arr)
        else:
            slot, gen = self._acquire_slot(prefer_gpu_only=prefer_gpu_only)
            try:
                try:
                    if slot.is_gpu:
                        with _DML_INFER_LOCK:
                            mark_gpu_ocr_enter()
                            try:
                                result, _ = slot.engine(img_arr)
                            finally:
                                mark_gpu_ocr_exit()
                    else:
                        result, _ = slot.engine(img_arr)
                except Exception as exc:
                    if not slot.is_gpu:
                        raise
                    # DirectML driver issue at runtime: retire GPU slot & transparently retry on CPU!
                    record_breadcrumb("dml_runtime_fallback_to_cpu", err=type(exc).__name__)
                    with self._pool_lock:
                        self._dml_failed = True
                        self._gpu_slot_created = False
                    cpu_eng = self._create_instance(use_dml=False)
                    slot = _OcrSlot(priority=1, slot_id=slot.slot_id, is_gpu=False, engine=cpu_eng)
                    result, _ = slot.engine(img_arr)
            finally:
                self._release_slot(slot, gen)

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
