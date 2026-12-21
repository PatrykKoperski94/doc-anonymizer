"""End-to-end offline anonymization pipeline with Human-in-the-Loop review & local RL learning."""

from __future__ import annotations

import csv
import gc
import hashlib
import json
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from app.core.exporter_text import anonymize_text_with_tokens, export_anonymized_markdown
from app.core.feedback_store import FeedbackLearner
from app.core.ingestion import (
    PYMUPDF_LOCK,
    DocumentNeedsReviewError,
    _build_digital_page_text,
    _recognize_with_auto_orientation,
    _recognize_with_safe_fallback,
    _render_page_rgb_safe,
    extract_pages,
    extract_single_page,
    is_supported_file,
    open_as_pdf_document,
    stream_extract_pages,
    summarize_exception,
)
from app.core.logo_matcher import MATCH_DPI, LogoMatcher, decode_logo_template_bgr
from app.core.models import (
    ActionType,
    BoundingBox,
    DetectionMatch,
    FileProcessResult,
    LogoTemplate,
    PageContent,
    PolicyConfig,
    SentenceSpan,
)
from app.core.ocr_engine import OcrEngine
from app.core.paths import enforce_offline_env, get_models_dir
from app.core.pii_detector import PiiDetector, apply_document_coreference
from app.core.policy_engine import merge_matches
from app.core.redactor_pdf import redact_document_to_pdf
from app.core.semantic_matcher import SemanticMatcher
from app.core.sentence_rules import SentenceRuleEngine


@dataclass
class DocumentAnalysis:
    """In-memory analysis state used for Human-in-the-Loop review, RL updates, and final export."""

    input_path: Path
    pages: list[PageContent]
    matches: list[DetectionMatch]


def extract_text_under_box(
    page: PageContent,
    box: BoundingBox,
) -> tuple[str, int, int, Optional[SentenceSpan]]:
    """Find OCR/PDF words overlapping a user-drawn rectangle, plus its enclosing sentence."""
    hit_words = []
    for w in page.words:
        wb = w.bbox
        inter_x = max(0.0, min(wb.x1, box.x1) - max(wb.x0, box.x0))
        inter_y = max(0.0, min(wb.y1, box.y1) - max(wb.y0, box.y0))
        w_area = max(1.0, (wb.x1 - wb.x0) * (wb.y1 - wb.y0))
        if (inter_x * inter_y) / w_area >= 0.25:
            hit_words.append(w)

    if not hit_words:
        return "", 0, 0, None

    start_char = min(w.start_char for w in hit_words)
    end_char = max(w.end_char for w in hit_words)
    extracted = page.text[start_char:end_char].strip()

    enclosing: Optional[SentenceSpan] = None
    for s in page.sentences:
        if s.start_char <= start_char and end_char <= s.end_char:
            enclosing = s
            break
        # Or highest overlap sentence
        if min(s.end_char, end_char) > max(s.start_char, start_char):
            enclosing = s

    return extracted, start_char, end_char, enclosing


def verify_models_manifest(models_dir: Optional[Path] = None) -> tuple[bool, list[str]]:
    """Verify vendored offline model files against manifest.sha256.json."""
    root = models_dir or get_models_dir()
    manifest_path = root / "manifest.sha256.json"
    if not manifest_path.exists():
        return False, [f"Missing model manifest: {manifest_path}"]

    try:
        expected: dict[str, str] = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, [f"Corrupted model manifest: {exc}"]

    errors: list[str] = []
    for rel, expected_hash in expected.items():
        fpath = root / rel
        if not fpath.exists():
            errors.append(f"Missing model file: {rel}")
            continue
        h = hashlib.sha256()
        with fpath.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        if h.hexdigest() != expected_hash:
            errors.append(f"Checksum mismatch: {rel}")

    return len(errors) == 0, errors


def collect_input_files(paths: list[Path], recursive: bool = True) -> list[Path]:
    """Expand dropped files and directories into a deduplicated, sorted list of supported files."""
    found: list[Path] = []
    seen: set[Path] = set()
    for p in paths:
        if p.is_file() and is_supported_file(p):
            rp = p.resolve()
            if rp not in seen:
                seen.add(rp)
                found.append(rp)
        elif p.is_dir():
            iterator = p.rglob("*") if recursive else p.glob("*")
            for child in sorted(iterator):
                if is_supported_file(child):
                    rp = child.resolve()
                    if rp not in seen:
                        seen.add(rp)
                        found.append(rp)
    return found


class AnonymizerPipeline:
    """Main offline engine orchestrating OCR, EN/PL PII, sentence rules, RL learning, and exports."""

    def __init__(
        self,
        models_dir: Optional[Path] = None,
        feedback_store_path: Optional[Path] = None,
    ) -> None:
        enforce_offline_env()
        self.models_dir = models_dir or get_models_dir()
        self.ocr_engine = OcrEngine(models_dir=self.models_dir / "ocr")
        self.pii_detector = PiiDetector(models_dir=self.models_dir)
        self.semantic_matcher = SemanticMatcher(cache_dir=self.models_dir / "embeddings")
        self.sentence_rules = SentenceRuleEngine(semantic_matcher=self.semantic_matcher)
        self.logo_matcher = LogoMatcher()
        self.feedback_learner = FeedbackLearner(
            store_path=feedback_store_path,
            semantic_matcher=self.semantic_matcher,
        )

    def configure_from_policy(self, policy: PolicyConfig) -> None:
        """Apply user worker-count & GPU acceleration settings to OCR, logos, and embeddings."""
        self.ocr_engine.configure(
            max_workers=policy.processing_workers,
            use_gpu=policy.use_gpu_acceleration,
        )
        self.logo_matcher.configure(use_gpu=policy.use_gpu_acceleration)
        self.semantic_matcher.configure(use_gpu=policy.use_gpu_acceleration)

    def prewarm_models(self, policy: Optional[PolicyConfig] = None) -> None:
        """Silently warm up offline OCR & EN/PL NER models in a background thread after app launch."""
        if policy is not None:
            self.configure_from_policy(policy)
        try:
            self.pii_detector.prewarm()
        except Exception:
            pass
        try:
            self.ocr_engine.prewarm()
        except Exception:
            pass

    def _detect_page_matches(self, page: PageContent, policy: PolicyConfig) -> list[DetectionMatch]:
        pii = self.pii_detector.analyze_page(page, policy=policy)
        rules = self.sentence_rules.evaluate_page(page, policy=policy)
        learned = self.feedback_learner.find_learned_matches_on_page(page)

        # Apply negative RL suppressions to machine hits before merging.
        pii_filtered = self.feedback_learner.filter_machine_matches(page.text, pii)
        rules_filtered = self.feedback_learner.filter_machine_matches(page.text, rules)

        return merge_matches(
            page.text,
            pii_filtered,
            [*rules_filtered, *learned],
            policy=policy,
            page=page,
        )

    def analyze_sample_text(
        self,
        text: str,
        policy: PolicyConfig,
    ) -> tuple[str, list[DetectionMatch]]:
        """Run default PII + user sentence rules + learned RL rules on pasted sample text."""
        pii = self.pii_detector.analyze_text(text, policy=policy, page_index=0)
        rules = self.sentence_rules.evaluate_text(text, policy=policy, page_index=0)
        learned = self.feedback_learner.find_learned_matches_on_text(text, page_index=0)

        pii_filtered = self.feedback_learner.filter_machine_matches(text, pii)
        rules_filtered = self.feedback_learner.filter_machine_matches(text, rules)

        merged = merge_matches(text, pii_filtered, [*rules_filtered, *learned], policy=policy, page=None)
        anonymized = anonymize_text_with_tokens(text, merged)
        return anonymized, merged

    def analyze_document(
        self,
        input_path: Path,
        policy: PolicyConfig,
        on_progress: Optional[Callable[[str, int, int], None]] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> DocumentAnalysis:
        """Continuous streaming pipeline: overlaps PDF rasterization, hybrid GPU+CPU OCR, NER, and logo matching."""
        self.configure_from_policy(policy)
        doc = open_as_pdf_document(input_path)
        total_pages = max(1, doc.page_count)
        logo_matches: list[DetectionMatch] = []
        ner_matches: list[DetectionMatch] = []
        active_logos = [t for t in policy.logo_templates if t.enabled and t.image_b64]

        # Background NER consumer: runs PII + sentence rules + RL on each page IMMEDIATELY as OCR finishes,
        # eliminating the idle GPU valley between OCR and NER!
        ner_q: queue.Queue[Optional[PageContent]] = queue.Queue()
        ner_done_count = 0

        def _ner_consumer() -> None:
            nonlocal ner_done_count
            while True:
                page = ner_q.get()
                if page is None:
                    ner_q.task_done()
                    return
                try:
                    if cancel_check is not None and cancel_check():
                        continue
                    ner_done_count += 1
                    if not page.error_message:
                        try:
                            ner_matches.extend(self._detect_page_matches(page, policy=policy))
                        except Exception as exc:
                            page.error_message = summarize_exception(exc)
                    if on_progress is not None:
                        on_progress("detect", ner_done_count, total_pages)
                finally:
                    ner_q.task_done()

        ner_thread = threading.Thread(target=_ner_consumer, name="ner-stream-worker", daemon=True)
        ner_thread.start()
        try:
            if on_progress is not None and (not self.ocr_engine.is_loaded or not self.pii_detector.is_loaded):
                on_progress("loading_models", 0, total_pages)

            def _ocr_cb(done_p: int, tot_p: int, stage: str) -> None:
                if on_progress is not None:
                    on_progress(stage, done_p, tot_p)

            pages = stream_extract_pages(
                doc,
                ocr_engine=self.ocr_engine,
                ocr_dpi=policy.ocr_dpi,
                on_page_ready=ner_q.put,
                on_page_progress=_ocr_cb,
                cancel_check=cancel_check,
            )
            # Signal NER consumer that no more pages will arrive, while overlapping logo matching on `doc`!
            ner_q.put(None)

            if (active_logos or policy.auto_detect_repeating_letterheads) and not (cancel_check is not None and cancel_check()):
                healthy_pages = [p for p in pages if not p.error_message]
                if healthy_pages:
                    try:
                        logo_matches = self.logo_matcher.find_matches_in_doc(
                            doc,
                            healthy_pages,
                            active_logos,
                            on_page_progress=_ocr_cb,
                            cancel_check=cancel_check,
                            auto_detect_repeating_letterheads=policy.auto_detect_repeating_letterheads,
                        )
                    except Exception:
                        # Never fail the entire document if visual logo matching throws on a weird page
                        logo_matches = []
        except Exception:
            ner_q.put(None)
            ner_thread.join(timeout=10.0)
            raise
        finally:
            with PYMUPDF_LOCK:
                doc.close()

        ner_thread.join()

        all_matches: list[DetectionMatch] = [*ner_matches, *logo_matches]
        all_matches = apply_document_coreference(
            pages,
            all_matches,
            policy=policy,
            suppress_check=self.feedback_learner.is_suppressed,
        )
        all_matches.sort(key=lambda m: (m.page_index, m.start_char))
        return DocumentAnalysis(input_path=input_path, pages=pages, matches=all_matches)

    def analyze_batch_decoupled(
        self,
        items: list[tuple[int, Path]],
        policy: PolicyConfig,
        on_file_started: Optional[Callable[[int], None]] = None,
        on_doc_progress: Optional[Callable[[int, int, int, int, str], None]] = None,
        on_batch_progress: Optional[Callable[[int, int, int, int, int, str], None]] = None,
        on_file_finished: Optional[Callable[[int, FileProcessResult, Optional[DocumentAnalysis], float], None]] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> None:
        """True session-wide 3-stage decoupled assembly line across ALL files in a batch:

        Stage 0 (Producer — single thread owning PyMuPDF):
            Continuously opens PDFs/images, extracts digital pages straight to Stage 2, and
            pre-renders scanned pages into a RAM-bounded `ocr_q` without pausing between files.
        Stage 1 (Dedicated OCR Pool — DirectML GPU Priority #0 + CPU workers):
            Continuously OCRs scanned pages across ALL files without waiting for NER/logos/saving,
            pushing each completed `PageContent` straight into `analysis_q`.
        Stage 2 (Dedicated Lagging Analysis Pool — 2 independent threads):
            Pulls OCR'd/digital pages asynchronously behind Stage 1, runs PII/NER + sentence rules
            + RL + optional logo matching per page (preserving per-page `error_message` isolation!),
            and immediately finalizes & emits each document the moment its pages complete.

        Callbacks:
            on_file_started(row_idx)
            on_doc_progress(row_idx, ocr_done, analysis_done, total_pages, fname)
            on_batch_progress(ocr_done_total, analysis_done_total, pages_known_total, files_done, files_total, stage)
            on_file_finished(row_idx, result, analysis_or_none, duration_sec)
        """
        if not items:
            return
        self.configure_from_policy(policy)

        from app.core.sentence_splitter import split_sentences

        active_logos = [t for t in policy.logo_templates if t.enabled and t.image_b64]
        decoded_logos: list[tuple[LogoTemplate, np.ndarray]] = []
        for t in active_logos:
            bgr = decode_logo_template_bgr(t)
            if bgr is not None:
                decoded_logos.append((t, bgr))
        want_logos = bool(decoded_logos)

        total_files = len(items)
        ocr_workers = max(1, int(self.ocr_engine.max_workers))
        analysis_workers = 2 if want_logos else 1

        if on_batch_progress is not None and (not self.ocr_engine.is_loaded or not self.pii_detector.is_loaded):
            on_batch_progress(0, 0, total_files, 0, total_files, "loading_models")

        @dataclass
        class _DocTracker:
            row_idx: int
            input_path: Path
            fname: str
            total_pages: int
            started_at: float
            pages: list[Optional[PageContent]]
            matches: list[DetectionMatch] = field(default_factory=list)
            ocr_done: int = 0
            analysis_done: int = 0
            lock: threading.Lock = field(default_factory=threading.Lock)

        batch_lock = threading.Lock()
        batch_state = {
            "ocr_done": 0,
            "analysis_done": 0,
            "pages_known": 0,
            "files_done": 0,
        }

        def _notify_batch(stage: str) -> None:
            if on_batch_progress is None:
                return
            with batch_lock:
                o_d = batch_state["ocr_done"]
                a_d = batch_state["analysis_done"]
                p_k = max(1, batch_state["pages_known"])
                f_d = batch_state["files_done"]
            on_batch_progress(o_d, a_d, p_k, f_d, total_files, stage)

        def _notify_doc(tr: _DocTracker) -> None:
            if on_doc_progress is None:
                return
            with tr.lock:
                od, ad, tp = tr.ocr_done, tr.analysis_done, tr.total_pages
            on_doc_progress(tr.row_idx, od, ad, tp, tr.fname)

        # Bounded queues keep RAM flat even on 500-page batches while keeping OCR 100% fed!
        ocr_q: queue.Queue[Optional[tuple[_DocTracker, int, float, float, np.ndarray, bool]]] = queue.Queue(
            maxsize=max(4, ocr_workers * 2)
        )
        analysis_q: queue.Queue[Optional[tuple[_DocTracker, PageContent, Optional[np.ndarray]]]] = queue.Queue(
            maxsize=max(12, ocr_workers * 6)
        )

        def _is_cancelled() -> bool:
            return cancel_check is not None and cancel_check()

        def _ocr_worker_loop() -> None:
            local_pages = 0
            while True:
                task = ocr_q.get()
                if task is None:
                    ocr_q.task_done()
                    return
                tr, p_idx, w_pts, h_pts, rgb_arr, is_tail = task
                logo_rgb: Optional[np.ndarray] = None
                try:
                    if _is_cancelled():
                        continue
                    text, words, mean_conf, auto_rot, final_w, final_h, final_rgb = _recognize_with_auto_orientation(
                        self.ocr_engine,
                        rgb_arr,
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
                    if want_logos:
                        logo_rgb = final_rgb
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
                    if logo_rgb is None:
                        del rgb_arr
                    ocr_q.task_done()

                if _is_cancelled():
                    continue
                with tr.lock:
                    tr.ocr_done += 1
                with batch_lock:
                    batch_state["ocr_done"] += 1
                _notify_doc(tr)
                _notify_batch("ocr")
                analysis_q.put((tr, page_obj, logo_rgb))
                local_pages += 1
                if local_pages % 25 == 0:
                    gc.collect()

        def _analysis_worker_loop() -> None:
            while True:
                task = analysis_q.get()
                if task is None:
                    analysis_q.task_done()
                    return
                tr, page_obj, logo_rgb = task
                try:
                    if _is_cancelled():
                        continue
                    page_hits: list[DetectionMatch] = []
                    if not page_obj.error_message:
                        try:
                            page_hits.extend(self._detect_page_matches(page_obj, policy=policy))
                        except Exception as exc:
                            page_obj.error_message = summarize_exception(exc)

                    if want_logos and logo_rgb is not None and not page_obj.error_message:
                        try:
                            page_hits.extend(
                                self.logo_matcher._match_decoded_on_rgb(logo_rgb, page_obj, decoded_logos)
                            )
                        except Exception:
                            pass

                    finished_analysis: Optional[DocumentAnalysis] = None
                    finished_res: Optional[FileProcessResult] = None
                    dur = 0.0
                    with tr.lock:
                        tr.pages[page_obj.page_index] = page_obj
                        if page_hits:
                            tr.matches.extend(page_hits)
                        tr.analysis_done += 1
                        if tr.analysis_done >= tr.total_pages:
                            ordered_pages = [p for p in tr.pages if p is not None]
                            doc_matches = apply_document_coreference(
                                ordered_pages,
                                list(tr.matches),
                                policy=policy,
                                suppress_check=self.feedback_learner.is_suppressed,
                            )
                            doc_matches.sort(key=lambda m: (m.page_index, m.start_char))
                            finished_analysis = DocumentAnalysis(
                                input_path=tr.input_path,
                                pages=ordered_pages,
                                matches=doc_matches,
                            )
                            finished_res = FileProcessResult(input_path=str(tr.input_path), status="processing")
                            self._populate_result_counts(finished_res, finished_analysis, policy)
                            finished_res.status = (
                                "needs_review" if finished_res.review_reasons else "ready_for_review"
                            )
                            dur = round(time.perf_counter() - tr.started_at, 3)

                    with batch_lock:
                        batch_state["analysis_done"] += 1
                        if finished_res is not None:
                            batch_state["files_done"] += 1

                    _notify_doc(tr)
                    _notify_batch("detect")

                    if finished_res is not None and on_file_finished is not None and not _is_cancelled():
                        on_file_finished(tr.row_idx, finished_res, finished_analysis, dur)
                finally:
                    del logo_rgb
                    analysis_q.task_done()

        # Start independent Stage 1 (OCR) and Stage 2 (Lagging Analysis) thread pools!
        ocr_pool = ThreadPoolExecutor(max_workers=ocr_workers, thread_name_prefix="ocr-stage")
        analysis_pool = ThreadPoolExecutor(max_workers=analysis_workers, thread_name_prefix="analysis-stage")
        ocr_futs = [ocr_pool.submit(_ocr_worker_loop) for _ in range(ocr_workers)]
        analysis_futs = [analysis_pool.submit(_analysis_worker_loop) for _ in range(analysis_workers)]

        try:
            # Stage 0: Producer streams continuously through ALL files without waiting for Stage 1 or Stage 2!
            for file_pos, (row_idx, fpath) in enumerate(items):
                if _is_cancelled():
                    break
                if on_file_started is not None:
                    on_file_started(row_idx)
                t_file0 = time.perf_counter()
                try:
                    doc = open_as_pdf_document(fpath)
                except DocumentNeedsReviewError as exc:
                    res = FileProcessResult(
                        input_path=str(fpath),
                        status="needs_review",
                        review_reasons=[summarize_exception(exc)],
                    )
                    with batch_lock:
                        batch_state["files_done"] += 1
                    if on_file_finished is not None:
                        on_file_finished(row_idx, res, None, round(time.perf_counter() - t_file0, 3))
                    _notify_batch("detect")
                    continue
                except Exception as exc:
                    res = FileProcessResult(
                        input_path=str(fpath),
                        status="error",
                        error_message=summarize_exception(exc),
                    )
                    with batch_lock:
                        batch_state["files_done"] += 1
                    if on_file_finished is not None:
                        on_file_finished(row_idx, res, None, round(time.perf_counter() - t_file0, 3))
                    _notify_batch("detect")
                    continue

                try:
                    with PYMUPDF_LOCK:
                        total_pages = doc.page_count
                    tr = _DocTracker(
                        row_idx=row_idx,
                        input_path=fpath,
                        fname=fpath.name,
                        total_pages=total_pages,
                        started_at=t_file0,
                        pages=[None] * total_pages,
                    )
                    with batch_lock:
                        batch_state["pages_known"] += total_pages
                    _notify_doc(tr)

                    is_last_file = file_pos == total_files - 1
                    for page_idx in range(total_pages):
                        if _is_cancelled():
                            break
                        width_pts, height_pts = 595.0, 842.0
                        try:
                            digital_page: Optional[PageContent] = None
                            rgb_arr: Optional[np.ndarray] = None
                            digital_logo_rgb: Optional[np.ndarray] = None
                            with PYMUPDF_LOCK:
                                page = doc[page_idx]
                                rect = page.rect
                                width_pts, height_pts = float(rect.width), float(rect.height)
                                digital_words = page.get_text("words", sort=True)
                                joined_preview = "".join(w[4] for w in digital_words)
                                has_garbled = joined_preview.count("\ufffd") > max(3, len(joined_preview) * 0.05)
                                if len(joined_preview.strip()) >= 15 and not has_garbled:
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
                                    if want_logos:
                                        digital_logo_rgb = _render_page_rgb_safe(page, dpi=MATCH_DPI)
                                else:
                                    rgb_arr = _render_page_rgb_safe(page, dpi=policy.ocr_dpi)

                            if digital_page is not None:
                                with tr.lock:
                                    tr.ocr_done += 1
                                with batch_lock:
                                    batch_state["ocr_done"] += 1
                                _notify_doc(tr)
                                _notify_batch("ocr")
                                analysis_q.put((tr, digital_page, digital_logo_rgb))
                            else:
                                assert rgb_arr is not None
                                is_tail = is_last_file and (page_idx >= total_pages - 1) and (total_pages >= 2 or total_files >= 2)
                                ocr_q.put((tr, page_idx, width_pts, height_pts, rgb_arr, is_tail))
                        except Exception as exc:
                            err_page = PageContent(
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
                            )
                            with tr.lock:
                                tr.ocr_done += 1
                            with batch_lock:
                                batch_state["ocr_done"] += 1
                            _notify_doc(tr)
                            analysis_q.put((tr, err_page, None))
                finally:
                    with PYMUPDF_LOCK:
                        doc.close()
        finally:
            # Drain Stage 1 (OCR) cleanly first, then signal Stage 2 (Analysis) to drain & finish!
            for _ in range(ocr_workers):
                ocr_q.put(None)
            for fut in ocr_futs:
                fut.result()
            ocr_pool.shutdown(wait=True)

            for _ in range(analysis_workers):
                analysis_q.put(None)
            for fut in analysis_futs:
                fut.result()
            analysis_pool.shutdown(wait=True)

    def reanalyze_cached_analysis(
        self,
        analysis: DocumentAnalysis,
        policy: PolicyConfig,
        on_progress: Optional[Callable[[str, int, int], None]] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> DocumentAnalysis:
        """Re-run PII + global/session rules + logo templates + RL on cached OCR pages WITHOUT re-running OCR!

        Preserves all user-drawn manual boxes so editing rules inside a session is instant.
        """
        self.configure_from_policy(policy)
        manual_boxes = [m for m in analysis.matches if m.manual]
        fresh_matches: list[DetectionMatch] = []
        n_pages = max(1, len(analysis.pages))
        for idx, page in enumerate(analysis.pages, start=1):
            if cancel_check is not None and cancel_check():
                break
            if on_progress is not None:
                on_progress("detect", idx, n_pages)
            if page.error_message:
                continue
            try:
                fresh_matches.extend(self._detect_page_matches(page, policy=policy))
            except Exception as exc:
                page.error_message = summarize_exception(exc)

        active_logos = [t for t in policy.logo_templates if t.enabled and t.image_b64]
        healthy_pages = [p for p in analysis.pages if not p.error_message]
        if (active_logos or policy.auto_detect_repeating_letterheads) and healthy_pages and analysis.input_path.exists() and not (cancel_check is not None and cancel_check()):
            doc = open_as_pdf_document(analysis.input_path)
            try:
                def _logo_cb(done_p: int, tot_p: int, stage: str) -> None:
                    if on_progress is not None:
                        on_progress(stage, done_p, tot_p)

                try:
                    fresh_matches.extend(
                        self.logo_matcher.find_matches_in_doc(
                            doc,
                            healthy_pages,
                            active_logos,
                            on_page_progress=_logo_cb,
                            cancel_check=cancel_check,
                            auto_detect_repeating_letterheads=policy.auto_detect_repeating_letterheads,
                        )
                    )
                except Exception:
                    pass
            finally:
                with PYMUPDF_LOCK:
                    doc.close()

        fresh_matches = apply_document_coreference(
            analysis.pages,
            fresh_matches,
            policy=policy,
            suppress_check=self.feedback_learner.is_suppressed,
        )
        fresh_matches.extend(manual_boxes)
        fresh_matches.sort(key=lambda m: (m.page_index, m.start_char))
        analysis.matches = fresh_matches
        return analysis

    def apply_logo_templates_to_analysis(
        self,
        analysis: DocumentAnalysis,
        templates: list[LogoTemplate],
        open_doc=None,
    ) -> int:
        """Match one or more LogoTemplates across all pages of an existing DocumentAnalysis without re-OCR."""
        active = [t for t in templates if t.enabled and t.image_b64]
        if not active:
            return 0
        owns_doc = open_doc is None
        doc = open_doc if open_doc is not None else open_as_pdf_document(analysis.input_path)
        try:
            hits = self.logo_matcher.find_matches_in_doc(doc, analysis.pages, active)
        finally:
            if owns_doc:
                doc.close()

        added = 0
        for cand in hits:
            if not cand.bboxes:
                continue
            cb = cand.bboxes[0]
            already_covered = False
            for ex in analysis.matches:
                if ex.page_index != cand.page_index or not ex.approved:
                    continue
                for eb in ex.bboxes:
                    ix0, iy0 = max(cb.x0, eb.x0), max(cb.y0, eb.y0)
                    ix1, iy1 = min(cb.x1, eb.x1), min(cb.y1, eb.y1)
                    if ix1 > ix0 and iy1 > iy0:
                        inter = (ix1 - ix0) * (iy1 - iy0)
                        c_area = max(1.0, (cb.x1 - cb.x0) * (cb.y1 - cb.y0))
                        if inter / c_area >= 0.45:
                            already_covered = True
                            break
                if already_covered:
                    break
            if not already_covered:
                analysis.matches.append(cand)
                added += 1

        if added:
            analysis.matches.sort(key=lambda m: (m.page_index, m.start_char))
        return added

    def rotate_and_reanalyze_pages(
        self,
        analysis: DocumentAnalysis,
        page_indices: list[int],
        delta_deg: int,
        policy: PolicyConfig,
        on_progress: Optional[Callable[[int, int, int, str], None]] = None,
    ) -> int:
        """Rotate one or more pages clockwise, re-extract/re-OCR in parallel, and re-detect PII.

        Calls on_progress(completed_steps, total_steps, page_index, stage) where stage is
        "ocr" | "detect" | "done". Returns total new matches detected on rotated pages.
        """
        self.configure_from_policy(policy)
        valid_indices = sorted({i for i in page_indices if 0 <= i < len(analysis.pages)})
        if not valid_indices:
            return 0

        total_steps = len(valid_indices) * 2
        completed = 0
        rotated_set = set(valid_indices)
        updated_pages: dict[int, PageContent] = {}
        fresh_matches: list[DetectionMatch] = []

        doc = open_as_pdf_document(analysis.input_path)
        try:
            workers = max(1, int(self.ocr_engine.max_workers))
            if len(valid_indices) == 1 or workers == 1:
                for p_idx in valid_indices:
                    old_page = analysis.pages[p_idx]
                    new_rot = (int(getattr(old_page, "rotation", 0)) + int(delta_deg)) % 360
                    if on_progress is not None:
                        on_progress(completed, total_steps, p_idx, "ocr")
                    updated_page = extract_single_page(
                        doc,
                        page_idx=p_idx,
                        ocr_engine=self.ocr_engine,
                        ocr_dpi=policy.ocr_dpi,
                        force_ocr=old_page.is_scanned,
                        extra_rotation=new_rot,
                    )
                    updated_pages[p_idx] = updated_page
                    completed += 1

                    if on_progress is not None:
                        on_progress(completed, total_steps, p_idx, "detect")
                    fresh_matches.extend(self._detect_page_matches(updated_page, policy=policy))
                    if policy.logo_templates:
                        fresh_matches.extend(
                            self.logo_matcher.find_matches_on_page(doc, updated_page, policy.logo_templates)
                        )
                    completed += 1
                    if on_progress is not None:
                        on_progress(completed, total_steps, p_idx, "done")
            else:
                from app.core.sentence_splitter import split_sentences

                # Pass 1: Extract digital pages directly & rasterize scanned pages in chunks on doc handle,
                # then OCR scanned pages in parallel across the hybrid GPU+CPU pool!
                pending_ocr: list[tuple[int, int, float, float, np.ndarray]] = []
                chunk_size = max(4, workers * 3)

                def _ocr_rotated(task: tuple[int, int, float, float, np.ndarray]) -> PageContent:
                    p_idx, new_rot, w_pts, h_pts, rgb_arr = task
                    text, words, mean_conf = self.ocr_engine.recognize_image(
                        rgb_arr,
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
                        rotation=new_rot,
                        words=words,
                        sentences=sentences,
                    )

                def _flush_rotated_ocr() -> None:
                    nonlocal completed
                    if not pending_ocr:
                        return
                    chunk = list(pending_ocr)
                    pending_ocr.clear()
                    with ThreadPoolExecutor(max_workers=min(workers, len(chunk))) as pool:
                        futs = {pool.submit(_ocr_rotated, t): t[0] for t in chunk}
                        for fut in as_completed(futs):
                            upage = fut.result()
                            updated_pages[upage.page_index] = upage
                            completed += 1
                            if on_progress is not None:
                                on_progress(completed, total_steps, upage.page_index, "ocr")

                for p_idx in valid_indices:
                    old_page = analysis.pages[p_idx]
                    new_rot = (int(getattr(old_page, "rotation", 0)) + int(delta_deg)) % 360
                    if not old_page.is_scanned:
                        updated_pages[p_idx] = extract_single_page(
                            doc,
                            page_idx=p_idx,
                            ocr_engine=self.ocr_engine,
                            ocr_dpi=policy.ocr_dpi,
                            force_ocr=False,
                            extra_rotation=new_rot,
                        )
                        completed += 1
                        if on_progress is not None:
                            on_progress(completed, total_steps, p_idx, "ocr")
                    else:
                        with PYMUPDF_LOCK:
                            pdf_page = doc[p_idx]
                            orig_rot = int(pdf_page.rotation)
                            if new_rot:
                                pdf_page.set_rotation((orig_rot + new_rot) % 360)
                            try:
                                rect = pdf_page.rect
                                w_pts, h_pts = float(rect.width), float(rect.height)
                                pix = pdf_page.get_pixmap(dpi=policy.ocr_dpi, alpha=False)
                                rgb_arr = (
                                    np.frombuffer(pix.samples, dtype=np.uint8)
                                    .reshape(pix.height, pix.width, 3)
                                    .copy()
                                )
                            finally:
                                if new_rot:
                                    pdf_page.set_rotation(orig_rot)
                        pending_ocr.append((p_idx, new_rot, w_pts, h_pts, rgb_arr))
                        if len(pending_ocr) >= chunk_size:
                            _flush_rotated_ocr()

                _flush_rotated_ocr()

                # Pass 2: Re-detect PII + logos on all updated pages
                for p_idx in valid_indices:
                    upage = updated_pages[p_idx]
                    if on_progress is not None:
                        on_progress(completed, total_steps, p_idx, "detect")
                    fresh_matches.extend(self._detect_page_matches(upage, policy=policy))
                    completed += 1
                    if on_progress is not None:
                        on_progress(completed, total_steps, p_idx, "done")

                if policy.logo_templates:
                    fresh_matches.extend(
                        self.logo_matcher.find_matches_in_doc(
                            doc,
                            [updated_pages[i] for i in valid_indices],
                            policy.logo_templates,
                        )
                    )
        finally:
            with PYMUPDF_LOCK:
                doc.close()

        for p_idx, upage in updated_pages.items():
            analysis.pages[p_idx] = upage

        kept_other_pages = [m for m in analysis.matches if m.page_index not in rotated_set]
        kept_other_pages.extend(fresh_matches)
        kept_other_pages.sort(key=lambda m: (m.page_index, m.start_char))
        analysis.matches = kept_other_pages
        return len(fresh_matches)

    def rotate_and_reanalyze_page(
        self,
        analysis: DocumentAnalysis,
        page_index: int,
        delta_deg: int,
        policy: PolicyConfig,
    ) -> tuple[PageContent, int]:
        """Rotate a single page by delta_deg clockwise, re-extract/re-OCR it, and re-detect PII."""
        if page_index < 0 or page_index >= len(analysis.pages):
            raise IndexError(f"Page index out of range: {page_index}")
        cnt = self.rotate_and_reanalyze_pages(
            analysis=analysis,
            page_indices=[page_index],
            delta_deg=delta_deg,
            policy=policy,
        )
        return analysis.pages[page_index], cnt

    def retry_failed_pages(
        self,
        analysis: DocumentAnalysis,
        policy: PolicyConfig,
        page_indices: Optional[list[int]] = None,
        use_safe_cpu_mode: bool = True,
        on_progress: Optional[Callable[[int, int, int, str], None]] = None,
    ) -> tuple[int, int]:
        """Retry OCR & detection ONLY on failed (or explicitly requested) pages without touching healthy pages.

        Returns (recovered_count, still_failed_count).
        """
        self.configure_from_policy(policy)
        if page_indices is None:
            targets = [p.page_index for p in analysis.pages if p.error_message]
        else:
            targets = sorted({i for i in page_indices if 0 <= i < len(analysis.pages)})
        if not targets:
            return 0, 0

        total_steps = len(targets) * 2
        completed = 0
        target_set = set(targets)
        recovered = 0
        still_failed = 0
        fresh_matches: list[DetectionMatch] = []
        retry_dpi = min(int(policy.ocr_dpi), 150) if use_safe_cpu_mode else int(policy.ocr_dpi)

        doc = open_as_pdf_document(analysis.input_path)
        try:
            for p_idx in targets:
                old_page = analysis.pages[p_idx]
                rot = int(getattr(old_page, "rotation", 0)) % 360
                if on_progress is not None:
                    on_progress(completed, total_steps, p_idx, "ocr")
                updated = extract_single_page(
                    doc,
                    page_idx=p_idx,
                    ocr_engine=self.ocr_engine,
                    ocr_dpi=retry_dpi,
                    force_ocr=False,
                    extra_rotation=rot,
                    force_cpu=use_safe_cpu_mode,
                    isolate_errors=True,
                )
                analysis.pages[p_idx] = updated
                completed += 1

                if on_progress is not None:
                    on_progress(completed, total_steps, p_idx, "detect")
                if updated.error_message:
                    still_failed += 1
                else:
                    try:
                        fresh_matches.extend(self._detect_page_matches(updated, policy=policy))
                        if policy.logo_templates:
                            try:
                                fresh_matches.extend(
                                    self.logo_matcher.find_matches_on_page(doc, updated, policy.logo_templates)
                                )
                            except Exception:
                                pass
                        recovered += 1
                    except Exception as exc:
                        updated.error_message = summarize_exception(exc)
                        still_failed += 1
                completed += 1
                if on_progress is not None:
                    on_progress(completed, total_steps, p_idx, "done")
        finally:
            with PYMUPDF_LOCK:
                doc.close()

        # Preserve manual user boxes on retried pages + all matches on untouched pages
        kept = [m for m in analysis.matches if (m.page_index not in target_set) or m.manual]
        kept.extend(fresh_matches)
        kept.sort(key=lambda m: (m.page_index, m.start_char))
        analysis.matches = kept
        return recovered, still_failed

    def analyze_for_review(
        self,
        input_path: Path,
        policy: PolicyConfig,
        on_progress: Optional[Callable[[str, int, int], None]] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> tuple[FileProcessResult, Optional[DocumentAnalysis]]:
        """Run OCR + detection only and return a 'ready_for_review' result without writing output yet."""
        result = FileProcessResult(input_path=str(input_path), status="processing")
        try:
            analysis = self.analyze_document(
                input_path,
                policy=policy,
                on_progress=on_progress,
                cancel_check=cancel_check,
            )
        except DocumentNeedsReviewError as exc:
            result.status = "needs_review"
            result.review_reasons.append(summarize_exception(exc))
            return result, None
        except Exception as exc:
            result.status = "error"
            result.error_message = summarize_exception(exc)
            return result, None

        self._populate_result_counts(result, analysis, policy)
        result.status = "needs_review" if result.review_reasons else "ready_for_review"
        return result, analysis

    def apply_feedback_to_analysis(self, analysis: DocumentAnalysis) -> tuple[int, int]:
        """Propagate latest local RL feedback across ALL pages of an already-analyzed document.

        Returns (newly_suppressed_count, newly_added_count).
        """
        suppressed_count = 0
        added_count = 0

        # 1. Auto-disapprove any machine match that matches newly learned negative feedback.
        for m in analysis.matches:
            if m.manual:
                continue
            if m.approved and m.matched_text and self.feedback_learner.is_suppressed(m.matched_text):
                m.approved = False
                suppressed_count += 1

        # 2. Discover new positively learned terms & semantic matches across every page.
        for page in analysis.pages:
            learned_hits = self.feedback_learner.find_learned_matches_on_page(page)
            page_existing = [m for m in analysis.matches if m.page_index == page.page_index]

            for cand in learned_hits:
                already_covered = False
                for ex in page_existing:
                    if ex.end_char > ex.start_char and cand.end_char > cand.start_char:
                        same_span = (
                            abs(cand.start_char - ex.start_char) <= 2
                            and abs(cand.end_char - ex.end_char) <= 2
                        )
                        if same_span:
                            if not ex.approved and not self.feedback_learner.is_suppressed(cand.matched_text):
                                ex.approved = True
                                added_count += 1
                            already_covered = True
                            break
                        # Only consider covered if an ALREADY-APPROVED match encloses this span.
                        if ex.approved and ex.start_char <= cand.start_char and cand.end_char <= ex.end_char:
                            already_covered = True
                            break
                if not already_covered:
                    analysis.matches.append(cand)
                    page_existing.append(cand)
                    added_count += 1

        analysis.matches.sort(key=lambda m: (m.page_index, m.start_char))
        return suppressed_count, added_count

    def export_reviewed_document(
        self,
        analysis: DocumentAnalysis,
        output_dir: Path,
        policy: PolicyConfig,
        relative_subdir: Optional[Path] = None,
    ) -> FileProcessResult:
        """Burn the user's approved redactions into _redacted.pdf (+ optional _anonymized.md)."""
        result = FileProcessResult(input_path=str(analysis.input_path), status="processing")
        try:
            doc = open_as_pdf_document(analysis.input_path)
        except DocumentNeedsReviewError as exc:
            result.status = "needs_review"
            result.review_reasons.append(str(exc))
            return result
        except Exception as exc:
            result.status = "error"
            result.error_message = str(exc)
            return result

        try:
            target_dir = output_dir / relative_subdir if relative_subdir else output_dir
            target_dir.mkdir(parents=True, exist_ok=True)
            stem = analysis.input_path.stem
            out_pdf = target_dir / f"{stem}_redacted.pdf"
            if out_pdf.resolve() == analysis.input_path.resolve():
                out_pdf = target_dir / f"{stem}_redacted_copy.pdf"

            redact_document_to_pdf(
                src_doc=doc,
                pages=analysis.pages,
                matches=analysis.matches,
                output_pdf_path=out_pdf,
                ocr_dpi=policy.ocr_dpi,
            )
            result.output_pdf_path = str(out_pdf)

            if policy.export_markdown:
                out_md = target_dir / f"{stem}_anonymized.md"
                export_anonymized_markdown(
                    source_name=analysis.input_path.name,
                    pages=analysis.pages,
                    matches=analysis.matches,
                    output_md_path=out_md,
                )
                result.output_md_path = str(out_md)

            self._populate_result_counts(result, analysis, policy)
            result.status = "needs_review" if result.review_reasons else "redacted"
            return result
        except Exception as exc:
            result.status = "error"
            result.error_message = summarize_exception(exc)
            return result
        finally:
            with PYMUPDF_LOCK:
                doc.close()

    def process_file(
        self,
        input_path: Path,
        output_dir: Path,
        policy: PolicyConfig,
        relative_subdir: Optional[Path] = None,
    ) -> tuple[FileProcessResult, Optional[DocumentAnalysis]]:
        """One-shot analyze + export (used by automated bulk mode and tests)."""
        res, analysis = self.analyze_for_review(input_path, policy=policy)
        if analysis is None:
            return res, None
        exported = self.export_reviewed_document(
            analysis=analysis,
            output_dir=output_dir,
            policy=policy,
            relative_subdir=relative_subdir,
        )
        return exported, analysis

    def process_batch(
        self,
        input_files: list[Path],
        output_dir: Path,
        policy: PolicyConfig,
        on_progress: Optional[Callable[[int, int, FileProcessResult], None]] = None,
    ) -> list[FileProcessResult]:
        """Process a batch of files sequentially (RAM-safe on regular laptops) and write audit reports."""
        output_dir.mkdir(parents=True, exist_ok=True)
        results: list[FileProcessResult] = []
        total = len(input_files)

        for idx, fpath in enumerate(input_files, start=1):
            res, _ = self.process_file(fpath, output_dir=output_dir, policy=policy)
            results.append(res)
            if on_progress is not None:
                on_progress(idx, total, res)

        write_audit_reports(results, output_dir=output_dir)
        return results

    @staticmethod
    def _populate_result_counts(
        result: FileProcessResult,
        analysis: DocumentAnalysis,
        policy: PolicyConfig,
    ) -> None:
        pages = analysis.pages
        result.page_count = len(pages)
        result.scanned_pages = sum(1 for p in pages if p.is_scanned)
        scanned_confs = [p.ocr_confidence for p in pages if p.is_scanned and p.words]
        result.min_ocr_confidence = round(min(scanned_confs), 3) if scanned_confs else 1.0

        counts: dict[str, int] = {}
        result.redacted_spans_count = 0
        result.dropped_sentences_count = 0
        result.flagged_count = 0

        for m in analysis.matches:
            if not m.approved:
                if m.action == ActionType.FLAG_ONLY:
                    result.flagged_count += 1
                continue
            if m.action == ActionType.REDACT_SPAN:
                result.redacted_spans_count += 1
            elif m.action == ActionType.DROP_SENTENCE:
                result.dropped_sentences_count += 1
            counts[m.entity_type] = counts.get(m.entity_type, 0) + 1
        result.counts_by_type = counts

        result.review_reasons = []
        failed_pages = [p for p in pages if p.error_message]
        if failed_pages:
            nums = ", ".join(str(p.page_index + 1) for p in failed_pages[:6])
            suffix = "…" if len(failed_pages) > 6 else ""
            first_err = failed_pages[0].error_message or ""
            result.review_reasons.append(
                f"{len(failed_pages)} page(s) failed (p. {nums}{suffix}): {first_err}"
            )
        if result.min_ocr_confidence < policy.ocr_low_confidence_threshold:
            result.review_reasons.append(
                f"Low OCR confidence ({result.min_ocr_confidence:.0%} < {policy.ocr_low_confidence_threshold:.0%})"
            )
        if result.flagged_count > 0:
            result.review_reasons.append(f"{result.flagged_count} flagged sentence(s) awaiting approval")
        if all(not p.text.strip() for p in pages) and not failed_pages:
            result.review_reasons.append("No text detected on any page (blank or unreadable scan)")


def write_audit_reports(results: list[FileProcessResult], output_dir: Path) -> tuple[Path, Path]:
    """Write zero-PII audit summaries in both JSON and CSV formats."""
    output_dir.mkdir(parents=True, exist_ok=True)

    json_path = output_dir / "redaction_report.json"
    json_payload = [r.model_dump() for r in results]
    json_path.write_text(json.dumps(json_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    csv_path = output_dir / "redaction_report.csv"
    fieldnames = [
        "input_path",
        "output_pdf_path",
        "output_md_path",
        "status",
        "page_count",
        "scanned_pages",
        "min_ocr_confidence",
        "redacted_spans_count",
        "dropped_sentences_count",
        "flagged_count",
        "counts_by_type",
        "review_reasons",
        "error_message",
    ]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            writer.writerow(
                {
                    "input_path": r.input_path,
                    "output_pdf_path": r.output_pdf_path or "",
                    "output_md_path": r.output_md_path or "",
                    "status": r.status,
                    "page_count": r.page_count,
                    "scanned_pages": r.scanned_pages,
                    "min_ocr_confidence": r.min_ocr_confidence,
                    "redacted_spans_count": r.redacted_spans_count,
                    "dropped_sentences_count": r.dropped_sentences_count,
                    "flagged_count": r.flagged_count,
                    "counts_by_type": json.dumps(r.counts_by_type, ensure_ascii=False),
                    "review_reasons": "; ".join(r.review_reasons),
                    "error_message": r.error_message or "",
                }
            )

    return json_path, csv_path
