"""Automated tests for parallelized OCR, per-page progress callbacks, and multi-session scan queueing."""

from __future__ import annotations

import os
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pymupdf as fitz
from PIL import Image, ImageDraw, ImageFont
from PySide6.QtWidgets import QApplication

from app.core.models import PolicyConfig
from app.core.pipeline import AnonymizerPipeline
from app.core.session_store import SessionDocument, SessionStore
from app.core.models import FileProcessResult
from app.ui.main_window import MainWindow


def _make_multipage_scanned_pdf(path: Path, page_count: int = 4) -> Path:
    """Create a multi-page image-only (scanned) PDF containing clear PII on each page."""
    doc = fitz.open()
    for i in range(page_count):
        img = Image.new("RGB", (900, 420), (255, 255, 255))
        draw = ImageDraw.Draw(img)
        font = ImageFont.load_default()
        draw.text((40, 60), f"PAGE {i + 1} CONFIDENTIAL CONTRACT", fill=(0, 0, 0), font=font)
        draw.text((40, 120), f"Client: Jan Kowalski", fill=(0, 0, 0), font=font)
        draw.text((40, 180), f"Email: jan.kowalski{i}@demo-example.pl", fill=(0, 0, 0), font=font)
        draw.text((40, 240), f"Phone: +48 601 234 56{i}", fill=(0, 0, 0), font=font)

        import io

        buf = io.BytesIO()
        img.save(buf, format="PNG")
        page = doc.new_page(width=595, height=280)
        page.insert_image(fitz.Rect(0, 0, 595, 280), stream=buf.getvalue())
    doc.save(str(path))
    doc.close()
    return path


def _make_digital_pdf(path: Path, text: str) -> Path:
    doc = fitz.open()
    p = doc.new_page()
    p.insert_text((50, 72), text, fontsize=12)
    doc.save(str(path))
    doc.close()
    return path


def test_parallel_multipage_ocr_and_granular_progress_callbacks(tmp_path) -> None:
    """Multi-page scanned PDF runs parallel OCR across pool workers and emits per-page progress."""
    pdf_path = _make_multipage_scanned_pdf(tmp_path / "scanned_4p.pdf", page_count=4)
    pipeline = AnonymizerPipeline(feedback_store_path=tmp_path / "rl.json")
    policy = PolicyConfig()

    events: list[tuple[str, int, int]] = []
    analysis = pipeline.analyze_document(
        pdf_path,
        policy=policy,
        on_progress=lambda stage, cur, tot: events.append((stage, cur, tot)),
    )

    assert len(analysis.pages) == 4
    assert [p.page_index for p in analysis.pages] == [0, 1, 2, 3]
    assert all(p.is_scanned for p in analysis.pages)
    # Per-page OCR and per-page detect progress events must be emitted for every page (1..4)
    ocr_events = [e for e in events if e[0] == "ocr"]
    detect_events = [e for e in events if e[0] == "detect"]
    assert len(ocr_events) == 4
    assert {e[1] for e in ocr_events} == {1, 2, 3, 4}
    assert len(detect_events) == 4
    assert [e[1] for e in detect_events] == [1, 2, 3, 4]


def test_multi_session_queue_processes_sequentially_in_background(tmp_path, monkeypatch) -> None:
    """Queuing Session B while Session A is scanning processes both automatically without blocking UI."""
    monkeypatch.setenv("AUTO_ANONYMIZER_DATA_DIR", str(tmp_path / "user_data"))
    from app.core.i18n import set_language

    set_language("en")
    app = QApplication.instance() or QApplication([])

    pdf_a1 = _make_digital_pdf(tmp_path / "a1.pdf", "Client: Anna Nowak, email anna.nowak@demo.pl")
    pdf_a2 = _make_digital_pdf(tmp_path / "a2.pdf", "Client: Piotr Zielinski, phone +48 600 111 222")
    pdf_b1 = _make_digital_pdf(tmp_path / "b1.pdf", "Contractor: Acme Systems Ltd., contact john.smith@acme.example")

    store = SessionStore(sessions_dir=tmp_path / "sessions")
    sess_a = store.create_session(name="Batch Alpha")
    sess_a.documents = [
        SessionDocument(input_path=str(pdf_a1), result=FileProcessResult(input_path=str(pdf_a1), status="queued")),
        SessionDocument(input_path=str(pdf_a2), result=FileProcessResult(input_path=str(pdf_a2), status="queued")),
    ]
    store.save_session(sess_a)

    sess_b = store.create_session(name="Batch Beta")
    sess_b.documents = [
        SessionDocument(input_path=str(pdf_b1), result=FileProcessResult(input_path=str(pdf_b1), status="queued")),
    ]
    store.save_session(sess_b)

    pipeline = AnonymizerPipeline(feedback_store_path=tmp_path / "rl.json")
    win = MainWindow(session_store=store, pipeline=pipeline)
    try:
        # Start Session A (open_review_after=False so headless test doesn't block in modal exec)
        win._open_session_by_id(sess_a.id)
        win._enqueue_or_start_job(sess_a, reanalyze_cached_only=False, open_review_after=False)
        assert win._running_job is not None
        assert win._running_job.session_id == sess_a.id
        assert win._heartbeat_timer.isActive()

        # Switch to Session B immediately while A is scanning and queue B!
        win._open_session_by_id(sess_b.id)
        assert win._active_session is not None and win._active_session.id == sess_b.id
        win._enqueue_or_start_job(sess_b, reanalyze_cached_only=False, open_review_after=False)

        # Wait for both Session A and queued Session B to complete
        deadline = time.perf_counter() + 45.0
        while (win._any_scan_running() or win._scan_queue) and time.perf_counter() < deadline:
            app.processEvents()
            time.sleep(0.05)

        assert not win._any_scan_running()
        assert not win._scan_queue
        assert not win._heartbeat_timer.isActive()

        # Verify both sessions were persisted with full pages & PII detections!
        reloaded_a = store.load_session(sess_a.id)
        reloaded_b = store.load_session(sess_b.id)
        assert reloaded_a is not None and all(d.pages for d in reloaded_a.documents)
        assert reloaded_b is not None and all(d.pages for d in reloaded_b.documents)
        assert any(d.matches for d in reloaded_a.documents)
        assert any(d.matches for d in reloaded_b.documents)
    finally:
        win.close()
        app.processEvents()


def test_worker_configuration_gpu_toggle_and_parallel_rotate_all(tmp_path) -> None:
    """Policy worker count / GPU toggle configures engines live and Rotate All runs in parallel."""
    pdf_path = _make_multipage_scanned_pdf(tmp_path / "rotate_3p.pdf", page_count=3)
    pipeline = AnonymizerPipeline(feedback_store_path=tmp_path / "rl.json")

    # CPU-only 2-worker override
    pol_cpu = PolicyConfig(processing_workers=2, use_gpu_acceleration=False, ocr_dpi=150)
    pipeline.configure_from_policy(pol_cpu)
    assert pipeline.ocr_engine.max_workers == 2
    assert not pipeline.ocr_engine.use_gpu

    analysis = pipeline.analyze_document(pdf_path, policy=pol_cpu)
    assert len(analysis.pages) == 3

    # Re-enable GPU + parallel Rotate All across all 3 scanned pages
    pol_gpu = PolicyConfig(processing_workers=3, use_gpu_acceleration=True, ocr_dpi=150)
    rot_events: list[tuple[int, int, int, str]] = []
    pipeline.rotate_and_reanalyze_pages(
        analysis=analysis,
        page_indices=[0, 1, 2],
        delta_deg=90,
        policy=pol_gpu,
        on_progress=lambda done, tot, p_idx, st: rot_events.append((done, tot, p_idx, st)),
    )
    assert pipeline.ocr_engine.max_workers == 3
    assert all(p.rotation == 90 for p in analysis.pages)
    assert len(rot_events) >= 6


def test_per_page_error_isolation_and_safe_retry_recovery(tmp_path, monkeypatch) -> None:
    """A single failing OCR page must NOT kill the whole document and can be cleanly retried later."""
    pdf_path = _make_multipage_scanned_pdf(tmp_path / "partial_fail_3p.pdf", page_count=3)
    pipeline = AnonymizerPipeline(feedback_store_path=tmp_path / "rl.json")
    policy = PolicyConfig(processing_workers=1, use_gpu_acceleration=False, ocr_dpi=150)

    real_recognize = pipeline.ocr_engine.recognize_image
    call_counter = {"n": 0}

    # Inject a persistent error ONLY for the second page (including its auto-fallback attempt)
    def flaky_recognize(image, page_width_pts, page_height_pts, force_cpu=False):
        call_counter["n"] += 1
        # Page 0 = call 1; Page 1 = call 2 (primary) & call 3 (auto-fallback); Page 2 = call 4
        if call_counter["n"] in (2, 3):
            raise RuntimeError("Simulated corrupt stream on page 2")
        return real_recognize(image, page_width_pts, page_height_pts, force_cpu=force_cpu)

    monkeypatch.setattr(pipeline.ocr_engine, "recognize_image", flaky_recognize)
    res, analysis = pipeline.analyze_for_review(pdf_path, policy=policy)

    # Document survived! Status is needs_review (NOT error), pages 0 & 2 succeeded, page 1 isolated.
    assert analysis is not None
    assert res.status == "needs_review"
    assert len(analysis.pages) == 3
    assert analysis.pages[0].error_message is None
    assert analysis.pages[1].error_message is not None
    assert "Simulated corrupt stream on page 2" in analysis.pages[1].error_message
    assert analysis.pages[2].error_message is None
    assert any("p. 2" in r for r in res.review_reasons)
    # Healthy pages 0 & 2 still detected PII!
    assert any(m.page_index == 0 for m in analysis.matches)
    assert any(m.page_index == 2 for m in analysis.matches)

    # Now restore healthy OCR and retry ONLY the failed page!
    monkeypatch.setattr(pipeline.ocr_engine, "recognize_image", real_recognize)
    recovered, still_failed = pipeline.retry_failed_pages(analysis, policy=policy, use_safe_cpu_mode=True)
    assert recovered == 1
    assert still_failed == 0
    assert analysis.pages[1].error_message is None
    assert any(m.page_index == 1 for m in analysis.matches)


def test_long_filename_does_not_resize_window_and_crash_logger_writes_report(tmp_path, monkeypatch) -> None:
    """Super-long filenames must elide cleanly without widening MainWindow; crash logger writes hidden reports."""
    monkeypatch.setenv("AUTO_ANONYMIZER_DATA_DIR", str(tmp_path / "user_data"))
    from app.core.crash_reporter import get_crashes_dir, record_breadcrumb, write_crash_report
    from app.core.i18n import set_language
    from app.ui.main_window import QueuedScanJob

    set_language("en")
    app = QApplication.instance() or QApplication([])
    store = SessionStore(sessions_dir=tmp_path / "sessions")
    sess = store.create_session(name="A" * 160)
    win = MainWindow(session_store=store)
    try:
        win.resize(1240, 780)
        win.show()
        app.processEvents()
        initial_w = win.width()

        win._open_session_by_id(sess.id)
        win._running_job = QueuedScanJob(session_id=sess.id, session_name=sess.name)
        long_fname = "2026_12_20_" + ("Super_Long_Confidential_Document_Name_" * 5) + ".pdf"
        win._scan_live_detail = win._friendly_banner_stage("ocr", 3, 10, long_fname)
        win._scan_started_at = time.perf_counter()
        win._scan_permille = 450
        win._sync_live_progress_widgets()
        app.processEvents()

        # Window must NOT have widened beyond its initial width!
        assert win.width() <= initial_w + 2
        assert win._bg_progress.objectName() == "compactProgress"
        assert win._progress.objectName() == "compactProgress"
    finally:
        win._running_job = None
        win.close()
        app.processEvents()

    # Verify hidden crash reporter writes structured report with breadcrumbs & zero popups
    record_breadcrumb("test_stage", page=2, mode="cpu")
    try:
        raise ValueError("Synthetic test crash for diagnostics")
    except ValueError as exc:
        report = write_crash_report("unit_test", type(exc), exc, exc.__traceback__)
    assert report is not None and report.exists()
    assert report.parent == get_crashes_dir()
    content = report.read_text(encoding="utf-8")
    assert "Synthetic test crash for diagnostics" in content
    assert "test_stage" in content
    assert "DOC ANONYMIZER CRASH REPORT" in content


def test_gpu_crash_sentinel_auto_disables_gpu_on_next_launch(tmp_path, monkeypatch) -> None:
    """If a previous run died natively inside DirectML GPU OCR, next launch must auto-switch to CPU."""
    monkeypatch.setenv("AUTO_ANONYMIZER_DATA_DIR", str(tmp_path / "user_data"))
    from app.core.crash_reporter import get_crashes_dir, mark_gpu_ocr_enter
    from app.core.policy_store import load_policy, save_policy

    # Persist policy with GPU enabled, then simulate a hard native crash leaving sentinel behind
    pol = PolicyConfig(use_gpu_acceleration=True)
    save_policy(pol)
    mark_gpu_ocr_enter()
    # Reset in-memory refcount to simulate fresh process start
    import app.core.crash_reporter as cr

    cr._GPU_INFLIGHT_COUNT = 0

    app = QApplication.instance() or QApplication([])
    store = SessionStore(sessions_dir=tmp_path / "sessions")
    win = MainWindow(session_store=store)
    try:
        assert not win._global_policy.use_gpu_acceleration
        assert not load_policy().use_gpu_acceleration
        assert list(get_crashes_dir().glob("crash_*.log"))
    finally:
        win.close()
        app.processEvents()


def test_concurrent_multifile_multipage_scanned_ocr_stress(tmp_path) -> None:
    """Stress-test concurrent PyMuPDF + DirectML/CPU OCR + OpenCV + NER across multiple scanned PDFs."""
    from concurrent.futures import ThreadPoolExecutor

    pdfs = [_make_multipage_scanned_pdf(tmp_path / f"stress_{i}.pdf", page_count=4) for i in range(3)]
    pipeline = AnonymizerPipeline(feedback_store_path=tmp_path / "rl.json")
    policy = PolicyConfig(processing_workers=4, use_gpu_acceleration=True, ocr_dpi=150)

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda p: pipeline.analyze_for_review(p, policy), pdfs))

    for res, analysis in results:
        assert analysis is not None
        assert res.status in ("ready_for_review", "needs_review")
        assert len(analysis.pages) == 4
        assert all(p.error_message is None for p in analysis.pages)
        assert len(analysis.matches) >= 4


def test_decoupled_batch_pipeline_preserves_partial_page_failures_and_retries(tmp_path, monkeypatch) -> None:
    """Session-wide decoupled OCR + lagging Analysis streams across multiple files while isolating 1 failing page."""
    pdf1 = _make_multipage_scanned_pdf(tmp_path / "batch_a.pdf", page_count=3)
    pdf2 = _make_multipage_scanned_pdf(tmp_path / "batch_b.pdf", page_count=2)
    pipeline = AnonymizerPipeline(feedback_store_path=tmp_path / "rl.json")
    policy = PolicyConfig(processing_workers=2, use_gpu_acceleration=False, ocr_dpi=150)

    real_recognize = pipeline.ocr_engine.recognize_image
    state = {"n": 0}
    import threading

    lock = threading.Lock()

    def flaky_once(image, page_width_pts, page_height_pts, force_cpu=False, prefer_gpu_only=False):
        with lock:
            state["n"] += 1
            cur = state["n"]
        # Fail ONLY calls 2 & 3 (one single scanned page + its auto-fallback)
        if cur in (2, 3):
            raise RuntimeError("Simulated isolated page failure in decoupled batch")
        return real_recognize(image, page_width_pts, page_height_pts, force_cpu=force_cpu)

    monkeypatch.setattr(pipeline.ocr_engine, "recognize_image", flaky_once)

    finished: dict[int, tuple] = {}
    batch_events: list[tuple] = []
    pipeline.analyze_batch_decoupled(
        items=[(0, pdf1), (1, pdf2)],
        policy=policy,
        on_batch_progress=lambda o, a, p, fd, ft, st: batch_events.append((o, a, p, fd, ft, st)),
        on_file_finished=lambda row, res, an, dur: finished.__setitem__(row, (res, an, dur)),
    )

    assert set(finished.keys()) == {0, 1}
    assert any(st == "ocr" for *_, st in batch_events)
    assert any(st == "detect" for *_, st in batch_events)

    all_pages = [p for _, an, _ in finished.values() for p in an.pages]
    failed_pages = [p for p in all_pages if p.error_message]
    healthy_pages = [p for p in all_pages if not p.error_message]
    # Exactly 1 page failed across both files, while all 4 healthy pages succeeded!
    assert len(all_pages) == 5
    assert len(failed_pages) == 1
    assert len(healthy_pages) == 4

    # Find the doc with the failed page and verify retry_failed_pages recovers ONLY that page!
    monkeypatch.setattr(pipeline.ocr_engine, "recognize_image", real_recognize)
    for row, (res, an, _dur) in finished.items():
        if any(p.error_message for p in an.pages):
            assert res.status == "needs_review"
            rec, still = pipeline.retry_failed_pages(an, policy=policy, use_safe_cpu_mode=True)
            assert rec == 1 and still == 0
            assert all(p.error_message is None for p in an.pages)





