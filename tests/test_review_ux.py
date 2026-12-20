"""Automated tests for all 8 Document Review Studio power UX features."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pymupdf as fitz
from PySide6.QtCore import QPoint, QRect, Qt
from PySide6.QtGui import QKeyEvent, QPixmap
from PySide6.QtWidgets import QApplication

from app.core.models import (
    ActionType,
    BoundingBox,
    DetectionMatch,
    FileProcessResult,
    PolicyConfig,
)
from app.core.pipeline import AnonymizerPipeline
from app.core.redactor_pdf import redact_document_to_pdf
from app.core.session_store import SessionData, SessionDocument
from app.ui.review_dialog import InteractivePageCanvas, ReviewStudioDialog


def _ensure_qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _make_multipage_pdf(path: Path, page_texts: list[str], landscape_first: bool = False) -> Path:
    doc = fitz.open()
    for idx, txt in enumerate(page_texts):
        w, h = (842, 595) if (landscape_first and idx == 0) else (595, 842)
        page = doc.new_page(width=w, height=h)
        page.insert_textbox(fitz.Rect(50, 60, w - 50, h - 60), txt, fontsize=12)
    doc.save(str(path))
    doc.close()
    return path


def test_canvas_corner_resize_move_and_pulse() -> None:
    _ensure_qapp()
    canvas = InteractivePageCanvas()
    pm = QPixmap(600, 800)
    pm.fill(Qt.GlobalColor.white)

    m = DetectionMatch(
        id="m1",
        page_index=0,
        start_char=0,
        end_char=8,
        entity_type="MANUAL_SPAN",
        source="manual",
        rule_name="Added by You",
        action=ActionType.REDACT_SPAN,
        bboxes=[BoundingBox(x0=100, y0=100, x1=200, y1=140)],
        approved=True,
        manual=True,
        matched_text="Codename",
    )
    canvas.set_page_data(pm, page_w=600.0, page_h=800.0, matches=[m], selected_id="m1")

    # Corner handle hit test at bottom-right (200, 140)
    hit = canvas._hit_test_selected_handle(QPoint(200, 140))
    assert hit is not None
    assert hit[0] == "m1" and hit[2] == "br"

    # Resize bottom-right to (260, 175)
    resized = canvas._compute_resized_rect(hit[3], "br", QPoint(260, 175))
    assert resized.width() >= 155 and resized.height() >= 70

    # Move box by (+30, +40)
    moved = canvas._compute_moved_rect(hit[3], QPoint(30, 40))
    assert moved.left() == hit[3].left() + 30
    assert moved.top() == hit[3].top() + 40

    # Center widget position + pulse highlight
    center = canvas.match_center_widget_pos("m1")
    assert center is not None and 140 <= center.x() <= 160
    canvas.pulse_match("m1")
    assert canvas._pulse_match_id == "m1"
    assert canvas._pulse_step == 8
    canvas._pulse_timer.stop()

    # In read-only mode (approved doc), corner handles are hidden / not hit-testable
    canvas.set_read_only(True)
    assert canvas._hit_test_selected_handle(QPoint(200, 140)) is None


def _wait_rotation(app: QApplication, dlg: ReviewStudioDialog) -> None:
    import time

    deadline = time.perf_counter() + 20.0
    while dlg._is_rotating() and time.perf_counter() < deadline:
        app.processEvents()
        time.sleep(0.02)
    app.processEvents()


def test_review_studio_power_ux_all_features(tmp_path: Path) -> None:
    app = _ensure_qapp()
    pdf1 = _make_multipage_pdf(
        tmp_path / "doc1.pdf",
        [
            "codename-falcon-99 agreement for John Smith.\nEmail: john.smith@example.org.\nSecret tag: codename-falcon-99.",
            "Second page references codename-falcon-99 again for billing.",
        ],
    )
    pdf2 = _make_multipage_pdf(
        tmp_path / "doc2.pdf",
        [
            "Another contract mentioning codename-falcon-99 and Anna Nowak.",
        ],
    )

    pipeline = AnonymizerPipeline(feedback_store_path=tmp_path / "fb.json")
    policy = PolicyConfig(semantic_enabled=False)

    an1 = pipeline.analyze_document(pdf1, policy)
    an2 = pipeline.analyze_document(pdf2, policy)
    res1 = FileProcessResult(input_path=str(pdf1), status="ready_for_review")
    res2 = FileProcessResult(input_path=str(pdf2), status="ready_for_review")
    pipeline._populate_result_counts(res1, an1, policy)
    pipeline._populate_result_counts(res2, an2, policy)

    session = SessionData(
        id="ux-test",
        name="UX Test Session",
        output_dir=str(tmp_path / "out"),
        documents=[
            SessionDocument(input_path=str(pdf1), pages=an1.pages, matches=an1.matches, result=res1),
            SessionDocument(input_path=str(pdf2), pages=an2.pages, matches=an2.matches, result=res2),
        ],
    )

    dlg = ReviewStudioDialog(
        pipeline=pipeline,
        policy=policy,
        output_dir=tmp_path / "out",
        batch_rows=[0, 1],
        analyses_by_row={0: an1, 1: an2},
        results_by_row={0: res1, 1: res2},
        start_row=0,
        on_file_exported=lambda _r, _res: None,
        on_learning_updated=lambda: None,
        session=session,
    )
    try:
        dlg.show()
        app.processEvents()

        # 1. Undo / Redo on bulk keep-all
        before_approved = sum(1 for m in an1.matches if m.page_index == 0 and m.approved)
        assert before_approved >= 1
        dlg._bulk_set_page_approval(False)
        assert sum(1 for m in an1.matches if m.page_index == 0 and m.approved) == 0
        assert dlg._btn_undo.isEnabled()

        dlg._undo()
        assert sum(1 for m in an1.matches if m.page_index == 0 and m.approved) == before_approved
        assert dlg._btn_redo.isEnabled()

        dlg._redo()
        assert sum(1 for m in an1.matches if m.page_index == 0 and m.approved) == 0
        dlg._undo()
        assert sum(1 for m in an1.matches if m.page_index == 0 and m.approved) == before_approved

        # 2. Quick Search (Ctrl+F) + Hide in Document + Hide in Session
        dlg._open_search_bar()
        assert dlg._search_bar.isVisible()
        dlg._txt_search.setText("codename-falcon-99")
        assert len(dlg._search_hits) == 3  # 2 on page 1 + 1 on page 2
        dlg._search_next()
        dlg._search_next()
        assert dlg._current_page == 1  # Jumped to page 2!
        dlg._prev_page()
        assert dlg._current_page == 0

        dlg._hide_search_in_session()
        assert any("codename-falcon-99" in m.matched_text and m.approved for m in an1.matches)
        assert any("codename-falcon-99" in m.matched_text and m.approved for m in an2.matches)
        assert any("codename-falcon-99" in p for r in session.local_rules for p in r.patterns)

        # Esc closes search bar without rejecting dialog
        esc_ev = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier)
        dlg.keyPressEvent(esc_ev)
        assert not dlg._search_bar.isVisible()

        # 3. Box modification via signal updates bbox & is undoable
        manual_hit = next(m for m in an1.matches if m.manual and m.page_index == 0)
        orig_box = manual_hit.bboxes[0].model_copy()
        shifted = BoundingBox(
            x0=orig_box.x0 + 5,
            y0=orig_box.y0 + 3,
            x1=orig_box.x1 + 12,
            y1=orig_box.y1 + 4,
        )
        dlg._on_canvas_box_modified(manual_hit.id, 0, shifted)
        updated_hit = dlg._find_match_by_id(manual_hit.id)
        assert updated_hit is not None
        assert abs(updated_hit.bboxes[0].x1 - shifted.x1) < 0.01

        # Delete shortcut removes selected manual match
        dlg._selected_match_id = manual_hit.id
        del_ev = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Delete, Qt.KeyboardModifier.NoModifier)
        dlg.keyPressEvent(del_ev)
        assert dlg._find_match_by_id(manual_hit.id) is None
        dlg._undo()
        assert dlg._find_match_by_id(manual_hit.id) is not None

        # 4. Ctrl+Scroll zoom stepping & Fit Width
        old_dpi = dlg._zoom_dpi
        dlg._step_zoom(1)
        assert dlg._zoom_dpi > old_dpi
        dlg._btn_fit_width.setChecked(True)
        assert dlg._fit_width_mode is True
        dlg._step_zoom(-1)
        assert dlg._fit_width_mode is False

        # 5. Copy Anonymized Text (page & full document)
        dlg._copy_current_page_text()
        clip_page = app.clipboard().text()
        assert "john.smith@example.org" not in clip_page
        assert "codename-falcon-99" not in clip_page

        dlg._copy_full_document_text()
        clip_doc = app.clipboard().text()
        assert "--- Page 2 ---" in clip_doc
        assert "codename-falcon-99" not in clip_doc

        # 6. Rotate Single Page (+90 deg) via background worker with progress bar, then Rotate All Pages (+90 deg)
        orig_w = an1.pages[0].width
        orig_h = an1.pages[0].height
        dlg._rotate_current_page()
        assert dlg._progress_frame.isVisible()
        _wait_rotation(app, dlg)
        assert not dlg._progress_frame.isVisible()
        assert an1.pages[0].rotation == 90
        assert an1.pages[1].rotation == 0
        assert abs(an1.pages[0].width - orig_h) < 1.0
        assert abs(an1.pages[0].height - orig_w) < 1.0

        out_rot_pdf = tmp_path / "rotated_redacted.pdf"
        src = fitz.open(str(pdf1))
        try:
            redact_document_to_pdf(src, an1.pages, an1.matches, out_rot_pdf, ocr_dpi=policy.ocr_dpi)
        finally:
            src.close()
        out_doc = fitz.open(str(out_rot_pdf))
        try:
            assert out_doc[0].rotation == 90
            assert "john.smith@example.org" not in out_doc[0].get_text()
        finally:
            out_doc.close()

        # Undo restores unrotated page cleanly!
        dlg._undo()
        assert an1.pages[0].rotation == 0
        assert abs(an1.pages[0].width - orig_w) < 1.0

        # Rotate ALL pages (+90 deg) rotates both page 0 and page 1
        dlg._rotate_all_pages()
        assert dlg._progress_frame.isVisible()
        _wait_rotation(app, dlg)
        assert not dlg._progress_frame.isVisible()
        assert an1.pages[0].rotation == 90
        assert an1.pages[1].rotation == 90
        dlg._undo()
        assert an1.pages[0].rotation == 0
        assert an1.pages[1].rotation == 0

        # 7. Clicking a box selects it (shows handles) WITHOUT changing approval or opening Keep dialog
        first_m = next(m for m in an1.matches if m.page_index == 0 and m.approved)
        dlg._on_canvas_match_selected(first_m.id)
        assert dlg._selected_match_id == first_m.id
        assert first_m.approved is True

        # 8. Approved document is LOCKED (read-only) until approval is reverted
        dlg._toggle_approve_current_doc()
        assert dlg._is_current_doc_locked() is True
        assert dlg._lock_banner.isVisible()
        assert dlg._canvas._read_only is True
        assert not dlg._btn_rotate_page.isEnabled()
        assert not dlg._btn_undo.isEnabled()
        assert not dlg._btn_approve_all_page.isEnabled()
        assert not dlg._btn_reject_all_page.isEnabled()
        # Mutations are blocked while approved
        approved_before_lock_attempt = sum(1 for m in an1.matches if m.page_index == 0 and m.approved)
        dlg._bulk_set_page_approval(False)
        assert sum(1 for m in an1.matches if m.page_index == 0 and m.approved) == approved_before_lock_attempt
        # Reverting approval immediately unlocks editing again
        dlg._toggle_approve_current_doc()
        assert dlg._is_current_doc_locked() is False
        assert not dlg._lock_banner.isVisible()
        assert dlg._canvas._read_only is False
        assert dlg._btn_rotate_page.isEnabled()

        # 9. Keyboard shortcuts: Right/Left page flip & Ctrl+Enter approve + jump to next unapproved
        right_ev = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Right, Qt.KeyboardModifier.NoModifier)
        dlg.keyPressEvent(right_ev)
        assert dlg._current_page == 1
        left_ev = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Left, Qt.KeyboardModifier.NoModifier)
        dlg.keyPressEvent(left_ev)
        assert dlg._current_page == 0

        ctrl_enter = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Return, Qt.KeyboardModifier.ControlModifier)
        dlg.keyPressEvent(ctrl_enter)
        assert 0 in dlg._approved_rows
        assert dlg._batch_pos == 1  # Jumped straight to next unapproved doc!
    finally:
        dlg.close()


def test_first_document_switch_avoids_redundant_onnx_rl_and_caches_docs(tmp_path: Path) -> None:
    """First document switch must NOT lazy-load ONNX semantic models when no new RL was recorded."""
    app = _ensure_qapp()
    pdf1 = _make_multipage_pdf(tmp_path / "a.pdf", ["Alpha contract document for client."])
    pdf2 = _make_multipage_pdf(tmp_path / "b.pdf", ["Beta contract mentioning custom secret phrase XYZ."])

    fb_path = tmp_path / "fb_with_sem.json"
    pipeline = AnonymizerPipeline(feedback_store_path=fb_path)
    # Pre-seed existing semantic positive memory (simulating a user with saved learned_feedback.json)
    pipeline.feedback_learner.memory.semantic_positives.append(
        "The parties agreed to an undisclosed out-of-court settlement."
    )
    pipeline.feedback_learner.save()
    assert pipeline.semantic_matcher._model is None

    policy = PolicyConfig(semantic_enabled=False)
    an1 = pipeline.analyze_document(pdf1, policy)
    an2 = pipeline.analyze_document(pdf2, policy)
    res1 = FileProcessResult(input_path=str(pdf1), status="ready_for_review")
    res2 = FileProcessResult(input_path=str(pdf2), status="ready_for_review")

    # Reset ONNX model handle to confirm ReviewStudioDialog never triggers ONNX on switch
    pipeline.semantic_matcher._model = None

    dlg = ReviewStudioDialog(
        pipeline=pipeline,
        policy=policy,
        output_dir=tmp_path / "out",
        batch_rows=[0, 1],
        analyses_by_row={0: an1, 1: an2},
        results_by_row={0: res1, 1: res2},
        start_row=0,
        on_file_exported=lambda _r, _res: None,
        on_learning_updated=lambda: None,
    )
    try:
        dlg.show()
        app.processEvents()

        # First switch: 0 -> 1 must NOT trigger ONNX model loading!
        dlg._doc_tray.setCurrentRow(1)
        app.processEvents()
        assert pipeline.semantic_matcher._model is None
        assert 0 in dlg._doc_cache and 1 in dlg._doc_cache
        assert len(dlg._pixmap_cache) >= 2

        # Switch back 1 -> 0 reuses cached doc & pixmap
        doc0_obj = dlg._doc_cache[0]
        dlg._doc_tray.setCurrentRow(0)
        app.processEvents()
        assert dlg._open_doc is doc0_obj
        assert pipeline.semantic_matcher._model is None
    finally:
        dlg.close()
        assert len(dlg._doc_cache) == 0
        assert len(dlg._pixmap_cache) == 0
