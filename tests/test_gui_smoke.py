"""Headless PySide6 GUI smoke test verifying MainWindow and RulesTab initialize cleanly offline."""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from app.ui.main_window import MainWindow


def test_main_window_initializes_offline(tmp_path, monkeypatch) -> None:
    from PySide6.QtCore import Qt

    from app.core.session_store import SessionStore
    from app.ui.global_settings_dialog import GlobalSettingsDialog
    from app.ui.theme import apply_app_theme

    monkeypatch.setenv("AUTO_ANONYMIZER_DATA_DIR", str(tmp_path / "user_data"))
    from app.core.i18n import set_language

    set_language("en")
    app = QApplication.instance() or QApplication([])
    assert apply_app_theme(app, "dark") == "dark"
    assert apply_app_theme(app, "light") == "dark"

    store = SessionStore(sessions_dir=tmp_path / "sessions")
    s1 = store.create_session(name="Alpha Audit")
    store.create_session(name="Beta Contracts")

    win = MainWindow(session_store=store)
    try:
        assert "Doc Anonymizer" in win.windowTitle()
        # Opens on Welcome Page (index 0) with no session forced open yet!
        assert win._main_stack.currentIndex() == 0
        assert win._active_session is None
        assert win._sess_list.count() == 2

        # Sidebar search filters sessions cleanly
        win._txt_side_search.setText("Alpha")
        assert win._sess_list.count() == 1
        win._txt_side_search.setText("")

        # Full Session Browser opens cleanly (index 1)
        win._show_session_browser()
        assert win._main_stack.currentIndex() == 1
        assert not hasattr(win, "_btn_nav_analytics")

        # Opening a session switches to Active Session workspace (index 2)
        win._open_session_by_id(s1.id)
        assert win._main_stack.currentIndex() == 2
        assert win._active_session is not None
        assert win._active_session.name == "Alpha Audit"
        assert not hasattr(win, "_txt_sess_name")
        row_w = win._sess_list.itemWidget(win._sess_list.item(0))
        assert row_w is not None and hasattr(row_w, "_btn_rename")

        # Integrated DocumentDropTable: empty-state drop card shown when empty, top bar shown once populated
        assert win._table.acceptDrops()
        assert not win._table._empty_overlay.isHidden()
        assert win._table_top_bar.isHidden()

        import pymupdf as fitz

        sample_pdf = tmp_path / "dropped_into_table.pdf"
        d = fitz.open()
        d.new_page().insert_text((50, 72), "Client: Anna Nowak", fontsize=12)
        d.save(str(sample_pdf))
        d.close()

        win._table.files_dropped.emit([sample_pdf])
        assert win._table.rowCount() == 1
        assert win._table._empty_overlay.isHidden()
        assert not win._table_top_bar.isHidden()

        # Redesigned Session Rules tab: quick-add keep-visible chips & live counters
        win._txt_local_allow_input.setText("Public Statute\nAcme Clause")
        win._add_local_allow_from_input()
        assert win._active_session.local_allowlist == ["Public Statute", "Acme Clause"]
        assert win._lbl_local_allow_count.text() == "2"
        win._remove_local_allow_term(0)
        assert win._active_session.local_allowlist == ["Acme Clause"]
        assert win._lbl_local_allow_count.text() == "1"
        win._clear_local_allowlist()
        assert win._active_session.local_allowlist == []
        assert win._lbl_local_allow_count.text() == "0"

        # Verify Gear Icon Global Settings dialog has Maximize button enabled & 5 sections!
        gear_dlg = GlobalSettingsDialog(
            policy=win._global_policy,
            pipeline=win._pipeline,
            get_policy_fn=win._get_current_policy,
            analytics_store=win._analytics,
            get_sessions_fn=lambda: win._sessions,
            parent=win,
        )
        assert bool(gear_dlg.windowFlags() & Qt.WindowType.WindowMaximizeButtonHint)
        assert gear_dlg._nav.count() == 8
        gear_dlg._nav.setCurrentRow(6)
        from app.ui.analytics_page import AdvancedAnalyticsDialog

        adv = AdvancedAnalyticsDialog(store=win._analytics, get_sessions_fn=lambda: win._sessions, parent=gear_dlg)
        adv.refresh()
        adv.close()
        assert not hasattr(win, "_btn_review")
        assert not hasattr(win, "_btn_bulk_approve")
        assert win._table.columnCount() == 7
        gear_dlg.close()

        # Verify live EN -> PL -> EN language switch updates MainWindow cleanly!
        set_language("pl")
        win._rebuild_ui_for_language()
        assert win._btn_nav_home.text() == "Strona główna"
        assert win._session_tabs.tabText(0) == "Dokumenty"
        assert win._btn_gear.text() == "⚙  Ustawienia"
        set_language("en")
        win._rebuild_ui_for_language()
        assert win._btn_nav_home.text() == "Home"
    finally:
        win.close()
        app.processEvents()


def test_review_studio_smoke(tmp_path, monkeypatch) -> None:
    import pymupdf as fitz
    from app.core.models import PolicyConfig
    from app.core.pipeline import AnonymizerPipeline
    from app.ui.review_dialog import ReviewStudioDialog

    monkeypatch.setenv("AUTO_ANONYMIZER_DATA_DIR", str(tmp_path / "user_data"))
    from app.core.i18n import set_language

    set_language("en")
    app = QApplication.instance() or QApplication([])

    pdf_path = tmp_path / "review_sample.pdf"
    d = fitz.open()
    page = d.new_page()
    page.insert_text((50, 72), "Client: Jan Kowalski (k.wisniewska@doradztwo-demo.pl)", fontsize=12)
    d.save(str(pdf_path))
    d.close()

    pipeline = AnonymizerPipeline(feedback_store_path=tmp_path / "rl.json")
    policy = PolicyConfig()
    res, analysis = pipeline.analyze_for_review(pdf_path, policy)
    assert analysis is not None

    exported_rows: list[int] = []
    dlg = ReviewStudioDialog(
        pipeline=pipeline,
        policy=policy,
        output_dir=tmp_path / "out",
        batch_rows=[0],
        analyses_by_row={0: analysis},
        results_by_row={0: res},
        start_row=0,
        on_file_exported=lambda r, _res: exported_rows.append(r),
        on_learning_updated=lambda: None,
    )
    try:
        from PySide6.QtCore import Qt

        assert dlg._table.rowCount() >= 2
        assert dlg._doc_tray.count() == 1
        assert dlg._table.horizontalHeaderItem(0).text() == "Anonymize"
        assert dlg._table.horizontalHeaderItem(3).text() == "Coverage"
        assert not hasattr(dlg, "_btn_compare_before_after")
        assert dlg._cmb_zoom.currentText() == "100%"
        assert dlg._btn_export_menu.text() == "Export (.zip)"
        assert dlg._btn_approve_doc.text() == "Approve"
        assert "Approved" not in dlg._doc_tray.item(0).text()

        # Simulate toggling a checkbox in the detections table (verifies no Qt use-after-free crash).
        chk_item = dlg._table.item(0, 0)
        assert chk_item is not None
        chk_item.setCheckState(Qt.CheckState.Unchecked)
        app.processEvents()
        app.processEvents()

        # Approve flips status from ready_for_review -> approved; unapprove flips back
        dlg._toggle_approve_current_doc()
        assert res.status == "approved"
        assert dlg._btn_approve_doc.text() == "✓ Approved"
        assert "Approved" not in dlg._doc_tray.item(0).text()
        dlg._toggle_approve_current_doc()
        assert res.status == "ready_for_review"
        assert dlg._btn_approve_doc.text() == "Approve"

        # Bulk Approve All approves every document in the session
        dlg._approve_all_documents()
        assert res.status == "approved"
        assert dlg._btn_approve_doc.text() == "✓ Approved"

        # Single-document ZIP export works cleanly & produces a .zip archive
        dlg._approve_and_export(advance=False)
        assert exported_rows == [0]
        assert (tmp_path / "out" / "review_sample_anonymized.zip").exists()
    finally:
        dlg.close()
        app.processEvents()


def test_export_zip_includes_only_approved_documents(tmp_path, monkeypatch) -> None:
    import zipfile
    import pymupdf as fitz
    from app.core.models import PolicyConfig
    from app.core.pipeline import AnonymizerPipeline
    from app.core.session_store import SessionDocument, SessionStore

    monkeypatch.setenv("AUTO_ANONYMIZER_DATA_DIR", str(tmp_path / "user_data"))
    from app.core.i18n import set_language

    set_language("en")
    app = QApplication.instance() or QApplication([])

    doc_a = tmp_path / "doc_approved.pdf"
    doc_b = tmp_path / "doc_unapproved.pdf"
    for p, txt in [
        (doc_a, "Client: Anna Nowak, email anna.nowak@demo.pl"),
        (doc_b, "Client: John Smith, email john.smith@demo.com"),
    ]:
        d = fitz.open()
        d.new_page().insert_text((50, 72), txt, fontsize=12)
        d.save(str(p))
        d.close()

    pipeline = AnonymizerPipeline(feedback_store_path=tmp_path / "rl.json")
    policy = PolicyConfig()
    res_a, an_a = pipeline.analyze_for_review(doc_a, policy)
    res_b, an_b = pipeline.analyze_for_review(doc_b, policy)
    assert an_a is not None and an_b is not None

    # Only doc_a is approved; doc_b stays ready_for_review
    res_a.status = "approved"
    res_b.status = "ready_for_review"

    store = SessionStore(sessions_dir=tmp_path / "sessions")
    sess = store.create_session(name="Approval Filter Test")
    sess.documents = [
        SessionDocument(input_path=str(doc_a), pages=an_a.pages, matches=an_a.matches, result=res_a),
        SessionDocument(input_path=str(doc_b), pages=an_b.pages, matches=an_b.matches, result=res_b),
    ]
    store.save_session(sess)

    win = MainWindow(session_store=store, pipeline=pipeline)
    try:
        win._open_session_by_id(sess.id)
        assert win._table.item(0, 1).text() == "Approved"
        assert win._table.item(1, 1).text() == "Ready to Review"
        assert win._btn_export_zip.text() == "Export Approved (1) (.zip)..."

        zip_path = win._export_session_zip(destination_dir=tmp_path / "zip_out")
        assert zip_path is not None and zip_path.exists()

        with zipfile.ZipFile(zip_path) as zf:
            names = zf.namelist()
        assert "pdfs/doc_approved_redacted.pdf" in names
        assert "pdfs/doc_unapproved_redacted.pdf" not in names
        assert win._table.item(0, 1).text() == "Approved"
        assert win._table.item(1, 1).text() == "Ready to Review"
    finally:
        win.close()
        app.processEvents()


def test_polish_translation_coverage_is_complete() -> None:
    """Verify every literal tr('...') string across app/ui/*.py has a Polish translation entry."""
    import ast
    from pathlib import Path

    from app.core.i18n import PL_TRANSLATIONS

    ui_dir = Path(__file__).resolve().parents[1] / "app" / "ui"
    missing: list[str] = []
    for py_file in sorted(ui_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "tr"
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
            ):
                key = node.args[0].value
                if key not in PL_TRANSLATIONS:
                    missing.append(f"{py_file.name}: {key!r}")
    assert not missing, "Missing Polish translations:\n" + "\n".join(missing)
