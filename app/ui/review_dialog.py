"""Interactive Document Review Studio with left document tray, inline controls, and scoped learning."""

from __future__ import annotations

import os
import re
import time
from pathlib import Path
from typing import Callable, Optional

import pymupdf as fitz
from PySide6.QtCore import QEvent, QPoint, QRect, QSize, Qt, QThread, QTimer, QUrl, Signal
from PySide6.QtGui import (
    QColor,
    QDesktopServices,
    QFontMetrics,
    QIcon,
    QImage,
    QKeyEvent,
    QMouseEvent,
    QPainter,
    QPaintEvent,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from app.core.analytics_store import (
    AnalyticsEvent,
    AnalyticsStore,
    estimate_manual_seconds,
    hash_doc_id,
)
from app.core.exporter_bundle import export_session_to_zip
from app.core.feedback_store import InferredPattern, infer_generalized_pattern
from app.core.i18n import (
    localize_matched_text,
    localize_pattern_label,
    localize_review_reason,
    localize_rule_name,
    tr,
)
from app.core.ingestion import PYMUPDF_LOCK, open_as_pdf_document
from app.core.logo_matcher import crop_pdf_box_to_logo_template
from app.core.models import (
    ActionType,
    BoundingBox,
    DetectionMatch,
    FileProcessResult,
    PageContent,
    PolicyConfig,
    SentenceSpan,
)
from app.core.paths import get_assets_dir
from app.core.pipeline import (
    AnonymizerPipeline,
    DocumentAnalysis,
    extract_text_under_box,
)
from app.core.policy_store import save_policy
from app.core.sentence_splitter import collect_bboxes_for_span
from app.core.session_store import SessionData, add_local_phrase_rule
from app.ui.theme import enable_dialog_maximize, style_clean_table
from app.ui.titlebar import (
    CustomTitleBar,
    apply_win11_frameless_polish,
    handle_win32_frameless_native_event,
    make_frameless_window,
)


class ApplyKeepScopeDialog(QDialog):
    """Quick, clear prompt asking whether keeping a highlight visible applies once, to this session, or always."""

    def __init__(self, snippet: str, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(tr("Keep Text Visible"))
        self.resize(450, 215)
        self.chosen_scope: str = "once"

        lay = QVBoxLayout(self)
        lay.setSpacing(12)

        preview = snippet if len(snippet) <= 75 else snippet[:72] + "..."
        lbl = QLabel(tr("Keep <b>\"{preview}\"</b> visible for:", preview=preview))
        lbl.setWordWrap(True)
        lay.addWidget(lbl)

        self._rad_once = QRadioButton(tr("Just this one highlight"))
        self._rad_session = QRadioButton(tr("All occurrences in this session"))
        self._rad_global = QRadioButton(tr("Always (this session and all future sessions)"))
        self._rad_once.setChecked(True)

        lay.addWidget(self._rad_once)
        lay.addWidget(self._rad_session)
        lay.addWidget(self._rad_global)

        self._chk_remember = QCheckBox(tr("Use this choice automatically for the rest of this review"))
        lay.addWidget(self._chk_remember)

        btns = QHBoxLayout()
        btns.addStretch(1)
        btn_cancel = QPushButton(tr("Cancel"))
        btn_ok = QPushButton(tr("Apply"))
        btn_ok.setObjectName("primaryBtn")
        btn_ok.setDefault(True)
        btn_cancel.clicked.connect(self.reject)
        btn_ok.clicked.connect(self._on_ok)
        btns.addWidget(btn_cancel)
        btns.addWidget(btn_ok)
        lay.addLayout(btns)

    def _on_ok(self) -> None:
        if self._rad_session.isChecked():
            self.chosen_scope = "session"
        elif self._rad_global.isChecked():
            self.chosen_scope = "global"
        else:
            self.chosen_scope = "once"
        self.accept()

    @property
    def remember_choice(self) -> bool:
        return self._chk_remember.isChecked()


class EditPartialSpanDialog(QDialog):
    """Lets the user highlight ONLY the exact sub-part of a large detection they want anonymized."""

    def __init__(self, full_text: str, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(tr("Anonymize Only Part of Selection"))
        self.resize(560, 290)
        enable_dialog_maximize(self)
        self._full_text = full_text
        self._sel_start = 0
        self._sel_end = 0

        layout = QVBoxLayout(self)
        hint = QLabel(
            tr(
                "<b>Highlight with your mouse</b> just the exact words below you want to anonymize. "
                "Everything else will stay visible."
            )
        )
        hint.setWordWrap(True)
        layout.addWidget(hint)

        self._editor = QPlainTextEdit(full_text)
        self._editor.setReadOnly(True)
        self._editor.setStyleSheet("font-size: 13px; padding: 6px;")
        layout.addWidget(self._editor, 1)

        self._chk_learn = QCheckBox(tr("Apply this exact phrase across the rest of this session"))
        self._chk_learn.setChecked(True)
        layout.addWidget(self._chk_learn)

        btns = QHBoxLayout()
        btns.addStretch(1)
        btn_cancel = QPushButton(tr("Cancel"))
        btn_apply = QPushButton(tr("Anonymize Only Highlighted Part"))
        btn_apply.setObjectName("primaryBtn")
        btn_apply.setDefault(True)
        btn_cancel.clicked.connect(self.reject)
        btn_apply.clicked.connect(self._on_apply)
        btns.addWidget(btn_cancel)
        btns.addWidget(btn_apply)
        layout.addLayout(btns)

    def _on_apply(self) -> None:
        cursor = self._editor.textCursor()
        s = cursor.selectionStart()
        e = cursor.selectionEnd()
        if e <= s or not self._full_text[s:e].strip():
            QMessageBox.warning(
                self,
                tr("Nothing Highlighted"),
                tr("Highlight at least one word in the text box above first."),
            )
            return
        raw = self._full_text[s:e]
        s += len(raw) - len(raw.lstrip())
        e -= len(raw) - len(raw.rstrip())
        self._sel_start = s
        self._sel_end = e
        self.accept()

    @property
    def selection_range(self) -> tuple[int, int]:
        return self._sel_start, self._sel_end

    @property
    def learn_trimmed(self) -> bool:
        return self._chk_learn.isChecked()


class AddRedactionDialog(QDialog):
    """Simple, self-explanatory dialog shown when the user draws a box on the document."""

    def __init__(
        self,
        extracted_text: str,
        enclosing_sentence: Optional[SentenceSpan],
        overlapping_larger_count: int = 0,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(tr("Add Anonymization"))
        self.resize(480, 360)
        self._enclosing_sentence = enclosing_sentence
        self._inferred_pattern: Optional[InferredPattern] = (
            infer_generalized_pattern(extracted_text) if extracted_text else None
        )

        lay = QVBoxLayout(self)
        lay.setContentsMargins(18, 16, 18, 16)
        lay.setSpacing(12)

        # 1. Text inside drawn box (always starts at char 0 so never scrolled off-left!)
        lbl_txt = QLabel(tr("<b>Text to anonymize:</b>"))
        self._txt_text = QLineEdit(extracted_text)
        self._txt_text.setCursorPosition(0)
        self._txt_text.setPlaceholderText(tr("No text detected — will place a black box over this area"))
        lay.addWidget(lbl_txt)
        lay.addWidget(self._txt_text)

        # 2. What to cover (clean, concise 3 options)
        lbl_what = QLabel(tr("<b>What should be anonymized?</b>"))
        lay.addWidget(lbl_what)

        self._what_group = QButtonGroup(self)
        self._rad_span = QRadioButton(tr("Only the selected text"))
        self._rad_sentence = QRadioButton(tr("The entire sentence"))
        self._rad_visual = QRadioButton(tr("Just the drawn area (logo, stamp, or signature)"))
        self._what_group.addButton(self._rad_span, 0)
        self._what_group.addButton(self._rad_sentence, 1)
        self._what_group.addButton(self._rad_visual, 2)

        if extracted_text:
            self._rad_span.setChecked(True)
        else:
            self._rad_visual.setChecked(True)
            self._rad_span.setEnabled(False)

        if enclosing_sentence is None:
            self._rad_sentence.setVisible(False)

        lay.addWidget(self._rad_span)
        if enclosing_sentence is not None:
            lay.addWidget(self._rad_sentence)
        lay.addWidget(self._rad_visual)

        self._chk_replace_outer = QCheckBox(tr("Replace the larger highlight behind this box"))
        self._chk_replace_outer.setChecked(overlapping_larger_count > 0)
        self._chk_replace_outer.setVisible(overlapping_larger_count > 0)
        if overlapping_larger_count > 0:
            lay.addWidget(self._chk_replace_outer)

        # 3. Where to apply (crystal-clear 3 choices)
        lbl_where = QLabel(tr("<b>Where should this apply?</b>"))
        lay.addWidget(lbl_where)

        self._scope_group = QButtonGroup(self)
        self._rad_only_here = QRadioButton(tr("Only here"))
        self._rad_this_session = QRadioButton(tr("Everywhere in this session"))
        self._rad_all_sessions = QRadioButton(tr("Always (this session and all future sessions)"))
        self._scope_group.addButton(self._rad_only_here, 0)
        self._scope_group.addButton(self._rad_this_session, 1)
        self._scope_group.addButton(self._rad_all_sessions, 2)

        if self._inferred_pattern is not None:
            self._rad_all_sessions.setChecked(True)
        elif extracted_text:
            self._rad_this_session.setChecked(True)
        else:
            self._rad_only_here.setChecked(True)

        for rb in (self._rad_only_here, self._rad_this_session, self._rad_all_sessions):
            rb.setEnabled(True)
            lay.addWidget(rb)

        # Optional logo rule name (shown when matching a visual logo/stamp across session/all sessions)
        self._txt_logo_name = QLineEdit("")
        self._txt_logo_name.setPlaceholderText(tr("Logo / stamp name (e.g. Company Logo)"))
        self._txt_logo_name.setVisible(False)
        lay.addWidget(self._txt_logo_name)

        # 4. Single contextual smart option (only shown when genuinely relevant!)
        self._chk_learn_pattern = QCheckBox("")
        if self._inferred_pattern is not None:
            self._chk_learn_pattern.setText(
                tr("Match all numbers/codes with this format ({shape})", shape=self._inferred_pattern.human_shape)
            )
            self._chk_learn_pattern.setChecked(True)
            lay.addWidget(self._chk_learn_pattern)
        else:
            self._chk_learn_pattern.setVisible(False)

        self._chk_learn_semantic = QCheckBox(tr("Also catch sentences with similar meaning"))
        is_long_sentence = len(extracted_text.split()) >= 6
        self._chk_learn_semantic.setChecked(is_long_sentence)
        self._chk_learn_semantic.setVisible(is_long_sentence or enclosing_sentence is not None)
        if self._chk_learn_semantic.isVisible():
            lay.addWidget(self._chk_learn_semantic)

        self._rad_sentence.toggled.connect(self._on_sentence_toggled)
        self._rad_visual.toggled.connect(self._on_visual_toggled)
        self._rad_only_here.toggled.connect(self._on_only_here_toggled)
        self._rad_this_session.toggled.connect(lambda _: self._sync_logo_name_visibility())
        self._rad_all_sessions.toggled.connect(lambda _: self._sync_logo_name_visibility())
        self._sync_logo_name_visibility()

        lay.addStretch(1)
        btns = QHBoxLayout()
        btns.addStretch(1)
        btn_cancel = QPushButton(tr("Cancel"))
        btn_add = QPushButton(tr("Anonymize"))
        btn_add.setObjectName("primaryBtn")
        btn_add.setDefault(True)
        btn_cancel.clicked.connect(self.reject)
        btn_add.clicked.connect(self.accept)
        btns.addWidget(btn_cancel)
        btns.addWidget(btn_add)
        lay.addLayout(btns)

    def _on_sentence_toggled(self, is_sentence: bool) -> None:
        if is_sentence:
            self._chk_learn_semantic.setVisible(True)
            self._chk_learn_semantic.setChecked(True)
            self._chk_learn_pattern.setChecked(False)

    def _sync_logo_name_visibility(self) -> None:
        show_logo_name = self._rad_visual.isChecked() and not self._rad_only_here.isChecked()
        self._txt_logo_name.setVisible(show_logo_name)

    def _on_only_here_toggled(self, only_here: bool) -> None:
        self._chk_learn_pattern.setEnabled(
            not only_here and not self._rad_visual.isChecked() and self._inferred_pattern is not None
        )
        self._chk_learn_semantic.setEnabled(not only_here and not self._rad_visual.isChecked())
        if only_here:
            self._chk_learn_pattern.setChecked(False)
            self._chk_learn_semantic.setChecked(False)
        self._sync_logo_name_visibility()

    def _on_visual_toggled(self, visual: bool) -> None:
        # Visual logo/stamp boxes CAN apply to "Everywhere in this session" or "Always" via visual template matching!
        self._chk_learn_semantic.setEnabled(not visual and not self._rad_only_here.isChecked())
        self._chk_learn_pattern.setEnabled(
            not visual and not self._rad_only_here.isChecked() and self._inferred_pattern is not None
        )
        if visual:
            self._chk_learn_semantic.setChecked(False)
            self._chk_learn_pattern.setChecked(False)
        self._sync_logo_name_visibility()

    @property
    def logo_name(self) -> str:
        return self._txt_logo_name.text().strip()

    @property
    def chosen_text(self) -> str:
        return self._txt_text.text().strip()

    @property
    def is_drop_sentence(self) -> bool:
        return self._rad_sentence.isChecked() and self._enclosing_sentence is not None

    @property
    def is_visual_only(self) -> bool:
        return self._rad_visual.isChecked()

    @property
    def replace_overlapping_outer(self) -> bool:
        return self._chk_replace_outer.isVisible() and self._chk_replace_outer.isChecked()

    @property
    def apply_to_document(self) -> bool:
        return not self._rad_only_here.isChecked()

    @property
    def learn_for_future(self) -> bool:
        return not self._rad_only_here.isChecked()

    @property
    def learn_scope(self) -> str:
        if self._rad_all_sessions.isChecked():
            return "global"
        if self._rad_this_session.isChecked():
            return "session"
        return "once"

    @property
    def learn_as_pattern(self) -> bool:
        return self._chk_learn_pattern.isVisible() and self._chk_learn_pattern.isChecked()

    @property
    def learn_semantic(self) -> bool:
        return self._chk_learn_semantic.isVisible() and self._chk_learn_semantic.isChecked()


class PageRotateWorker(QThread):
    """Background worker that rotates selected pages and re-runs OCR + PII detection with live progress."""

    progress = Signal(int, int, int, str)  # (completed_steps, total_steps, page_index, stage)
    finished_ok = Signal(list, list)  # (updated_pages, updated_matches)
    failed = Signal(str)

    def __init__(
        self,
        pipeline: AnonymizerPipeline,
        analysis: DocumentAnalysis,
        page_indices: list[int],
        delta_deg: int,
        policy: PolicyConfig,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._pipeline = pipeline
        self._working_analysis = DocumentAnalysis(
            input_path=analysis.input_path,
            pages=[p.model_copy(deep=True) for p in analysis.pages],
            matches=[m.model_copy(deep=True) for m in analysis.matches],
        )
        self._page_indices = list(page_indices)
        self._delta_deg = int(delta_deg)
        self._policy = policy

    def run(self) -> None:
        try:
            self._pipeline.rotate_and_reanalyze_pages(
                analysis=self._working_analysis,
                page_indices=self._page_indices,
                delta_deg=self._delta_deg,
                policy=self._policy,
                on_progress=lambda done, total, p_idx, stage: self.progress.emit(done, total, p_idx, stage),
            )
            self.finished_ok.emit(self._working_analysis.pages, self._working_analysis.matches)
        except Exception as exc:
            self.failed.emit(str(exc))


class PageRetryWorker(QThread):
    """Background worker that retries OCR + PII detection on failed page(s) in safe CPU mode."""

    progress = Signal(int, int, int, str)  # completed_steps, total_steps, page_index, stage
    finished_ok = Signal(list, list, int, int)  # updated_pages, updated_matches, recovered, still_failed
    failed = Signal(str)

    def __init__(
        self,
        pipeline: AnonymizerPipeline,
        analysis: DocumentAnalysis,
        page_indices: list[int],
        policy: PolicyConfig,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._pipeline = pipeline
        self._working_analysis = DocumentAnalysis(
            input_path=analysis.input_path,
            pages=[p.model_copy(deep=True) for p in analysis.pages],
            matches=[m.model_copy(deep=True) for m in analysis.matches],
        )
        self._page_indices = list(page_indices)
        self._policy = policy

    def run(self) -> None:
        try:
            recovered, still_failed = self._pipeline.retry_failed_pages(
                analysis=self._working_analysis,
                policy=self._policy,
                page_indices=self._page_indices,
                use_safe_cpu_mode=True,
                on_progress=lambda done, total, p_idx, stage: self.progress.emit(done, total, p_idx, stage),
            )
            self.finished_ok.emit(
                self._working_analysis.pages,
                self._working_analysis.matches,
                recovered,
                still_failed,
            )
        except Exception as exc:
            self.failed.emit(str(exc))


class InteractivePageCanvas(QWidget):
    """Interactive PDF page canvas: click selects (shows resize handles), drag moves/resizes/draws, right-click menu."""

    match_selected = Signal(str)  # match_id or "" to clear selection
    match_context_menu = Signal(str, object)
    box_drawn = Signal(object)
    box_modified = Signal(str, int, object)  # (match_id, bbox_idx, new_pdf_box)

    _HANDLE_HALF = 4
    _HANDLE_HIT = 7
    _MIN_BOX_PX = 8

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._pixmap: Optional[QPixmap] = None
        self._page_w: float = 1.0
        self._page_h: float = 1.0
        self._matches: list[DetectionMatch] = []
        self._selected_id: Optional[str] = None
        self._hovered_id: Optional[str] = None
        self._preview_black: bool = False
        self._read_only: bool = False

        # Search highlight overlays on current page
        self._search_boxes: list[BoundingBox] = []
        self._active_search_idx: int = -1

        # Brief pulse highlight animation when selecting a row in Items on Page
        self._pulse_match_id: Optional[str] = None
        self._pulse_step: int = 0
        self._pulse_timer = QTimer(self)
        self._pulse_timer.setInterval(55)
        self._pulse_timer.timeout.connect(self._on_pulse_tick)

        # Interaction state: None | "draw" | "resize" | "move_pending" | "move"
        self._edit_mode: Optional[str] = None
        self._drag_start: Optional[QPoint] = None
        self._drag_current: Optional[QPoint] = None
        self._edit_match_id: Optional[str] = None
        self._edit_bbox_idx: int = 0
        self._edit_corner: str = ""
        self._edit_orig_rect: Optional[QRect] = None
        self._edit_live_rect: Optional[QRect] = None

        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.CrossCursor)

    def set_page_data(
        self,
        pixmap: QPixmap,
        page_w: float,
        page_h: float,
        matches: list[DetectionMatch],
        selected_id: Optional[str] = None,
        preview_black: bool = False,
        read_only: bool = False,
    ) -> None:
        self._pixmap = pixmap
        self._page_w = max(1.0, page_w)
        self._page_h = max(1.0, page_h)
        self._matches = matches
        self._selected_id = selected_id
        self._preview_black = preview_black
        self._read_only = read_only
        self._edit_mode = None
        self._edit_live_rect = None
        self.setCursor(Qt.CursorShape.ArrowCursor if read_only else Qt.CursorShape.CrossCursor)
        self.setFixedSize(pixmap.size())
        self.update()

    def set_read_only(self, read_only: bool) -> None:
        self._read_only = read_only
        if read_only:
            self._edit_mode = None
            self._drag_start = None
            self._drag_current = None
            self._edit_live_rect = None
            self.setCursor(Qt.CursorShape.ArrowCursor)
        else:
            self.setCursor(Qt.CursorShape.CrossCursor)
        self.update()

    def set_selected_id(self, match_id: Optional[str]) -> None:
        self._selected_id = match_id
        self.update()

    def set_preview_black(self, enabled: bool) -> None:
        self._preview_black = enabled
        self.update()

    def set_search_highlights(self, boxes: list[BoundingBox], active_idx: int = -1) -> None:
        self._search_boxes = list(boxes)
        self._active_search_idx = active_idx
        self.update()

    def pulse_match(self, match_id: str) -> None:
        """Start a brief soft glow halo around match_id so the eye locks onto it immediately."""
        self._pulse_match_id = match_id
        self._pulse_step = 8
        self._pulse_timer.start()
        self.update()

    def _on_pulse_tick(self) -> None:
        self._pulse_step -= 1
        if self._pulse_step <= 0:
            self._pulse_timer.stop()
            self._pulse_match_id = None
            self._pulse_step = 0
        self.update()

    def box_center_widget_pos(self, box: BoundingBox) -> Optional[QPoint]:
        if self._pixmap is None:
            return None
        return self._pdf_to_widget_rect(box).center()

    def match_center_widget_pos(self, match_id: str) -> Optional[QPoint]:
        if self._pixmap is None:
            return None
        for m in self._matches:
            if m.id == match_id and m.bboxes:
                return self._pdf_to_widget_rect(m.bboxes[0]).center()
        return None

    def _pdf_to_widget_rect(self, b: BoundingBox) -> QRect:
        if self._pixmap is None:
            return QRect()
        sx = self._pixmap.width() / self._page_w
        sy = self._pixmap.height() / self._page_h
        return QRect(
            int(b.x0 * sx),
            int(b.y0 * sy),
            max(4, int((b.x1 - b.x0) * sx)),
            max(4, int((b.y1 - b.y0) * sy)),
        )

    def _widget_to_pdf_box(self, rect: QRect) -> BoundingBox:
        assert self._pixmap is not None
        sx = self._page_w / max(1, self._pixmap.width())
        sy = self._page_h / max(1, self._pixmap.height())
        norm = rect.normalized()
        return BoundingBox(
            x0=max(0.0, norm.left() * sx),
            y0=max(0.0, norm.top() * sy),
            x1=min(self._page_w, norm.right() * sx),
            y1=min(self._page_h, norm.bottom() * sy),
        )

    def _corner_points(self, rect: QRect) -> list[tuple[str, QPoint]]:
        return [
            ("tl", rect.topLeft()),
            ("tr", rect.topRight()),
            ("bl", rect.bottomLeft()),
            ("br", rect.bottomRight()),
        ]

    def _hit_test_selected_handle(self, pos: QPoint) -> Optional[tuple[str, int, str, QRect]]:
        """Check whether pos is over one of the 4 corner resize handles of the selected match."""
        if self._read_only or not self._selected_id or self._pixmap is None:
            return None
        for m in self._matches:
            if m.id != self._selected_id:
                continue
            for bi, b in enumerate(m.bboxes):
                r = self._pdf_to_widget_rect(b)
                for corner, pt in self._corner_points(r):
                    if abs(pos.x() - pt.x()) <= self._HANDLE_HIT and abs(pos.y() - pt.y()) <= self._HANDLE_HIT:
                        return m.id, bi, corner, r
        return None

    def _hit_test_selected_bbox(self, pos: QPoint) -> Optional[tuple[str, int, QRect]]:
        if not self._selected_id or self._pixmap is None:
            return None
        for m in self._matches:
            if m.id != self._selected_id:
                continue
            for bi, b in enumerate(m.bboxes):
                r = self._pdf_to_widget_rect(b)
                if r.adjusted(-2, -2, 2, 2).contains(pos):
                    return m.id, bi, r
        return None

    def _hit_test_match(self, pos: QPoint) -> Optional[DetectionMatch]:
        hits: list[tuple[int, DetectionMatch]] = []
        for m in self._matches:
            for b in m.bboxes:
                r = self._pdf_to_widget_rect(b).adjusted(-2, -2, 2, 2)
                if r.contains(pos):
                    hits.append((r.width() * r.height(), m))
                    break
        if not hits:
            return None
        hits.sort(key=lambda item: item[0])
        return hits[0][1]

    def _compute_resized_rect(self, orig: QRect, corner: str, pos: QPoint) -> QRect:
        assert self._pixmap is not None
        max_w = self._pixmap.width()
        max_h = self._pixmap.height()
        px = max(0, min(max_w, pos.x()))
        py = max(0, min(max_h, pos.y()))
        left, top, right, bottom = orig.left(), orig.top(), orig.right(), orig.bottom()

        if corner == "tl":
            left = min(px, right - self._MIN_BOX_PX)
            top = min(py, bottom - self._MIN_BOX_PX)
        elif corner == "tr":
            right = max(px, left + self._MIN_BOX_PX)
            top = min(py, bottom - self._MIN_BOX_PX)
        elif corner == "bl":
            left = min(px, right - self._MIN_BOX_PX)
            bottom = max(py, top + self._MIN_BOX_PX)
        elif corner == "br":
            right = max(px, left + self._MIN_BOX_PX)
            bottom = max(py, top + self._MIN_BOX_PX)

        return QRect(QPoint(left, top), QPoint(right, bottom)).normalized()

    def _compute_moved_rect(self, orig: QRect, delta: QPoint) -> QRect:
        assert self._pixmap is not None
        max_w = self._pixmap.width()
        max_h = self._pixmap.height()
        w = orig.width()
        h = orig.height()
        nx = max(0, min(max_w - w, orig.left() + delta.x()))
        ny = max(0, min(max_h - h, orig.top() + delta.y()))
        return QRect(nx, ny, w, h)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if self._pixmap is None:
            return
        pos = event.position().toPoint()
        if event.button() == Qt.MouseButton.RightButton:
            hit = self._hit_test_match(pos)
            if hit is not None:
                self.match_context_menu.emit(hit.id, event.globalPosition().toPoint())
            return

        if event.button() == Qt.MouseButton.LeftButton:
            if self._read_only:
                # Approved documents are locked: clicking a box only highlights/inspects it.
                hit = self._hit_test_match(pos)
                new_id = hit.id if hit is not None else ""
                self._selected_id = new_id or None
                self.match_selected.emit(new_id)
                self.update()
                return

            # 1. Corner resize handle of currently selected box
            handle_hit = self._hit_test_selected_handle(pos)
            if handle_hit is not None:
                mid, bi, corner, orig_r = handle_hit
                self._edit_mode = "resize"
                self._edit_match_id = mid
                self._edit_bbox_idx = bi
                self._edit_corner = corner
                self._edit_orig_rect = QRect(orig_r)
                self._edit_live_rect = QRect(orig_r)
                self._drag_start = pos
                self._drag_current = pos
                self.update()
                return

            # 2. Interior of currently selected box -> drag >=5px moves it
            sel_hit = self._hit_test_selected_bbox(pos)
            if sel_hit is not None:
                mid, bi, orig_r = sel_hit
                self._edit_mode = "move_pending"
                self._edit_match_id = mid
                self._edit_bbox_idx = bi
                self._edit_orig_rect = QRect(orig_r)
                self._edit_live_rect = QRect(orig_r)
                self._drag_start = pos
                self._drag_current = pos
                self.update()
                return

            # 3. Normal draw on empty space OR click to select an unselected box
            self._edit_mode = "draw"
            self._drag_start = pos
            self._drag_current = pos
            self.update()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._pixmap is None:
            return
        pos = event.position().toPoint()

        if self._read_only:
            hit = self._hit_test_match(pos)
            new_hover = hit.id if hit is not None else None
            changed = new_hover != self._hovered_id
            self._hovered_id = new_hover
            self.setCursor(Qt.CursorShape.PointingHandCursor if hit is not None else Qt.CursorShape.ArrowCursor)
            self.setToolTip(tr("Document is approved (locked) — click '✓ Approved' to unlock and edit"))
            if changed:
                self.update()
            return

        if self._edit_mode == "resize" and self._edit_orig_rect is not None:
            self._edit_live_rect = self._compute_resized_rect(self._edit_orig_rect, self._edit_corner, pos)
            self.update()
            return

        if self._edit_mode in ("move_pending", "move") and self._drag_start is not None and self._edit_orig_rect is not None:
            delta = pos - self._drag_start
            if self._edit_mode == "move_pending" and max(abs(delta.x()), abs(delta.y())) >= 5:
                self._edit_mode = "move"
                self.setCursor(Qt.CursorShape.ClosedHandCursor)
            if self._edit_mode == "move":
                self._edit_live_rect = self._compute_moved_rect(self._edit_orig_rect, delta)
                self.update()
            return

        if self._edit_mode == "draw" and self._drag_start is not None:
            self._drag_current = pos
            self.setCursor(Qt.CursorShape.CrossCursor)
            self.update()
            return

        # Hover cursor & tooltip feedback
        handle_hit = self._hit_test_selected_handle(pos)
        if handle_hit is not None:
            corner = handle_hit[2]
            self.setCursor(
                Qt.CursorShape.SizeFDiagCursor
                if corner in ("tl", "br")
                else Qt.CursorShape.SizeBDiagCursor
            )
            self.setToolTip(tr("Drag corner to resize box"))
            return

        sel_hit = self._hit_test_selected_bbox(pos)
        if sel_hit is not None:
            self._hovered_id = sel_hit[0]
            self.setCursor(Qt.CursorShape.OpenHandCursor)
            self.setToolTip(tr("Drag to move  •  Drag corners to resize  •  Right-click for options"))
            return

        hit = self._hit_test_match(pos)
        new_hover = hit.id if hit is not None else None
        changed = new_hover != self._hovered_id
        self._hovered_id = new_hover
        if hit is not None:
            self.setCursor(Qt.CursorShape.PointingHandCursor)
            self.setToolTip(tr("Click to select & resize  •  Right-click for options"))
        else:
            self.setCursor(Qt.CursorShape.CrossCursor)
            self.setToolTip(tr("Click & drag to anonymize an area"))
        if changed:
            self.update()

    def leaveEvent(self, event) -> None:  # type: ignore[override]
        if self._hovered_id is not None:
            self._hovered_id = None
            self.setCursor(Qt.CursorShape.ArrowCursor if self._read_only else Qt.CursorShape.CrossCursor)
            self.update()
        super().leaveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() != Qt.MouseButton.LeftButton or self._pixmap is None or self._read_only:
            return

        mode = self._edit_mode
        start = self._drag_start
        end = event.position().toPoint()
        match_id = self._edit_match_id
        bbox_idx = self._edit_bbox_idx
        live_rect = self._edit_live_rect

        self._edit_mode = None
        self._drag_start = None
        self._drag_current = None
        self._edit_match_id = None
        self._edit_orig_rect = None
        self._edit_live_rect = None
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.update()

        if mode in ("resize", "move") and match_id is not None and live_rect is not None:
            if live_rect.width() >= self._MIN_BOX_PX and live_rect.height() >= 6:
                self.box_modified.emit(match_id, bbox_idx, self._widget_to_pdf_box(live_rect))
            return

        if mode == "move_pending" and match_id is not None:
            # Clicking an already-selected box keeps it selected (no popup dialog!)
            self.match_selected.emit(match_id)
            return

        if mode == "draw" and start is not None:
            dx = abs(end.x() - start.x())
            dy = abs(end.y() - start.y())
            if dx < 8 and dy < 8:
                hit = self._hit_test_match(end)
                new_id = hit.id if hit is not None else ""
                self._selected_id = new_id or None
                self.match_selected.emit(new_id)
                self.update()
                return

            rect = QRect(start, end).normalized()
            if rect.width() >= 8 and rect.height() >= 6:
                pdf_box = self._widget_to_pdf_box(rect)
                self.box_drawn.emit(pdf_box)

    def paintEvent(self, event: QPaintEvent) -> None:
        if self._pixmap is None:
            return
        painter = QPainter(self)
        painter.drawPixmap(0, 0, self._pixmap)

        # Draw subtle amber search highlights first so redaction overlays remain crisp
        for si, sbox in enumerate(self._search_boxes):
            srect = self._pdf_to_widget_rect(sbox).adjusted(-2, -2, 2, 2)
            if si == self._active_search_idx:
                painter.setPen(QPen(QColor(251, 191, 36, 255), 3))
                painter.setBrush(QColor(245, 158, 11, 105))
            else:
                painter.setPen(QPen(QColor(245, 158, 11, 210), 1.5))
                painter.setBrush(QColor(245, 158, 11, 60))
            painter.drawRect(srect)

        for m in self._matches:
            is_selected = m.id == self._selected_id
            is_hovered = m.id == self._hovered_id
            for bi, b in enumerate(m.bboxes):
                if (
                    self._edit_mode in ("resize", "move")
                    and self._edit_match_id == m.id
                    and self._edit_bbox_idx == bi
                    and self._edit_live_rect is not None
                ):
                    rect = self._edit_live_rect
                else:
                    rect = self._pdf_to_widget_rect(b)

                if m.approved:
                    if self._preview_black:
                        painter.setPen(QPen(QColor(15, 23, 42), 2 if is_selected else 1))
                        painter.setBrush(QColor(0, 0, 0, 245))
                    elif m.action == ActionType.DROP_SENTENCE:
                        painter.setPen(QPen(QColor(220, 38, 38, 220), 2))
                        painter.setBrush(QColor(220, 38, 38, 70))
                    elif m.source == "logo_template":
                        painter.setPen(QPen(QColor(20, 184, 166, 235), 2))
                        painter.setBrush(QColor(20, 184, 166, 75))
                    elif m.source in ("manual", "learned_rl"):
                        painter.setPen(QPen(QColor(56, 189, 248, 230), 2))
                        painter.setBrush(QColor(56, 189, 248, 70))
                    else:
                        painter.setPen(QPen(QColor(37, 99, 235, 220), 2))
                        painter.setBrush(QColor(37, 99, 235, 70))
                    painter.drawRect(rect)
                else:
                    pen = QPen(QColor(100, 116, 139, 190), 1.5, Qt.PenStyle.DashLine)
                    painter.setPen(pen)
                    painter.setBrush(QColor(148, 163, 184, 30))
                    painter.drawRect(rect)
                    painter.drawLine(rect.topLeft(), rect.bottomRight())

                if is_selected:
                    focus_pen = QPen(QColor(234, 179, 8, 255), 2.5)
                    painter.setPen(focus_pen)
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    painter.drawRect(rect.adjusted(-1, -1, 1, 1))

                    # Draw 4 crisp corner resize handles only when document is unlocked/editable
                    if not self._read_only:
                        hs = self._HANDLE_HALF
                        painter.setPen(QPen(QColor(255, 255, 255, 245), 1.5))
                        painter.setBrush(QColor(56, 189, 248, 255))
                        for _, pt in self._corner_points(rect):
                            painter.drawRect(QRect(pt.x() - hs, pt.y() - hs, hs * 2, hs * 2))
                elif is_hovered:
                    hover_pen = QPen(QColor(255, 255, 255, 230), 2)
                    painter.setPen(hover_pen)
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    painter.drawRect(rect.adjusted(-1, -1, 1, 1))

                # Expanding gentle pulse glow when row is clicked in Items on Page
                if self._pulse_match_id == m.id and self._pulse_step > 0:
                    grow = (9 - self._pulse_step) * 3
                    alpha = int((self._pulse_step / 8.0) * 230)
                    pulse_pen = QPen(QColor(56, 189, 248, alpha), 3)
                    painter.setPen(pulse_pen)
                    painter.setBrush(QColor(56, 189, 248, max(0, alpha // 5)))
                    painter.drawRect(rect.adjusted(-grow, -grow, grow, grow))

        if self._edit_mode == "draw" and self._drag_start is not None and self._drag_current is not None:
            drag_rect = QRect(self._drag_start, self._drag_current).normalized()
            painter.setPen(QPen(QColor(56, 189, 248, 240), 2, Qt.PenStyle.DashLine))
            painter.setBrush(QColor(56, 189, 248, 55))
            painter.drawRect(drag_rect)

        painter.end()


class ReviewStudioDialog(QDialog):
    """3-pane Document Review Studio: Left Document Tray | Center Preview | Right Detections."""

    def __init__(
        self,
        pipeline: AnonymizerPipeline,
        policy: PolicyConfig,
        output_dir: Path,
        batch_rows: list[int],
        analyses_by_row: dict[int, DocumentAnalysis],
        results_by_row: dict[int, FileProcessResult],
        start_row: int,
        on_file_exported: Callable[[int, FileProcessResult], None],
        on_learning_updated: Callable[[], None],
        session: Optional[SessionData] = None,
        on_finish_export_zip: Optional[Callable[[], Optional[Path]]] = None,
        analytics_store: Optional[AnalyticsStore] = None,
        global_policy: Optional[PolicyConfig] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(tr("Document Review"))
        self.resize(1380, 860)
        self._edge_resizer = make_frameless_window(self)

        self._pipeline = pipeline
        self._policy = policy
        self._global_policy = global_policy
        self._output_dir = output_dir
        self._batch_rows = batch_rows
        self._analyses_by_row = analyses_by_row
        self._results_by_row = results_by_row
        self._on_file_exported = on_file_exported
        self._on_learning_updated = on_learning_updated
        self._session = session
        self._on_finish_export_zip = on_finish_export_zip
        self._analytics = analytics_store

        self._doc_opened_ts: float = time.perf_counter()
        self._doc_edit_stats: dict[int, dict[str, int]] = {}
        self._flushed_rows: set[int] = set()

        self._batch_pos = batch_rows.index(start_row) if start_row in batch_rows else 0
        # Single source of truth: a document is approved iff its status is "approved" or "redacted".
        self._approved_rows: set[int] = {
            r
            for r in batch_rows
            if results_by_row.get(r) and results_by_row[r].status in ("approved", "redacted")
        }
        self._current_page = 0
        self._zoom_dpi = 105  # 100% default zoom
        self._fit_width_mode: bool = False
        self._zoom_steps: list[int] = [75, 90, 105, 130, 160, 190, 225, 260]
        self._selected_match_id: Optional[str] = None
        self._remembered_keep_scope: Optional[str] = None
        self._open_doc: Optional[fitz.Document] = None
        self._base_page_rotations: dict[int, int] = {}

        # Fast-switching caches (avoids re-decoding PDFs/PNGs & re-rasterizing pages on switch)
        self._doc_cache: dict[int, fitz.Document] = {}
        self._base_rotations_by_row: dict[int, dict[int, int]] = {}
        self._max_cached_docs: int = 12
        self._pixmap_cache: dict[tuple[int, int, int, int], QPixmap] = {}
        self._max_cached_pixmaps: int = 28

        # Only propagate RL on document switch if global feedback actually changed since review opened
        init_rl_ver = int(getattr(self._pipeline.feedback_learner, "version", 0))
        self._applied_rl_version_by_row: dict[int, int] = {r: init_rl_ver for r in batch_rows}

        # Per-document Undo / Redo stacks (deep copies of pages + matches + selected_id)
        self._undo_stacks: dict[int, list[tuple[list[PageContent], list[DetectionMatch], Optional[str]]]] = {}
        self._redo_stacks: dict[int, list[tuple[list[PageContent], list[DetectionMatch], Optional[str]]]] = {}
        self._max_undo_depth: int = 35

        # Quick Search (Ctrl+F) state: list of (page_idx, start_char, end_char, bboxes, matched_text)
        self._search_hits: list[tuple[int, int, int, list[BoundingBox], str]] = []
        self._search_cursor: int = -1

        # Background page rotation + re-OCR worker & failed-page retry worker
        self._rotate_worker: Optional[PageRotateWorker] = None
        self._retry_worker: Optional[PageRetryWorker] = None
        self._pending_rotate_snapshot: Optional[tuple[list[PageContent], list[DetectionMatch], Optional[str]]] = None

        assets = get_assets_dir()
        self._icon_approved = QIcon(str(assets / "status_approved.png"))
        self._icon_pending = QIcon(str(assets / "status_pending.png"))
        self._icon_trash = QIcon(str(assets / "action_trash.png"))

        self._build_ui()
        self._populate_doc_tray()
        self._load_current_file(propagate_rl=False)

    def showEvent(self, event) -> None:  # type: ignore[override]
        super().showEvent(event)
        apply_win11_frameless_polish(self)

    def resizeEvent(self, event) -> None:  # type: ignore[override]
        super().resizeEvent(event)
        if self._fit_width_mode and self._open_doc is not None:
            self._apply_fit_width_dpi(rerender=True)

    def eventFilter(self, obj, event) -> bool:  # type: ignore[override]
        if (
            hasattr(self, "_canvas_scroll")
            and obj is self._canvas_scroll.viewport()
            and event.type() == QEvent.Type.Wheel
            and (event.modifiers() & Qt.KeyboardModifier.ControlModifier)
        ):
            delta_y = event.angleDelta().y()
            if delta_y != 0:
                self._step_zoom(1 if delta_y > 0 else -1)
            return True
        return super().eventFilter(obj, event)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        key = event.key()
        mods = event.modifiers()
        typing_in_search = hasattr(self, "_txt_search") and self._txt_search.hasFocus()

        # Ctrl+F: Quick Search
        if (mods & Qt.KeyboardModifier.ControlModifier) and key == Qt.Key.Key_F:
            self._open_search_bar()
            event.accept()
            return

        # Esc: close search bar first (without closing the review dialog)
        if key == Qt.Key.Key_Escape and hasattr(self, "_search_bar") and self._search_bar.isVisible():
            self._close_search_bar()
            event.accept()
            return

        # Ctrl+Enter / Ctrl+Return: Approve current document & jump to next unapproved
        if (mods & Qt.KeyboardModifier.ControlModifier) and key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self._approve_and_next_unapproved()
            event.accept()
            return

        # Ctrl+Z / Ctrl+Y / Ctrl+Shift+Z: Undo / Redo (when not typing inside search input & doc unlocked)
        if not typing_in_search and (mods & Qt.KeyboardModifier.ControlModifier):
            if key == Qt.Key.Key_Z:
                if not self._is_current_doc_locked() and not self._is_rotating():
                    if mods & Qt.KeyboardModifier.ShiftModifier:
                        self._redo()
                    else:
                        self._undo()
                event.accept()
                return
            if key == Qt.Key.Key_Y:
                if not self._is_current_doc_locked() and not self._is_rotating():
                    self._redo()
                event.accept()
                return

        if not typing_in_search:
            if key == Qt.Key.Key_Left:
                if not self._is_rotating():
                    self._prev_page()
                event.accept()
                return
            if key == Qt.Key.Key_Right:
                if not self._is_rotating():
                    self._next_page()
                event.accept()
                return
            if key in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
                if self._selected_match_id and not self._is_current_doc_locked() and not self._is_rotating():
                    sel = self._find_match_by_id(self._selected_match_id)
                    if sel is not None and sel.manual:
                        self._delete_manual_by_id(sel.id)
                        event.accept()
                        return

        super().keyPressEvent(event)

    def closeEvent(self, event) -> None:  # type: ignore[override]
        if self._rotate_worker is not None and self._rotate_worker.isRunning():
            self._rotate_worker.wait(5000)
        if self._retry_worker is not None and self._retry_worker.isRunning():
            self._retry_worker.wait(5000)
        self._flush_current_doc_analytics(event_type="document_reviewed")
        for doc in self._doc_cache.values():
            try:
                doc.close()
            except Exception:
                pass
        self._doc_cache.clear()
        self._pixmap_cache.clear()
        self._open_doc = None
        super().closeEvent(event)

    def _is_current_doc_locked(self) -> bool:
        return bool(self._batch_rows) and self._current_row in self._approved_rows

    def _is_rotating(self) -> bool:
        return (self._rotate_worker is not None and self._rotate_worker.isRunning()) or (
            self._retry_worker is not None and self._retry_worker.isRunning()
        )

    def _stats_for(self, row_idx: int) -> dict[str, int]:
        return self._doc_edit_stats.setdefault(
            row_idx,
            {"trimmed": 0, "split": 0, "rl_suppressed": 0, "rl_added": 0},
        )

    def _flush_current_doc_analytics(self, event_type: str = "document_reviewed") -> None:
        if self._analytics is None or not self._batch_rows:
            return
        row_idx = self._current_row
        an = self._analyses_by_row.get(row_idx)
        if an is None:
            return
        review_dur = max(0.0, round(time.perf_counter() - self._doc_opened_ts, 2))
        self._doc_opened_ts = time.perf_counter()
        st = self._stats_for(row_idx)

        final_spans = sum(1 for m in an.matches if m.approved and m.action == ActionType.REDACT_SPAN)
        final_sents = sum(1 for m in an.matches if m.approved and m.action == ActionType.DROP_SENTENCE)
        fp_rejected = sum(1 for m in an.matches if not m.manual and not m.approved)
        fn_manual = sum(1 for m in an.matches if m.manual and m.approved)
        ent_counts: dict[str, int] = {}
        for m in an.matches:
            if m.approved:
                ent_counts[m.entity_type] = ent_counts.get(m.entity_type, 0) + 1

        scanned_p = sum(1 for p in an.pages if p.is_scanned)
        dig_p = max(0, len(an.pages) - scanned_p)
        ext = an.input_path.suffix.lower()
        est_manual = estimate_manual_seconds(
            digital_pages=dig_p,
            scanned_pages=scanned_p,
            redacted_spans=final_spans,
            dropped_sentences=final_sents,
            transcribed_to_docx=ext in (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"),
        )
        self._analytics.record_event(
            AnalyticsEvent(
                event_type=event_type,
                session_id=self._session.id if self._session else "",
                doc_hash=hash_doc_id(an.input_path),
                file_ext=ext,
                page_count=len(an.pages),
                digital_pages=dig_p,
                scanned_pages=scanned_p,
                final_spans=final_spans,
                final_sentences=final_sents,
                user_rejected_auto=fp_rejected,
                user_added_manual=fn_manual,
                user_trimmed_partial=st["trimmed"],
                user_split_multiline=st["split"],
                rl_suppressed=st["rl_suppressed"],
                rl_added=st["rl_added"],
                entity_counts=ent_counts,
                review_duration_sec=review_dur,
                estimated_manual_sec=est_manual,
                actual_total_sec=review_dur,
                time_saved_sec=max(0.0, est_manual - review_dur),
            )
        )
        # Reset incremental counters after flushing so they aren't double-counted
        st["rl_suppressed"] = 0
        st["rl_added"] = 0

    @property
    def _current_row(self) -> int:
        return self._batch_rows[self._batch_pos]

    @property
    def _current_analysis(self) -> DocumentAnalysis:
        return self._analyses_by_row[self._current_row]

    def nativeEvent(self, eventType, message):  # type: ignore[override]
        handled = handle_win32_frameless_native_event(
            self,
            getattr(self, "_title_bar", None),
            eventType,
            message,
        )
        if handled is not None:
            return handled
        return super().nativeEvent(eventType, message)

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        self._title_bar = CustomTitleBar(
            self,
            brand_text="Doc Anonymizer",
            center_title=tr("Document Review"),
        )
        root.addWidget(self._title_bar)

        main_splitter = QSplitter(Qt.Orientation.Horizontal)

        # --- Pane 1: Left Documents Tray + Ergonomic Document Actions ---
        tray = QFrame()
        tray.setObjectName("sidebarFrame")
        tray.setMinimumWidth(225)
        tray.setMaximumWidth(290)
        tray_lay = QVBoxLayout(tray)
        tray_lay.setContentsMargins(10, 14, 10, 12)
        tray_lay.setSpacing(8)

        lbl_tray = QLabel(tr("DOCUMENTS"))
        lbl_tray.setStyleSheet("color: #94a3b8; font-size: 11px; font-weight: 700; padding: 2px 4px;")
        tray_lay.addWidget(lbl_tray)

        self._doc_tray = QListWidget()
        self._doc_tray.setObjectName("sidebarList")
        self._doc_tray.setIconSize(QSize(18, 18))
        self._doc_tray.currentRowChanged.connect(self._on_tray_doc_changed)
        tray_lay.addWidget(self._doc_tray, 1)

        # Batch / session-wide controls directly beneath the multi-document list
        batch_box = QFrame()
        batch_box.setObjectName("infoCard")
        batch_lay = QVBoxLayout(batch_box)
        batch_lay.setContentsMargins(10, 10, 10, 10)
        batch_lay.setSpacing(8)

        self._lbl_tray_progress = QLabel("")
        self._lbl_tray_progress.setStyleSheet("color: #94a3b8; font-size: 11px; font-weight: 600;")
        batch_lay.addWidget(self._lbl_tray_progress)

        self._btn_approve_all = QPushButton(tr("Approve All"))
        self._btn_approve_all.setMinimumHeight(34)
        self._btn_approve_all.setToolTip(tr("Approve all documents in this session at once"))
        self._btn_approve_all.clicked.connect(self._approve_all_documents)
        batch_lay.addWidget(self._btn_approve_all)

        # Unambiguous Export dropdown: choose This Document vs. All Approved Documents
        self._btn_export_menu = QPushButton(tr("Export (.zip)"))
        self._btn_export_menu.setMinimumHeight(34)
        self._btn_export_menu.setToolTip(tr("Export this document or all approved documents in the session"))
        self._export_menu = QMenu(self._btn_export_menu)
        self._act_export_this = self._export_menu.addAction(tr("Export This Document (.zip)"))
        self._act_export_this.triggered.connect(self._export_single_file)
        self._act_export_all_approved = self._export_menu.addAction(tr("Export All Approved (.zip)"))
        self._act_export_all_approved.triggered.connect(self._export_approved_session_zip)
        self._btn_export_menu.setMenu(self._export_menu)
        batch_lay.addWidget(self._btn_export_menu)

        tray_lay.addWidget(batch_box)
        main_splitter.addWidget(tray)

        # --- Pane 2: Center Document Preview + Per-Document Header Bar ---
        center_wrap = QWidget()
        center_lay = QVBoxLayout(center_wrap)
        center_lay.setContentsMargins(12, 10, 8, 6)
        center_lay.setSpacing(8)

        # Active-document header bar: filename on left; Undo/Redo, Search, Tips & Approve on right
        doc_hdr_card = QFrame()
        doc_hdr_card.setObjectName("infoCard")
        doc_hdr = QHBoxLayout(doc_hdr_card)
        doc_hdr.setContentsMargins(12, 8, 10, 8)
        doc_hdr.setSpacing(6)

        self._lbl_file = QLabel("")
        self._lbl_file.setStyleSheet("font-weight: 700; font-size: 14px;")
        self._lbl_file.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._lbl_file.setMinimumWidth(0)

        doc_hdr.addWidget(self._lbl_file, 1)

        self._btn_undo = QPushButton("↶")
        self._btn_undo.setObjectName("iconBtn")
        self._btn_undo.setFixedWidth(34)
        self._btn_undo.setToolTip(tr("Undo (Ctrl+Z)"))
        self._btn_undo.setEnabled(False)
        self._btn_undo.clicked.connect(self._undo)
        doc_hdr.addWidget(self._btn_undo)

        self._btn_redo = QPushButton("↷")
        self._btn_redo.setObjectName("iconBtn")
        self._btn_redo.setFixedWidth(34)
        self._btn_redo.setToolTip(tr("Redo (Ctrl+Y)"))
        self._btn_redo.setEnabled(False)
        self._btn_redo.clicked.connect(self._redo)
        doc_hdr.addWidget(self._btn_redo)

        self._btn_search_toggle = QPushButton("🔍")
        self._btn_search_toggle.setObjectName("iconBtn")
        self._btn_search_toggle.setFixedWidth(34)
        self._btn_search_toggle.setToolTip(tr("Find text in document (Ctrl+F)"))
        self._btn_search_toggle.clicked.connect(self._toggle_search_bar)
        doc_hdr.addWidget(self._btn_search_toggle)

        btn_info = QPushButton(tr("ⓘ  Tips && Legend"))
        btn_info.setObjectName("iconBtn")
        btn_info.setToolTip(tr("Show how to interact with highlights and color legend"))
        btn_info.clicked.connect(self._show_help_popup)
        doc_hdr.addWidget(btn_info)

        self._btn_approve_doc = QPushButton(tr("Approve"))
        self._btn_approve_doc.setObjectName("primaryBtn")
        self._btn_approve_doc.setMinimumHeight(34)
        self._btn_approve_doc.setMinimumWidth(116)
        self._btn_approve_doc.setToolTip(tr("Approve this document (Ctrl+Enter to approve and move to next)"))
        self._btn_approve_doc.clicked.connect(self._toggle_approve_current_doc)
        doc_hdr.addWidget(self._btn_approve_doc)

        center_lay.addWidget(doc_hdr_card)

        # Collapsible Quick Search bar (Ctrl+F)
        self._search_bar = QFrame()
        self._search_bar.setObjectName("infoCard")
        search_lay = QHBoxLayout(self._search_bar)
        search_lay.setContentsMargins(10, 6, 10, 6)
        search_lay.setSpacing(6)

        self._txt_search = QLineEdit()
        self._txt_search.setPlaceholderText(tr("Find text in document..."))
        self._txt_search.textChanged.connect(self._on_search_text_changed)
        self._txt_search.returnPressed.connect(self._search_next)
        search_lay.addWidget(self._txt_search, 1)

        self._lbl_search_count = QLabel("0")
        self._lbl_search_count.setObjectName("mutedLabel")
        self._lbl_search_count.setMinimumWidth(46)
        self._lbl_search_count.setAlignment(Qt.AlignmentFlag.AlignCenter)
        search_lay.addWidget(self._lbl_search_count)

        self._btn_search_prev = QPushButton("◀")
        self._btn_search_prev.setObjectName("iconBtn")
        self._btn_search_prev.setFixedWidth(28)
        self._btn_search_prev.setToolTip(tr("Previous match"))
        self._btn_search_prev.clicked.connect(self._search_prev)
        search_lay.addWidget(self._btn_search_prev)

        self._btn_search_next = QPushButton("▶")
        self._btn_search_next.setObjectName("iconBtn")
        self._btn_search_next.setFixedWidth(28)
        self._btn_search_next.setToolTip(tr("Next match"))
        self._btn_search_next.clicked.connect(self._search_next)
        search_lay.addWidget(self._btn_search_next)

        self._btn_hide_doc = QPushButton(tr("Hide in Document"))
        self._btn_hide_doc.setToolTip(tr("Anonymize all matches of this text in the current document"))
        self._btn_hide_doc.clicked.connect(self._hide_search_in_document)
        self._btn_hide_doc.setEnabled(False)
        search_lay.addWidget(self._btn_hide_doc)

        self._btn_hide_session = QPushButton(tr("Hide in Session"))
        self._btn_hide_session.setObjectName("primaryBtn")
        self._btn_hide_session.setToolTip(
            tr("Anonymize all matches across every document in this session and remember for this session")
        )
        self._btn_hide_session.clicked.connect(self._hide_search_in_session)
        self._btn_hide_session.setEnabled(False)
        search_lay.addWidget(self._btn_hide_session)

        btn_search_close = QPushButton("✕")
        btn_search_close.setObjectName("iconBtn")
        btn_search_close.setFixedWidth(28)
        btn_search_close.setToolTip(tr("Close search (Esc)"))
        btn_search_close.clicked.connect(self._close_search_bar)
        search_lay.addWidget(btn_search_close)

        self._search_bar.setVisible(False)
        center_lay.addWidget(self._search_bar)

        # Subtle read-only lock banner shown when the current document is Approved
        self._lock_banner = QFrame()
        self._lock_banner.setStyleSheet(
            "QFrame { background-color: #132a24; border: 1px solid #166534; border-radius: 6px; }"
        )
        lock_lay = QHBoxLayout(self._lock_banner)
        lock_lay.setContentsMargins(10, 5, 10, 5)
        lbl_lock = QLabel(
            tr("🔒 This document is approved and locked. Click '✓ Approved' to unlock and make changes.")
        )
        lbl_lock.setStyleSheet("color: #86efac; font-size: 12px; font-weight: 500; border: none; background: transparent;")
        lock_lay.addWidget(lbl_lock)
        lock_lay.addStretch(1)
        self._lock_banner.setVisible(False)
        center_lay.addWidget(self._lock_banner)

        # Per-page error banner with 1-click Retry (safe CPU mode) whenever 1+ pages failed OCR/detection
        self._page_error_banner = QFrame()
        self._page_error_banner.setStyleSheet(
            "QFrame { background-color: #2b1a12; border: 1px solid #b45309; border-radius: 6px; }"
        )
        perr_lay = QHBoxLayout(self._page_error_banner)
        perr_lay.setContentsMargins(10, 6, 10, 6)
        perr_lay.setSpacing(8)
        self._lbl_page_error = QLabel("")
        self._lbl_page_error.setStyleSheet(
            "color: #fcd34d; font-size: 12px; font-weight: 500; border: none; background: transparent;"
        )
        self._lbl_page_error.setWordWrap(True)
        self._btn_jump_failed = QPushButton(tr("Go to Failed Page"))
        self._btn_jump_failed.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_jump_failed.clicked.connect(self._jump_to_next_failed_page)
        self._btn_retry_page = QPushButton(tr("↻ Retry This Page"))
        self._btn_retry_page.setObjectName("primaryBtn")
        self._btn_retry_page.setToolTip(tr("Retry OCR on this page in safe CPU mode (150 DPI)"))
        self._btn_retry_page.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_retry_page.clicked.connect(lambda: self._start_page_retry([self._current_page]))
        self._btn_retry_all_failed = QPushButton(tr("↻ Retry All Failed"))
        self._btn_retry_all_failed.setToolTip(tr("Retry OCR on all failed pages in this document in safe CPU mode"))
        self._btn_retry_all_failed.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_retry_all_failed.clicked.connect(self._retry_all_failed_pages)
        perr_lay.addWidget(self._lbl_page_error, 1)
        perr_lay.addWidget(self._btn_jump_failed)
        perr_lay.addWidget(self._btn_retry_page)
        perr_lay.addWidget(self._btn_retry_all_failed)
        self._page_error_banner.setVisible(False)
        center_lay.addWidget(self._page_error_banner)

        # Inline progress banner shown while rotating & re-OCR'ing pages
        self._progress_frame = QFrame()
        self._progress_frame.setObjectName("infoCard")
        prog_lay = QHBoxLayout(self._progress_frame)
        prog_lay.setContentsMargins(10, 6, 10, 6)
        prog_lay.setSpacing(10)
        self._lbl_progress = QLabel("")
        self._lbl_progress.setStyleSheet("color: #cbd5e1; font-size: 12px; font-weight: 600;")
        self._progress_bar = QProgressBar()
        self._progress_bar.setRange(0, 100)
        self._progress_bar.setValue(0)
        self._progress_bar.setTextVisible(True)
        self._progress_bar.setFixedHeight(16)
        self._progress_bar.setMinimumWidth(180)
        prog_lay.addWidget(self._lbl_progress, 1)
        prog_lay.addWidget(self._progress_bar)
        self._progress_frame.setVisible(False)
        center_lay.addWidget(self._progress_frame)

        # Scrollable canvas
        self._canvas = InteractivePageCanvas()
        self._canvas.match_selected.connect(self._on_canvas_match_selected)
        self._canvas.match_context_menu.connect(self._on_canvas_context_menu)
        self._canvas.box_drawn.connect(self._on_canvas_box_drawn)
        self._canvas.box_modified.connect(self._on_canvas_box_modified)

        self._canvas_scroll = QScrollArea()
        self._canvas_scroll.setWidgetResizable(False)
        self._canvas_scroll.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._canvas_scroll.setWidget(self._canvas)
        self._canvas_scroll.viewport().installEventFilter(self)
        center_lay.addWidget(self._canvas_scroll, 1)

        # Bottom of Document Preview: Page nav + Rotate menu + Zoom + Fit Width + Preview Solid Black Boxes
        doc_bottom = QHBoxLayout()
        doc_bottom.setSpacing(6)
        self._btn_prev_page = QPushButton("◀")
        self._btn_next_page = QPushButton("▶")
        self._lbl_page = QLabel("")
        self._lbl_page.setObjectName("mutedLabel")
        self._btn_prev_page.clicked.connect(self._prev_page)
        self._btn_next_page.clicked.connect(self._next_page)

        self._btn_rotate_page = QPushButton(tr("↻ Rotate"))
        self._btn_rotate_page.setToolTip(tr("Rotate this page or all pages 90° clockwise and re-scan text"))
        self._rotate_menu = QMenu(self._btn_rotate_page)
        self._act_rotate_this = self._rotate_menu.addAction(tr("Rotate This Page (+90°)"))
        self._act_rotate_this.triggered.connect(self._rotate_current_page)
        self._act_rotate_all = self._rotate_menu.addAction(tr("Rotate All Pages (+90°)"))
        self._act_rotate_all.triggered.connect(self._rotate_all_pages)
        self._btn_rotate_page.setMenu(self._rotate_menu)

        doc_bottom.addWidget(self._btn_prev_page)
        doc_bottom.addWidget(self._lbl_page)
        doc_bottom.addWidget(self._btn_next_page)
        doc_bottom.addWidget(self._btn_rotate_page)
        doc_bottom.addStretch(1)

        doc_bottom.addWidget(QLabel(tr("Zoom:")))
        self._cmb_zoom = QComboBox()
        for label, dpi in [("75%", 80), ("100%", 105), ("125%", 130), ("150%", 160), ("180%", 190), ("220%", 230)]:
            self._cmb_zoom.addItem(label, dpi)
        self._cmb_zoom.setCurrentIndex(1)
        self._cmb_zoom.currentIndexChanged.connect(self._on_zoom_changed)
        doc_bottom.addWidget(self._cmb_zoom)

        self._btn_fit_width = QPushButton(tr("Fit Width"))
        self._btn_fit_width.setCheckable(True)
        self._btn_fit_width.setToolTip(tr("Automatically fit page width to the preview area (or use Ctrl+Scroll)"))
        self._btn_fit_width.toggled.connect(self._on_fit_width_toggled)
        doc_bottom.addWidget(self._btn_fit_width)

        doc_bottom.addSpacing(8)
        self._chk_preview_black = QCheckBox(tr("Preview Solid Black Boxes"))
        self._chk_preview_black.toggled.connect(self._canvas_preview_toggled)
        doc_bottom.addWidget(self._chk_preview_black)
        center_lay.addLayout(doc_bottom)

        main_splitter.addWidget(center_wrap)

        # --- Pane 3: Right Detections Panel ---
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(8, 10, 12, 6)
        right_layout.setSpacing(8)

        self._lbl_counts = QLabel("")
        self._lbl_counts.setObjectName("mutedLabel")
        right_layout.addWidget(self._lbl_counts)

        right_tabs = QTabWidget()

        det_tab = QWidget()
        det_lay = QVBoxLayout(det_tab)
        det_lay.setContentsMargins(6, 6, 6, 6)
        det_lay.setSpacing(8)

        # 5 clean columns: Anonymize | Text | Type | Coverage | (inline Delete icon)
        self._table = QTableWidget(0, 5)
        style_clean_table(self._table)
        self._table.setHorizontalHeaderLabels([tr("Anonymize"), tr("Text"), tr("Type"), tr("Coverage"), ""])
        self._table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self._table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self._table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self._table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        self._table.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeMode.Fixed)
        self._table.setColumnWidth(4, 38)
        self._table.itemSelectionChanged.connect(self._on_table_selection_changed)
        self._table.itemChanged.connect(self._on_table_item_changed)
        self._table.cellDoubleClicked.connect(self._on_table_double_clicked)
        self._table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self._table.customContextMenuRequested.connect(self._on_table_context_menu)
        det_lay.addWidget(self._table, 1)

        # Only simple page-level bulk buttons (Toggle / Trim / Delete moved to double-click, right-click & inline icon!)
        quick_btns = QHBoxLayout()
        self._btn_approve_all_page = QPushButton(tr("Anonymize All on Page"))
        self._btn_reject_all_page = QPushButton(tr("Keep All on Page"))
        self._btn_approve_all_page.clicked.connect(lambda: self._bulk_set_page_approval(True))
        self._btn_reject_all_page.clicked.connect(lambda: self._bulk_set_page_approval(False))
        quick_btns.addWidget(self._btn_approve_all_page)
        quick_btns.addWidget(self._btn_reject_all_page)
        quick_btns.addStretch(1)
        det_lay.addLayout(quick_btns)

        right_tabs.addTab(det_tab, tr("Items on Page"))

        # Anonymized Text tab with 1-click Copy Page / Copy Full Document buttons
        anon_tab = QWidget()
        anon_lay = QVBoxLayout(anon_tab)
        anon_lay.setContentsMargins(6, 6, 6, 6)
        anon_lay.setSpacing(6)

        copy_bar = QHBoxLayout()
        copy_bar.setSpacing(6)
        self._btn_copy_page = QPushButton(tr("Copy Page"))
        self._btn_copy_page.setToolTip(tr("Copy anonymized text from this page to clipboard"))
        self._btn_copy_page.clicked.connect(self._copy_current_page_text)
        copy_bar.addWidget(self._btn_copy_page)

        self._btn_copy_doc = QPushButton(tr("Copy Full Document"))
        self._btn_copy_doc.setObjectName("primaryBtn")
        self._btn_copy_doc.setToolTip(tr("Copy anonymized text from all pages of this document to clipboard"))
        self._btn_copy_doc.clicked.connect(self._copy_full_document_text)
        copy_bar.addWidget(self._btn_copy_doc)
        copy_bar.addStretch(1)
        anon_lay.addLayout(copy_bar)

        self._txt_md_preview = QPlainTextEdit()
        self._txt_md_preview.setReadOnly(True)
        anon_lay.addWidget(self._txt_md_preview, 1)
        right_tabs.addTab(anon_tab, tr("Anonymized Text"))

        right_layout.addWidget(right_tabs, 1)

        main_splitter.addWidget(right_panel)
        main_splitter.setSizes([245, 735, 400])
        root.addWidget(main_splitter, 1)

    # ------------------------------------------------------------------
    # Left Document Tray & Workflow Status
    # ------------------------------------------------------------------

    def _populate_doc_tray(self) -> None:
        self._doc_tray.blockSignals(True)
        if self._doc_tray.count() != len(self._batch_rows):
            self._doc_tray.clear()
            for pos, row_idx in enumerate(self._batch_rows):
                an = self._analyses_by_row[row_idx]
                is_final = row_idx in self._approved_rows
                item = QListWidgetItem(an.input_path.name)
                item.setIcon(self._icon_approved if is_final else self._icon_pending)
                item.setToolTip(
                    f"{an.input_path.name} — {tr('Approved') if is_final else tr('Pending review')}"
                )
                item.setData(Qt.ItemDataRole.UserRole, pos)
                self._doc_tray.addItem(item)
        else:
            for pos, row_idx in enumerate(self._batch_rows):
                item = self._doc_tray.item(pos)
                if item is None:
                    continue
                an = self._analyses_by_row[row_idx]
                is_final = row_idx in self._approved_rows
                item.setIcon(self._icon_approved if is_final else self._icon_pending)
                item.setToolTip(
                    f"{an.input_path.name} — {tr('Approved') if is_final else tr('Pending review')}"
                )
        self._doc_tray.setCurrentRow(self._batch_pos)
        self._doc_tray.blockSignals(False)

        total = len(self._batch_rows)
        done = len(self._approved_rows)
        self._lbl_tray_progress.setText(tr("{done} of {total} ready for export", done=done, total=total))

    def _on_tray_doc_changed(self, pos: int) -> None:
        if self._is_rotating():
            self._doc_tray.blockSignals(True)
            self._doc_tray.setCurrentRow(self._batch_pos)
            self._doc_tray.blockSignals(False)
            return
        if 0 <= pos < len(self._batch_rows) and pos != self._batch_pos:
            self._flush_current_doc_analytics(event_type="document_reviewed")
            self._batch_pos = pos
            self._load_current_file(propagate_rl=True)

    def _show_help_popup(self) -> None:
        QMessageBox.information(
            self,
            tr("Review Tips & Color Legend"),
            tr(
                "<b>How to review a document:</b><br>"
                "• <b>Click</b> any highlight to select it and show its corner resize handles.<br>"
                "• <b>Drag a selected box</b> to move it, or <b>drag its corner handles</b> to resize it.<br>"
                "• <b>Right-click</b> any highlight to keep it visible, anonymize only part of it, split lines, or delete.<br>"
                "• <b>Click &amp; drag</b> on empty page area to draw a new anonymization box.<br>"
                "• <b>Approved documents are locked</b> — click <i>✓ Approved</i> again to unlock and edit.<br><br>"
                "<b>Useful shortcuts:</b><br>"
                "• <b>Ctrl+Z / Ctrl+Y</b> — Undo / Redo<br>"
                "• <b>Ctrl+F</b> — Find text &amp; hide all occurrences<br>"
                "• <b>Ctrl+Scroll</b> — Zoom in / out<br>"
                "• <b>← / →</b> — Previous / Next page<br>"
                "• <b>Delete</b> — Delete selected manual box<br>"
                "• <b>Ctrl+Enter</b> — Approve document &amp; jump to next unapproved<br><br>"
                "<b>Highlight colors:</b><br>"
                "<span style='color:#60a5fa;'>■ Blue</span> — Personal information<br>"
                "<span style='color:#f87171;'>■ Red</span> — Full sentence rule<br>"
                "<span style='color:#2dd4bf;'>■ Teal</span> — Logo / screenshot visual match<br>"
                "<span style='color:#38bdf8;'>■ Sky Blue</span> — Added by you / learned pattern<br>"
                "<span style='color:#94a3b8;'>□ Dashed Gray</span> — Kept visible (will not be hidden)"
            ),
        )

    def _show_toast(self, _message: str) -> None:
        return None

    # ------------------------------------------------------------------
    # Loading & rendering
    # ------------------------------------------------------------------

    def _sync_open_doc_rotations(self) -> None:
        if self._open_doc is None:
            return
        with PYMUPDF_LOCK:
            for page_info in self._current_analysis.pages:
                idx = page_info.page_index
                if 0 <= idx < self._open_doc.page_count:
                    base_rot = self._base_page_rotations.get(idx, 0)
                    extra_rot = int(getattr(page_info, "rotation", 0)) % 360
                    self._open_doc[idx].set_rotation((base_rot + extra_rot) % 360)

    def _get_or_open_doc(self, row_idx: int, input_path: Path) -> fitz.Document:
        doc = self._doc_cache.get(row_idx)
        if doc is not None:
            return doc

        # Evict oldest cached document if we exceed the bounded cache size
        while len(self._doc_cache) >= self._max_cached_docs:
            oldest_row = next(iter(self._doc_cache))
            if oldest_row == row_idx:
                break
            old_doc = self._doc_cache.pop(oldest_row)
            self._base_rotations_by_row.pop(oldest_row, None)
            try:
                with PYMUPDF_LOCK:
                    old_doc.close()
            except Exception:
                pass

        with PYMUPDF_LOCK:
            doc = open_as_pdf_document(input_path)
            self._doc_cache[row_idx] = doc
            self._base_rotations_by_row[row_idx] = {i: int(doc[i].rotation) for i in range(doc.page_count)}
        return doc

    def _load_current_file(self, propagate_rl: bool = True) -> None:
        row_idx = self._current_row
        analysis = self._current_analysis
        self._doc_opened_ts = time.perf_counter()

        # Only propagate global RL if feedback actually changed AND this document is not approved/locked.
        cur_rl_ver = int(getattr(self._pipeline.feedback_learner, "version", 0))
        if (
            propagate_rl
            and not self._is_current_doc_locked()
            and self._applied_rl_version_by_row.get(row_idx) != cur_rl_ver
        ):
            suppressed, added = self._pipeline.apply_feedback_to_analysis(analysis)
            self._applied_rl_version_by_row[row_idx] = cur_rl_ver
            if suppressed or added:
                st = self._stats_for(row_idx)
                st["rl_suppressed"] += suppressed
                st["rl_added"] += added

        self._open_doc = self._get_or_open_doc(row_idx, analysis.input_path)
        self._base_page_rotations = self._base_rotations_by_row.get(row_idx, {})
        self._sync_open_doc_rotations()

        self._current_page = 0
        self._selected_match_id = None
        fname = analysis.input_path.name
        fm = QFontMetrics(self._lbl_file.font())
        avail_w = max(220, self._lbl_file.width() - 8)
        self._lbl_file.setText(fm.elidedText(fname, Qt.TextElideMode.ElideMiddle, avail_w))
        self._lbl_file.setToolTip(fname)
        self._title_bar.set_center_title(tr("Document Review  •  {fname}", fname=fname))

        if self._fit_width_mode:
            self._apply_fit_width_dpi(rerender=False)

        self._update_undo_buttons()
        self._update_workflow_buttons()
        if self._search_bar.isVisible() and self._txt_search.text().strip():
            self._recompute_search_hits(jump=False)
        else:
            self._search_hits = []
            self._search_cursor = -1
        self._render_page_and_table()

    def _update_workflow_buttons(self) -> None:
        locked = self._is_current_doc_locked()
        busy = self._is_rotating()

        if locked:
            self._btn_approve_doc.setText(tr("✓ Approved"))
            self._btn_approve_doc.setObjectName("successBtn")
            self._btn_approve_doc.setToolTip(tr("Approved (locked for editing) — click to unlock and make changes"))
        else:
            self._btn_approve_doc.setText(tr("Approve"))
            self._btn_approve_doc.setObjectName("primaryBtn")
            self._btn_approve_doc.setToolTip(tr("Approve this document (Ctrl+Enter to approve and move to next)"))
        self._btn_approve_doc.setEnabled(not busy)
        self._btn_approve_doc.style().unpolish(self._btn_approve_doc)
        self._btn_approve_doc.style().polish(self._btn_approve_doc)

        self._lock_banner.setVisible(locked)
        self._canvas.set_read_only(locked or busy)
        self._btn_rotate_page.setEnabled(not locked and not busy)
        self._btn_approve_all_page.setEnabled(not locked and not busy)
        self._btn_reject_all_page.setEnabled(not locked and not busy)
        self._doc_tray.setEnabled(not busy)
        self._update_undo_buttons()
        self._update_search_hide_buttons()

        approved_cnt = len(self._approved_rows)
        total_cnt = len(self._batch_rows)
        all_done = total_cnt > 0 and approved_cnt >= total_cnt
        self._btn_approve_all.setEnabled(not all_done and not busy)
        self._btn_approve_all.setText(tr("All Approved ✓") if all_done else tr("Approve All"))

        if approved_cnt > 0:
            self._act_export_all_approved.setText(tr("Export All Approved ({n}) (.zip)", n=approved_cnt))
            self._act_export_all_approved.setEnabled(self._on_finish_export_zip is not None and not busy)
        else:
            self._act_export_all_approved.setText(tr("Export All Approved (none approved yet)"))
            self._act_export_all_approved.setEnabled(False)

        self._populate_doc_tray()

    def _update_search_hide_buttons(self) -> None:
        query = self._txt_search.text().strip()
        locked = self._is_current_doc_locked()
        busy = self._is_rotating()
        has_unlocked_in_session = any(r not in self._approved_rows for r in self._batch_rows)
        self._btn_hide_doc.setEnabled(bool(self._search_hits) and not locked and not busy)
        self._btn_hide_session.setEnabled(bool(query) and has_unlocked_in_session and not busy)

    def _render_page_and_table(self) -> None:
        assert self._open_doc is not None
        analysis = self._current_analysis
        total_pages = len(analysis.pages)
        page_info = analysis.pages[self._current_page]
        locked = self._is_current_doc_locked()
        busy = self._is_rotating()

        self._lbl_page.setText(tr("Page {cur} / {total}", cur=self._current_page + 1, total=total_pages))
        self._btn_prev_page.setVisible(total_pages > 1)
        self._btn_next_page.setVisible(total_pages > 1)
        self._btn_prev_page.setEnabled(self._current_page > 0 and not busy)
        self._btn_next_page.setEnabled(self._current_page + 1 < total_pages and not busy)
        self._act_rotate_all.setText(tr("Rotate All Pages ({n}) (+90°)", n=total_pages))
        self._act_rotate_all.setEnabled(total_pages > 1)

        extra_rot = int(getattr(page_info, "rotation", 0)) % 360
        cache_key = (self._current_row, self._current_page, self._zoom_dpi, extra_rot)
        pm = self._pixmap_cache.get(cache_key)
        if pm is None:
            try:
                with PYMUPDF_LOCK:
                    pdf_page = self._open_doc[self._current_page]
                    pix = pdf_page.get_pixmap(dpi=self._zoom_dpi, alpha=False)
                    qimg = QImage(pix.samples, pix.width, pix.height, pix.stride, QImage.Format.Format_RGB888)
                    pm = QPixmap.fromImage(qimg.copy())
            except Exception:
                # Fallback placeholder if a corrupted PDF page cannot be rasterized
                pm = QPixmap(600, 800)
                pm.fill(QColor("#1e293b"))
            if len(self._pixmap_cache) >= self._max_cached_pixmaps:
                self._pixmap_cache.pop(next(iter(self._pixmap_cache)))
            self._pixmap_cache[cache_key] = pm

        self._update_page_error_banner()

        page_matches = [m for m in analysis.matches if m.page_index == self._current_page]
        self._canvas.set_page_data(
            pixmap=pm,
            page_w=page_info.width,
            page_h=page_info.height,
            matches=page_matches,
            selected_id=self._selected_match_id,
            preview_black=self._chk_preview_black.isChecked(),
            read_only=locked or busy,
        )
        self._sync_canvas_search_highlights()

        # Populate detections table
        self._table.blockSignals(True)
        self._table.setRowCount(0)
        for row_idx, m in enumerate(page_matches):
            self._table.insertRow(row_idx)

            chk_item = QTableWidgetItem()
            if locked or busy:
                chk_item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
            else:
                chk_item.setFlags(
                    Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
                )
            chk_item.setCheckState(Qt.CheckState.Checked if m.approved else Qt.CheckState.Unchecked)
            chk_item.setData(Qt.ItemDataRole.UserRole, m.id)
            self._table.setItem(row_idx, 0, chk_item)

            snippet = localize_matched_text(m.matched_text).replace("\n", " ")
            if len(snippet) > 65:
                snippet = snippet[:62] + "..."
            item_txt = QTableWidgetItem(snippet)
            item_txt.setData(Qt.ItemDataRole.UserRole, m.id)
            if not m.approved:
                item_txt.setForeground(QColor("#94a3b8"))
            self._table.setItem(row_idx, 1, item_txt)

            src_item = QTableWidgetItem(localize_rule_name(m.rule_name))
            if m.source in ("learned_rl", "manual"):
                src_item.setForeground(QColor("#38bdf8"))
            self._table.setItem(row_idx, 2, src_item)

            cov_label = tr("Whole Sentence") if m.action == ActionType.DROP_SENTENCE else tr("Word / Phrase")
            self._table.setItem(row_idx, 3, QTableWidgetItem(cov_label))

            # Inline delete icon button for manual items (disabled when document is approved/locked)
            if m.manual:
                btn_del = QPushButton("")
                btn_del.setObjectName("iconBtn")
                btn_del.setIcon(self._icon_trash)
                btn_del.setIconSize(QSize(15, 15))
                btn_del.setEnabled(not locked and not busy)
                btn_del.setCursor(
                    Qt.CursorShape.ArrowCursor if (locked or busy) else Qt.CursorShape.PointingHandCursor
                )
                btn_del.setToolTip(
                    tr("Unlock document to delete") if locked else tr("Delete this manual box")
                )
                btn_del.clicked.connect(
                    lambda _=False, mid=m.id: QTimer.singleShot(0, lambda m_id=mid: self._delete_manual_by_id(m_id))
                )
                self._table.setCellWidget(row_idx, 4, btn_del)
            else:
                self._table.setItem(row_idx, 4, QTableWidgetItem(""))

            if m.id == self._selected_match_id:
                self._table.selectRow(row_idx)
        self._table.blockSignals(False)

        approved_total = sum(1 for m in analysis.matches if m.approved)
        kept_total = sum(1 for m in analysis.matches if not m.approved)
        self._lbl_counts.setText(
            tr(
                "<b>{approved}</b> anonymized  •  <b>{kept}</b> kept visible",
                approved=approved_total,
                kept=kept_total,
            )
        )

        from app.core.exporter_text import anonymize_text_with_tokens

        anon_text = anonymize_text_with_tokens(page_info.text, page_matches)
        self._txt_md_preview.setPlainText(anon_text)

    # ------------------------------------------------------------------
    # Undo / Redo (Per-Document)
    # ------------------------------------------------------------------

    def _capture_snapshot(self) -> tuple[list[PageContent], list[DetectionMatch], Optional[str]]:
        an = self._current_analysis
        return (
            [p.model_copy(deep=True) for p in an.pages],
            [m.model_copy(deep=True) for m in an.matches],
            self._selected_match_id,
        )

    def _push_undo_snapshot(self) -> None:
        row_idx = self._current_row
        stack = self._undo_stacks.setdefault(row_idx, [])
        stack.append(self._capture_snapshot())
        if len(stack) > self._max_undo_depth:
            del stack[:-self._max_undo_depth]
        self._redo_stacks[row_idx] = []
        self._update_undo_buttons()

    def _update_undo_buttons(self) -> None:
        row_idx = self._current_row
        can_edit = not self._is_current_doc_locked() and not self._is_rotating()
        self._btn_undo.setEnabled(can_edit and bool(self._undo_stacks.get(row_idx)))
        self._btn_redo.setEnabled(can_edit and bool(self._redo_stacks.get(row_idx)))

    def _undo(self) -> None:
        if self._is_current_doc_locked() or self._is_rotating():
            return
        row_idx = self._current_row
        stack = self._undo_stacks.get(row_idx)
        if not stack:
            return
        self._redo_stacks.setdefault(row_idx, []).append(self._capture_snapshot())
        pages, matches, sel_id = stack.pop()
        self._current_analysis.pages = pages
        self._current_analysis.matches = matches
        self._selected_match_id = sel_id
        self._sync_open_doc_rotations()
        self._update_undo_buttons()
        self._on_learning_updated()
        self._render_page_and_table()

    def _redo(self) -> None:
        if self._is_current_doc_locked() or self._is_rotating():
            return
        row_idx = self._current_row
        stack = self._redo_stacks.get(row_idx)
        if not stack:
            return
        self._undo_stacks.setdefault(row_idx, []).append(self._capture_snapshot())
        pages, matches, sel_id = stack.pop()
        self._current_analysis.pages = pages
        self._current_analysis.matches = matches
        self._selected_match_id = sel_id
        self._sync_open_doc_rotations()
        self._update_undo_buttons()
        self._on_learning_updated()
        self._render_page_and_table()

    # ------------------------------------------------------------------
    # Quick Search & "Hide All Occurrences" (Ctrl+F)
    # ------------------------------------------------------------------

    def _toggle_search_bar(self) -> None:
        if self._search_bar.isVisible():
            self._close_search_bar()
        else:
            self._open_search_bar()

    def _open_search_bar(self) -> None:
        self._search_bar.setVisible(True)
        self._txt_search.setFocus()
        self._txt_search.selectAll()
        if self._txt_search.text().strip():
            self._recompute_search_hits(jump=True)

    def _close_search_bar(self) -> None:
        self._search_bar.setVisible(False)
        self._search_hits = []
        self._search_cursor = -1
        self._canvas.set_search_highlights([], -1)
        self._canvas.setFocus()

    def _find_occurrences_in_analysis(
        self,
        an: DocumentAnalysis,
        query: str,
    ) -> list[tuple[int, int, int, list[BoundingBox], str]]:
        q = query.strip()
        if not q:
            return []
        pattern = re.compile(re.escape(q), re.IGNORECASE)
        hits: list[tuple[int, int, int, list[BoundingBox], str]] = []
        for page in an.pages:
            for m in pattern.finditer(page.text):
                sc, ec = m.start(), m.end()
                boxes = collect_bboxes_for_span(page.words, sc, ec)
                if boxes:
                    hits.append((page.page_index, sc, ec, boxes, m.group(0)))
        return hits

    def _on_search_text_changed(self, _text: str) -> None:
        self._recompute_search_hits(jump=True)

    def _recompute_search_hits(self, jump: bool = True) -> None:
        query = self._txt_search.text().strip()
        self._search_hits = self._find_occurrences_in_analysis(self._current_analysis, query)
        total = len(self._search_hits)
        self._update_search_hide_buttons()

        if total == 0:
            self._search_cursor = -1
            self._lbl_search_count.setText("0")
            self._canvas.set_search_highlights([], -1)
            return

        # Prefer first hit on the current page if available
        start_idx = 0
        for idx, hit in enumerate(self._search_hits):
            if hit[0] == self._current_page:
                start_idx = idx
                break
        self._search_cursor = start_idx
        self._update_search_count_label()
        if jump:
            self._jump_to_search_hit(self._search_cursor)
        else:
            self._sync_canvas_search_highlights()

    def _update_search_count_label(self) -> None:
        total = len(self._search_hits)
        if total == 0 or self._search_cursor < 0:
            self._lbl_search_count.setText("0")
        else:
            self._lbl_search_count.setText(f"{self._search_cursor + 1} / {total}")

    def _sync_canvas_search_highlights(self) -> None:
        if not self._search_hits:
            self._canvas.set_search_highlights([], -1)
            return
        page_boxes: list[BoundingBox] = []
        active_box_idx = -1
        for hi, hit in enumerate(self._search_hits):
            p_idx, _sc, _ec, boxes, _txt = hit
            if p_idx != self._current_page:
                continue
            for bi, b in enumerate(boxes):
                if hi == self._search_cursor and bi == 0:
                    active_box_idx = len(page_boxes)
                page_boxes.append(b)
        self._canvas.set_search_highlights(page_boxes, active_box_idx)

    def _jump_to_search_hit(self, hit_idx: int) -> None:
        if not (0 <= hit_idx < len(self._search_hits)):
            return
        self._search_cursor = hit_idx
        self._update_search_count_label()
        p_idx, _sc, _ec, boxes, _txt = self._search_hits[hit_idx]
        if p_idx != self._current_page:
            self._current_page = p_idx
            self._selected_match_id = None
            self._render_page_and_table()
        else:
            self._sync_canvas_search_highlights()

        if boxes:
            pt = self._canvas.box_center_widget_pos(boxes[0])
            if pt is not None:
                self._canvas_scroll.ensureVisible(pt.x(), pt.y(), 120, 120)

    def _search_next(self) -> None:
        if not self._search_hits:
            return
        self._jump_to_search_hit((self._search_cursor + 1) % len(self._search_hits))

    def _search_prev(self) -> None:
        if not self._search_hits:
            return
        self._jump_to_search_hit((self._search_cursor - 1) % len(self._search_hits))

    def _apply_search_hide_to_analysis(self, an: DocumentAnalysis, query: str) -> int:
        hits = self._find_occurrences_in_analysis(an, query)
        added = 0
        for p_idx, sc, ec, boxes, matched_text in hits:
            already_hidden = any(
                m.page_index == p_idx
                and m.approved
                and m.end_char > m.start_char
                and m.start_char <= sc
                and ec <= m.end_char
                for m in an.matches
            )
            if already_hidden:
                continue
            an.matches.append(
                DetectionMatch(
                    page_index=p_idx,
                    start_char=sc,
                    end_char=ec,
                    entity_type="MANUAL_SPAN",
                    source="manual",
                    rule_name="Search Redaction",
                    action=ActionType.REDACT_SPAN,
                    score=1.0,
                    bboxes=list(boxes),
                    approved=True,
                    manual=True,
                    matched_text=matched_text,
                )
            )
            added += 1
        if added:
            an.matches.sort(key=lambda m: (m.page_index, m.start_char))
        return added

    def _hide_search_in_document(self) -> None:
        if self._is_current_doc_locked() or self._is_rotating():
            return
        query = self._txt_search.text().strip()
        if not query:
            return
        self._push_undo_snapshot()
        added = self._apply_search_hide_to_analysis(self._current_analysis, query)
        if added > 0:
            self._on_learning_updated()
            self._render_page_and_table()

    def _hide_search_in_session(self) -> None:
        if self._is_rotating():
            return
        query = self._txt_search.text().strip()
        if not query:
            return
        unlocked_rows = [r for r in self._batch_rows if r not in self._approved_rows]
        if not unlocked_rows:
            return
        if not self._is_current_doc_locked():
            self._push_undo_snapshot()
        total_added = 0
        for r_idx in unlocked_rows:
            an = self._analyses_by_row.get(r_idx)
            if an is not None:
                total_added += self._apply_search_hide_to_analysis(an, query)
        if self._session is not None:
            add_local_phrase_rule(
                self._session,
                name=f"Local: {query[:32]}",
                phrase=query,
                action=ActionType.REDACT_SPAN,
            )
        if total_added > 0 or self._session is not None:
            self._on_learning_updated()
            self._render_page_and_table()

    # ------------------------------------------------------------------
    # Interactive editing & scoped learning
    # ------------------------------------------------------------------

    def _find_match_by_id(self, match_id: str) -> Optional[DetectionMatch]:
        for m in self._current_analysis.matches:
            if m.id == match_id:
                return m
        return None

    def _scroll_to_match(self, match_id: str, pulse: bool = True) -> None:
        pt = self._canvas.match_center_widget_pos(match_id)
        if pt is not None:
            self._canvas_scroll.ensureVisible(pt.x(), pt.y(), 120, 120)
        if pulse:
            self._canvas.pulse_match(match_id)

    def _on_canvas_box_modified(self, match_id: str, bbox_idx: int, new_box: BoundingBox) -> None:
        if self._is_current_doc_locked() or self._is_rotating():
            return
        m = self._find_match_by_id(match_id)
        if m is None or not (0 <= bbox_idx < len(m.bboxes)):
            return
        self._push_undo_snapshot()
        m.bboxes[bbox_idx] = new_box
        if len(m.bboxes) == 1 and m.entity_type != "MANUAL_VISUAL":
            page_info = self._current_analysis.pages[m.page_index]
            extracted, sc, ec, _ = extract_text_under_box(page_info, new_box)
            if extracted:
                m.matched_text = extracted
                m.start_char = sc
                m.end_char = ec
        self._selected_match_id = match_id
        self._on_learning_updated()
        self._render_page_and_table()

    def _on_canvas_match_selected(self, match_id: str) -> None:
        """Select a highlight box on click (revealing resize handles) and sync table row without opening dialogs."""
        self._selected_match_id = match_id or None
        self._canvas.set_selected_id(self._selected_match_id)

        self._table.blockSignals(True)
        if not self._selected_match_id:
            self._table.clearSelection()
        else:
            for row_idx in range(self._table.rowCount()):
                item = self._table.item(row_idx, 1)
                if item is not None and item.data(Qt.ItemDataRole.UserRole) == self._selected_match_id:
                    self._table.selectRow(row_idx)
                    self._table.scrollToItem(item)
                    break
        self._table.blockSignals(False)

    def _on_canvas_context_menu(self, match_id: str, global_pos: QPoint) -> None:
        m = self._find_match_by_id(match_id)
        if m is None:
            return
        self._selected_match_id = match_id
        self._canvas.set_selected_id(match_id)

        menu = QMenu(self)
        if self._is_current_doc_locked() or self._is_rotating():
            act_locked = menu.addAction(tr("🔒 Approved — click '✓ Approved' to unlock and edit"))
            act_locked.setEnabled(False)
            menu.exec(global_pos)
            return

        act_toggle = menu.addAction(tr("Keep Visible...") if m.approved else tr("Anonymize"))
        act_partial = None
        if m.matched_text.strip() and len(m.matched_text.strip()) > 2:
            act_partial = menu.addAction(tr("Anonymize Only Part of This..."))
        act_split = None
        if len(m.bboxes) > 1:
            act_split = menu.addAction(tr("Split Into {n} Separate Lines", n=len(m.bboxes)))
        act_delete = None
        if m.manual:
            menu.addSeparator()
            act_delete = menu.addAction(tr("Delete Manual Box"))

        chosen = menu.exec(global_pos)
        if chosen is None:
            return
        if chosen == act_toggle:
            self._set_match_approval(match_id, not m.approved)
        elif chosen == act_partial:
            self._edit_partial_match(match_id)
        elif chosen == act_split:
            self._split_multiline_match(match_id)
        elif chosen == act_delete:
            self._delete_manual_by_id(match_id)

    def _on_table_context_menu(self, pos: QPoint) -> None:
        row = self._table.rowAt(pos.y())
        if row < 0:
            return
        item = self._table.item(row, 1)
        if item is None:
            return
        mid = item.data(Qt.ItemDataRole.UserRole)
        if mid:
            self._on_canvas_context_menu(mid, self._table.viewport().mapToGlobal(pos))

    def _on_table_double_clicked(self, row: int, col: int) -> None:
        if self._is_current_doc_locked() or self._is_rotating():
            return
        if col == 0 or col == 4:
            return
        item = self._table.item(row, 1)
        if item is None:
            return
        mid = item.data(Qt.ItemDataRole.UserRole)
        if mid:
            self._edit_partial_match(mid)

    def _edit_partial_match(self, match_id: str) -> None:
        if self._is_current_doc_locked() or self._is_rotating():
            return
        m = self._find_match_by_id(match_id)
        if m is None or not m.matched_text.strip():
            return

        dlg = EditPartialSpanDialog(m.matched_text, parent=self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return

        rel_s, rel_e = dlg.selection_range
        page_info = self._current_analysis.pages[m.page_index]
        new_start = m.start_char + rel_s
        new_end = m.start_char + rel_e
        trimmed_text = m.matched_text[rel_s:rel_e].strip()
        new_boxes = collect_bboxes_for_span(page_info.words, new_start, new_end) or list(m.bboxes)

        self._push_undo_snapshot()
        m.approved = False
        sub_match = DetectionMatch(
            page_index=m.page_index,
            start_char=new_start,
            end_char=new_end,
            entity_type=m.entity_type,
            source="manual",
            rule_name="Trimmed Selection",
            action=ActionType.REDACT_SPAN,
            score=1.0,
            bboxes=new_boxes,
            approved=True,
            manual=True,
            matched_text=trimmed_text,
        )
        self._current_analysis.matches.append(sub_match)
        self._selected_match_id = sub_match.id
        self._stats_for(self._current_row)["trimmed"] += 1

        if dlg.learn_trimmed and trimmed_text and self._session is not None:
            add_local_phrase_rule(
                self._session,
                name=f"Local: {trimmed_text[:32]}",
                phrase=trimmed_text,
                action=ActionType.REDACT_SPAN,
            )
            self._show_toast(
                tr(
                    "Anonymized only \"{snippet}\" and saved for this session.",
                    snippet=trimmed_text[:55],
                )
            )
            self._on_learning_updated()
        else:
            self._show_toast(
                tr(
                    "Anonymized only \"{snippet}\" (rest kept visible).",
                    snippet=trimmed_text[:60],
                )
            )

        self._render_page_and_table()

    def _split_multiline_match(self, match_id: str) -> None:
        if self._is_current_doc_locked() or self._is_rotating():
            return
        m = self._find_match_by_id(match_id)
        if m is None or len(m.bboxes) <= 1:
            return
        self._push_undo_snapshot()
        page_info = self._current_analysis.pages[m.page_index]
        m.approved = False

        created_ids: list[str] = []
        for box in m.bboxes:
            line_text, sc, ec, _ = extract_text_under_box(page_info, box)
            child = DetectionMatch(
                page_index=m.page_index,
                start_char=sc,
                end_char=ec,
                entity_type=m.entity_type,
                source="manual",
                rule_name="Split Line",
                action=ActionType.REDACT_SPAN,
                score=m.score,
                bboxes=[box],
                approved=True,
                manual=True,
                matched_text=line_text or "(Line Box)",
            )
            self._current_analysis.matches.append(child)
            created_ids.append(child.id)

        if created_ids:
            self._selected_match_id = created_ids[0]
        self._stats_for(self._current_row)["split"] += 1
        self._show_toast(tr("Split into {n} individual lines.", n=len(created_ids)))
        self._render_page_and_table()

    def _delete_manual_by_id(self, match_id: str) -> None:
        if self._is_current_doc_locked() or self._is_rotating():
            return
        if self._find_match_by_id(match_id) is None:
            return
        self._push_undo_snapshot()
        self._current_analysis.matches = [x for x in self._current_analysis.matches if x.id != match_id]
        if self._selected_match_id == match_id:
            self._selected_match_id = None
        self._on_learning_updated()
        self._render_page_and_table()

    def _set_match_approval(self, match_id: str, approved: bool) -> None:
        if self._is_current_doc_locked() or self._is_rotating():
            return
        m = self._find_match_by_id(match_id)
        if m is None:
            return

        snippet = m.matched_text.strip()
        scope = "once"

        if not approved and snippet:
            if self._remembered_keep_scope is not None:
                scope = self._remembered_keep_scope
            elif os.environ.get("QT_QPA_PLATFORM") == "offscreen":
                scope = "once"
            else:
                ask = ApplyKeepScopeDialog(snippet, parent=self)
                if ask.exec() != QDialog.DialogCode.Accepted:
                    self._render_page_and_table()
                    return
                scope = ask.chosen_scope
                if ask.remember_choice:
                    self._remembered_keep_scope = scope

        self._push_undo_snapshot()
        m.approved = approved
        self._selected_match_id = match_id

        if snippet:
            if not approved:
                if scope == "once":
                    self._show_toast(
                        tr("Kept only this highlight visible: \"{snippet}\".", snippet=snippet[:55])
                    )
                    self._on_learning_updated()
                elif scope == "session" and self._session is not None:
                    from app.core.feedback_store import normalize_feedback_key

                    target_key = normalize_feedback_key(snippet)
                    if snippet not in self._session.local_suppress_terms:
                        self._session.local_suppress_terms.append(snippet)
                    suppressed = 0
                    for an in self._analyses_by_row.values():
                        for cand in an.matches:
                            if not cand.manual and cand.approved and normalize_feedback_key(cand.matched_text) == target_key:
                                cand.approved = False
                                suppressed += 1
                    self._show_toast(
                        tr(
                            "Kept \"{snippet}\" visible across this session ({n} highlight(s)).",
                            snippet=snippet[:55],
                            n=suppressed + 1,
                        )
                    )
                    self._on_learning_updated()
                else:
                    self._pipeline.feedback_learner.record_rejection(
                        text=snippet,
                        entity_type=m.entity_type,
                        action=m.action,
                        is_sentence=(m.action == ActionType.DROP_SENTENCE),
                        source_rule_name=m.rule_name,
                    )
                    suppressed, _ = self._pipeline.apply_feedback_to_analysis(self._current_analysis)
                    self._applied_rl_version_by_row[self._current_row] = int(
                        getattr(self._pipeline.feedback_learner, "version", 0)
                    )
                    self._show_toast(
                        tr(
                            "Remembered for all future sessions: keep \"{snippet}\" visible.",
                            snippet=snippet[:55],
                        )
                    )
                    self._on_learning_updated()
            else:
                if m.action == ActionType.FLAG_ONLY:
                    m.action = ActionType.DROP_SENTENCE
                self._show_toast(tr("Will anonymize: \"{snippet}\".", snippet=snippet[:60]))
                self._on_learning_updated()

        self._render_page_and_table()

    def _find_overlapping_larger_matches(self, pdf_box: BoundingBox) -> list[DetectionMatch]:
        drawn_area = max(1.0, (pdf_box.x1 - pdf_box.x0) * (pdf_box.y1 - pdf_box.y0))
        larger: list[DetectionMatch] = []
        for m in self._current_analysis.matches:
            if m.page_index != self._current_page or not m.approved:
                continue
            total_area = sum(max(1.0, (b.x1 - b.x0) * (b.y1 - b.y0)) for b in m.bboxes)
            overlaps = any(
                min(b.x1, pdf_box.x1) > max(b.x0, pdf_box.x0)
                and min(b.y1, pdf_box.y1) > max(b.y0, pdf_box.y0)
                for b in m.bboxes
            )
            if overlaps and total_area > drawn_area * 1.15:
                larger.append(m)
        return larger

    def _on_canvas_box_drawn(self, pdf_box: BoundingBox) -> None:
        if self._is_current_doc_locked() or self._is_rotating():
            return
        page_info = self._current_analysis.pages[self._current_page]
        extracted, start_c, end_c, enclosing_sent = extract_text_under_box(page_info, pdf_box)
        overlapping_larger = self._find_overlapping_larger_matches(pdf_box)

        dlg = AddRedactionDialog(
            extracted_text=extracted,
            enclosing_sentence=enclosing_sent,
            overlapping_larger_count=len(overlapping_larger),
            parent=self,
        )
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return

        self._push_undo_snapshot()
        if dlg.replace_overlapping_outer:
            for outer in overlapping_larger:
                outer.approved = False

        if dlg.is_drop_sentence and enclosing_sent is not None:
            new_match = DetectionMatch(
                page_index=self._current_page,
                start_char=enclosing_sent.start_char,
                end_char=enclosing_sent.end_char,
                entity_type="MANUAL_SENTENCE",
                source="manual",
                rule_name="Added Sentence",
                action=ActionType.DROP_SENTENCE,
                score=1.0,
                bboxes=list(enclosing_sent.bboxes) or [pdf_box],
                approved=True,
                manual=True,
                matched_text=enclosing_sent.text,
            )
            learn_text = enclosing_sent.text
        elif dlg.is_visual_only or not dlg.chosen_text:
            logo_label = dlg.logo_name or tr("Drawn Box")
            new_match = DetectionMatch(
                page_index=self._current_page,
                start_char=0,
                end_char=0,
                entity_type="LOGO_MATCH" if dlg.learn_scope != "once" else "MANUAL_VISUAL",
                source="manual",
                rule_name=f"Logo: {logo_label}" if dlg.learn_scope != "once" else "Drawn Box",
                action=ActionType.REDACT_SPAN,
                score=1.0,
                bboxes=[pdf_box],
                approved=True,
                manual=True,
                matched_text=f"[Logo: {logo_label}]" if dlg.learn_scope != "once" else "",
            )
            learn_text = ""
        else:
            new_match = DetectionMatch(
                page_index=self._current_page,
                start_char=start_c,
                end_char=end_c,
                entity_type="MANUAL_SPAN",
                source="manual",
                rule_name="Added by You",
                action=ActionType.REDACT_SPAN,
                score=1.0,
                bboxes=[pdf_box],
                approved=True,
                manual=True,
                matched_text=dlg.chosen_text,
            )
            learn_text = dlg.chosen_text

        self._current_analysis.matches.append(new_match)
        self._selected_match_id = new_match.id

        # Visual screenshot / logo rule learning (Everywhere in this session OR Always globally)
        if (dlg.is_visual_only or not learn_text) and dlg.learn_scope != "once" and self._open_doc is not None:
            existing_count = len(self._policy.logo_templates) + (
                len(self._session.local_logo_templates) if self._session is not None else 0
            )
            t_name = dlg.logo_name or f"Logo {existing_count + 1}"
            tmpl = crop_pdf_box_to_logo_template(
                doc=self._open_doc,
                page_index=self._current_page,
                pdf_box=pdf_box,
                name=t_name,
                extra_rotation=int(getattr(page_info, "rotation", 0)),
            )
            if dlg.learn_scope == "global":
                target_pol = self._global_policy if self._global_policy is not None else self._policy
                target_pol.logo_templates.append(tmpl)
                if self._global_policy is not None:
                    save_policy(self._global_policy)
                if self._policy is not target_pol:
                    self._policy.logo_templates.append(tmpl)
            elif self._session is not None:
                self._session.local_logo_templates.append(tmpl)
                self._policy.logo_templates.append(tmpl)

            # Immediately match similar logos across all unlocked documents in this session
            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            try:
                for r_idx, an in self._analyses_by_row.items():
                    if r_idx in self._approved_rows:
                        continue
                    self._pipeline.apply_logo_templates_to_analysis(
                        an,
                        [tmpl],
                        open_doc=self._doc_cache.get(r_idx),
                    )
            finally:
                QApplication.restoreOverrideCursor()
            self._on_learning_updated()
        elif learn_text and dlg.learn_scope != "once":
            is_session_only = (dlg.learn_scope == "session" and self._session is not None)
            if is_session_only and not dlg.learn_as_pattern:
                add_local_phrase_rule(
                    self._session,
                    name=f"Local: {learn_text[:32]}",
                    phrase=learn_text,
                    action=new_match.action,
                )
                from app.core.feedback_store import normalize_feedback_key

                self._pipeline.feedback_learner.record_positive_addition(
                    text=learn_text,
                    entity_type=new_match.entity_type,
                    action=new_match.action,
                    learn_semantic=dlg.learn_semantic,
                    learn_as_pattern=False,
                )
                added = 0
                for r_idx, an in self._analyses_by_row.items():
                    if r_idx in self._approved_rows:
                        continue
                    _, a_cnt = self._pipeline.apply_feedback_to_analysis(an)
                    added += a_cnt
                self._pipeline.feedback_learner.remove_term(normalize_feedback_key(learn_text))
                self._pipeline.feedback_learner.remove_semantic_positive(learn_text)
                cur_ver = int(getattr(self._pipeline.feedback_learner, "version", 0))
                for r_idx in self._batch_rows:
                    self._applied_rl_version_by_row[r_idx] = cur_ver
                self._show_toast(
                    tr(
                        "Saved for this session: \"{snippet}\" (+{n} match(es)).",
                        snippet=learn_text[:50],
                        n=added,
                    )
                )
                self._on_learning_updated()
            else:
                learned_pat = self._pipeline.feedback_learner.record_positive_addition(
                    text=learn_text,
                    entity_type=new_match.entity_type,
                    action=new_match.action,
                    learn_semantic=dlg.learn_semantic,
                    learn_as_pattern=dlg.learn_as_pattern,
                )
                _, added = self._pipeline.apply_feedback_to_analysis(self._current_analysis)
                self._applied_rl_version_by_row[self._current_row] = int(
                    getattr(self._pipeline.feedback_learner, "version", 0)
                )
                if learned_pat is not None:
                    self._show_toast(
                        tr(
                            "Saved reusable pattern: {label} (+{n} match(es)).",
                            label=localize_pattern_label(learned_pat.label),
                            n=added,
                        )
                    )
                else:
                    self._show_toast(
                        tr(
                            "Saved for all future sessions: \"{snippet}\" (+{n} match(es)).",
                            snippet=learn_text[:55],
                            n=added,
                        )
                    )
                self._on_learning_updated()
        else:
            self._on_learning_updated()

        self._render_page_and_table()

    def _on_table_item_changed(self, item: QTableWidgetItem) -> None:
        if self._is_current_doc_locked() or self._is_rotating():
            return
        if item.column() != 0:
            return
        mid = item.data(Qt.ItemDataRole.UserRole)
        if not mid:
            return
        approved = item.checkState() == Qt.CheckState.Checked
        QTimer.singleShot(0, lambda m_id=mid, app_val=approved: self._set_match_approval(m_id, app_val))

    def _on_table_selection_changed(self) -> None:
        row = self._table.currentRow()
        if row < 0:
            return
        item = self._table.item(row, 1)
        if item is None:
            return
        mid = item.data(Qt.ItemDataRole.UserRole)
        self._selected_match_id = mid
        self._canvas.set_selected_id(mid)
        if mid:
            self._scroll_to_match(mid, pulse=True)

    def _bulk_set_page_approval(self, approved: bool) -> None:
        if self._is_current_doc_locked() or self._is_rotating():
            return
        self._push_undo_snapshot()
        for m in self._current_analysis.matches:
            if m.page_index == self._current_page:
                m.approved = approved
        self._on_learning_updated()
        self._render_page_and_table()

    # ------------------------------------------------------------------
    # Copy Anonymized Text (1-Click Clipboard)
    # ------------------------------------------------------------------

    def _flash_copied(self, btn: QPushButton, original_label: str) -> None:
        btn.setText(tr("✓ Copied"))
        QTimer.singleShot(1800, lambda b=btn, lbl=original_label: b.setText(lbl))

    def _copy_current_page_text(self) -> None:
        text = self._txt_md_preview.toPlainText()
        QApplication.clipboard().setText(text)
        self._flash_copied(self._btn_copy_page, tr("Copy Page"))

    def _copy_full_document_text(self) -> None:
        from app.core.exporter_text import anonymize_text_with_tokens

        analysis = self._current_analysis
        chunks: list[str] = []
        for page in analysis.pages:
            p_matches = [m for m in analysis.matches if m.page_index == page.page_index]
            anon_page = anonymize_text_with_tokens(page.text, p_matches).strip()
            if len(analysis.pages) > 1:
                chunks.append(f"--- Page {page.page_index + 1} ---\n{anon_page}")
            else:
                chunks.append(anon_page)
        QApplication.clipboard().setText("\n\n".join(chunks))
        self._flash_copied(self._btn_copy_doc, tr("Copy Full Document"))

    # ------------------------------------------------------------------
    # Navigation, Zoom, Fit Width, Page Rotation & Power Approval Flow
    # ------------------------------------------------------------------

    def _sync_zoom_combo_to_dpi(self) -> None:
        best_idx = 0
        best_diff = 9999
        for i in range(self._cmb_zoom.count()):
            val = int(self._cmb_zoom.itemData(i) or 105)
            diff = abs(val - self._zoom_dpi)
            if diff < best_diff:
                best_diff = diff
                best_idx = i
        self._cmb_zoom.blockSignals(True)
        self._cmb_zoom.setCurrentIndex(best_idx)
        self._cmb_zoom.blockSignals(False)

    def _step_zoom(self, direction: int) -> None:
        if self._fit_width_mode:
            self._btn_fit_width.blockSignals(True)
            self._btn_fit_width.setChecked(False)
            self._btn_fit_width.blockSignals(False)
            self._fit_width_mode = False

        # Find nearest step and move by +1 or -1
        nearest_idx = min(
            range(len(self._zoom_steps)),
            key=lambda i: abs(self._zoom_steps[i] - self._zoom_dpi),
        )
        new_idx = max(0, min(len(self._zoom_steps) - 1, nearest_idx + direction))
        new_dpi = self._zoom_steps[new_idx]
        if new_dpi != self._zoom_dpi:
            self._zoom_dpi = new_dpi
            self._sync_zoom_combo_to_dpi()
            self._render_page_and_table()

    def _apply_fit_width_dpi(self, rerender: bool = True) -> None:
        page_info = self._current_analysis.pages[self._current_page]
        avail_w = max(240, self._canvas_scroll.viewport().width() - 28)
        target_dpi = max(60, min(260, int(round((avail_w * 72.0) / max(1.0, page_info.width)))))
        if abs(target_dpi - self._zoom_dpi) >= 2:
            self._zoom_dpi = target_dpi
            self._sync_zoom_combo_to_dpi()
            if rerender and self._open_doc is not None:
                self._render_page_and_table()

    def _on_fit_width_toggled(self, checked: bool) -> None:
        self._fit_width_mode = checked
        if checked:
            self._apply_fit_width_dpi(rerender=True)

    def _on_zoom_changed(self) -> None:
        dpi = self._cmb_zoom.currentData()
        if dpi:
            if self._fit_width_mode:
                self._btn_fit_width.blockSignals(True)
                self._btn_fit_width.setChecked(False)
                self._btn_fit_width.blockSignals(False)
                self._fit_width_mode = False
            self._zoom_dpi = int(dpi)
            self._render_page_and_table()

    def _canvas_preview_toggled(self, checked: bool) -> None:
        self._canvas.set_preview_black(checked)

    def _prev_page(self) -> None:
        if self._current_page > 0:
            self._current_page -= 1
            self._selected_match_id = None
            if self._fit_width_mode:
                self._apply_fit_width_dpi(rerender=False)
            self._render_page_and_table()

    def _next_page(self) -> None:
        if self._current_page + 1 < len(self._current_analysis.pages):
            self._current_page += 1
            self._selected_match_id = None
            if self._fit_width_mode:
                self._apply_fit_width_dpi(rerender=False)
            self._render_page_and_table()

    def _rotate_current_page(self) -> None:
        """Rotate only the current page +90° clockwise and re-OCR / re-detect with live progress."""
        self._start_page_rotation([self._current_page])

    def _rotate_all_pages(self) -> None:
        """Rotate every page in the current document +90° clockwise and re-OCR / re-detect with live progress."""
        total = len(self._current_analysis.pages)
        self._start_page_rotation(list(range(total)))

    def _start_page_rotation(self, page_indices: list[int]) -> None:
        if self._is_current_doc_locked() or self._is_rotating() or not page_indices:
            return

        self._pending_rotate_snapshot = self._capture_snapshot()
        self._progress_bar.setRange(0, max(1, len(page_indices) * 2))
        self._progress_bar.setValue(0)
        if len(page_indices) == 1:
            self._lbl_progress.setText(tr("Rotating & re-scanning page {p}...", p=page_indices[0] + 1))
        else:
            self._lbl_progress.setText(tr("Rotating & re-scanning {n} pages...", n=len(page_indices)))
        self._progress_frame.setVisible(True)

        worker = PageRotateWorker(
            pipeline=self._pipeline,
            analysis=self._current_analysis,
            page_indices=page_indices,
            delta_deg=90,
            policy=self._policy,
            parent=self,
        )
        self._rotate_worker = worker
        worker.progress.connect(self._on_rotate_progress)
        worker.finished_ok.connect(self._on_rotate_finished)
        worker.failed.connect(self._on_rotate_failed)
        self._update_workflow_buttons()
        worker.start()

    def _on_rotate_progress(self, completed: int, total: int, page_index: int, stage: str) -> None:
        self._progress_bar.setRange(0, max(1, total))
        self._progress_bar.setValue(min(completed, total))
        if stage == "ocr":
            self._lbl_progress.setText(tr("Running OCR on rotated page {p}...", p=page_index + 1))
        elif stage == "detect":
            self._lbl_progress.setText(tr("Detecting sensitive data on page {p}...", p=page_index + 1))
        else:
            self._lbl_progress.setText(tr("Finished page {p}.", p=page_index + 1))

    def _on_rotate_finished(self, updated_pages: list, updated_matches: list) -> None:
        worker = self._rotate_worker
        self._rotate_worker = None
        if worker is not None:
            worker.wait(2000)
            worker.deleteLater()

        if self._pending_rotate_snapshot is not None:
            row_idx = self._current_row
            stack = self._undo_stacks.setdefault(row_idx, [])
            stack.append(self._pending_rotate_snapshot)
            if len(stack) > self._max_undo_depth:
                del stack[:-self._max_undo_depth]
            self._redo_stacks[row_idx] = []
            self._pending_rotate_snapshot = None

        self._current_analysis.pages = updated_pages
        self._current_analysis.matches = updated_matches
        self._sync_open_doc_rotations()
        self._selected_match_id = None
        self._progress_frame.setVisible(False)
        if self._fit_width_mode:
            self._apply_fit_width_dpi(rerender=False)
        if self._search_bar.isVisible() and self._txt_search.text().strip():
            self._recompute_search_hits(jump=False)
        self._on_learning_updated()
        self._update_workflow_buttons()
        self._render_page_and_table()

    def _on_rotate_failed(self, error_msg: str) -> None:
        worker = self._rotate_worker
        self._rotate_worker = None
        if worker is not None:
            worker.wait(2000)
            worker.deleteLater()
        self._pending_rotate_snapshot = None
        self._progress_frame.setVisible(False)
        self._update_workflow_buttons()
        QMessageBox.warning(
            self,
            tr("Page Rotation Failed"),
            tr("Could not rotate this page:\n{exc}", exc=error_msg),
        )

    # ------------------------------------------------------------------
    # Per-Page Error Banner & Retry Failed Pages (Safe CPU Mode)
    # ------------------------------------------------------------------

    def _update_page_error_banner(self) -> None:
        analysis = self._current_analysis
        failed_indices = [p.page_index for p in analysis.pages if p.error_message]
        if not failed_indices:
            self._page_error_banner.setVisible(False)
            return

        locked = self._is_current_doc_locked()
        busy = self._is_rotating()
        cur_page = analysis.pages[self._current_page]
        self._page_error_banner.setVisible(True)

        if cur_page.error_message:
            self._lbl_page_error.setText(
                tr(
                    "⚠ Page {p} could not be read automatically: {reason}",
                    p=self._current_page + 1,
                    reason=localize_review_reason(cur_page.error_message),
                )
            )
            self._btn_jump_failed.setVisible(len(failed_indices) > 1)
            self._btn_retry_page.setVisible(True)
            self._btn_retry_page.setEnabled(not locked and not busy)
            self._btn_retry_all_failed.setVisible(len(failed_indices) > 1)
            self._btn_retry_all_failed.setText(tr("↻ Retry All Failed ({n})", n=len(failed_indices)))
            self._btn_retry_all_failed.setEnabled(not locked and not busy)
        else:
            nums = ", ".join(str(i + 1) for i in failed_indices[:6])
            if len(failed_indices) > 6:
                nums += "…"
            self._lbl_page_error.setText(
                tr(
                    "⚠ {n} page(s) in this document had read errors (p. {pages}). Other pages are ready.",
                    n=len(failed_indices),
                    pages=nums,
                )
            )
            self._btn_jump_failed.setVisible(True)
            self._btn_jump_failed.setEnabled(not busy)
            self._btn_retry_page.setVisible(False)
            self._btn_retry_all_failed.setVisible(True)
            self._btn_retry_all_failed.setText(tr("↻ Retry All Failed ({n})", n=len(failed_indices)))
            self._btn_retry_all_failed.setEnabled(not locked and not busy)

    def _jump_to_next_failed_page(self) -> None:
        failed_indices = [p.page_index for p in self._current_analysis.pages if p.error_message]
        if not failed_indices:
            return
        for idx in failed_indices:
            if idx > self._current_page:
                self._current_page = idx
                self._selected_match_id = None
                self._render_page_and_table()
                return
        self._current_page = failed_indices[0]
        self._selected_match_id = None
        self._render_page_and_table()

    def _retry_all_failed_pages(self) -> None:
        failed_indices = [p.page_index for p in self._current_analysis.pages if p.error_message]
        if failed_indices:
            self._start_page_retry(failed_indices)

    def _start_page_retry(self, page_indices: list[int]) -> None:
        if self._is_current_doc_locked() or self._is_rotating() or not page_indices:
            return

        self._pending_rotate_snapshot = self._capture_snapshot()
        self._progress_bar.setRange(0, max(1, len(page_indices) * 2))
        self._progress_bar.setValue(0)
        if len(page_indices) == 1:
            self._lbl_progress.setText(tr("Retrying page {p} in safe CPU mode...", p=page_indices[0] + 1))
        else:
            self._lbl_progress.setText(tr("Retrying {n} failed page(s) in safe CPU mode...", n=len(page_indices)))
        self._progress_frame.setVisible(True)

        worker = PageRetryWorker(
            pipeline=self._pipeline,
            analysis=self._current_analysis,
            page_indices=page_indices,
            policy=self._policy,
            parent=self,
        )
        self._retry_worker = worker
        worker.progress.connect(self._on_retry_progress)
        worker.finished_ok.connect(self._on_retry_finished)
        worker.failed.connect(self._on_retry_failed)
        self._update_workflow_buttons()
        self._update_page_error_banner()
        worker.start()

    def _on_retry_progress(self, completed: int, total: int, page_index: int, stage: str) -> None:
        self._progress_bar.setRange(0, max(1, total))
        self._progress_bar.setValue(min(completed, total))
        if stage == "ocr":
            self._lbl_progress.setText(tr("Retrying OCR on page {p} (CPU mode)...", p=page_index + 1))
        elif stage == "detect":
            self._lbl_progress.setText(tr("Detecting sensitive data on page {p}...", p=page_index + 1))
        else:
            self._lbl_progress.setText(tr("Finished page {p}.", p=page_index + 1))

    def _on_retry_finished(
        self,
        updated_pages: list,
        updated_matches: list,
        recovered: int,
        still_failed: int,
    ) -> None:
        worker = self._retry_worker
        self._retry_worker = None
        if worker is not None:
            worker.wait(2000)
            worker.deleteLater()

        if self._pending_rotate_snapshot is not None:
            row_idx = self._current_row
            stack = self._undo_stacks.setdefault(row_idx, [])
            stack.append(self._pending_rotate_snapshot)
            if len(stack) > self._max_undo_depth:
                del stack[:-self._max_undo_depth]
            self._redo_stacks[row_idx] = []
            self._pending_rotate_snapshot = None

        self._current_analysis.pages = updated_pages
        self._current_analysis.matches = updated_matches
        res = self._results_by_row.get(self._current_row)
        if res is not None:
            self._pipeline._populate_result_counts(res, self._current_analysis, self._policy)
            if res.status not in ("approved", "redacted"):
                res.status = "needs_review" if res.review_reasons else "ready_for_review"

        # Evict pixmap cache entries for this row in case page dimensions changed
        for k in [k for k in self._pixmap_cache if k[0] == self._current_row]:
            self._pixmap_cache.pop(k, None)

        self._progress_frame.setVisible(False)
        self._on_learning_updated()
        self._update_workflow_buttons()
        self._render_page_and_table()

        if still_failed > 0:
            QMessageBox.information(
                self,
                tr("Retry Summary"),
                tr(
                    "Recovered {ok} page(s). {fail} page(s) still could not be read automatically — "
                    "you can still review the page image and draw manual redaction boxes.",
                    ok=recovered,
                    fail=still_failed,
                ),
            )

    def _on_retry_failed(self, error_msg: str) -> None:
        worker = self._retry_worker
        self._retry_worker = None
        if worker is not None:
            worker.wait(2000)
            worker.deleteLater()
        self._pending_rotate_snapshot = None
        self._progress_frame.setVisible(False)
        self._update_workflow_buttons()
        self._update_page_error_banner()
        QMessageBox.warning(
            self,
            tr("Page Retry Failed"),
            tr("Could not retry failed page(s):\n{exc}", exc=error_msg),
        )

    def _approve_and_next_unapproved(self) -> None:
        """Approve current document (if not already approved) and jump straight to next unapproved document."""
        if self._current_row not in self._approved_rows:
            self._toggle_approve_current_doc()

        total = len(self._batch_rows)
        if total <= 1:
            return
        for offset in range(1, total):
            cand_pos = (self._batch_pos + offset) % total
            if self._batch_rows[cand_pos] not in self._approved_rows:
                self._doc_tray.setCurrentRow(cand_pos)
                return

    def _export_single_file(self) -> None:
        analysis = self._current_analysis
        out_dir = self._output_dir
        if os.environ.get("QT_QPA_PLATFORM") != "offscreen":
            chosen = QFileDialog.getExistingDirectory(
                self,
                tr("Choose Destination Folder for {stem}_anonymized.zip", stem=analysis.input_path.stem),
                str(out_dir),
            )
            if not chosen:
                return
            out_dir = Path(chosen)
            self._output_dir = out_dir
            if self._session is not None:
                self._session.output_dir = str(out_dir)

        base_res = self._results_by_row.get(self._current_row) or FileProcessResult(
            input_path=str(analysis.input_path),
            status="ready_for_review",
        )
        self._pipeline._populate_result_counts(base_res, analysis, self._policy)

        include_md = self._policy.export_markdown
        include_docx_img = self._policy.export_docx_images
        include_docx_all = self._session.export_docx_all if self._session is not None else False

        try:
            zip_path, updated_list = export_session_to_zip(
                session_name=analysis.input_path.stem,
                documents=[(analysis.input_path, analysis.pages, analysis.matches, base_res)],
                output_dir=out_dir,
                policy=self._policy,
                include_markdown=include_md,
                include_docx_for_images=include_docx_img,
                include_docx_for_all=include_docx_all,
            )
        except Exception as exc:
            QMessageBox.critical(
                self,
                tr("Export Error"),
                tr("Failed to create ZIP archive:\n{exc}", exc=exc),
            )
            return

        res = updated_list[0]
        self._results_by_row[self._current_row] = res
        self._approved_rows.add(self._current_row)
        self._on_file_exported(self._current_row, res)
        self._update_workflow_buttons()
        self._show_toast(tr("Exported this document: {name}", name=zip_path.name))

    def _export_approved_session_zip(self) -> None:
        if self._on_finish_export_zip is None:
            return
        self._on_learning_updated()
        zip_path = self._on_finish_export_zip()
        if zip_path is not None:
            # Refresh local result statuses after session export
            if self._session is not None:
                for r_idx in self._batch_rows:
                    if 0 <= r_idx < len(self._session.documents):
                        self._results_by_row[r_idx] = self._session.documents[r_idx].result
            self._update_workflow_buttons()
            self._show_toast(tr("Exported all approved documents: {name}", name=zip_path.name))

    def _approve_all_documents(self) -> None:
        """Bulk-approve every document in this session."""
        for r_idx in self._batch_rows:
            self._approved_rows.add(r_idx)
            res = self._results_by_row.get(r_idx)
            if res is not None and res.status != "redacted":
                res.status = "approved"
        self._on_learning_updated()
        self._update_workflow_buttons()
        self._render_page_and_table()
        self._show_toast(tr("Approved all {n} document(s) in this session.", n=len(self._batch_rows)))

    def _toggle_approve_current_doc(self) -> None:
        if self._is_rotating():
            return
        cur_res = self._results_by_row.get(self._current_row)
        if self._current_row in self._approved_rows:
            self._approved_rows.discard(self._current_row)
            if cur_res is not None:
                cur_res.status = "needs_review" if cur_res.review_reasons else "ready_for_review"
            self._on_learning_updated()
            self._update_workflow_buttons()
            self._render_page_and_table()
            self._show_toast(tr("Marked this document as pending review."))
            return

        self._approved_rows.add(self._current_row)
        if cur_res is not None and cur_res.status != "redacted":
            cur_res.status = "approved"
        self._flush_current_doc_analytics(event_type="document_approved")
        self._on_learning_updated()
        self._update_workflow_buttons()
        self._render_page_and_table()

        done = len(self._approved_rows)
        total = len(self._batch_rows)
        if done >= total:
            self._show_toast(
                tr("All documents in this session are approved. Close this window to export the full session ZIP.")
            )
        else:
            self._show_toast(
                tr(
                    "Document approved ({done} of {total} reviewed). Pick another document from the left list to continue.",
                    done=done,
                    total=total,
                )
            )

    # Backwards-compatible alias for unit tests
    def _approve_and_export(self, advance: bool) -> None:
        if advance:
            self._toggle_approve_current_doc()
        else:
            self._export_single_file()
