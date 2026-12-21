"""Clean, non-technical MainWindow with Welcome Page, Session Browser, Sidebar Search, and ZIP Export."""

from __future__ import annotations

import os
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

from PySide6.QtCore import QPoint, QRect, QSize, Qt, QThread, QTimer, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices, QDragEnterEvent, QDropEvent, QFontMetrics, QIcon, QMouseEvent, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QDialog,
    QFileDialog,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLayout,
    QLayoutItem,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from app import __version__
from app.core.analytics_store import (
    AnalyticsEvent,
    AnalyticsStore,
    estimate_manual_seconds,
    hash_doc_id,
)
from app.core.crash_reporter import (
    consume_previous_gpu_crash_sentinel,
    log_handled_exception,
    record_breadcrumb,
)
from app.core.encrypted_pack import (
    InvalidPackPasswordError,
    decrypt_pack,
    get_bundled_pack_path,
    has_pending_bundled_pack,
    inspect_pack_header,
    mark_pack_unlocked,
    merge_pack_into_policy,
)
from app.core.exporter_bundle import export_session_to_zip
from app.core.i18n import localize_review_reason, localize_rule_name, tr
from app.core.logo_matcher import file_to_logo_template, pil_image_to_logo_template
from app.core.models import FileProcessResult, LogoTemplate, PolicyConfig, SentenceRule
from app.core.paths import get_assets_dir
from app.core.pipeline import (
    AnonymizerPipeline,
    DocumentAnalysis,
    collect_input_files,
)
from app.core.policy_store import load_policy, save_policy
from app.core.session_store import (
    SessionData,
    SessionDocument,
    SessionStore,
    build_effective_policy,
    promote_logo_to_global,
    promote_rule_to_global,
)
from app.ui.global_settings_dialog import GlobalSettingsDialog
from app.ui.pages_settings import (
    _FRIENDLY_ACTION_LABELS,
    _FRIENDLY_MODE_LABELS,
    pil_image_from_qimage,
    qpixmap_from_logo_b64,
)
from app.ui.review_dialog import ReviewStudioDialog
from app.ui.rules_tab import RuleEditorDialog
from app.ui.session_browser import SessionBrowserPage, WelcomePage
from app.ui.theme import enable_dialog_maximize, style_clean_table
from app.ui.titlebar import (
    CustomTitleBar,
    apply_win11_frameless_polish,
    handle_win32_frameless_native_event,
    make_frameless_window,
)


class DocumentDropTable(QTableWidget):
    """Documents inventory table with integrated drag-and-drop, empty-state card, and live drop overlay."""

    files_dropped = Signal(list)
    browse_files_requested = Signal()
    browse_folder_requested = Signal()

    def __init__(self, rows: int = 0, cols: int = 7, parent: Optional[QWidget] = None) -> None:
        super().__init__(rows, cols, parent)
        self.setAcceptDrops(True)
        self.viewport().setAcceptDrops(True)
        self.setDragDropMode(QAbstractItemView.DragDropMode.DropOnly)
        self._drag_active = False

        # 1. Centered Empty-State Drop Card inside the table viewport (shown only when 0 documents)
        self._empty_overlay = QWidget(self.viewport())
        self._empty_overlay.setStyleSheet("background: transparent;")
        eo_lay = QVBoxLayout(self._empty_overlay)
        eo_lay.setAlignment(Qt.AlignmentFlag.AlignCenter)
        eo_lay.setContentsMargins(24, 24, 24, 24)

        card = QFrame()
        card.setObjectName("emptyDropCard")
        card.setStyleSheet(
            "QFrame#emptyDropCard {"
            "  background-color: rgba(17, 27, 46, 0.72);"
            "  border: 1.5px dashed #334a6e;"
            "  border-radius: 14px;"
            "}"
        )
        card.setMaximumWidth(520)
        cl = QVBoxLayout(card)
        cl.setContentsMargins(32, 28, 32, 26)
        cl.setSpacing(10)
        cl.setAlignment(Qt.AlignmentFlag.AlignCenter)

        badge_ico = QLabel("⬇")
        badge_ico.setFixedSize(44, 44)
        badge_ico.setAlignment(Qt.AlignmentFlag.AlignCenter)
        badge_ico.setStyleSheet(
            "background-color: rgba(59, 130, 246, 0.16);"
            "color: #60a5fa;"
            "border: 1px solid rgba(96, 165, 250, 0.35);"
            "border-radius: 22px;"
            "font-size: 20px;"
            "font-weight: 700;"
        )
        cl.addWidget(badge_ico, alignment=Qt.AlignmentFlag.AlignCenter)

        lbl_title = QLabel(tr("Drop documents or folders here"))
        lbl_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lbl_title.setStyleSheet("font-size: 16px; font-weight: 700; color: #f1f5f9;")
        cl.addWidget(lbl_title)

        lbl_sub = QLabel(tr("Drag PDFs or scanned images directly onto this list  •  PDF, PNG, JPG, TIFF"))
        lbl_sub.setObjectName("mutedLabel")
        lbl_sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lbl_sub.setWordWrap(True)
        cl.addWidget(lbl_sub)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(10)
        btn_row.setContentsMargins(0, 6, 0, 0)
        btn_row.setAlignment(Qt.AlignmentFlag.AlignCenter)

        btn_files = QPushButton(tr("Select Files..."))
        btn_files.setObjectName("primaryBtn")
        btn_files.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_files.clicked.connect(self.browse_files_requested.emit)

        btn_folder = QPushButton(tr("Select Folder..."))
        btn_folder.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_folder.clicked.connect(self.browse_folder_requested.emit)

        btn_row.addWidget(btn_files)
        btn_row.addWidget(btn_folder)
        cl.addLayout(btn_row)

        eo_lay.addWidget(card)

        # 2. Translucent Glowing Drag-Hover Overlay (shown over empty OR populated table while dragging)
        self._drag_overlay = QWidget(self.viewport())
        self._drag_overlay.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self._drag_overlay.setStyleSheet(
            "background-color: rgba(37, 99, 235, 0.16);"
            "border: 2px dashed #60a5fa;"
            "border-radius: 10px;"
        )
        do_lay = QVBoxLayout(self._drag_overlay)
        do_lay.setAlignment(Qt.AlignmentFlag.AlignCenter)
        pill = QLabel(tr("⬇ Drop files or folders here to add them"))
        pill.setStyleSheet(
            "background-color: #1d4ed8;"
            "color: #ffffff;"
            "border: 1px solid #93c5fd;"
            "border-radius: 18px;"
            "padding: 10px 22px;"
            "font-size: 14px;"
            "font-weight: 700;"
        )
        do_lay.addWidget(pill, alignment=Qt.AlignmentFlag.AlignCenter)
        self._drag_overlay.setVisible(False)

        self.update_overlays()

    def _sync_overlay_geometry(self) -> None:
        vp_rect = self.viewport().rect()
        self._empty_overlay.setGeometry(vp_rect)
        self._drag_overlay.setGeometry(vp_rect.adjusted(3, 3, -3, -3))

    def update_overlays(self) -> None:
        self._sync_overlay_geometry()
        self._drag_overlay.setVisible(self._drag_active)
        self._empty_overlay.setVisible(self.rowCount() == 0 and not self._drag_active)
        if self._drag_active:
            self._drag_overlay.raise_()
        elif self.rowCount() == 0:
            self._empty_overlay.raise_()

    def resizeEvent(self, event) -> None:  # type: ignore[override]
        super().resizeEvent(event)
        self._sync_overlay_geometry()

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:  # type: ignore[override]
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
            self._drag_active = True
            self.update_overlays()
        else:
            event.ignore()

    def dragMoveEvent(self, event) -> None:  # type: ignore[override]
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragLeaveEvent(self, event) -> None:  # type: ignore[override]
        self._drag_active = False
        self.update_overlays()
        event.accept()

    def dropEvent(self, event: QDropEvent) -> None:  # type: ignore[override]
        self._drag_active = False
        self.update_overlays()
        if event.mimeData().hasUrls():
            paths = [Path(url.toLocalFile()) for url in event.mimeData().urls() if url.isLocalFile()]
            if paths:
                event.acceptProposedAction()
                self.files_dropped.emit(paths)
                return
        event.ignore()


class _TableTopBar(QWidget):
    """Minimal 1-line bar above the populated Documents table (plain hint + '+ Add Documents' button)."""

    browse_files_requested = Signal()
    browse_folder_requested = Signal()

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(2, 0, 2, 0)
        lay.setSpacing(10)

        lbl = QLabel(tr("⬇ Drag & drop files or folders directly onto the table"))
        lbl.setObjectName("mutedLabel")
        lbl.setStyleSheet("font-size: 12px;")
        lay.addWidget(lbl, 1)

        btn_add = QPushButton(tr("+ Add Documents"))
        btn_add.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_add.clicked.connect(self._show_menu)
        lay.addWidget(btn_add, 0)

    def _show_menu(self) -> None:
        btn = self.sender()
        menu = QMenu(self)
        act_files = menu.addAction(tr("Select Files..."))
        act_folder = menu.addAction(tr("Select Folder..."))
        pos = btn.mapToGlobal(QPoint(0, btn.height())) if isinstance(btn, QPushButton) else self.mapToGlobal(QPoint(0, 0))
        chosen = menu.exec(pos)
        if chosen == act_files:
            self.browse_files_requested.emit()
        elif chosen == act_folder:
            self.browse_folder_requested.emit()


class _FlowLayout(QLayout):
    """Lightweight wrapping flow layout for removable keep-visible pill chips."""

    def __init__(self, parent: Optional[QWidget] = None, h_spacing: int = 6, v_spacing: int = 6) -> None:
        super().__init__(parent)
        self._items: list[QLayoutItem] = []
        self._h_space = h_spacing
        self._v_space = v_spacing
        self.setContentsMargins(0, 0, 0, 0)

    def addItem(self, item: QLayoutItem) -> None:  # type: ignore[override]
        self._items.append(item)

    def count(self) -> int:  # type: ignore[override]
        return len(self._items)

    def itemAt(self, index: int) -> Optional[QLayoutItem]:  # type: ignore[override]
        if 0 <= index < len(self._items):
            return self._items[index]
        return None

    def takeAt(self, index: int) -> Optional[QLayoutItem]:  # type: ignore[override]
        if 0 <= index < len(self._items):
            return self._items.pop(index)
        return None

    def expandingDirections(self) -> Qt.Orientation:  # type: ignore[override]
        return Qt.Orientation(0)

    def hasHeightForWidth(self) -> bool:  # type: ignore[override]
        return True

    def heightForWidth(self, width: int) -> int:  # type: ignore[override]
        return self._do_layout(QRect(0, 0, width, 0), test_only=True)

    def setGeometry(self, rect: QRect) -> None:  # type: ignore[override]
        super().setGeometry(rect)
        self._do_layout(rect, test_only=False)

    def sizeHint(self) -> QSize:  # type: ignore[override]
        return self.minimumSize()

    def minimumSize(self) -> QSize:  # type: ignore[override]
        size = QSize()
        for item in self._items:
            size = size.expandedTo(item.minimumSize())
        m = self.contentsMargins()
        size += QSize(m.left() + m.right(), m.top() + m.bottom())
        return size

    def _do_layout(self, rect: QRect, test_only: bool) -> int:
        m = self.contentsMargins()
        eff = rect.adjusted(m.left(), m.top(), -m.right(), -m.bottom())
        x = eff.x()
        y = eff.y()
        line_h = 0
        for item in self._items:
            sz = item.sizeHint()
            next_x = x + sz.width() + self._h_space
            if next_x - self._h_space > eff.right() and line_h > 0:
                x = eff.x()
                y += line_h + self._v_space
                next_x = x + sz.width() + self._h_space
                line_h = 0
            if not test_only:
                item.setGeometry(QRect(QPoint(x, y), sz))
            x = next_x
            line_h = max(line_h, sz.height())
        return y + line_h - rect.y() + m.bottom()


_LOGO_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}


class _LogoDropPanel(QFrame):
    """Section panel that accepts dropped logo/screenshot images directly."""

    images_dropped = Signal(list)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("sectionPanel")
        self.setAcceptDrops(True)

    def _set_drag_active(self, active: bool) -> None:
        self.setProperty("dragActive", "true" if active else "false")
        self.style().unpolish(self)
        self.style().polish(self)

    def _extract_image_paths(self, event) -> list[Path]:
        if not event.mimeData().hasUrls():
            return []
        paths: list[Path] = []
        for url in event.mimeData().urls():
            if url.isLocalFile():
                p = Path(url.toLocalFile())
                if p.is_file() and p.suffix.lower() in _LOGO_IMAGE_EXTS:
                    paths.append(p)
        return paths

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:  # type: ignore[override]
        if self._extract_image_paths(event):
            self._set_drag_active(True)
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragLeaveEvent(self, event) -> None:  # type: ignore[override]
        self._set_drag_active(False)
        event.accept()

    def dropEvent(self, event: QDropEvent) -> None:  # type: ignore[override]
        self._set_drag_active(False)
        paths = self._extract_image_paths(event)
        if paths:
            event.acceptProposedAction()
            self.images_dropped.emit(paths)
        else:
            event.ignore()


class _LogoEmptyDropArea(QFrame):
    """Full-height clickable empty-state drop zone filling the Logos & Visual Stamps panel."""

    clicked = Signal()

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("logoEmptyDrop")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        lay = QVBoxLayout(self)
        lay.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.setContentsMargins(18, 18, 18, 18)
        lay.setSpacing(6)

        icon = QLabel("🖼")
        icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        icon.setStyleSheet("font-size: 20px; background: transparent;")
        title = QLabel(tr("Drop a logo image here"))
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setWordWrap(True)
        title.setStyleSheet("color: #e2e8f0; font-size: 13px; font-weight: 600; background: transparent;")
        sub = QLabel(tr("or use Upload / Paste (Win+Shift+S) above"))
        sub.setObjectName("mutedLabel")
        sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
        sub.setWordWrap(True)
        sub.setStyleSheet("background: transparent;")

        lay.addWidget(icon)
        lay.addWidget(title)
        lay.addWidget(sub)

    def mousePressEvent(self, event: QMouseEvent) -> None:  # type: ignore[override]
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()
            event.accept()
            return
        super().mousePressEvent(event)


class _SidebarSessionRowWidget(QWidget):
    """Compact left-sidebar session row with elided name, live file/scan status, and inline rename pencil."""

    rename_clicked = Signal(str)

    def __init__(self, session_id: str, name: str, subtitle: str, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.session_id = session_id
        self._full_name = name
        self._selected = False
        self._hovered = False
        self._status_color: Optional[str] = None
        self.setStyleSheet("background: transparent;")

        lay = QHBoxLayout(self)
        lay.setContentsMargins(10, 7, 6, 7)
        lay.setSpacing(6)

        text_col = QVBoxLayout()
        text_col.setContentsMargins(0, 0, 0, 0)
        text_col.setSpacing(2)

        self._lbl_name = QLabel()
        self._lbl_name.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._lbl_name.setMinimumWidth(0)
        self._lbl_sub = QLabel()
        self._lbl_sub.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._lbl_sub.setMinimumWidth(0)

        text_col.addWidget(self._lbl_name)
        text_col.addWidget(self._lbl_sub)
        lay.addLayout(text_col, 1)

        self._btn_rename = QPushButton("✎")
        self._btn_rename.setObjectName("sidebarPencilBtn")
        self._btn_rename.setFixedSize(26, 26)
        self._btn_rename.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_rename.setToolTip(tr("Rename Session"))
        self._btn_rename.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._btn_rename.clicked.connect(lambda _=False: self.rename_clicked.emit(self.session_id))
        lay.addWidget(self._btn_rename, 0, Qt.AlignmentFlag.AlignVCenter)

        self.set_content(name, subtitle)
        self._sync_styles()

    def set_content(self, name: str, subtitle: str, status_color: Optional[str] = None) -> None:
        self._full_name = name
        self._status_color = status_color
        self.setToolTip(name)
        self._lbl_sub.setText(subtitle)
        self._update_elided_name()
        self._sync_styles()

    def set_selected(self, selected: bool) -> None:
        self._selected = selected
        self._sync_styles()

    def _update_elided_name(self) -> None:
        avail = max(120, self._lbl_name.width() if self._lbl_name.width() > 20 else 172)
        fm = QFontMetrics(self._lbl_name.font())
        self._lbl_name.setText(fm.elidedText(self._full_name, Qt.TextElideMode.ElideRight, avail))

    def _sync_styles(self) -> None:
        if self._selected:
            name_col = "#ffffff"
            sub_col = self._status_color or "#dbeafe"
            weight = "600"
        else:
            name_col = "#e2e8f0"
            sub_col = self._status_color or "#94a3b8"
            weight = "500"
        self._lbl_name.setStyleSheet(f"color: {name_col}; font-size: 13px; font-weight: {weight}; background: transparent;")
        self._lbl_sub.setStyleSheet(f"color: {sub_col}; font-size: 11px; background: transparent;")
        self._btn_rename.setVisible(self._selected or self._hovered)
        self._btn_rename.setProperty("rowSelected", "true" if self._selected else "false")
        self._btn_rename.style().unpolish(self._btn_rename)
        self._btn_rename.style().polish(self._btn_rename)

    def resizeEvent(self, event) -> None:  # type: ignore[override]
        super().resizeEvent(event)
        self._update_elided_name()

    def enterEvent(self, event) -> None:  # type: ignore[override]
        self._hovered = True
        self._sync_styles()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:  # type: ignore[override]
        self._hovered = False
        self._sync_styles()
        super().leaveEvent(event)


_SPINNER_FRAMES: tuple[str, ...] = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")


def _format_elapsed(seconds: float) -> str:
    secs = max(0, int(seconds))
    mins, rem = divmod(secs, 60)
    hrs, mins = divmod(mins, 60)
    if hrs > 0:
        return f"{hrs}:{mins:02d}:{rem:02d}"
    return f"{mins:02d}:{rem:02d}"


def _elide_filename(name: str, max_chars: int = 38) -> str:
    """Shorten very long filenames in the middle while preserving extension so UI never stretches."""
    if len(name) <= max_chars:
        return name
    keep_head = max(10, int(max_chars * 0.58))
    keep_tail = max(8, max_chars - keep_head - 1)
    return f"{name[:keep_head]}…{name[-keep_tail:]}"


def _set_elided_label_text(label: QLabel, full_text: str) -> None:
    """Set label text elided cleanly to its available width without ever expanding the parent window."""
    label.setToolTip(full_text)
    avail = max(120, label.width() - 6)
    fm = QFontMetrics(label.font())
    label.setText(fm.elidedText(full_text, Qt.TextElideMode.ElideMiddle, avail))


@dataclass
class QueuedScanJob:
    """Represents a session queued for background OCR + anonymization analysis."""

    session_id: str
    session_name: str
    reanalyze_cached_only: bool = False
    open_review_after: bool = True
    retry_rows: Optional[list[int]] = None


class SessionScanWorker(QThread):
    """Decoupled multi-stage background worker emitting live OCR & Analysis progress for a session."""

    file_started = Signal(str, int)
    file_stage_progress = Signal(str, int, str, int, int, str, int)
    doc_dual_progress = Signal(str, int, int, int, int)
    batch_dual_progress = Signal(str, int, int, int, int, int, str, int)
    file_finished = Signal(str, int, object, object, float)
    scan_finished = Signal(str, bool, bool)

    def __init__(
        self,
        session_id: str,
        pipeline: AnonymizerPipeline,
        docs: list[SessionDocument],
        effective_policy: PolicyConfig,
        reanalyze_cached_only: bool = False,
        open_review_after: bool = True,
        retry_rows: Optional[list[int]] = None,
    ) -> None:
        super().__init__()
        self.session_id = session_id
        self._pipeline = pipeline
        self._docs = docs
        self._policy = effective_policy
        self._reanalyze_cached_only = reanalyze_cached_only
        self._open_review_after = open_review_after
        self._retry_rows = sorted({r for r in (retry_rows or []) if 0 <= r < len(docs)}) if retry_rows else None
        self._cancelled = False
        self._progress_lock = threading.Lock()

    def cancel(self) -> None:
        self._cancelled = True

    def _compute_overall_permille(self, fractions: dict[int, float], total_work: int) -> int:
        if total_work <= 0:
            return 1000
        total_frac = sum(fractions.values()) / float(total_work)
        return max(0, min(1000, int(round(total_frac * 1000.0))))

    def run(self) -> None:
        if self._retry_rows is not None:
            work_indices = list(self._retry_rows)
        else:
            work_indices = []
            for idx, sdoc in enumerate(self._docs):
                if sdoc.pages:
                    if self._reanalyze_cached_only:
                        work_indices.append(idx)
                elif not self._reanalyze_cached_only:
                    work_indices.append(idx)

        total_work = len(work_indices)
        if total_work == 0:
            self.scan_finished.emit(self.session_id, self._open_review_after, self._cancelled)
            return

        # Fast path: fresh session scans use the true session-wide 3-stage decoupled pipeline
        # (Stage 0 PDF Producer -> Stage 1 Dedicated OCR Pool -> Stage 2 Lagging Analysis Pool)
        # so OCR/GPU NEVER stalls between files waiting for NER/logos/saving!
        if not self._reanalyze_cached_only and self._retry_rows is None:
            batch_items = [(idx, Path(self._docs[idx].input_path)) for idx in work_indices]
            doc_fracs: dict[int, float] = {idx: 0.0 for idx in work_indices}

            def _on_decoupled_doc_prog(row_idx: int, ocr_d: int, an_d: int, tot_p: int, _fname: str) -> None:
                if self._cancelled:
                    return
                tp = float(max(1, tot_p))
                f_val = 0.03 + 0.72 * (ocr_d / tp) + 0.25 * (an_d / tp)
                with self._progress_lock:
                    doc_fracs[row_idx] = max(doc_fracs.get(row_idx, 0.0), min(1.0, f_val))
                self.doc_dual_progress.emit(self.session_id, row_idx, ocr_d, an_d, tot_p)

            def _on_decoupled_batch_prog(
                ocr_tot: int,
                an_tot: int,
                pages_known: int,
                files_done: int,
                files_tot: int,
                stage: str,
            ) -> None:
                if self._cancelled:
                    return
                with self._progress_lock:
                    permille = self._compute_overall_permille(doc_fracs, total_work)
                self.batch_dual_progress.emit(
                    self.session_id,
                    ocr_tot,
                    an_tot,
                    pages_known,
                    files_done,
                    files_tot,
                    stage,
                    permille,
                )

            def _on_decoupled_file_done(
                row_idx: int,
                res: FileProcessResult,
                analysis: Optional[DocumentAnalysis],
                dur: float,
            ) -> None:
                if self._cancelled:
                    return
                with self._progress_lock:
                    doc_fracs[row_idx] = 1.0
                self.file_finished.emit(self.session_id, row_idx, res, analysis, dur)

            try:
                self._pipeline.analyze_batch_decoupled(
                    items=batch_items,
                    policy=self._policy,
                    on_file_started=lambda r: self.file_started.emit(self.session_id, r),
                    on_doc_progress=_on_decoupled_doc_prog,
                    on_batch_progress=_on_decoupled_batch_prog,
                    on_file_finished=_on_decoupled_file_done,
                    cancel_check=lambda: self._cancelled,
                )
            except Exception as exc:
                log_handled_exception("SessionScanWorker.decoupled", exc)

            self.scan_finished.emit(self.session_id, self._open_review_after, self._cancelled)
            return

        has_active_logos = any(t.enabled and t.image_b64 for t in self._policy.logo_templates)
        file_fractions: dict[int, float] = {idx: 0.0 for idx in work_indices}
        file_stage_ratios: dict[int, dict[str, float]] = {
            idx: {"ocr": 0.0, "detect": 0.0, "logos": 0.0} for idx in work_indices
        }

        def _update_file_frac(idx: int, stage: str, cur: int, tot: int) -> float:
            ratio = min(1.0, max(0.0, float(cur) / float(max(1, tot))))
            if stage == "loading_models":
                return max(file_fractions.get(idx, 0.0), 0.02)
            st = file_stage_ratios.setdefault(idx, {"ocr": 0.0, "detect": 0.0, "logos": 0.0})
            if stage in ("extract", "ocr"):
                st["ocr"] = max(st["ocr"], ratio)
            elif stage == "detect":
                st["detect"] = max(st["detect"], ratio)
            elif stage == "logos":
                st["logos"] = max(st["logos"], ratio)

            if self._reanalyze_cached_only:
                if has_active_logos:
                    val = 0.04 + 0.60 * st["detect"] + 0.34 * st["logos"]
                else:
                    val = 0.04 + 0.94 * st["detect"]
            elif has_active_logos:
                val = 0.03 + 0.65 * st["ocr"] + 0.17 * st["detect"] + 0.13 * st["logos"]
            else:
                val = 0.03 + 0.77 * st["ocr"] + 0.18 * st["detect"]
            return max(file_fractions.get(idx, 0.0), min(0.98, val))

        def _process_one(idx: int) -> None:
            if self._cancelled:
                return
            sdoc = self._docs[idx]
            fpath = Path(sdoc.input_path)
            fname = fpath.name
            self.file_started.emit(self.session_id, idx)

            def _on_prog(stage: str, cur: int, tot: int) -> None:
                if self._cancelled:
                    return
                with self._progress_lock:
                    file_fractions[idx] = _update_file_frac(idx, stage, cur, tot)
                    permille = self._compute_overall_permille(file_fractions, total_work)
                self.file_stage_progress.emit(self.session_id, idx, stage, cur, tot, fname, permille)

            t0 = time.perf_counter()
            if self._retry_rows is not None and sdoc.pages and any(p.error_message for p in sdoc.pages):
                # Retry ONLY the failed pages in safe CPU mode while preserving all healthy pages!
                analysis = DocumentAnalysis(
                    input_path=fpath,
                    pages=[p.model_copy(deep=True) for p in sdoc.pages],
                    matches=[m.model_copy(deep=True) for m in sdoc.matches],
                )
                self._pipeline.retry_failed_pages(
                    analysis,
                    self._policy,
                    page_indices=None,
                    use_safe_cpu_mode=True,
                    on_progress=lambda done, tot, _p, st: _on_prog(st, done, max(1, tot)),
                )
                if self._cancelled:
                    return
                res = sdoc.result.model_copy(deep=True)
                self._pipeline._populate_result_counts(res, analysis, self._policy)
                res.error_message = None
                res.status = "needs_review" if res.review_reasons else "ready_for_review"
                dur = round(time.perf_counter() - t0, 3)
            elif self._retry_rows is not None:
                # Full document retry in safe CPU mode (150 DPI, GPU disabled)
                safe_pol = self._policy.model_copy(deep=True)
                safe_pol.use_gpu_acceleration = False
                safe_pol.ocr_dpi = min(int(safe_pol.ocr_dpi), 150)
                res, analysis = self._pipeline.analyze_for_review(
                    fpath,
                    policy=safe_pol,
                    on_progress=_on_prog,
                    cancel_check=lambda: self._cancelled,
                )
                if self._cancelled:
                    return
                dur = round(time.perf_counter() - t0, 3)
            elif self._reanalyze_cached_only:
                analysis = DocumentAnalysis(
                    input_path=fpath,
                    pages=sdoc.pages,
                    matches=list(sdoc.matches),
                )
                self._pipeline.reanalyze_cached_analysis(
                    analysis,
                    self._policy,
                    on_progress=_on_prog,
                    cancel_check=lambda: self._cancelled,
                )
                if self._cancelled:
                    return
                res = sdoc.result.model_copy(deep=True)
                self._pipeline._populate_result_counts(res, analysis, self._policy)
                res.status = "needs_review" if res.review_reasons else "ready_for_review"
                dur = round(time.perf_counter() - t0, 3)
            else:
                res, analysis = self._pipeline.analyze_for_review(
                    fpath,
                    policy=self._policy,
                    on_progress=_on_prog,
                    cancel_check=lambda: self._cancelled,
                )
                if self._cancelled:
                    return
                dur = round(time.perf_counter() - t0, 3)

            with self._progress_lock:
                file_fractions[idx] = 1.0
                permille = self._compute_overall_permille(file_fractions, total_work)
            self.file_stage_progress.emit(self.session_id, idx, "done", 1, 1, fname, permille)
            self.file_finished.emit(self.session_id, idx, res, analysis, dur)

        ocr_workers = max(1, int(getattr(self._pipeline.ocr_engine, "max_workers", 2)))
        # Keep file-level concurrency bounded to 2 (multi-page PDFs already saturate all ocr_workers
        # via stream_extract_pages), keeping peak RAM & native thread contention strictly low.
        file_workers = min(2, ocr_workers, total_work)

        if file_workers <= 1:
            for idx in work_indices:
                if self._cancelled:
                    break
                try:
                    _process_one(idx)
                except Exception as exc:
                    log_handled_exception("SessionScanWorker", exc)
        else:
            with ThreadPoolExecutor(max_workers=file_workers) as pool:
                futures = [pool.submit(_process_one, idx) for idx in work_indices]
                for fut in as_completed(futures):
                    try:
                        fut.result()
                    except Exception as exc:
                        log_handled_exception("SessionScanWorker.future", exc)

        self.scan_finished.emit(self.session_id, self._open_review_after, self._cancelled)


class ModelPrewarmWorker(QThread):
    """Silently pre-warms offline OCR & EN/PL NER models in the background after window launch."""

    def __init__(self, pipeline: AnonymizerPipeline, policy: PolicyConfig) -> None:
        super().__init__()
        self._pipeline = pipeline
        self._policy = policy

    def run(self) -> None:
        self._pipeline.prewarm_models(self._policy)


class MainWindow(QMainWindow):
    """Non-technical, session-oriented desktop window."""

    def __init__(
        self,
        session_store: Optional[SessionStore] = None,
        pipeline: Optional[AnonymizerPipeline] = None,
        analytics_store: Optional[AnalyticsStore] = None,
    ) -> None:
        super().__init__()
        self.setWindowTitle(f"Doc Anonymizer v{__version__}")
        self.resize(1240, 780)
        self._edge_resizer = make_frameless_window(self)

        self._pipeline = pipeline or AnonymizerPipeline()
        self._global_policy = load_policy()
        # Native GPU crash-sentinel watchdog: if the previous run died natively inside DirectML GPU OCR,
        # automatically switch permanently to rock-solid CPU mode so the user never hits a crash loop.
        if consume_previous_gpu_crash_sentinel() and self._global_policy.use_gpu_acceleration:
            self._global_policy.use_gpu_acceleration = False
            save_policy(self._global_policy)
        self._pipeline.configure_from_policy(self._global_policy)
        self._session_store = session_store or SessionStore()
        self._analytics = analytics_store or AnalyticsStore()
        self._sessions: list[SessionData] = []
        self._filtered_sessions: list[SessionData] = []
        self._active_session: Optional[SessionData] = None
        self._worker: Optional[SessionScanWorker] = None
        self._prewarm_worker: Optional[ModelPrewarmWorker] = None

        # Multi-session background queue + live heartbeat state
        self._scan_queue: list[QueuedScanJob] = []
        self._running_job: Optional[QueuedScanJob] = None
        self._running_session_data: Optional[SessionData] = None
        self._scan_started_at: float = 0.0
        self._scan_permille: int = 0
        self._scan_warming_up: bool = False
        self._scan_done_files: int = 0
        self._scan_total_files: int = 0
        self._scan_live_detail: str = ""
        self._row_stage_text: dict[int, str] = {}
        self._spinner_idx: int = 0
        self._session_rules_dirty: bool = False

        self._heartbeat_timer = QTimer(self)
        self._heartbeat_timer.setInterval(150)
        self._heartbeat_timer.timeout.connect(self._on_scan_heartbeat)

        assets = get_assets_dir()
        self._ico_review = QIcon(str(assets / "action_review.png"))
        self._ico_trash = QIcon(str(assets / "action_trash.png"))

        self._build_ui()
        self._reload_sessions_index()
        self._show_welcome_page()

        # Silently warm up offline OCR & NER models right after the UI appears so first scan is instant
        if os.environ.get("QT_QPA_PLATFORM") != "offscreen":
            QTimer.singleShot(800, self._start_background_prewarm)

    def _start_background_prewarm(self) -> None:
        if self._any_scan_running():
            return
        if self._pipeline.ocr_engine.is_loaded and self._pipeline.pii_detector.is_loaded:
            return
        if self._prewarm_worker is not None and self._prewarm_worker.isRunning():
            return
        self._prewarm_worker = ModelPrewarmWorker(self._pipeline, self._global_policy.model_copy(deep=True))
        self._prewarm_worker.start()

    def showEvent(self, event) -> None:  # type: ignore[override]
        super().showEvent(event)
        apply_win11_frameless_polish(self)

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

    def closeEvent(self, event) -> None:  # type: ignore[override]
        self._heartbeat_timer.stop()
        self._scan_queue.clear()
        if self._worker is not None and self._worker.isRunning():
            self._worker.cancel()
            self._worker.wait(3000)
        if self._prewarm_worker is not None and self._prewarm_worker.isRunning():
            self._prewarm_worker.wait(1500)
        super().closeEvent(event)

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        central = QWidget()
        outer = QVBoxLayout(central)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # Integrated Discord-style custom titlebar (single app icon — no OS bar duplication!)
        self._title_bar = CustomTitleBar(
            self,
            brand_text="Doc Anonymizer",
            center_title=tr("Home"),
        )
        outer.addWidget(self._title_bar)

        body = QWidget()
        root = QHBoxLayout(body)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # --- Left Sidebar ---
        sidebar = QFrame()
        sidebar.setObjectName("sidebarFrame")
        sidebar.setFixedWidth(250)
        side_lay = QVBoxLayout(sidebar)
        side_lay.setContentsMargins(12, 14, 12, 14)
        side_lay.setSpacing(8)

        btn_new_sess = QPushButton(tr("+ New Session"))
        btn_new_sess.setObjectName("primaryBtn")
        btn_new_sess.clicked.connect(self._create_new_session_prompt)
        side_lay.addWidget(btn_new_sess)

        self._btn_nav_home = QPushButton(tr("Home"))
        self._btn_nav_home.setObjectName("sidebarNavBtn")
        self._btn_nav_home.clicked.connect(self._show_welcome_page)
        side_lay.addWidget(self._btn_nav_home)

        self._btn_nav_browser = QPushButton(tr("All Sessions"))
        self._btn_nav_browser.setObjectName("sidebarNavBtn")
        self._btn_nav_browser.clicked.connect(self._show_session_browser)
        side_lay.addWidget(self._btn_nav_browser)

        # Compact search bar for quick session lookup
        lbl_sess = QLabel(tr("SESSIONS"))
        lbl_sess.setStyleSheet("color: #64748b; font-size: 10px; font-weight: 700; padding: 8px 4px 2px 4px;")
        side_lay.addWidget(lbl_sess)

        self._txt_side_search = QLineEdit()
        self._txt_side_search.setObjectName("sidebarSearch")
        self._txt_side_search.setPlaceholderText(tr("Search sessions..."))
        self._txt_side_search.textChanged.connect(self._populate_sidebar_sessions)
        side_lay.addWidget(self._txt_side_search)

        self._sess_list = QListWidget()
        self._sess_list.setObjectName("sidebarList")
        self._sess_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._sess_list.itemClicked.connect(self._on_sidebar_session_clicked)
        side_lay.addWidget(self._sess_list, 1)

        # Single Global Settings button (ONLY in left tray!)
        self._btn_gear = QPushButton(tr("⚙  Settings"))
        self._btn_gear.setObjectName("gearBtn")
        self._btn_gear.setToolTip(tr("Open Global Settings & Rules"))
        self._btn_gear.clicked.connect(self._open_global_settings)
        side_lay.addWidget(self._btn_gear)

        root.addWidget(sidebar)

        # --- Right Stacked Views: 0=Welcome, 1=Session Browser, 2=Active Session ---
        self._main_stack = QStackedWidget()

        self._welcome_page = WelcomePage()
        self._welcome_page.new_session_requested.connect(self._create_new_session_prompt)
        self._welcome_page.browse_sessions_requested.connect(self._show_session_browser)
        self._welcome_page.open_session_requested.connect(self._open_session_by_id)
        self._welcome_page.unlock_bundled_pack_requested.connect(self._unlock_bundled_rule_pack)
        self._welcome_page.set_bundled_pack_available(has_pending_bundled_pack())
        self._main_stack.addWidget(self._welcome_page)

        self._browser_page = SessionBrowserPage()
        self._browser_page.new_session_requested.connect(self._create_new_session_prompt)
        self._browser_page.open_session_requested.connect(self._open_session_by_id)
        self._browser_page.rename_session_requested.connect(self._rename_session_by_id)
        self._browser_page.duplicate_session_requested.connect(self._duplicate_session_by_id)
        self._browser_page.delete_session_requested.connect(self._delete_session_by_id)
        self._main_stack.addWidget(self._browser_page)

        self._session_workspace = self._build_session_workspace()
        self._main_stack.addWidget(self._session_workspace)

        root.addWidget(self._main_stack, 1)
        outer.addWidget(body, 1)

        # Persistent Background Processing & Multi-Session Queue Bar (visible across all views while active)
        self._queue_banner = QFrame()
        self._queue_banner.setObjectName("queueBanner")
        self._queue_banner.setStyleSheet(
            "QFrame#queueBanner { background-color: #111b2e; border-top: 1px solid #263959; }"
        )
        self._queue_banner.setVisible(False)
        qb_lay = QHBoxLayout(self._queue_banner)
        qb_lay.setContentsMargins(16, 8, 16, 8)
        qb_lay.setSpacing(12)

        self._lbl_bg_spinner = QLabel("⠋")
        self._lbl_bg_spinner.setStyleSheet("color: #60a5fa; font-size: 15px; font-weight: 700;")
        self._lbl_bg_spinner.setFixedWidth(18)

        self._lbl_bg_status = QLabel("")
        self._lbl_bg_status.setStyleSheet("color: #e2e8f0; font-size: 12px; font-weight: 600;")
        self._lbl_bg_status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._lbl_bg_status.setMinimumWidth(0)

        self._bg_progress = QProgressBar()
        self._bg_progress.setObjectName("compactProgress")
        self._bg_progress.setRange(0, 1000)
        self._bg_progress.setValue(0)
        self._bg_progress.setTextVisible(False)
        self._bg_progress.setFixedWidth(180)
        self._bg_progress.setFixedHeight(10)

        self._lbl_bg_elapsed = QLabel("00:00")
        self._lbl_bg_elapsed.setStyleSheet("color: #94a3b8; font-size: 12px; font-family: Consolas, monospace;")

        self._btn_bg_queue = QPushButton("")
        self._btn_bg_queue.setVisible(False)
        self._btn_bg_queue.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_bg_queue.clicked.connect(self._show_queue_menu)

        self._btn_bg_jump = QPushButton(tr("Open"))
        self._btn_bg_jump.setToolTip(tr("Switch to the currently scanning session"))
        self._btn_bg_jump.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_bg_jump.clicked.connect(self._jump_to_running_session)

        self._btn_bg_cancel = QPushButton(tr("Cancel"))
        self._btn_bg_cancel.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_bg_cancel.clicked.connect(self._cancel_scan)

        vcenter = Qt.AlignmentFlag.AlignVCenter
        qb_lay.addWidget(self._lbl_bg_spinner, 0, vcenter)
        qb_lay.addWidget(self._lbl_bg_status, 1, vcenter)
        qb_lay.addWidget(self._bg_progress, 0, vcenter)
        qb_lay.addWidget(self._lbl_bg_elapsed, 0, vcenter)
        qb_lay.addWidget(self._btn_bg_queue, 0, vcenter)
        qb_lay.addWidget(self._btn_bg_jump, 0, vcenter)
        qb_lay.addWidget(self._btn_bg_cancel, 0, vcenter)
        outer.addWidget(self._queue_banner)

        self.setCentralWidget(central)
        self.statusBar().setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.statusBar().showMessage(tr("Ready"))

    def _rebuild_ui_for_language(self) -> None:
        """Rebuild the MainWindow UI in-place when the user switches EN <-> PL in Global Settings."""
        prev_idx = self._main_stack.currentIndex()
        active_sid = self._active_session.id if self._active_session else None
        active_tab = self._session_tabs.currentIndex() if hasattr(self, "_session_tabs") else 0

        self._build_ui()
        self._reload_sessions_index()
        if prev_idx == 2 and active_sid:
            self._open_session_by_id(active_sid)
            self._session_tabs.setCurrentIndex(active_tab)
        elif prev_idx == 1:
            self._show_session_browser()
        else:
            self._show_welcome_page()
        self._update_queue_banner()

    def _build_session_workspace(self) -> QWidget:
        workspace = QWidget()
        ws_lay = QVBoxLayout(workspace)
        ws_lay.setContentsMargins(18, 12, 18, 12)
        ws_lay.setSpacing(10)

        # Tabs sit cleanly right at the top (no wasted Session header row above!)
        self._session_tabs = QTabWidget()
        self._session_tabs.addTab(self._build_files_tab(), tr("Documents"))
        self._session_tabs.addTab(self._build_session_rules_tab(), tr("Rules for This Session"))
        ws_lay.addWidget(self._session_tabs, 1)
        return workspace

    def _build_files_tab(self) -> QWidget:
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.setContentsMargins(14, 10, 14, 12)
        lay.setSpacing(10)

        # Clean 1-line bar right above the table (plain hint + '+ Add Documents', shown once >= 1 doc)
        self._table_top_bar = _TableTopBar()
        self._table_top_bar.browse_files_requested.connect(self._browse_files)
        self._table_top_bar.browse_folder_requested.connect(self._browse_folder)
        self._table_top_bar.setVisible(False)
        lay.addWidget(self._table_top_bar)

        # Spacious Documents Inventory Table with integrated drag-and-drop & empty-state drop card
        self._table = DocumentDropTable(0, 7)
        style_clean_table(self._table)
        self._table.files_dropped.connect(self._add_paths)
        self._table.browse_files_requested.connect(self._browse_files)
        self._table.browse_folder_requested.connect(self._browse_folder)
        self._table.verticalHeader().setDefaultSectionSize(44)
        self._table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self._table.setHorizontalHeaderLabels(
            [
                tr("Document"),
                tr("Status"),
                tr("Pages"),
                tr("Hidden Details"),
                tr("Hidden Sentences"),
                tr("Notes"),
                tr("Actions"),
            ]
        )
        self._table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for col in (1, 2, 3, 4):
            self._table.horizontalHeader().setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)
        self._table.horizontalHeader().setSectionResizeMode(5, QHeaderView.ResizeMode.Stretch)
        self._table.horizontalHeader().setSectionResizeMode(6, QHeaderView.ResizeMode.Fixed)
        self._table.setColumnWidth(6, 122)
        self._table.doubleClicked.connect(self._open_review_selected)
        self._table.selectionModel().selectionChanged.connect(self._update_action_buttons)
        self._table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self._table.customContextMenuRequested.connect(self._on_files_table_context_menu)
        lay.addWidget(self._table, 1)

        # Uncluttered Bottom Action Bar: live progress on the left, action buttons on the right
        bot = QHBoxLayout()
        bot.setSpacing(10)

        self._inline_scan_box = QWidget()
        self._inline_scan_box.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._inline_scan_box.setMinimumWidth(0)
        scan_box_lay = QHBoxLayout(self._inline_scan_box)
        scan_box_lay.setContentsMargins(0, 0, 0, 0)
        scan_box_lay.setSpacing(10)

        self._lbl_scan_status = QLabel("")
        self._lbl_scan_status.setStyleSheet("color: #93c5fd; font-size: 12px; font-weight: 600;")
        self._lbl_scan_status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._lbl_scan_status.setMinimumWidth(0)
        self._lbl_scan_status.setVisible(False)

        self._progress = QProgressBar()
        self._progress.setObjectName("compactProgress")
        self._progress.setRange(0, 1000)
        self._progress.setValue(0)
        self._progress.setTextVisible(False)
        self._progress.setFixedWidth(160)
        self._progress.setFixedHeight(10)
        self._progress.setVisible(False)

        scan_box_lay.addWidget(self._lbl_scan_status, 1, Qt.AlignmentFlag.AlignVCenter)
        scan_box_lay.addWidget(self._progress, 0, Qt.AlignmentFlag.AlignVCenter)

        self._btn_cancel = QPushButton(tr("Cancel"))
        self._btn_cancel.setVisible(False)
        self._btn_cancel.clicked.connect(self._cancel_scan)

        self._btn_scan_review = QPushButton(tr("Analyze Documents"))
        self._btn_scan_review.setObjectName("primaryBtn")
        self._btn_scan_review.clicked.connect(self._start_scan_and_review)

        self._btn_export_zip = QPushButton(tr("Export Approved (.zip)..."))
        self._btn_export_zip.setObjectName("successBtn")
        self._btn_export_zip.clicked.connect(self._export_session_zip)

        bot.addWidget(self._inline_scan_box, 1, Qt.AlignmentFlag.AlignVCenter)
        bot.addWidget(self._btn_cancel, 0, Qt.AlignmentFlag.AlignVCenter)
        bot.addWidget(self._btn_scan_review, 0, Qt.AlignmentFlag.AlignVCenter)
        bot.addWidget(self._btn_export_zip, 0, Qt.AlignmentFlag.AlignVCenter)
        lay.addLayout(bot)
        return tab

    def _build_session_rules_tab(self) -> QWidget:
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.setContentsMargins(16, 12, 16, 12)
        lay.setSpacing(12)

        # Compact 1-line context strip (no repetitive titles or heavy badges)
        top_strip = QHBoxLayout()
        top_strip.setSpacing(10)
        lbl_ctx = QLabel(
            tr("Extra phrases, logos, and exceptions for this session only — global rules remain active.")
        )
        lbl_ctx.setObjectName("mutedLabel")
        lbl_ctx.setWordWrap(True)
        btn_open_global = QPushButton(tr("⚙ Global Settings"))
        btn_open_global.setObjectName("subtleLinkBtn")
        btn_open_global.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_open_global.clicked.connect(self._open_global_settings)
        top_strip.addWidget(lbl_ctx, 1, Qt.AlignmentFlag.AlignVCenter)
        top_strip.addWidget(btn_open_global, 0, Qt.AlignmentFlag.AlignVCenter)
        lay.addLayout(top_strip)

        # Ergonomic 2-column workspace: Left = Phrases & Topics (56%), Right = Logos + Always Keep Visible (44%)
        cols = QHBoxLayout()
        cols.setSpacing(14)

        # --- LEFT PANEL: Phrases & Topics to Hide ---
        phrases_panel = QFrame()
        phrases_panel.setObjectName("sectionPanel")
        pl = QVBoxLayout(phrases_panel)
        pl.setContentsMargins(14, 12, 14, 12)
        pl.setSpacing(10)

        p_hdr = QHBoxLayout()
        p_hdr.setSpacing(8)
        lbl_p_title = QLabel(tr("Phrases & Topics to Hide"))
        lbl_p_title.setObjectName("cardTitle")
        self._lbl_local_rules_count = QLabel("0")
        self._lbl_local_rules_count.setObjectName("countPill")
        btn_add_rule = QPushButton(tr("+ Add Rule"))
        btn_add_rule.setObjectName("compactPrimaryBtn")
        btn_add_rule.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_add_rule.clicked.connect(self._add_local_rule)
        p_hdr.addWidget(lbl_p_title, 0, Qt.AlignmentFlag.AlignVCenter)
        p_hdr.addWidget(self._lbl_local_rules_count, 0, Qt.AlignmentFlag.AlignVCenter)
        p_hdr.addStretch(1)
        p_hdr.addWidget(btn_add_rule, 0, Qt.AlignmentFlag.AlignVCenter)
        pl.addLayout(p_hdr)

        p_div = QFrame()
        p_div.setObjectName("panelDivider")
        pl.addWidget(p_div)

        rules_scroll = QScrollArea()
        rules_scroll.setObjectName("transparentScroll")
        rules_scroll.setWidgetResizable(True)
        rules_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        rules_scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        self._local_cards_host = QWidget()
        self._local_cards_lay = QVBoxLayout(self._local_cards_host)
        self._local_cards_lay.setContentsMargins(0, 2, 4, 2)
        self._local_cards_lay.setSpacing(8)
        rules_scroll.setWidget(self._local_cards_host)
        pl.addWidget(rules_scroll, 1)
        cols.addWidget(phrases_panel, 13)

        # --- RIGHT COLUMN: Logos & Visual Stamps (top) + Always Keep Visible (bottom) ---
        right_col = QVBoxLayout()
        right_col.setSpacing(12)

        # Top-Right: Logos & Visual Stamps (supports drag-and-drop images directly!)
        logos_panel = _LogoDropPanel()
        logos_panel.images_dropped.connect(self._drop_local_logos)
        ll = QVBoxLayout(logos_panel)
        ll.setContentsMargins(14, 12, 14, 12)
        ll.setSpacing(10)

        l_hdr = QHBoxLayout()
        l_hdr.setSpacing(6)
        lbl_l_title = QLabel(tr("Logos & Visual Stamps"))
        lbl_l_title.setObjectName("cardTitle")
        self._lbl_local_logos_count = QLabel("0")
        self._lbl_local_logos_count.setObjectName("countPill")
        btn_up_logo = QPushButton(tr("+ Upload"))
        btn_up_logo.setObjectName("compactBtn")
        btn_up_logo.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_up_logo.setToolTip(tr("Select Logo or Screenshot Image"))
        btn_up_logo.clicked.connect(self._upload_local_logo)
        btn_paste_logo = QPushButton(tr("📋 Paste"))
        btn_paste_logo.setObjectName("compactBtn")
        btn_paste_logo.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_paste_logo.setToolTip(tr("Paste a screenshot from clipboard (e.g. captured with Win+Shift+S)"))
        btn_paste_logo.clicked.connect(self._paste_local_logo)
        l_hdr.addWidget(lbl_l_title, 0, Qt.AlignmentFlag.AlignVCenter)
        l_hdr.addWidget(self._lbl_local_logos_count, 0, Qt.AlignmentFlag.AlignVCenter)
        l_hdr.addStretch(1)
        l_hdr.addWidget(btn_up_logo, 0, Qt.AlignmentFlag.AlignVCenter)
        l_hdr.addWidget(btn_paste_logo, 0, Qt.AlignmentFlag.AlignVCenter)
        ll.addLayout(l_hdr)

        l_div = QFrame()
        l_div.setObjectName("panelDivider")
        ll.addWidget(l_div)

        logo_scroll = QScrollArea()
        logo_scroll.setObjectName("transparentScroll")
        logo_scroll.setWidgetResizable(True)
        logo_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        logo_scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        self._local_logos_host = QWidget()
        self._local_logos_lay = QVBoxLayout(self._local_logos_host)
        self._local_logos_lay.setContentsMargins(0, 2, 0, 2)
        self._local_logos_lay.setSpacing(8)
        logo_scroll.setWidget(self._local_logos_host)
        ll.addWidget(logo_scroll, 1)
        right_col.addWidget(logos_panel, 55)

        # Bottom-Right: Always Keep Visible (interactive quick-add input + wrapping pill chips)
        allow_panel = QFrame()
        allow_panel.setObjectName("sectionPanel")
        al = QVBoxLayout(allow_panel)
        al.setContentsMargins(14, 12, 14, 12)
        al.setSpacing(10)

        a_hdr = QHBoxLayout()
        a_hdr.setSpacing(8)
        lbl_a_title = QLabel(tr("Always Keep Visible"))
        lbl_a_title.setObjectName("cardTitle")
        self._lbl_local_allow_count = QLabel("0")
        self._lbl_local_allow_count.setObjectName("countPill")
        self._btn_clear_local_allow = QPushButton(tr("Clear All"))
        self._btn_clear_local_allow.setObjectName("subtleLinkBtn")
        self._btn_clear_local_allow.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_clear_local_allow.setVisible(False)
        self._btn_clear_local_allow.clicked.connect(self._clear_local_allowlist)
        a_hdr.addWidget(lbl_a_title, 0, Qt.AlignmentFlag.AlignVCenter)
        a_hdr.addWidget(self._lbl_local_allow_count, 0, Qt.AlignmentFlag.AlignVCenter)
        a_hdr.addStretch(1)
        a_hdr.addWidget(self._btn_clear_local_allow, 0, Qt.AlignmentFlag.AlignVCenter)
        al.addLayout(a_hdr)

        a_div = QFrame()
        a_div.setObjectName("panelDivider")
        al.addWidget(a_div)

        add_allow_row = QHBoxLayout()
        add_allow_row.setSpacing(8)
        self._txt_local_allow_input = QLineEdit()
        self._txt_local_allow_input.setPlaceholderText(tr("Type a word or phrase and press Enter..."))
        self._txt_local_allow_input.returnPressed.connect(self._add_local_allow_from_input)
        btn_add_allow = QPushButton(tr("+ Add"))
        btn_add_allow.setObjectName("compactBtn")
        btn_add_allow.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_add_allow.clicked.connect(self._add_local_allow_from_input)
        add_allow_row.addWidget(self._txt_local_allow_input, 1)
        add_allow_row.addWidget(btn_add_allow, 0)
        al.addLayout(add_allow_row)

        allow_scroll = QScrollArea()
        allow_scroll.setObjectName("transparentScroll")
        allow_scroll.setWidgetResizable(True)
        allow_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        allow_scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        self._local_allow_chips_host = QWidget()
        self._local_allow_chips_lay = _FlowLayout(self._local_allow_chips_host, h_spacing=6, v_spacing=6)
        allow_scroll.setWidget(self._local_allow_chips_host)
        al.addWidget(allow_scroll, 1)
        right_col.addWidget(allow_panel, 45)

        cols.addLayout(right_col, 10)
        lay.addLayout(cols, 1)

        # Unified Bottom Action Bar (mirrors the Documents tab bottom bar)
        bot = QHBoxLayout()
        bot.setSpacing(10)
        self._lbl_session_rules_summary = QLabel("")
        self._lbl_session_rules_summary.setObjectName("mutedLabel")
        self._btn_apply_session_rules = QPushButton(tr("Apply Rules to Documents"))
        self._btn_apply_session_rules.setObjectName("primaryBtn")
        self._btn_apply_session_rules.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_apply_session_rules.clicked.connect(self._reapply_rules_fast)
        bot.addWidget(self._lbl_session_rules_summary, 1, Qt.AlignmentFlag.AlignVCenter)
        bot.addWidget(self._btn_apply_session_rules, 0, Qt.AlignmentFlag.AlignVCenter)
        lay.addLayout(bot)
        return tab

    # ------------------------------------------------------------------
    # Navigation: Home (Welcome) / All Sessions Browser / Active Session
    # ------------------------------------------------------------------

    def _set_nav_active(self, which: str) -> None:
        self._btn_nav_home.setProperty("active", which == "home")
        self._btn_nav_browser.setProperty("active", which == "browser")
        for b in (self._btn_nav_home, self._btn_nav_browser):
            b.style().unpolish(b)
            b.style().polish(b)
        if which != "session":
            self._sess_list.clearSelection()
            self._sync_sidebar_selection_styles(None)

    def _show_welcome_page(self) -> None:
        self._active_session = None
        self._welcome_page.refresh_recent(self._sessions)
        self._main_stack.setCurrentIndex(0)
        self._title_bar.set_center_title(tr("Home"))
        self._set_nav_active("home")
        self._update_queue_banner()

    def _show_session_browser(self) -> None:
        self._active_session = None
        self._browser_page.set_sessions(self._sessions)
        self._main_stack.setCurrentIndex(1)
        self._title_bar.set_center_title(tr("All Sessions"))
        self._set_nav_active("browser")
        self._update_queue_banner()

    def _open_session_by_id(self, session_id: str) -> None:
        # If this session is actively scanning in the background, bind directly to its live state.
        if (
            self._running_job is not None
            and self._running_job.session_id == session_id
            and self._running_session_data is not None
        ):
            loaded = self._running_session_data
        else:
            loaded = self._session_store.load_session(session_id)
        if loaded is None:
            return
        self._active_session = loaded
        self._session_rules_dirty = False
        self._sync_workspace_from_session(loaded)
        self._main_stack.setCurrentIndex(2)
        self._title_bar.set_center_title(loaded.name)
        self._set_nav_active("session")
        self._highlight_sidebar_session(session_id)
        self._update_queue_banner()

    # ------------------------------------------------------------------
    # Sessions Index, Search, Naming, Rename, Duplicate, Delete
    # ------------------------------------------------------------------

    def _reload_sessions_index(self) -> None:
        self._sessions = self._session_store.list_sessions()
        self._populate_sidebar_sessions()
        self._welcome_page.refresh_recent(self._sessions)
        self._browser_page.set_sessions(self._sessions)

    def _queue_position(self, session_id: str) -> int:
        """Return 1-based queue position for session_id, or 0 if not queued."""
        for i, job in enumerate(self._scan_queue, start=1):
            if job.session_id == session_id:
                return i
        return 0

    def _is_session_running(self, session_id: str) -> bool:
        return self._running_job is not None and self._running_job.session_id == session_id

    def _any_scan_running(self) -> bool:
        return self._running_job is not None

    def _populate_sidebar_sessions(self) -> None:
        query = self._txt_side_search.text().strip().casefold()
        self._filtered_sessions = []
        for s in self._sessions:
            if query:
                file_names = " ".join(Path(d.input_path).name for d in s.documents).casefold()
                if query not in s.name.casefold() and query not in file_names:
                    continue
            self._filtered_sessions.append(s)

        self._sess_list.blockSignals(True)
        self._sess_list.clear()
        active_id = self._active_session.id if self._active_session else None
        spinner = _SPINNER_FRAMES[self._spinner_idx % len(_SPINNER_FRAMES)]
        for idx, s in enumerate(self._filtered_sessions):
            tag = tr("{n} file(s)", n=len(s.documents))
            status_color: Optional[str] = None
            if self._is_session_running(s.id):
                pct = int(round(self._scan_permille / 10.0))
                subtitle = f"{tag}  •  {spinner} {tr('Scanning {pct}%', pct=pct)}"
                status_color = "#93c5fd"
            else:
                qpos = self._queue_position(s.id)
                if qpos > 0:
                    subtitle = f"{tag}  •  ⏳ {tr('Queued #{pos}', pos=qpos)}"
                    status_color = "#fbbf24"
                else:
                    subtitle = tag
            item = QListWidgetItem()
            item.setData(Qt.ItemDataRole.UserRole, s.id)
            item.setSizeHint(QSize(0, 52))
            self._sess_list.addItem(item)
            row_widget = _SidebarSessionRowWidget(s.id, s.name, subtitle)
            row_widget.set_content(s.name, subtitle, status_color=status_color)
            row_widget.rename_clicked.connect(self._rename_session_by_id)
            is_sel = bool(active_id and s.id == active_id)
            row_widget.set_selected(is_sel)
            self._sess_list.setItemWidget(item, row_widget)
            if is_sel:
                self._sess_list.setCurrentRow(idx)
        self._sess_list.blockSignals(False)

    def _sync_sidebar_selection_styles(self, active_id: Optional[str]) -> None:
        for i in range(self._sess_list.count()):
            item = self._sess_list.item(i)
            if item is None:
                continue
            w = self._sess_list.itemWidget(item)
            if isinstance(w, _SidebarSessionRowWidget):
                w.set_selected(bool(active_id and item.data(Qt.ItemDataRole.UserRole) == active_id))

    def _highlight_sidebar_session(self, session_id: str) -> None:
        self._sess_list.blockSignals(True)
        for i in range(self._sess_list.count()):
            item = self._sess_list.item(i)
            if item and item.data(Qt.ItemDataRole.UserRole) == session_id:
                self._sess_list.setCurrentRow(i)
                break
        self._sess_list.blockSignals(False)
        self._sync_sidebar_selection_styles(session_id)

    def _on_sidebar_session_clicked(self, item: QListWidgetItem) -> None:
        sid = item.data(Qt.ItemDataRole.UserRole)
        if sid:
            self._open_session_by_id(sid)

    def _create_new_session_prompt(self) -> None:
        # Never block creating new sessions while another session scans in the background!
        default_name = tr("Session {dt}", dt=datetime.now().strftime("%Y-%m-%d %H:%M"))
        name, ok = QInputDialog.getText(
            self,
            tr("New Session"),
            tr("Give this session a name (or press Enter to keep the default):"),
            text=default_name,
        )
        if not ok:
            return
        chosen = name.strip() or default_name
        new_sess = self._session_store.create_session(name=chosen)
        self._reload_sessions_index()
        self._open_session_by_id(new_sess.id)

    def _rename_session_by_id(self, session_id: str) -> None:
        # Use in-memory active/running session when renaming so unsaved state isn't overwritten.
        if self._active_session and self._active_session.id == session_id:
            sess = self._active_session
        elif self._running_session_data and self._running_session_data.id == session_id:
            sess = self._running_session_data
        else:
            sess = self._session_store.load_session(session_id)
        if sess is None:
            return
        new_name, ok = QInputDialog.getText(self, tr("Rename Session"), tr("Session name:"), text=sess.name)
        cleaned = new_name.strip()
        if ok and cleaned and cleaned != sess.name:
            sess.name = cleaned
            self._session_store.save_session(sess)
            if self._active_session and self._active_session.id == session_id:
                self._active_session.name = cleaned
                if self._main_stack.currentIndex() == 2:
                    self._title_bar.set_center_title(cleaned)
            if self._running_session_data and self._running_session_data.id == session_id:
                self._running_session_data.name = cleaned
            if self._running_job and self._running_job.session_id == session_id:
                self._running_job.session_name = cleaned
            for job in self._scan_queue:
                if job.session_id == session_id:
                    job.session_name = cleaned
            self._reload_sessions_index()
            self._update_queue_banner()

    def _duplicate_session_by_id(self, session_id: str) -> None:
        sess = self._session_store.load_session(session_id)
        if sess is None:
            return
        copy = sess.model_copy(deep=True)
        copy.id = f"sess-{uuid.uuid4().hex[:10]}"
        copy.name = tr("{name} (Copy)", name=sess.name)
        copy.last_export_zip_path = None
        copy.created_at = datetime.now().isoformat(timespec="seconds")
        self._session_store.save_session(copy)
        self._reload_sessions_index()

    def _delete_session_by_id(self, session_id: str) -> None:
        sess = self._session_store.load_session(session_id)
        if sess is None:
            return
        if self._is_session_running(session_id):
            QMessageBox.information(
                self,
                tr("Session Currently Scanning"),
                tr("\"{name}\" is currently being scanned. Cancel the scan first before deleting it.", name=sess.name),
            )
            return
        ans = QMessageBox.question(
            self,
            tr("Delete Session"),
            tr(
                "Delete session \"{name}\"?\n(Your original files and any exported ZIPs on disk stay untouched.)",
                name=sess.name,
            ),
        )
        if ans == QMessageBox.StandardButton.Yes:
            self._scan_queue = [j for j in self._scan_queue if j.session_id != session_id]
            self._session_store.delete_session(session_id)
            if self._active_session and self._active_session.id == session_id:
                self._active_session = None
            self._reload_sessions_index()
            self._update_queue_banner()
            if self._main_stack.currentIndex() == 2 and self._active_session is None:
                self._show_welcome_page()

    # ------------------------------------------------------------------
    # Active Session Sync & Helpers
    # ------------------------------------------------------------------

    def _sync_workspace_from_session(self, session: SessionData) -> None:
        if self._main_stack.currentIndex() == 2:
            self._title_bar.set_center_title(session.name)

        self._txt_local_allow_input.clear()
        self._refresh_files_table()
        self._rebuild_local_rule_cards()
        self._rebuild_local_logo_cards()
        self._rebuild_local_allow_chips()
        self._update_session_rules_summary()
        self._update_action_buttons()

    def _save_active_session(self) -> None:
        if self._active_session is None:
            return
        self._session_store.save_session(self._active_session)
        self._reload_sessions_index()
        self._sync_workspace_from_session(self._active_session)

    def _get_effective_policy(self) -> PolicyConfig:
        if self._active_session is None:
            return self._global_policy.model_copy(deep=True)
        return build_effective_policy(self._global_policy, self._active_session)

    # Accessor used by tests & Playground
    def _get_current_policy(self) -> PolicyConfig:
        return self._get_effective_policy()

    def _mark_session_rules_dirty(self) -> None:
        if self._active_session and any(d.pages for d in self._active_session.documents):
            self._session_rules_dirty = True
        self._update_session_rules_summary()

    def _update_session_rules_summary(self) -> None:
        if self._active_session is None:
            self._lbl_local_rules_count.setText("0")
            self._lbl_local_logos_count.setText("0")
            self._lbl_local_allow_count.setText("0")
            self._btn_clear_local_allow.setVisible(False)
            self._lbl_session_rules_summary.setText("")
            return

        r_cnt = len(self._active_session.local_rules)
        l_cnt = len(self._active_session.local_logo_templates)
        e_cnt = len(self._active_session.local_allowlist)
        self._lbl_local_rules_count.setText(str(r_cnt))
        self._lbl_local_logos_count.setText(str(l_cnt))
        self._lbl_local_allow_count.setText(str(e_cnt))
        self._btn_clear_local_allow.setVisible(e_cnt > 0)

        base = tr("{r} rules • {l} logos • {e} exceptions", r=r_cnt, l=l_cnt, e=e_cnt)
        if self._session_rules_dirty:
            cue = tr("Click Apply to update documents")
            self._lbl_session_rules_summary.setText(f"{base}   •   {cue}")
            self._lbl_session_rules_summary.setStyleSheet("color: #fbbf24; font-size: 12px; font-weight: 600;")
        else:
            self._lbl_session_rules_summary.setText(base)
            self._lbl_session_rules_summary.setStyleSheet("")

    # ------------------------------------------------------------------
    # Session-Scoped Rule Cards + Promote to Global
    # ------------------------------------------------------------------

    def _rebuild_local_rule_cards(self) -> None:
        while self._local_cards_lay.count():
            item = self._local_cards_lay.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        if self._active_session is None or not self._active_session.local_rules:
            empty_wrap = QWidget()
            empty_wrap.setStyleSheet("background: transparent;")
            el = QVBoxLayout(empty_wrap)
            el.setAlignment(Qt.AlignmentFlag.AlignCenter)
            el.setContentsMargins(24, 36, 24, 36)
            el.setSpacing(8)

            badge = QLabel("Aa")
            badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
            badge.setFixedSize(44, 44)
            badge.setStyleSheet(
                "background-color: #1e293b; color: #60a5fa; border: 1px solid #334155;"
                "border-radius: 11px; font-size: 17px; font-weight: 700;"
            )
            lbl_t = QLabel(tr("No custom phrase rules yet"))
            lbl_t.setAlignment(Qt.AlignmentFlag.AlignCenter)
            lbl_t.setStyleSheet("color: #e2e8f0; font-size: 14px; font-weight: 600;")
            lbl_s = QLabel(tr("Hide extra words, wildcard templates, or topics in this session."))
            lbl_s.setObjectName("mutedLabel")
            lbl_s.setWordWrap(True)
            lbl_s.setAlignment(Qt.AlignmentFlag.AlignCenter)

            el.addWidget(badge, 0, Qt.AlignmentFlag.AlignHCenter)
            el.addWidget(lbl_t)
            el.addWidget(lbl_s)
            self._local_cards_lay.addStretch(1)
            self._local_cards_lay.addWidget(empty_wrap)
            self._local_cards_lay.addStretch(1)
            return

        for idx, rule in enumerate(self._active_session.local_rules):
            self._local_cards_lay.addWidget(self._build_local_rule_card(idx, rule))
        self._local_cards_lay.addStretch(1)

    def _build_local_rule_card(self, idx: int, rule: SentenceRule) -> QFrame:
        card = QFrame()
        card.setObjectName("card")
        row = QHBoxLayout(card)
        row.setContentsMargins(12, 10, 10, 10)
        row.setSpacing(10)

        cb = QCheckBox("")
        cb.setChecked(rule.enabled)
        cb.toggled.connect(lambda checked, i=idx: self._toggle_local_rule(i, checked))
        row.addWidget(cb, 0, Qt.AlignmentFlag.AlignTop)

        info = QVBoxLayout()
        info.setSpacing(4)
        top = QHBoxLayout()
        top.setSpacing(6)
        lbl_name = QLabel(localize_rule_name(rule.name))
        lbl_name.setObjectName("cardTitle")
        p_mode = QLabel(tr(_FRIENDLY_MODE_LABELS.get(rule.mode, rule.mode.value)))
        p_mode.setObjectName("scopeBadgeLocal")
        p_act = QLabel(tr(_FRIENDLY_ACTION_LABELS.get(rule.action, rule.action.value)))
        p_act.setObjectName("scopeBadgeGlobal")
        top.addWidget(lbl_name)
        top.addWidget(p_mode)
        top.addWidget(p_act)
        top.addStretch(1)
        info.addLayout(top)

        preview = "  •  ".join(rule.patterns[:4])
        if len(rule.patterns) > 4:
            preview += tr(" (+{n} more)", n=len(rule.patterns) - 4)
        lbl_p = QLabel(preview)
        lbl_p.setObjectName("mutedLabel")
        lbl_p.setWordWrap(True)
        info.addWidget(lbl_p)
        row.addLayout(info, 1)

        btn_promote = QPushButton(tr("↑ Global"))
        btn_promote.setObjectName("compactBtn")
        btn_promote.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_promote.setToolTip(tr("Copy this rule into Global Settings so it applies to all future sessions"))
        btn_promote.clicked.connect(lambda _=False, i=idx: self._promote_local_rule(i))

        btn_edit = QPushButton("✎")
        btn_edit.setObjectName("iconBtn")
        btn_edit.setFixedSize(30, 30)
        btn_edit.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_edit.setToolTip(tr("Edit"))
        btn_edit.clicked.connect(lambda _=False, i=idx: self._edit_local_rule(i))

        btn_del = QPushButton()
        btn_del.setObjectName("iconBtn")
        btn_del.setIcon(self._ico_trash)
        btn_del.setIconSize(QSize(16, 16))
        btn_del.setFixedSize(30, 30)
        btn_del.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_del.setToolTip(tr("Delete"))
        btn_del.clicked.connect(lambda _=False, i=idx: self._delete_local_rule(i))

        row.addWidget(btn_promote, 0, Qt.AlignmentFlag.AlignVCenter)
        row.addWidget(btn_edit, 0, Qt.AlignmentFlag.AlignVCenter)
        row.addWidget(btn_del, 0, Qt.AlignmentFlag.AlignVCenter)
        return card

    def _toggle_local_rule(self, idx: int, enabled: bool) -> None:
        if self._active_session and 0 <= idx < len(self._active_session.local_rules):
            self._active_session.local_rules[idx].enabled = enabled
            self._session_store.save_session(self._active_session)
            self._mark_session_rules_dirty()

    # ------------------------------------------------------------------
    # Session-Scoped Keep-Visible Exceptions (Interactive Pill Chips)
    # ------------------------------------------------------------------

    def _rebuild_local_allow_chips(self) -> None:
        while self._local_allow_chips_lay.count():
            item = self._local_allow_chips_lay.takeAt(0)
            if item and item.widget():
                item.widget().deleteLater()

        terms = self._active_session.local_allowlist if self._active_session else []
        if not terms:
            lbl_empty = QLabel(tr("Words listed here will never be hidden in this session."))
            lbl_empty.setObjectName("mutedLabel")
            lbl_empty.setWordWrap(True)
            lbl_empty.setContentsMargins(2, 6, 2, 6)
            self._local_allow_chips_lay.addWidget(lbl_empty)
            return

        for idx, term in enumerate(terms):
            chip = QFrame()
            chip.setObjectName("allowChip")
            cl = QHBoxLayout(chip)
            cl.setContentsMargins(10, 3, 5, 3)
            cl.setSpacing(4)
            lbl = QLabel(term)
            lbl.setStyleSheet("font-size: 12px; color: #e2e8f0;")
            btn_x = QPushButton("×")
            btn_x.setObjectName("chipRemoveBtn")
            btn_x.setCursor(Qt.CursorShape.PointingHandCursor)
            btn_x.setToolTip(tr("Remove"))
            btn_x.clicked.connect(lambda _=False, i=idx: self._remove_local_allow_term(i))
            cl.addWidget(lbl)
            cl.addWidget(btn_x)
            self._local_allow_chips_lay.addWidget(chip)

    def _add_local_allow_from_input(self) -> None:
        if self._active_session is None:
            return
        raw = self._txt_local_allow_input.text().strip()
        if not raw:
            return
        # Support pasting multi-line text directly into the quick-add field
        existing_lower = {t.lower() for t in self._active_session.local_allowlist}
        added = False
        for part in raw.splitlines():
            clean = part.strip()
            if clean and clean.lower() not in existing_lower:
                self._active_session.local_allowlist.append(clean)
                existing_lower.add(clean.lower())
                added = True
        self._txt_local_allow_input.clear()
        if added:
            self._session_store.save_session(self._active_session)
            self._rebuild_local_allow_chips()
            self._mark_session_rules_dirty()

    def _remove_local_allow_term(self, idx: int) -> None:
        if self._active_session and 0 <= idx < len(self._active_session.local_allowlist):
            self._active_session.local_allowlist.pop(idx)
            self._session_store.save_session(self._active_session)
            self._rebuild_local_allow_chips()
            self._mark_session_rules_dirty()

    def _clear_local_allowlist(self) -> None:
        if self._active_session and self._active_session.local_allowlist:
            self._active_session.local_allowlist.clear()
            self._session_store.save_session(self._active_session)
            self._rebuild_local_allow_chips()
            self._mark_session_rules_dirty()

    def _add_local_rule(self) -> None:
        if self._active_session is None:
            return
        dlg = RuleEditorDialog(parent=self)
        enable_dialog_maximize(dlg)
        dlg.setWindowTitle(tr("Add Rule for This Session"))
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self._active_session.local_rules.append(dlg.build_rule(enabled=True))
            self._mark_session_rules_dirty()
            self._save_active_session()

    def _edit_local_rule(self, idx: int) -> None:
        if self._active_session is None or not (0 <= idx < len(self._active_session.local_rules)):
            return
        existing = self._active_session.local_rules[idx]
        dlg = RuleEditorDialog(rule=existing, parent=self)
        enable_dialog_maximize(dlg)
        dlg.setWindowTitle(tr("Edit Session Rule"))
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self._active_session.local_rules[idx] = dlg.build_rule(enabled=existing.enabled)
            self._mark_session_rules_dirty()
            self._save_active_session()

    def _delete_local_rule(self, idx: int) -> None:
        if self._active_session is None or not (0 <= idx < len(self._active_session.local_rules)):
            return
        self._active_session.local_rules.pop(idx)
        self._mark_session_rules_dirty()
        self._save_active_session()

    def _promote_local_rule(self, idx: int) -> None:
        if self._active_session is None or not (0 <= idx < len(self._active_session.local_rules)):
            return
        rule = self._active_session.local_rules[idx]
        promoted = promote_rule_to_global(
            session=self._active_session,
            rule_id=rule.id,
            global_policy=self._global_policy,
            remove_from_session=False,
        )
        if promoted is not None:
            save_policy(self._global_policy)
            self.statusBar().showMessage(tr("Added \"{name}\" to Global Settings.", name=promoted.name))
            QMessageBox.information(
                self,
                tr("Added to Global Settings"),
                tr("\"{name}\" will now apply automatically to all future sessions.", name=promoted.name),
            )

    # ------------------------------------------------------------------
    # Session-Scoped Logos & Screenshots + Promote to Global
    # ------------------------------------------------------------------

    def _rebuild_local_logo_cards(self) -> None:
        while self._local_logos_lay.count():
            item = self._local_logos_lay.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        if self._active_session is None or not self._active_session.local_logo_templates:
            drop_area = _LogoEmptyDropArea()
            drop_area.clicked.connect(self._upload_local_logo)
            self._local_logos_lay.addWidget(drop_area, 1)
            return

        for idx, tmpl in enumerate(self._active_session.local_logo_templates):
            self._local_logos_lay.addWidget(self._build_local_logo_card(idx, tmpl))
        self._local_logos_lay.addStretch(1)

    def _build_local_logo_card(self, idx: int, tmpl: LogoTemplate) -> QFrame:
        card = QFrame()
        card.setObjectName("card")
        row = QHBoxLayout(card)
        row.setContentsMargins(10, 8, 8, 8)
        row.setSpacing(10)

        chk = QCheckBox("")
        chk.setChecked(tmpl.enabled)
        chk.toggled.connect(lambda checked, i=idx: self._toggle_local_logo(i, checked))
        row.addWidget(chk, 0, Qt.AlignmentFlag.AlignVCenter)

        thumb = QLabel()
        thumb.setFixedSize(58, 38)
        thumb.setAlignment(Qt.AlignmentFlag.AlignCenter)
        thumb.setStyleSheet(
            "background-color: #f8fafc; border: 1px solid #334155; border-radius: 5px; padding: 2px;"
        )
        pm = qpixmap_from_logo_b64(tmpl.image_b64, 52, 32)
        if not pm.isNull():
            thumb.setPixmap(pm)
        row.addWidget(thumb, 0, Qt.AlignmentFlag.AlignVCenter)

        zone_map = {
            "header": tr("Header"),
            "footer": tr("Footer"),
            "header_footer": tr("Header & Footer"),
            "full": tr("Full Page"),
        }
        zone_lbl = zone_map.get(getattr(tmpl, "zone", "full"), tr("Full Page"))
        info = QVBoxLayout()
        info.setSpacing(2)
        lbl_name = QLabel(tmpl.name)
        lbl_name.setStyleSheet("font-size: 13px; font-weight: 600; color: #f1f5f9;")
        lbl_meta = QLabel(f"{tmpl.width_px}×{tmpl.height_px} px  •  {zone_lbl}")
        lbl_meta.setObjectName("mutedLabel")
        info.addWidget(lbl_name)
        info.addWidget(lbl_meta)
        row.addLayout(info, 1)

        btn_prom = QPushButton(tr("↑ Global"))
        btn_prom.setObjectName("compactBtn")
        btn_prom.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_prom.setToolTip(tr("Copy this logo rule into Global Settings so it applies to all future sessions"))
        btn_prom.clicked.connect(lambda _=False, i=idx: self._promote_local_logo(i))

        btn_del = QPushButton()
        btn_del.setObjectName("iconBtn")
        btn_del.setIcon(self._ico_trash)
        btn_del.setIconSize(QSize(16, 16))
        btn_del.setFixedSize(30, 30)
        btn_del.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_del.setToolTip(tr("Remove"))
        btn_del.clicked.connect(lambda _=False, i=idx: self._delete_local_logo(i))

        row.addWidget(btn_prom, 0, Qt.AlignmentFlag.AlignVCenter)
        row.addWidget(btn_del, 0, Qt.AlignmentFlag.AlignVCenter)
        return card

    def _drop_local_logos(self, paths: list[Path]) -> None:
        if self._active_session is None or not paths:
            return
        added = 0
        for p in paths:
            try:
                tmpl = file_to_logo_template(p, name=p.stem)
                self._active_session.local_logo_templates.append(tmpl)
                added += 1
            except Exception as exc:
                QMessageBox.warning(self, tr("Invalid Image"), tr("Could not read image:\n{exc}", exc=exc))
        if added:
            self._mark_session_rules_dirty()
            self._save_active_session()

    def _upload_local_logo(self) -> None:
        if self._active_session is None:
            return
        path_str, _ = QFileDialog.getOpenFileName(
            self,
            tr("Select Logo or Screenshot Image"),
            "",
            tr("Images (*.png *.jpg *.jpeg *.bmp *.webp)"),
        )
        if not path_str:
            return
        p = Path(path_str)
        name, ok = QInputDialog.getText(
            self,
            tr("Name This Logo Rule"),
            tr("Give this logo or stamp a short name:"),
            text=p.stem,
        )
        if not ok:
            return
        try:
            tmpl = file_to_logo_template(p, name=name.strip() or p.stem)
        except Exception as exc:
            QMessageBox.warning(self, tr("Invalid Image"), tr("Could not read image:\n{exc}", exc=exc))
            return
        self._active_session.local_logo_templates.append(tmpl)
        self._mark_session_rules_dirty()
        self._save_active_session()

    def _paste_local_logo(self) -> None:
        if self._active_session is None:
            return
        qimg = QApplication.clipboard().image()
        if qimg.isNull():
            QMessageBox.information(
                self,
                tr("No Screenshot in Clipboard"),
                tr("Copy a screenshot first (for example using Win+Shift+S), then click 'Paste Screenshot'."),
            )
            return
        default_name = f"Logo {len(self._active_session.local_logo_templates) + 1}"
        name, ok = QInputDialog.getText(
            self,
            tr("Name This Logo Rule"),
            tr("Give this logo or stamp a short name:"),
            text=default_name,
        )
        if not ok:
            return
        tmpl = pil_image_to_logo_template(pil_image_from_qimage(qimg), name=name.strip() or default_name)
        self._active_session.local_logo_templates.append(tmpl)
        self._mark_session_rules_dirty()
        self._save_active_session()

    def _toggle_local_logo(self, idx: int, enabled: bool) -> None:
        if self._active_session and 0 <= idx < len(self._active_session.local_logo_templates):
            self._active_session.local_logo_templates[idx].enabled = enabled
            self._session_store.save_session(self._active_session)
            self._mark_session_rules_dirty()

    def _delete_local_logo(self, idx: int) -> None:
        if self._active_session and 0 <= idx < len(self._active_session.local_logo_templates):
            self._active_session.local_logo_templates.pop(idx)
            self._mark_session_rules_dirty()
            self._save_active_session()

    def _promote_local_logo(self, idx: int) -> None:
        if self._active_session is None or not (0 <= idx < len(self._active_session.local_logo_templates)):
            return
        tmpl = self._active_session.local_logo_templates[idx]
        promoted = promote_logo_to_global(
            session=self._active_session,
            logo_id=tmpl.id,
            global_policy=self._global_policy,
            remove_from_session=False,
        )
        if promoted is not None:
            save_policy(self._global_policy)
            self.statusBar().showMessage(tr("Added \"{name}\" to Global Settings.", name=promoted.name))
            QMessageBox.information(
                self,
                tr("Added to Global Settings"),
                tr("\"{name}\" will now apply automatically to all future sessions.", name=promoted.name),
            )

    # ------------------------------------------------------------------
    # Global Settings (Single Gear Button in Left Sidebar)
    # ------------------------------------------------------------------

    def _open_global_settings(self) -> None:
        dlg = GlobalSettingsDialog(
            policy=self._global_policy,
            pipeline=self._pipeline,
            get_policy_fn=self._get_effective_policy,
            analytics_store=self._analytics,
            get_sessions_fn=lambda: self._sessions,
            parent=self,
        )
        dlg.policy_changed.connect(self._on_global_policy_changed)
        dlg.language_changed.connect(lambda _lang: self._rebuild_ui_for_language())
        dlg.exec()

    def _on_global_policy_changed(self, policy: PolicyConfig) -> None:
        self._global_policy = policy
        self._pipeline.configure_from_policy(policy)
        save_policy(policy)
        self._welcome_page.set_bundled_pack_available(has_pending_bundled_pack())

    def _unlock_bundled_rule_pack(self) -> None:
        pack_path = get_bundled_pack_path()
        if pack_path is None:
            self._welcome_page.set_bundled_pack_available(False)
            return
        try:
            raw = pack_path.read_bytes()
            hdr = inspect_pack_header(raw)
        except Exception as exc:
            QMessageBox.critical(self, tr("Import Failed"), tr("Invalid rules file:\n{exc}", exc=exc))
            return

        pack_name = str(hdr.get("pack_name") or pack_path.name)
        pwd, ok = QInputDialog.getText(
            self,
            tr("Unlock Rule Pack"),
            tr("Enter the passphrase to unlock \"{name}\":", name=pack_name),
            echo=QLineEdit.EchoMode.Password,
        )
        if not ok or not pwd:
            return
        try:
            payload = decrypt_pack(raw, pwd)
        except InvalidPackPasswordError:
            QMessageBox.warning(
                self,
                tr("Incorrect Password"),
                tr("The passphrase is incorrect or the pack file is damaged."),
            )
            return
        except Exception as exc:
            QMessageBox.critical(self, tr("Import Failed"), tr("Invalid rules file:\n{exc}", exc=exc))
            return

        r_cnt, l_cnt = merge_pack_into_policy(self._global_policy, payload)
        mark_pack_unlocked(pack_path)
        save_policy(self._global_policy)
        self._welcome_page.set_bundled_pack_available(False)
        QMessageBox.information(
            self,
            tr("Rule Pack Unlocked"),
            tr(
                "Unlocked and activated {r} rule(s) and {l} logo template(s) in your local profile.\n"
                "You won't need to enter this password again.",
                r=r_cnt,
                l=l_cnt,
            ),
        )

    # ------------------------------------------------------------------
    # Documents Table, Scanning, Review Studio & Clean ZIP Export
    # ------------------------------------------------------------------

    def _refresh_files_table(self) -> None:
        self._table.setRowCount(0)
        if self._active_session is None:
            self._table.update_overlays()
            self._table_top_bar.setVisible(False)
            return
        is_running_this = self._is_session_running(self._active_session.id)
        spinner = _SPINNER_FRAMES[self._spinner_idx % len(_SPINNER_FRAMES)]
        for row, sdoc in enumerate(self._active_session.documents):
            self._table.insertRow(row)
            self._table.setItem(row, 0, QTableWidgetItem(Path(sdoc.input_path).name))
            self._update_row_display(row, sdoc.result)
            if is_running_this and row in self._row_stage_text:
                st_item = QTableWidgetItem(f"{spinner} {self._row_stage_text[row]}")
                st_item.setForeground(QColor("#93c5fd"))
                self._table.setItem(row, 1, st_item)
        self._table.update_overlays()
        self._table_top_bar.setVisible(self._table.rowCount() > 0)

    def _update_row_display(self, row: int, res: FileProcessResult) -> None:
        label_map = {
            "queued": tr("Not Scanned"),
            "processing": tr("Scanning..."),
            "ready_for_review": tr("Ready to Review"),
            "approved": tr("Approved"),
            "redacted": tr("Approved"),
            "needs_review": tr("Needs Attention"),
            "error": tr("Could Not Read"),
        }
        status_item = QTableWidgetItem(label_map.get(res.status, res.status.replace("_", " ").title()))
        if res.status in ("approved", "redacted"):
            status_item.setForeground(QColor("#34d399"))
        elif res.status == "ready_for_review":
            status_item.setForeground(QColor("#60a5fa"))
        elif res.status == "needs_review":
            status_item.setForeground(QColor("#f59e0b"))
        elif res.status == "error":
            status_item.setForeground(QColor("#f87171"))
        self._table.setItem(row, 1, status_item)

        self._table.setItem(row, 2, QTableWidgetItem(str(res.page_count) if res.page_count else "—"))
        self._table.setItem(row, 3, QTableWidgetItem(str(res.redacted_spans_count) if res.page_count else "—"))
        self._table.setItem(row, 4, QTableWidgetItem(str(res.dropped_sentences_count) if res.page_count else "—"))

        notes = (
            "; ".join(localize_review_reason(r) for r in res.review_reasons)
            if res.review_reasons
            else (localize_review_reason(res.error_message) if res.error_message else ("OK" if res.page_count else "—"))
        )
        notes_item = QTableWidgetItem(notes)
        if res.error_message or res.review_reasons:
            notes_item.setToolTip(notes)
            if res.status == "error":
                notes_item.setForeground(QColor("#fca5a5"))
        self._table.setItem(row, 5, notes_item)

        # Column 6: Clean uniform icon actions (Review eye icon + optional Retry + Remove trash icon)
        sdoc = (
            self._active_session.documents[row]
            if self._active_session is not None and 0 <= row < len(self._active_session.documents)
            else None
        )
        has_pages = bool(sdoc and sdoc.pages)
        has_failed_pages = bool(sdoc and any(p.error_message for p in sdoc.pages))
        can_retry = bool(
            sdoc
            and (
                has_failed_pages
                or res.status == "error"
                or (res.status == "needs_review" and not has_pages)
            )
        )

        act_wrap = QWidget()
        act_wrap.setStyleSheet("background: transparent;")
        act_lay = QHBoxLayout(act_wrap)
        act_lay.setContentsMargins(6, 2, 6, 2)
        act_lay.setSpacing(5)
        act_lay.setAlignment(Qt.AlignmentFlag.AlignCenter)

        if has_pages:
            btn_rev = QPushButton("")
            btn_rev.setObjectName("iconBtn")
            btn_rev.setIcon(self._ico_review)
            btn_rev.setIconSize(QSize(16, 16))
            btn_rev.setFixedSize(30, 30)
            btn_rev.setCursor(Qt.CursorShape.PointingHandCursor)
            btn_rev.setToolTip(tr("Review document"))
            btn_rev.clicked.connect(lambda _=False, r=row: self._open_review_studio(start_row=r))
            act_lay.addWidget(btn_rev)

        if can_retry:
            btn_retry = QPushButton("↻")
            btn_retry.setObjectName("iconBtn")
            btn_retry.setFixedSize(30, 30)
            btn_retry.setCursor(Qt.CursorShape.PointingHandCursor)
            btn_retry.setToolTip(
                tr("Retry failed page(s) in safe CPU mode")
                if has_failed_pages
                else tr("Retry reading this document in safe CPU mode")
            )
            btn_retry.clicked.connect(
                lambda _=False, r=row: QTimer.singleShot(0, lambda idx=r: self._retry_rows([idx]))
            )
            act_lay.addWidget(btn_retry)

        btn_del = QPushButton("")
        btn_del.setObjectName("iconBtn")
        btn_del.setIcon(self._ico_trash)
        btn_del.setIconSize(QSize(16, 16))
        btn_del.setFixedSize(30, 30)
        btn_del.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_del.setToolTip(tr("Remove document from session"))
        btn_del.clicked.connect(
            lambda _=False, r=row: QTimer.singleShot(0, lambda idx=r: self._remove_file_at(idx))
        )
        act_lay.addWidget(btn_del)
        self._table.setCellWidget(row, 6, act_wrap)

    def _browse_files(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(
            self,
            tr("Select Documents"),
            "",
            tr("Documents (*.pdf *.png *.jpg *.jpeg *.tif *.tiff *.bmp *.webp)"),
        )
        if files:
            self._add_paths([Path(f) for f in files])

    def _browse_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, tr("Select Folder"))
        if folder:
            self._add_paths([Path(folder)])

    def _add_paths(self, paths: list[Path]) -> None:
        if self._active_session is None or self._is_session_running(self._active_session.id):
            return
        new_files = collect_input_files(paths, recursive=True)
        existing = {Path(d.input_path).resolve() for d in self._active_session.documents}
        added = 0
        for f in new_files:
            if f.resolve() not in existing:
                self._active_session.documents.append(
                    SessionDocument(
                        input_path=str(f),
                        result=FileProcessResult(input_path=str(f), status="queued"),
                    )
                )
                existing.add(f.resolve())
                added += 1
        if added:
            self._save_active_session()

    def _remove_file_at(self, row: int) -> None:
        if self._active_session is None or self._is_session_running(self._active_session.id):
            return
        if 0 <= row < len(self._active_session.documents):
            self._active_session.documents.pop(row)
            self._save_active_session()

    def _start_scan_and_review(self) -> None:
        if self._active_session is None or not self._active_session.documents:
            QMessageBox.information(
                self,
                tr("No Documents"),
                tr("Drop or click above to add at least one document first."),
            )
            return
        sid = self._active_session.id
        # Clicking the button while this session is queued removes it cleanly from the queue.
        if self._queue_position(sid) > 0:
            self._remove_from_queue(sid)
            return
        if self._is_session_running(sid):
            return

        unscanned = [d for d in self._active_session.documents if not d.pages]
        if not unscanned:
            self._open_review_studio(start_row=0)
            return
        self._enqueue_or_start_job(
            session=self._active_session,
            reanalyze_cached_only=False,
            open_review_after=True,
        )

    def _reapply_rules_fast(self) -> None:
        if self._active_session is None or not any(d.pages for d in self._active_session.documents):
            QMessageBox.information(
                self,
                tr("Analyze First"),
                tr("Click 'Analyze Documents' once before re-scanning with rules."),
            )
            return
        self._session_rules_dirty = False
        self._update_session_rules_summary()
        # Switch to Documents tab so the user immediately sees the progress bar and scanning status.
        self._session_tabs.setCurrentIndex(0)
        self._enqueue_or_start_job(
            session=self._active_session,
            reanalyze_cached_only=True,
            open_review_after=False,
        )

    def _retry_rows(self, rows: list[int]) -> None:
        if self._active_session is None or not rows:
            return
        if self._is_session_running(self._active_session.id):
            return
        self._enqueue_or_start_job(
            session=self._active_session,
            reanalyze_cached_only=False,
            open_review_after=False,
            retry_rows=rows,
        )

    def _show_error_details_dialog(self, row: int) -> None:
        if self._active_session is None or not (0 <= row < len(self._active_session.documents)):
            return
        sdoc = self._active_session.documents[row]
        fname = Path(sdoc.input_path).name
        details: list[str] = []
        if sdoc.result.error_message:
            details.append(localize_review_reason(sdoc.result.error_message))
        for reason in sdoc.result.review_reasons:
            loc_reason = localize_review_reason(reason)
            if loc_reason not in details:
                details.append(loc_reason)
        for p in sdoc.pages:
            if p.error_message:
                details.append(
                    tr("Page {p}: {msg}", p=p.page_index + 1, msg=localize_review_reason(p.error_message))
                )
        body = "\n".join(f"• {d}" for d in details) if details else tr("No detailed error message recorded.")

        msg = QMessageBox(self)
        msg.setWindowTitle(tr("Document Read Error"))
        msg.setIcon(QMessageBox.Icon.Warning)
        msg.setText(tr("Could not fully read \"{name}\":\n\n{body}", name=fname, body=body))
        btn_retry = msg.addButton(tr("↻ Retry (Safe CPU Mode)"), QMessageBox.ButtonRole.ActionRole)
        msg.addButton(tr("Close"), QMessageBox.ButtonRole.RejectRole)
        msg.exec()
        if msg.clickedButton() == btn_retry:
            self._retry_rows([row])

    def _enqueue_or_start_job(
        self,
        session: SessionData,
        reanalyze_cached_only: bool,
        open_review_after: bool,
        retry_rows: Optional[list[int]] = None,
    ) -> None:
        """Start scanning immediately if idle, or append to the multi-session processing queue."""
        if self._is_session_running(session.id):
            return
        # Save latest edits (added files / local rules / logos) before queueing or starting.
        self._session_store.save_session(session)

        existing_pos = self._queue_position(session.id)
        if existing_pos > 0:
            self.statusBar().showMessage(
                tr("Added \"{name}\" to processing queue (#{pos}).", name=session.name, pos=existing_pos)
            )
            return

        job = QueuedScanJob(
            session_id=session.id,
            session_name=session.name,
            reanalyze_cached_only=reanalyze_cached_only,
            open_review_after=open_review_after,
            retry_rows=list(retry_rows) if retry_rows else None,
        )
        if self._any_scan_running():
            self._scan_queue.append(job)
            pos = len(self._scan_queue)
            self.statusBar().showMessage(
                tr("Added \"{name}\" to processing queue (#{pos}).", name=session.name, pos=pos)
            )
            self._populate_sidebar_sessions()
            self._update_action_buttons()
            self._update_queue_banner()
            return

        self._launch_job(job, preloaded_session=session)

    def _launch_job(self, job: QueuedScanJob, preloaded_session: Optional[SessionData] = None) -> None:
        """Start background SessionScanWorker for a single session job."""
        # Always pull freshest session data from memory/disk so edits made while queued are honored.
        if (
            self._active_session is not None
            and self._active_session.id == job.session_id
        ):
            session_data = self._active_session
        elif preloaded_session is not None and preloaded_session.id == job.session_id:
            session_data = preloaded_session
        else:
            loaded = self._session_store.load_session(job.session_id)
            if loaded is None:
                self._start_next_queued_job()
                return
            session_data = loaded

        job.session_name = session_data.name
        effective_policy = build_effective_policy(self._global_policy, session_data)
        if job.retry_rows:
            work_count = sum(1 for r in job.retry_rows if 0 <= r < len(session_data.documents))
        else:
            work_count = sum(
                1
                for d in session_data.documents
                if (bool(d.pages) if job.reanalyze_cached_only else (not d.pages))
            )
        if work_count == 0:
            self._start_next_queued_job()
            return

        self._running_job = job
        self._running_session_data = session_data
        self._scan_started_at = time.perf_counter()
        self._scan_permille = 0
        self._scan_warming_up = not (self._pipeline.ocr_engine.is_loaded and self._pipeline.pii_detector.is_loaded)
        self._scan_done_files = 0
        self._scan_total_files = work_count
        self._scan_live_detail = (
            tr("Loading offline AI && OCR models...") if self._scan_warming_up else tr("Starting...")
        )
        self._row_stage_text.clear()
        self._spinner_idx = 0

        self._worker = SessionScanWorker(
            session_id=job.session_id,
            pipeline=self._pipeline,
            docs=list(session_data.documents),
            effective_policy=effective_policy,
            reanalyze_cached_only=job.reanalyze_cached_only,
            open_review_after=job.open_review_after,
            retry_rows=job.retry_rows,
        )
        self._worker.file_started.connect(self._on_file_started)
        self._worker.file_stage_progress.connect(self._on_file_stage_progress)
        self._worker.doc_dual_progress.connect(self._on_doc_dual_progress)
        self._worker.batch_dual_progress.connect(self._on_batch_dual_progress)
        self._worker.file_finished.connect(self._on_file_finished)
        self._worker.scan_finished.connect(self._on_scan_finished)

        self._heartbeat_timer.start()
        self._populate_sidebar_sessions()
        self._update_action_buttons()
        self._update_queue_banner()
        self.statusBar().showMessage(
            tr("Scanning \"{name}\"  •  {detail}", name=job.session_name, detail=self._scan_live_detail)
        )
        self._worker.start()
        record_breadcrumb(
            "scan_started",
            files=work_count,
            reanalyze=job.reanalyze_cached_only,
            retry=bool(job.retry_rows),
            workers=effective_policy.processing_workers,
            gpu=effective_policy.use_gpu_acceleration,
            dpi=effective_policy.ocr_dpi,
        )

    def _start_next_queued_job(self) -> None:
        while self._scan_queue:
            next_job = self._scan_queue.pop(0)
            sess = self._session_store.load_session(next_job.session_id)
            if sess is not None and sess.documents:
                self._launch_job(next_job, preloaded_session=sess)
                return
        self._populate_sidebar_sessions()
        self._update_action_buttons()
        self._update_queue_banner()

    def _remove_from_queue(self, session_id: str) -> None:
        removed_name = ""
        kept: list[QueuedScanJob] = []
        for job in self._scan_queue:
            if job.session_id == session_id:
                removed_name = job.session_name
            else:
                kept.append(job)
        self._scan_queue = kept
        if removed_name:
            self.statusBar().showMessage(tr("Removed \"{name}\" from processing queue.", name=removed_name))
        self._populate_sidebar_sessions()
        self._update_action_buttons()
        self._update_queue_banner()

    def _clear_queue(self) -> None:
        self._scan_queue.clear()
        self._populate_sidebar_sessions()
        self._update_action_buttons()
        self._update_queue_banner()

    def _show_queue_menu(self) -> None:
        if not self._scan_queue:
            return
        menu = QMenu(self)
        for pos, job in enumerate(self._scan_queue, start=1):
            act = menu.addAction(f"#{pos}  •  " + tr("Remove \"{name}\" from Queue", name=job.session_name))
            act.triggered.connect(lambda _=False, sid=job.session_id: self._remove_from_queue(sid))
        menu.addSeparator()
        act_clear = menu.addAction(tr("Clear Queue"))
        act_clear.triggered.connect(self._clear_queue)
        menu.exec(self._btn_bg_queue.mapToGlobal(QPoint(0, 0)))

    def _jump_to_running_session(self) -> None:
        if self._running_job is not None:
            self._open_session_by_id(self._running_job.session_id)

    def _cancel_scan(self) -> None:
        if self._worker and self._worker.isRunning():
            self._worker.cancel()

    @staticmethod
    def _friendly_row_stage(stage: str, cur: int, tot: int) -> str:
        if stage == "loading_models":
            return tr("Loading models...")
        if stage == "ocr":
            return tr("OCR {cur}/{tot}", cur=cur, tot=tot)
        if stage == "extract":
            return tr("Reading {cur}/{tot}", cur=cur, tot=tot)
        if stage == "detect":
            return tr("Detecting {cur}/{tot}", cur=cur, tot=tot)
        if stage == "logos":
            return tr("Logos {cur}/{tot}", cur=cur, tot=tot)
        return tr("Scanning...")

    @staticmethod
    def _friendly_banner_stage(stage: str, cur: int, tot: int, fname: str) -> str:
        short_name = _elide_filename(fname, max_chars=38)
        if stage == "loading_models":
            return tr("Loading offline AI && OCR models...")
        if stage == "ocr":
            return f"{short_name} — " + tr("OCR page {cur}/{tot}...", cur=cur, tot=tot)
        if stage == "extract":
            return f"{short_name} — " + tr("Reading page {cur}/{tot}...", cur=cur, tot=tot)
        if stage == "detect":
            return f"{short_name} — " + tr("Detecting info {cur}/{tot}...", cur=cur, tot=tot)
        if stage == "logos":
            return f"{short_name} — " + tr("Matching logos {cur}/{tot}...", cur=cur, tot=tot)
        return short_name

    def _on_file_started(self, session_id: str, row: int) -> None:
        if self._running_job is None or self._running_job.session_id != session_id:
            return
        self._row_stage_text[row] = tr("Loading models...") if self._scan_warming_up else tr("Starting...")
        if self._active_session is not None and self._active_session.id == session_id:
            if 0 <= row < self._table.rowCount():
                spinner = _SPINNER_FRAMES[self._spinner_idx % len(_SPINNER_FRAMES)]
                item = QTableWidgetItem(f"{spinner} {self._row_stage_text[row]}")
                item.setForeground(QColor("#93c5fd"))
                self._table.setItem(row, 1, item)

    def _on_doc_dual_progress(
        self,
        session_id: str,
        row: int,
        ocr_done: int,
        analysis_done: int,
        total_pages: int,
    ) -> None:
        if self._running_job is None or self._running_job.session_id != session_id:
            return
        row_txt = tr("OCR {o}/{t} • Info {a}/{t}", o=ocr_done, a=analysis_done, t=max(1, total_pages))
        self._row_stage_text[row] = row_txt
        if self._active_session is not None and self._active_session.id == session_id:
            if 0 <= row < self._table.rowCount():
                spinner = _SPINNER_FRAMES[self._spinner_idx % len(_SPINNER_FRAMES)]
                item = QTableWidgetItem(f"{spinner} {row_txt}")
                item.setForeground(QColor("#93c5fd"))
                self._table.setItem(row, 1, item)

    def _on_batch_dual_progress(
        self,
        session_id: str,
        ocr_done: int,
        analysis_done: int,
        pages_known: int,
        files_done: int,
        files_total: int,
        stage: str,
        permille: int,
    ) -> None:
        if self._running_job is None or self._running_job.session_id != session_id:
            return
        self._scan_warming_up = stage == "loading_models"
        self._scan_permille = max(self._scan_permille, int(permille))
        if stage == "loading_models":
            self._scan_live_detail = tr("Loading offline AI && OCR models...")
        else:
            self._scan_live_detail = tr(
                "OCR: {o}/{p} p.  •  Analyzed: {a}/{p} p.  ({fd}/{ft} files)",
                o=ocr_done,
                a=analysis_done,
                p=max(1, pages_known),
                fd=files_done,
                ft=max(1, files_total),
            )
        self._sync_live_progress_widgets()

    def _on_file_stage_progress(
        self,
        session_id: str,
        row: int,
        stage: str,
        cur: int,
        tot: int,
        fname: str,
        permille: int,
    ) -> None:
        if self._running_job is None or self._running_job.session_id != session_id:
            return
        self._scan_warming_up = stage == "loading_models"
        self._scan_permille = max(self._scan_permille, int(permille))
        if stage != "done":
            row_txt = self._friendly_row_stage(stage, cur, tot)
            self._row_stage_text[row] = row_txt
            self._scan_live_detail = self._friendly_banner_stage(stage, cur, tot, fname)
            if self._active_session is not None and self._active_session.id == session_id:
                if 0 <= row < self._table.rowCount():
                    spinner = _SPINNER_FRAMES[self._spinner_idx % len(_SPINNER_FRAMES)]
                    item = QTableWidgetItem(f"{spinner} {row_txt}")
                    item.setForeground(QColor("#93c5fd"))
                    self._table.setItem(row, 1, item)
        self._sync_live_progress_widgets()

    def _on_file_finished(
        self,
        session_id: str,
        row: int,
        res: FileProcessResult,
        analysis: Optional[DocumentAnalysis],
        duration_sec: float = 0.0,
    ) -> None:
        self._row_stage_text.pop(row, None)
        self._scan_done_files += 1
        target_session = self._running_session_data
        if target_session is not None and target_session.id == session_id and 0 <= row < len(target_session.documents):
            sdoc = target_session.documents[row]
            sdoc.result = res
            if analysis is not None:
                sdoc.pages = analysis.pages
                sdoc.matches = analysis.matches
                dig_pages = max(0, res.page_count - res.scanned_pages)
                ext = Path(sdoc.input_path).suffix.lower()
                est_manual = estimate_manual_seconds(
                    digital_pages=dig_pages,
                    scanned_pages=res.scanned_pages,
                    redacted_spans=res.redacted_spans_count,
                    dropped_sentences=res.dropped_sentences_count,
                    transcribed_to_docx=ext in (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"),
                )
                self._analytics.record_event(
                    AnalyticsEvent(
                        event_type="document_scanned",
                        session_id=target_session.id,
                        doc_hash=hash_doc_id(sdoc.input_path),
                        file_ext=ext,
                        page_count=res.page_count,
                        digital_pages=dig_pages,
                        scanned_pages=res.scanned_pages,
                        min_ocr_confidence=res.min_ocr_confidence,
                        auto_spans=res.redacted_spans_count,
                        auto_sentences=res.dropped_sentences_count,
                        entity_counts=dict(res.counts_by_type or {}),
                        scan_duration_sec=duration_sec,
                        estimated_manual_sec=est_manual,
                        actual_total_sec=duration_sec,
                        time_saved_sec=max(0.0, est_manual - duration_sec),
                    )
                )
            # Persist incrementally after each finished document so progress is never lost!
            self._session_store.save_session(target_session)

            # Mirror directly into active table if the user is currently viewing this session.
            if self._active_session is not None and self._active_session.id == session_id:
                if self._active_session is not target_session and 0 <= row < len(self._active_session.documents):
                    self._active_session.documents[row] = sdoc
                if 0 <= row < self._table.rowCount():
                    self._update_row_display(row, res)
        self._sync_live_progress_widgets()

    def _on_scan_finished(self, session_id: str, open_review_after: bool, cancelled: bool) -> None:
        self._heartbeat_timer.stop()
        finished_job = self._running_job
        finished_session = self._running_session_data
        finished_name = finished_job.session_name if finished_job is not None else ""

        if finished_session is not None:
            self._session_store.save_session(finished_session)

        self._running_job = None
        self._running_session_data = None
        self._worker = None
        self._row_stage_text.clear()
        self._scan_warming_up = False
        self._scan_permille = 0

        self._reload_sessions_index()
        viewing_finished = (
            self._active_session is not None
            and self._active_session.id == session_id
            and self._main_stack.currentIndex() == 2
        )
        if viewing_finished and finished_session is not None:
            self._active_session = finished_session
            self._sync_workspace_from_session(finished_session)

        has_more_queued = bool(self._scan_queue)
        if cancelled:
            self.statusBar().showMessage(tr("Scan cancelled for \"{name}\".", name=finished_name))
        elif has_more_queued:
            self.statusBar().showMessage(
                tr("Finished \"{name}\" — starting next queued session...", name=finished_name)
            )
        else:
            self.statusBar().showMessage(tr("Finished \"{name}\" — ready for review.", name=finished_name))

        # Immediately launch the next queued session so unattended batch chains keep rolling!
        if has_more_queued:
            self._start_next_queued_job()
        else:
            self._update_action_buttons()
            self._update_queue_banner()

        # Only auto-open Review Studio if the user stayed on the finished session, didn't cancel,
        # and doesn't have another queued session actively running right behind it.
        if (
            viewing_finished
            and open_review_after
            and not cancelled
            and not has_more_queued
            and self._active_session is not None
        ):
            reviewable = [i for i, d in enumerate(self._active_session.documents) if d.pages]
            if reviewable:
                self._table.selectRow(reviewable[0])
                self._open_review_studio(start_row=reviewable[0])

    def _on_scan_heartbeat(self) -> None:
        """Runs every 150ms while scanning so spinner, elapsed timer, and progress always show live motion."""
        if not self._any_scan_running():
            self._heartbeat_timer.stop()
            self._update_queue_banner()
            return
        self._spinner_idx = (self._spinner_idx + 1) % len(_SPINNER_FRAMES)
        self._sync_live_progress_widgets()

        # Update sidebar badge every ~600ms (every 4th heartbeat tick) without flicker
        if self._spinner_idx % 4 == 0:
            self._update_sidebar_live_badges()

    def _update_sidebar_live_badges(self) -> None:
        """In-place text update of running/queued items in sidebar so selection never flickers."""
        spinner = _SPINNER_FRAMES[self._spinner_idx % len(_SPINNER_FRAMES)]
        pct = int(round(self._scan_permille / 10.0))
        by_id = {s.id: s for s in self._filtered_sessions}
        for i in range(self._sess_list.count()):
            item = self._sess_list.item(i)
            if item is None:
                continue
            sid = item.data(Qt.ItemDataRole.UserRole)
            s = by_id.get(sid)
            if s is None:
                continue
            tag = tr("{n} file(s)", n=len(s.documents))
            row_w = self._sess_list.itemWidget(item)
            if self._is_session_running(sid):
                sub = f"{tag}  •  {spinner} {tr('Scanning {pct}%', pct=pct)}"
                if isinstance(row_w, _SidebarSessionRowWidget):
                    row_w.set_content(s.name, sub, status_color="#93c5fd")
                else:
                    item.setText(f"{s.name}\n  {sub}")
                    item.setForeground(QColor("#93c5fd"))
            else:
                qpos = self._queue_position(sid)
                if qpos > 0:
                    sub = f"{tag}  •  ⏳ {tr('Queued #{pos}', pos=qpos)}"
                    if isinstance(row_w, _SidebarSessionRowWidget):
                        row_w.set_content(s.name, sub, status_color="#fbbf24")
                    else:
                        item.setText(f"{s.name}\n  {sub}")
                        item.setForeground(QColor("#fbbf24"))

    def _sync_live_progress_widgets(self) -> None:
        """Update both the persistent bottom queue banner and the active session's inline progress widgets."""
        if not self._any_scan_running() or self._running_job is None:
            self._update_queue_banner()
            return

        spinner = _SPINNER_FRAMES[self._spinner_idx % len(_SPINNER_FRAMES)]
        elapsed = _format_elapsed(time.perf_counter() - self._scan_started_at)
        pct = int(round(self._scan_permille / 10.0))
        detail = self._scan_live_detail or tr(
            "Scanning \"{name}\"  •  {done}/{total} file(s)",
            name=self._running_job.session_name,
            done=self._scan_done_files,
            total=max(1, self._scan_total_files),
        )

        # 1. Persistent bottom banner (always visible regardless of which session/view user is on)
        self._queue_banner.setVisible(True)
        self._lbl_bg_spinner.setText(spinner)
        bg_full = tr(
            "Scanning \"{name}\"  •  {detail}",
            name=_elide_filename(self._running_job.session_name, max_chars=30),
            detail=detail,
        )
        _set_elided_label_text(self._lbl_bg_status, bg_full)
        if self._scan_warming_up:
            self._bg_progress.setRange(0, 0)
            self._lbl_bg_elapsed.setText(elapsed)
        else:
            if self._bg_progress.maximum() == 0:
                self._bg_progress.setRange(0, 1000)
            self._bg_progress.setValue(self._scan_permille)
            self._lbl_bg_elapsed.setText(f"{pct}%  •  {elapsed}")

        # 2. Inline progress widgets inside the currently scanning session's Documents tab
        viewing_running = (
            self._active_session is not None
            and self._active_session.id == self._running_job.session_id
            and self._main_stack.currentIndex() == 2
        )
        self._btn_bg_jump.setVisible(not viewing_running)
        if viewing_running:
            self._lbl_scan_status.setVisible(True)
            _set_elided_label_text(self._lbl_scan_status, f"{spinner}  {detail}  ({elapsed})")
            self._progress.setVisible(True)
            if self._scan_warming_up:
                self._progress.setRange(0, 0)
            else:
                if self._progress.maximum() == 0:
                    self._progress.setRange(0, 1000)
                self._progress.setValue(self._scan_permille)
            # Keep active row spinners alive in column 1
            for row_idx, rtxt in list(self._row_stage_text.items()):
                if 0 <= row_idx < self._table.rowCount():
                    item = self._table.item(row_idx, 1)
                    if item is not None:
                        item.setText(f"{spinner} {rtxt}")

    def _update_queue_banner(self) -> None:
        running = self._any_scan_running()
        q_len = len(self._scan_queue)
        self._queue_banner.setVisible(running or q_len > 0)
        if q_len > 0:
            self._btn_bg_queue.setVisible(True)
            self._btn_bg_queue.setText(f"⏳ {tr('Queue ({n})', n=q_len)}")
        else:
            self._btn_bg_queue.setVisible(False)
        if running:
            self._sync_live_progress_widgets()

    def _selected_doc_rows(self) -> list[int]:
        return sorted({idx.row() for idx in self._table.selectionModel().selectedRows()})

    def _on_files_table_context_menu(self, pos: QPoint) -> None:
        if self._active_session is None:
            return
        rows = self._selected_doc_rows()
        if not rows:
            clicked_row = self._table.rowAt(pos.y())
            if clicked_row >= 0:
                rows = [clicked_row]
        valid_rows = [r for r in rows if 0 <= r < len(self._active_session.documents)]
        if not valid_rows:
            return
        scanned_rows = [r for r in valid_rows if self._active_session.documents[r].pages]
        retryable_rows = [
            r
            for r in valid_rows
            if (
                any(p.error_message for p in self._active_session.documents[r].pages)
                or self._active_session.documents[r].result.status == "error"
                or (
                    self._active_session.documents[r].result.status == "needs_review"
                    and not self._active_session.documents[r].pages
                )
            )
        ]
        if not scanned_rows and not retryable_rows:
            return

        menu = QMenu(self)
        act_review = menu.addAction(tr("Review Document")) if len(scanned_rows) == 1 else None
        act_retry = None
        if retryable_rows and not self._is_session_running(self._active_session.id):
            act_retry = menu.addAction(
                tr("↻ Retry Selected ({n}) (Safe CPU Mode)", n=len(retryable_rows))
                if len(retryable_rows) > 1
                else tr("↻ Retry Failed Pages / Document (Safe CPU Mode)")
            )
        act_err = None
        if len(valid_rows) == 1:
            d0 = self._active_session.documents[valid_rows[0]]
            if d0.result.error_message or d0.result.review_reasons or any(p.error_message for p in d0.pages):
                act_err = menu.addAction(tr("View Error Details..."))

        act_approve = None
        act_unapprove = None
        if scanned_rows:
            if act_retry is not None or act_err is not None:
                menu.addSeparator()
            act_approve = menu.addAction(
                tr("Approve Selected ({n})", n=len(scanned_rows)) if len(scanned_rows) > 1 else tr("Approve Document")
            )
            act_unapprove = menu.addAction(
                tr("Mark Selected as Pending ({n})", n=len(scanned_rows))
                if len(scanned_rows) > 1
                else tr("Mark as Pending")
            )

        chosen = menu.exec(self._table.viewport().mapToGlobal(pos))
        if chosen is None:
            return
        if act_review is not None and chosen == act_review:
            self._open_review_studio(start_row=scanned_rows[0])
        elif act_retry is not None and chosen == act_retry:
            self._retry_rows(retryable_rows)
        elif act_err is not None and chosen == act_err:
            self._show_error_details_dialog(valid_rows[0])
        elif act_approve is not None and chosen == act_approve:
            for r in scanned_rows:
                res = self._active_session.documents[r].result
                if res.status != "redacted":
                    res.status = "approved"
            self._save_active_session()
        elif act_unapprove is not None and chosen == act_unapprove:
            for r in scanned_rows:
                res = self._active_session.documents[r].result
                res.status = "needs_review" if res.review_reasons else "ready_for_review"
            self._save_active_session()

    def _update_action_buttons(self) -> None:
        if self._active_session is None:
            return
        sid = self._active_session.id
        docs = self._active_session.documents
        scanned_rows = [i for i, d in enumerate(docs) if d.pages]
        has_unscanned = any(not d.pages for d in docs)
        is_running_this = self._is_session_running(sid)
        qpos = self._queue_position(sid)

        self._lbl_scan_status.setVisible(is_running_this)
        self._progress.setVisible(is_running_this)
        self._btn_cancel.setVisible(is_running_this)
        self._btn_cancel.setEnabled(is_running_this)

        if is_running_this:
            self._btn_scan_review.setEnabled(False)
            self._btn_scan_review.setText(tr("Scanning..."))
            self._btn_scan_review.setToolTip(tr("Scanning documents..."))
        elif qpos > 0:
            self._btn_scan_review.setEnabled(True)
            self._btn_scan_review.setText(tr("⏳ Queued (#{pos}) — Remove", pos=qpos))
            self._btn_scan_review.setToolTip(tr("Click to remove this session from the processing queue"))
        elif not docs or has_unscanned:
            self._btn_scan_review.setEnabled(True)
            if self._any_scan_running() and docs:
                self._btn_scan_review.setText(tr("+ Add to Queue"))
                self._btn_scan_review.setToolTip(
                    tr("Queue this session to analyze automatically right after the current scan finishes")
                )
            else:
                self._btn_scan_review.setText(tr("Analyze Documents"))
                self._btn_scan_review.setToolTip(tr("Detect personal information and rules across your documents"))
        else:
            self._btn_scan_review.setEnabled(True)
            self._btn_scan_review.setText(tr("Review All Documents"))
            self._btn_scan_review.setToolTip(tr("Open the interactive document reviewer"))

        approved_cnt = sum(
            1 for d in docs if d.pages and d.result.status in ("approved", "redacted")
        )
        self._btn_export_zip.setEnabled(bool(scanned_rows) and not is_running_this)
        if approved_cnt > 0:
            self._btn_export_zip.setText(tr("Export Approved ({n}) (.zip)...", n=approved_cnt))
            self._btn_export_zip.setToolTip(tr("Export all {n} approved document(s) into one ZIP archive", n=approved_cnt))
        else:
            self._btn_export_zip.setText(tr("Export Approved (.zip)..."))
            self._btn_export_zip.setToolTip(tr("Approve at least one document in Review before exporting"))

    def _open_review_selected(self) -> None:
        if self._active_session is None:
            return
        row = self._table.currentRow()
        if not (0 <= row < len(self._active_session.documents)):
            return
        sdoc = self._active_session.documents[row]
        if sdoc.pages:
            self._open_review_studio(start_row=row)
        elif sdoc.result.status in ("error", "needs_review"):
            self._show_error_details_dialog(row)

    def _open_review_studio(self, start_row: int) -> None:
        if self._active_session is None:
            return
        analyses_by_row: dict[int, DocumentAnalysis] = {}
        results_by_row: dict[int, FileProcessResult] = {}
        missing_names: list[str] = []
        for idx, sdoc in enumerate(self._active_session.documents):
            if sdoc.pages:
                fpath = Path(sdoc.input_path)
                if not fpath.exists():
                    missing_names.append(fpath.name)
                    continue
                analyses_by_row[idx] = DocumentAnalysis(
                    input_path=fpath,
                    pages=sdoc.pages,
                    matches=sdoc.matches,
                )
                results_by_row[idx] = sdoc.result

        reviewable_rows = sorted(analyses_by_row.keys())
        if not reviewable_rows:
            if missing_names:
                QMessageBox.warning(
                    self,
                    tr("Original File Not Found"),
                    tr("The original document file(s) could not be found on disk (moved or deleted):\n\n")
                    + "\n".join(f"• {n}" for n in missing_names[:6]),
                )
            return
        if missing_names:
            QMessageBox.warning(
                self,
                tr("Some Original Files Missing"),
                tr("Skipped missing file(s) that were moved or deleted from disk:\n\n")
                + "\n".join(f"• {n}" for n in missing_names[:6]),
            )

        effective_policy = self._get_effective_policy()
        default_dir = self._pick_default_export_dir()

        def _sync_back_and_save() -> None:
            if self._active_session is None:
                return
            for r_idx, an in analyses_by_row.items():
                self._active_session.documents[r_idx].pages = an.pages
                self._active_session.documents[r_idx].matches = an.matches
                if r_idx in results_by_row:
                    self._active_session.documents[r_idx].result.status = results_by_row[r_idx].status
                self._pipeline._populate_result_counts(
                    self._active_session.documents[r_idx].result, an, effective_policy
                )
            self._save_active_session()

        def _on_file_exported(r_idx: int, res: FileProcessResult) -> None:
            if self._active_session is None:
                return
            self._active_session.documents[r_idx].result = res
            self._active_session.documents[r_idx].pages = analyses_by_row[r_idx].pages
            self._active_session.documents[r_idx].matches = analyses_by_row[r_idx].matches
            self._save_active_session()

        dlg = ReviewStudioDialog(
            pipeline=self._pipeline,
            policy=effective_policy,
            global_policy=self._global_policy,
            output_dir=default_dir,
            batch_rows=reviewable_rows,
            analyses_by_row=analyses_by_row,
            results_by_row=results_by_row,
            start_row=start_row,
            on_file_exported=_on_file_exported,
            on_learning_updated=_sync_back_and_save,
            session=self._active_session,
            on_finish_export_zip=self._export_session_zip,
            analytics_store=self._analytics,
            parent=self,
        )
        dlg.exec()
        _sync_back_and_save()

    def _pick_default_export_dir(self) -> Path:
        if self._active_session:
            if self._active_session.output_dir:
                return Path(self._active_session.output_dir)
            if self._active_session.documents:
                return Path(self._active_session.documents[0].input_path).parent
        return Path.home() / "Documents"

    def _export_session_zip(
        self,
        _checked: bool = False,
        *,
        destination_dir: Optional[Path] = None,
    ) -> Optional[Path]:
        if self._active_session is None or not any(d.pages for d in self._active_session.documents):
            QMessageBox.information(
                self,
                tr("Nothing to Export"),
                tr("Scan at least one document before exporting."),
            )
            return None

        approved_indices = [
            idx
            for idx, d in enumerate(self._active_session.documents)
            if d.pages and d.result.status in ("approved", "redacted")
        ]
        if not approved_indices:
            QMessageBox.information(
                self,
                tr("No Approved Documents"),
                tr(
                    "Only approved documents are included in the ZIP export.\n\n"
                    "Open a document in 'Review Document' (or 'Scan & Review') and click "
                    "'Approve Document' for each file you want to export."
                ),
            )
            return None

        if destination_dir is not None:
            out_dir = destination_dir
        else:
            start_dir = self._pick_default_export_dir()
            chosen_dir = QFileDialog.getExistingDirectory(
                self,
                tr("Choose Destination Folder for Exported ZIP"),
                str(start_dir),
            )
            if not chosen_dir:
                return None
            out_dir = Path(chosen_dir)

        self._active_session.output_dir = str(out_dir)
        effective_policy = self._get_effective_policy()

        payload = [
            (
                Path(self._active_session.documents[i].input_path),
                self._active_session.documents[i].pages,
                self._active_session.documents[i].matches,
                self._active_session.documents[i].result,
            )
            for i in approved_indices
        ]
        t_exp0 = time.perf_counter()
        try:
            zip_path, updated_results = export_session_to_zip(
                session_name=self._active_session.name,
                documents=payload,
                output_dir=out_dir,
                policy=effective_policy,
                include_markdown=effective_policy.export_markdown,
                include_docx_for_images=effective_policy.export_docx_images,
                include_docx_for_all=self._active_session.export_docx_all,
            )
        except Exception as exc:
            QMessageBox.critical(
                self,
                tr("Export Failed"),
                tr("Could not create export archive:\n{exc}", exc=exc),
            )
            return None
        exp_dur = round(time.perf_counter() - t_exp0, 3)

        for pos, doc_idx in enumerate(approved_indices):
            self._active_session.documents[doc_idx].result = updated_results[pos]

        total_pages = sum(r.page_count for r in updated_results)
        total_spans = sum(r.redacted_spans_count for r in updated_results)
        total_sents = sum(r.dropped_sentences_count for r in updated_results)
        docx_cnt = sum(
            1
            for i in approved_indices
            if Path(self._active_session.documents[i].input_path).suffix.lower()
            in (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp")
        )
        self._analytics.record_event(
            AnalyticsEvent(
                event_type="export_completed",
                session_id=self._active_session.id,
                doc_count=len(approved_indices),
                page_count=total_pages,
                final_spans=total_spans,
                final_sentences=total_sents,
                export_duration_sec=exp_dur,
                included_markdown=effective_policy.export_markdown,
                included_docx_count=docx_cnt if effective_policy.export_docx_images else 0,
            )
        )

        self._active_session.last_export_zip_path = str(zip_path)
        self._save_active_session()
        self.statusBar().showMessage(
            tr("Exported {n} approved document(s): {name}", n=len(approved_indices), name=zip_path.name)
        )

        if destination_dir is None:
            skipped = len(self._active_session.documents) - len(approved_indices)
            skip_note = (
                tr("\n({n} unapproved document(s) were not included.)", n=skipped)
                if skipped > 0
                else ""
            )
            msg = QMessageBox(self)
            msg.setWindowTitle(tr("Export Complete"))
            msg.setIcon(QMessageBox.Icon.Information)
            msg.setText(
                tr(
                    "Saved anonymized archive ({n} approved document(s)):\n{path}{skip_note}\n\n"
                    "Includes redacted PDFs, extracted anonymized text (.md), "
                    "Word copies for scanned images, and a summary report.\n\n"
                    "You can reopen this session anytime to adjust highlights and re-export.",
                    n=len(approved_indices),
                    path=zip_path,
                    skip_note=skip_note,
                )
            )
            btn_open = msg.addButton(tr("Open Folder"), QMessageBox.ButtonRole.ActionRole)
            msg.addButton(tr("Done"), QMessageBox.ButtonRole.AcceptRole)
            msg.exec()
            if msg.clickedButton() == btn_open:
                QDesktopServices.openUrl(QUrl.fromLocalFile(str(out_dir.resolve())))
        return zip_path
