"""Before / After visual PDF spot-check preview dialog with synchronized scrolling."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pymupdf as fitz  # PyMuPDF
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QScrollBar,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from app.core.exporter_text import build_anonymized_markdown
from app.core.ingestion import open_as_pdf_document
from app.core.models import ActionType, DetectionMatch
from app.core.pipeline import DocumentAnalysis
from app.ui.theme import enable_dialog_maximize


class PreviewDialog(QDialog):
    """Side-by-side spot-check dialog comparing Original (+ highlights) vs. Final Redacted PDF."""

    def __init__(
        self,
        analysis: DocumentAnalysis,
        redacted_pdf_path: Path,
        markdown_path: Optional[Path] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Before / After — {analysis.input_path.name}")
        self.resize(1240, 820)
        enable_dialog_maximize(self)

        self._analysis = analysis
        self._redacted_pdf_path = redacted_pdf_path
        self._markdown_path = markdown_path
        self._current_page = 0
        self._zoom_dpi = 125
        self._syncing_scroll = False

        self._orig_doc = open_as_pdf_document(analysis.input_path)
        self._redacted_doc = fitz.open(str(redacted_pdf_path))

        self._build_ui()
        self._render_current_page()

    def closeEvent(self, event) -> None:  # type: ignore[override]
        self._orig_doc.close()
        self._redacted_doc.close()
        super().closeEvent(event)

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 12, 16, 14)
        layout.setSpacing(10)

        # Clean Header Bar (filename, page navigation when multi-page, zoom selector)
        top_bar = QHBoxLayout()
        top_bar.setSpacing(10)

        lbl_doc = QLabel(self._analysis.input_path.name)
        lbl_doc.setObjectName("pageTitle")
        top_bar.addWidget(lbl_doc)

        self._lbl_sync_badge = QLabel("Synced Scroll")
        self._lbl_sync_badge.setObjectName("scopeBadgeLocal")
        self._lbl_sync_badge.setToolTip("Scrolling either side moves both documents together")
        top_bar.addWidget(self._lbl_sync_badge)

        top_bar.addStretch(1)

        self._btn_prev = QPushButton("◀ Previous")
        self._lbl_page = QLabel("")
        self._lbl_page.setObjectName("mutedLabel")
        self._lbl_page.setStyleSheet("font-weight: 600; padding: 0 6px;")
        self._btn_next = QPushButton("Next ▶")
        self._btn_prev.clicked.connect(self._prev_page)
        self._btn_next.clicked.connect(self._next_page)

        top_bar.addWidget(self._btn_prev)
        top_bar.addWidget(self._lbl_page)
        top_bar.addWidget(self._btn_next)

        lbl_zoom = QLabel("Zoom:")
        lbl_zoom.setObjectName("mutedLabel")
        self._cmb_zoom = QComboBox()
        for pct, dpi in [("90%", 90), ("110%", 110), ("125%", 125), ("150%", 150), ("175%", 175)]:
            self._cmb_zoom.addItem(pct, dpi)
        self._cmb_zoom.setCurrentIndex(2)
        self._cmb_zoom.currentIndexChanged.connect(self._on_zoom_changed)

        top_bar.addWidget(lbl_zoom)
        top_bar.addWidget(self._cmb_zoom)
        layout.addLayout(top_bar)

        # Tabs: Side-by-Side Comparison | Extracted Anonymized Text
        self._tabs = QTabWidget()

        visual_widget = QWidget()
        visual_layout = QVBoxLayout(visual_widget)
        visual_layout.setContentsMargins(10, 10, 10, 10)
        visual_layout.setSpacing(8)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)

        # Left Pane — Original Document with Highlights
        orig_card = QFrame()
        orig_card.setObjectName("infoCard")
        orig_wrap_layout = QVBoxLayout(orig_card)
        orig_wrap_layout.setContentsMargins(10, 8, 10, 10)
        orig_wrap_layout.setSpacing(6)

        orig_hdr = QHBoxLayout()
        lbl_orig_title = QLabel("Original (Detected Highlights)")
        lbl_orig_title.setObjectName("cardTitle")
        orig_legend = QLabel(
            "<span style='color:#2563eb;font-weight:600;'>■ Personal Info</span> &nbsp; "
            "<span style='color:#dc2626;font-weight:600;'>■ Whole Sentence</span> &nbsp; "
            "<span style='color:#0284c7;font-weight:600;'>■ Added / Learned</span>"
        )
        orig_hdr.addWidget(lbl_orig_title)
        orig_hdr.addStretch(1)
        orig_hdr.addWidget(orig_legend)
        orig_wrap_layout.addLayout(orig_hdr)

        self._lbl_orig = QLabel()
        self._lbl_orig.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignHCenter)
        self._orig_scroll = QScrollArea()
        self._orig_scroll.setWidgetResizable(True)
        self._orig_scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        self._orig_scroll.setWidget(self._lbl_orig)
        orig_wrap_layout.addWidget(self._orig_scroll, 1)

        # Right Pane — Final Anonymized PDF
        red_card = QFrame()
        red_card.setObjectName("infoCard")
        red_wrap_layout = QVBoxLayout(red_card)
        red_wrap_layout.setContentsMargins(10, 8, 10, 10)
        red_wrap_layout.setSpacing(6)

        red_hdr = QHBoxLayout()
        lbl_red_title = QLabel("Final Anonymized Document")
        lbl_red_title.setObjectName("cardTitle")
        lbl_red_hint = QLabel("Redacted text permanently removed")
        lbl_red_hint.setObjectName("mutedLabel")
        red_hdr.addWidget(lbl_red_title)
        red_hdr.addStretch(1)
        red_hdr.addWidget(lbl_red_hint)
        red_wrap_layout.addLayout(red_hdr)

        self._lbl_redacted = QLabel()
        self._lbl_redacted.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignHCenter)
        self._red_scroll = QScrollArea()
        self._red_scroll.setWidgetResizable(True)
        self._red_scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        self._red_scroll.setWidget(self._lbl_redacted)
        red_wrap_layout.addWidget(self._red_scroll, 1)

        # Synchronized vertical and horizontal scrolling between both panes
        self._orig_scroll.verticalScrollBar().valueChanged.connect(
            lambda val: self._sync_scrollbar(self._red_scroll.verticalScrollBar(), val)
        )
        self._red_scroll.verticalScrollBar().valueChanged.connect(
            lambda val: self._sync_scrollbar(self._orig_scroll.verticalScrollBar(), val)
        )
        self._orig_scroll.horizontalScrollBar().valueChanged.connect(
            lambda val: self._sync_scrollbar(self._red_scroll.horizontalScrollBar(), val)
        )
        self._red_scroll.horizontalScrollBar().valueChanged.connect(
            lambda val: self._sync_scrollbar(self._orig_scroll.horizontalScrollBar(), val)
        )

        splitter.addWidget(orig_card)
        splitter.addWidget(red_card)
        splitter.setSizes([600, 600])
        visual_layout.addWidget(splitter, 1)

        # Clean, theme-safe summary banner at bottom of comparison view
        self._lbl_page_summary = QLabel("")
        self._lbl_page_summary.setObjectName("hintBanner")
        self._lbl_page_summary.setWordWrap(True)
        visual_layout.addWidget(self._lbl_page_summary, 0)

        self._tabs.addTab(visual_widget, "Side-by-Side Comparison")

        # Tab 2: Extracted Anonymized Text (always available — reads exported .md or generates live)
        md_wrap = QWidget()
        md_lay = QVBoxLayout(md_wrap)
        md_lay.setContentsMargins(10, 10, 10, 10)
        md_lay.setSpacing(8)
        md_note = QLabel(
            "Clean anonymized text extracted from this document with consistent placeholders."
        )
        md_note.setObjectName("mutedLabel")
        md_lay.addWidget(md_note)

        self._md_view = QPlainTextEdit()
        self._md_view.setReadOnly(True)
        if self._markdown_path and self._markdown_path.exists():
            md_text = self._markdown_path.read_text(encoding="utf-8")
        else:
            md_text = build_anonymized_markdown(
                self._analysis.input_path.name,
                self._analysis.pages,
                self._analysis.matches,
            )
        self._md_view.setPlainText(md_text)
        md_lay.addWidget(self._md_view, 1)
        self._tabs.addTab(md_wrap, "Extracted Anonymized Text")

        layout.addWidget(self._tabs, 1)

    def _sync_scrollbar(self, target: QScrollBar, value: int) -> None:
        if self._syncing_scroll:
            return
        self._syncing_scroll = True
        try:
            target.setValue(value)
        finally:
            self._syncing_scroll = False

    def _on_zoom_changed(self) -> None:
        dpi = self._cmb_zoom.currentData()
        if dpi:
            self._zoom_dpi = int(dpi)
            self._render_current_page()

    def _prev_page(self) -> None:
        if self._current_page > 0:
            self._current_page -= 1
            self._render_current_page()

    def _next_page(self) -> None:
        if self._current_page + 1 < len(self._analysis.pages):
            self._current_page += 1
            self._render_current_page()

    def _render_page_pixmap(self, doc: fitz.Document, page_index: int) -> QPixmap:
        page = doc[page_index]
        pix = page.get_pixmap(dpi=self._zoom_dpi, alpha=False)
        qimg = QImage(pix.samples, pix.width, pix.height, pix.stride, QImage.Format.Format_RGB888)
        return QPixmap.fromImage(qimg.copy())

    def _render_current_page(self) -> None:
        total = len(self._analysis.pages)
        self._lbl_page.setText(f"Page {self._current_page + 1} of {total}")
        self._btn_prev.setVisible(total > 1)
        self._btn_next.setVisible(total > 1)
        self._btn_prev.setEnabled(self._current_page > 0)
        self._btn_next.setEnabled(self._current_page + 1 < total)

        orig_pm = self._render_page_pixmap(self._orig_doc, self._current_page)
        red_pm = self._render_page_pixmap(self._redacted_doc, self._current_page)

        page_info = self._analysis.pages[self._current_page]
        approved_matches: list[DetectionMatch] = [
            m for m in self._analysis.matches if m.page_index == self._current_page and m.approved
        ]

        # Paint semi-transparent highlight boxes onto the Original preview for every anonymized item.
        if approved_matches and page_info.width > 0 and page_info.height > 0:
            sx = orig_pm.width() / page_info.width
            sy = orig_pm.height() / page_info.height
            painter = QPainter(orig_pm)
            for m in approved_matches:
                if m.action == ActionType.DROP_SENTENCE:
                    fill = QColor(220, 38, 38, 68)
                    border = QColor(220, 38, 38, 210)
                elif m.source in ("learned_rl", "manual"):
                    fill = QColor(2, 132, 199, 72)
                    border = QColor(2, 132, 199, 220)
                else:
                    fill = QColor(37, 99, 235, 68)
                    border = QColor(37, 99, 235, 210)

                painter.setPen(QPen(border, 2))
                painter.setBrush(fill)
                for b in m.bboxes:
                    painter.drawRect(
                        int(b.x0 * sx),
                        int(b.y0 * sy),
                        max(2, int((b.x1 - b.x0) * sx)),
                        max(2, int((b.y1 - b.y0) * sy)),
                    )
            painter.end()

        self._lbl_orig.setPixmap(orig_pm)
        self._lbl_redacted.setPixmap(red_pm)

        # Plain-English page summary (zero raw PII, zero technical debug brackets)
        dropped_cnt = sum(1 for m in approved_matches if m.action == ActionType.DROP_SENTENCE)
        detail_cnt = len(approved_matches) - dropped_cnt
        source_type = "Scanned Document" if page_info.is_scanned else "Digital PDF"
        if approved_matches:
            parts = []
            if detail_cnt:
                parts.append(f"{detail_cnt} personal detail(s)")
            if dropped_cnt:
                parts.append(f"{dropped_cnt} whole sentence(s)")
            breakdown = ", ".join(parts)
            self._lbl_page_summary.setText(
                f"Page {self._current_page + 1}: {len(approved_matches)} item(s) anonymized ({breakdown})  •  {source_type}"
            )
        else:
            self._lbl_page_summary.setText(
                f"Page {self._current_page + 1}: No anonymized items on this page  •  {source_type}"
            )
