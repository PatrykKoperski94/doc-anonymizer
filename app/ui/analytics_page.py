"""Simple non-technical Time-Saved Analytics page + hidden Advanced Developer/Statistician modal."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QFont, QLinearGradient, QPainter, QPaintEvent, QPen
from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from app.core.analytics_store import (
    MANUAL_DOC_SETUP_SEC,
    MANUAL_PAGE_SCREENSHOT_SEC,
    MANUAL_SENTENCE_DROP_SEC,
    MANUAL_SPAN_REDACT_SEC,
    AnalyticsStore,
    AnalyticsSummary,
    format_duration_friendly,
)
from app.core.i18n import get_language, tr
from app.ui.theme import style_clean_table
from app.ui.titlebar import (
    CustomTitleBar,
    apply_win11_frameless_polish,
    handle_win32_frameless_native_event,
    make_frameless_window,
)


# ---------------------------------------------------------------------------
# Crisp Custom QPainter Charts (100% offline, native Dark Mode, zero deps)
# ---------------------------------------------------------------------------

class TimeComparisonChart(QWidget):
    """Visual horizontal bar comparison: Legacy Manual (Screenshots + Paint) vs. Doc Anonymizer."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._manual_sec: float = 0.0
        self._auto_sec: float = 0.0
        self.setMinimumHeight(180)

    def set_values(self, manual_sec: float, auto_sec: float) -> None:
        self._manual_sec = max(0.0, manual_sec)
        self._auto_sec = max(0.0, auto_sec)
        self.update()

    def paintEvent(self, _event: QPaintEvent) -> None:  # type: ignore[override]
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)

        w = self.width()
        h = self.height()
        lang = get_language()

        if self._manual_sec <= 0:
            p.setPen(QColor("#64748b"))
            p.drawText(
                QRectF(0, 0, w, h),
                Qt.AlignmentFlag.AlignCenter,
                tr("Analyze your first document to see time savings here."),
            )
            p.end()
            return

        pad_x = 12
        bar_h = 30
        max_val = max(self._manual_sec, self._auto_sec, 1.0)
        bar_max_w = max(80.0, w - 2 * pad_x - 10)

        rows = [
            (
                tr("Manual work (Screenshots + Paint)"),
                self._manual_sec,
                QColor("#f59e0b"),
                QColor("#d97706"),
            ),
            (
                tr("With Doc Anonymizer"),
                self._auto_sec,
                QColor("#34d399"),
                QColor("#10b981"),
            ),
        ]

        y = 14
        label_font = QFont("Segoe UI", 9, QFont.Weight.DemiBold)
        val_font = QFont("Segoe UI", 9, QFont.Weight.Bold)

        for title, secs, c_start, c_end in rows:
            p.setFont(label_font)
            p.setPen(QColor("#cbd5e1"))
            p.drawText(QRectF(pad_x, y, w - 2 * pad_x - 100, 20), Qt.AlignmentFlag.AlignLeft, title)

            p.setFont(val_font)
            p.setPen(QColor("#f8fafc"))
            p.drawText(
                QRectF(pad_x, y, w - 2 * pad_x, 20),
                Qt.AlignmentFlag.AlignRight,
                format_duration_friendly(secs, lang),
            )
            y += 24

            # Track background
            track_rect = QRectF(pad_x, y, bar_max_w, bar_h)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor("#0f172a"))
            p.drawRoundedRect(track_rect, 8, 8)

            # Filled gradient bar
            frac = max(0.03, min(1.0, secs / max_val))
            fill_w = max(14.0, bar_max_w * frac)
            fill_rect = QRectF(pad_x, y, fill_w, bar_h)
            grad = QLinearGradient(fill_rect.left(), fill_rect.top(), fill_rect.right(), fill_rect.top())
            grad.setColorAt(0.0, c_start)
            grad.setColorAt(1.0, c_end)
            p.setBrush(grad)
            p.drawRoundedRect(fill_rect, 8, 8)

            y += bar_h + 22

        # Bottom percentage saved callout
        pct = max(0.0, min(99.9, (1.0 - self._auto_sec / self._manual_sec) * 100.0))
        p.setFont(QFont("Segoe UI", 10, QFont.Weight.DemiBold))
        p.setPen(QColor("#34d399"))
        p.drawText(
            QRectF(pad_x, y - 4, w - 2 * pad_x, 24),
            Qt.AlignmentFlag.AlignLeft,
            tr("You saved approximately {pct:.0f}% of manual redaction time.", pct=pct),
        )
        p.end()


class DailySavingsBarChart(QWidget):
    """Clean vertical bar chart displaying minutes saved per active day."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._points: list[tuple[str, float, int]] = []
        self.setMinimumHeight(200)

    def set_data(self, points: list[tuple[str, float, int]]) -> None:
        self._points = list(points)
        self.update()

    def paintEvent(self, _event: QPaintEvent) -> None:  # type: ignore[override]
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w = self.width()
        h = self.height()

        if not self._points:
            p.setPen(QColor("#64748b"))
            p.drawText(
                QRectF(0, 0, w, h),
                Qt.AlignmentFlag.AlignCenter,
                tr("Daily time-saved trend will appear after you process documents."),
            )
            p.end()
            return

        left, right, top, bottom = 42, 16, 26, 34
        plot_w = max(60, w - left - right)
        plot_h = max(60, h - top - bottom)
        max_val = max(max(pt[1] for pt in self._points), 1.0) * 1.15

        # Subtle horizontal gridlines
        grid_pen = QPen(QColor("#243247"), 1)
        p.setFont(QFont("Segoe UI", 8))
        for step in range(4):
            frac = step / 3.0
            gy = top + plot_h * (1.0 - frac)
            p.setPen(grid_pen)
            p.drawLine(int(left), int(gy), int(w - right), int(gy))
            p.setPen(QColor("#64748b"))
            val_lbl = f"{max_val * frac:.0f}m"
            p.drawText(QRectF(0, gy - 8, left - 6, 16), Qt.AlignmentFlag.AlignRight, val_lbl)

        n = len(self._points)
        slot_w = plot_w / max(1, n)
        bar_w = min(44.0, max(12.0, slot_w * 0.56))

        for idx, (day_str, mins, _docs) in enumerate(self._points):
            cx = left + slot_w * (idx + 0.5)
            bh = max(4.0, (mins / max_val) * plot_h)
            bx = cx - bar_w / 2.0
            by = top + plot_h - bh

            grad = QLinearGradient(bx, by, bx, top + plot_h)
            grad.setColorAt(0.0, QColor("#38bdf8"))
            grad.setColorAt(1.0, QColor("#2563eb"))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(grad)
            p.drawRoundedRect(QRectF(bx, by, bar_w, bh), 5, 5)

            # Value label above bar
            p.setPen(QColor("#e2e8f0"))
            p.setFont(QFont("Segoe UI", 8, QFont.Weight.DemiBold))
            p.drawText(
                QRectF(cx - 28, by - 18, 56, 16),
                Qt.AlignmentFlag.AlignCenter,
                f"{mins:.0f}m" if mins >= 1 else "<1m",
            )

            # Short date label below bar (MM-DD)
            short_day = day_str[5:] if len(day_str) >= 10 else day_str
            p.setPen(QColor("#94a3b8"))
            p.setFont(QFont("Segoe UI", 8))
            p.drawText(
                QRectF(cx - 28, top + plot_h + 6, 56, 18),
                Qt.AlignmentFlag.AlignCenter,
                short_day,
            )

        p.end()


class HorizontalBreakdownChart(QWidget):
    """Ranked horizontal bar chart for entity types or document formats (Advanced view)."""

    def __init__(self, bar_color: str = "#60a5fa", parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._items: list[tuple[str, int]] = []
        self._bar_color = QColor(bar_color)
        self.setMinimumHeight(180)

    def set_items(self, counts: dict[str, int], max_bars: int = 8) -> None:
        ordered = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)[:max_bars]
        self._items = ordered
        self.setMinimumHeight(max(150, len(ordered) * 32 + 24))
        self.update()

    def paintEvent(self, _event: QPaintEvent) -> None:  # type: ignore[override]
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w = self.width()
        h = self.height()

        if not self._items:
            p.setPen(QColor("#64748b"))
            p.drawText(QRectF(0, 0, w, h), Qt.AlignmentFlag.AlignCenter, tr("No data collected yet."))
            p.end()
            return

        total = sum(v for _, v in self._items) or 1
        max_v = max(v for _, v in self._items) or 1
        label_w = 148
        val_w = 78
        bar_area_w = max(50, w - label_w - val_w - 20)

        y = 10
        for name, val in self._items:
            p.setFont(QFont("Segoe UI", 9))
            p.setPen(QColor("#cbd5e1"))
            short_name = name if len(name) <= 19 else name[:17] + "…"
            p.drawText(QRectF(6, y, label_w - 8, 22), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, short_name)

            # Track
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor("#0f172a"))
            p.drawRoundedRect(QRectF(label_w, y + 3, bar_area_w, 16), 5, 5)

            # Bar
            bw = max(6.0, bar_area_w * (val / max_v))
            p.setBrush(self._bar_color)
            p.drawRoundedRect(QRectF(label_w, y + 3, bw, 16), 5, 5)

            # Count & %
            pct = (val / total) * 100.0
            p.setPen(QColor("#e2e8f0"))
            p.setFont(QFont("Segoe UI", 8, QFont.Weight.DemiBold))
            p.drawText(
                QRectF(label_w + bar_area_w + 8, y, val_w, 22),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                f"{val} ({pct:.0f}%)",
            )
            y += 30

        p.end()


# ---------------------------------------------------------------------------
# Helper: Clean KPI Card
# ---------------------------------------------------------------------------

def _make_kpi_card(title: str, value: str, subtitle: str, accent: str = "#f8fafc") -> tuple[QFrame, QLabel, QLabel]:
    card = QFrame()
    card.setObjectName("card")
    lay = QVBoxLayout(card)
    lay.setContentsMargins(16, 14, 16, 14)
    lay.setSpacing(4)

    lbl_t = QLabel(title)
    lbl_t.setObjectName("mutedLabel")
    lbl_v = QLabel(value)
    lbl_v.setStyleSheet(f"font-size: 26px; font-weight: 700; color: {accent};")
    lbl_s = QLabel(subtitle)
    lbl_s.setObjectName("mutedLabel")
    lbl_s.setWordWrap(True)

    lay.addWidget(lbl_t)
    lay.addWidget(lbl_v)
    lay.addWidget(lbl_s)
    return card, lbl_v, lbl_s


# ---------------------------------------------------------------------------
# Hidden Advanced Analytics Dialog (Developer & Statistician Deep-Dive)
# ---------------------------------------------------------------------------

class AdvancedAnalyticsDialog(QDialog):
    """Detailed statistical & developer telemetry screen (hidden from main non-technical view)."""

    def __init__(
        self,
        store: AnalyticsStore,
        get_sessions_fn: Callable[[], list],
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(tr("Advanced Analytics"))
        self.resize(1160, 780)
        self._edge_resizer = make_frameless_window(self)
        self._store = store
        self._get_sessions_fn = get_sessions_fn

        self._build_ui()
        self.refresh()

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

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 12)
        outer.setSpacing(0)

        self._title_bar = CustomTitleBar(
            self,
            brand_text="Doc Anonymizer",
            center_title=tr("Advanced Analytics"),
        )
        outer.addWidget(self._title_bar)

        body = QWidget()
        lay = QVBoxLayout(body)
        lay.setContentsMargins(20, 14, 20, 8)
        lay.setSpacing(12)

        # Header
        hdr = QHBoxLayout()
        col = QVBoxLayout()
        col.setSpacing(2)
        t = QLabel(tr("Developer & Statistical Telemetry"))
        t.setObjectName("pageTitle")
        sub = QLabel(
            tr("Granular quality, latency percentiles, entity distributions, and raw zero-PII event logs.")
        )
        sub.setObjectName("mutedLabel")
        col.addWidget(t)
        col.addWidget(sub)
        hdr.addLayout(col, 1)

        btn_crashes = QPushButton(tr("Crash Logs"))
        btn_crashes.setToolTip(tr("Open the hidden local folder containing diagnostic crash reports"))
        btn_csv = QPushButton(tr("Export CSV..."))
        btn_json = QPushButton(tr("Export JSON..."))
        btn_reset = QPushButton(tr("Reset Data"))
        btn_crashes.clicked.connect(self._open_crash_logs_folder)
        btn_csv.clicked.connect(self._export_csv)
        btn_json.clicked.connect(self._export_json)
        btn_reset.clicked.connect(self._reset_data)
        hdr.addWidget(btn_crashes)
        hdr.addWidget(btn_csv)
        hdr.addWidget(btn_json)
        hdr.addWidget(btn_reset)
        lay.addLayout(hdr)

        # 6 Statistical Metric Cards (2 x 3 grid)
        grid = QGridLayout()
        grid.setSpacing(10)
        c1, self._v_prec, self._s_prec = _make_kpi_card(tr("Auto Precision"), "—", "", "#38bdf8")
        c2, self._v_rec, self._s_rec = _make_kpi_card(tr("Auto Recall"), "—", "", "#34d399")
        c3, self._v_f1, self._s_f1 = _make_kpi_card(tr("F1 / Zero-Touch"), "—", "", "#a78bfa")
        c4, self._v_scan, self._s_scan = _make_kpi_card(tr("Scan Latency / Page"), "—", "", "#f8fafc")
        c5, self._v_rev, self._s_rev = _make_kpi_card(tr("Review Time / Doc"), "—", "", "#f8fafc")
        c6, self._v_ocr, self._s_ocr = _make_kpi_card(tr("OCR Confidence & RL"), "—", "", "#fbbf24")
        for idx, card in enumerate((c1, c2, c3, c4, c5, c6)):
            grid.addWidget(card, idx // 3, idx % 3)
        lay.addLayout(grid)

        # Tabs: Distributions | Raw Telemetry Log | Baseline Model
        tabs = QTabWidget()

        # Tab 1: Charts & Breakdowns
        dist_tab = QWidget()
        dist_lay = QHBoxLayout(dist_tab)
        dist_lay.setContentsMargins(10, 10, 10, 10)
        dist_lay.setSpacing(12)

        ent_card = QFrame()
        ent_card.setObjectName("infoCard")
        el = QVBoxLayout(ent_card)
        el.setContentsMargins(14, 12, 14, 12)
        lbl_e = QLabel(tr("Detected Entity Categories"))
        lbl_e.setObjectName("cardTitle")
        el.addWidget(lbl_e)
        self._ent_chart = HorizontalBreakdownChart("#38bdf8")
        el.addWidget(self._ent_chart, 1)

        right_col = QVBoxLayout()
        right_col.setSpacing(12)

        fmt_card = QFrame()
        fmt_card.setObjectName("infoCard")
        fl = QVBoxLayout(fmt_card)
        fl.setContentsMargins(14, 12, 14, 12)
        lbl_f = QLabel(tr("Document Formats"))
        lbl_f.setObjectName("cardTitle")
        fl.addWidget(lbl_f)
        self._fmt_chart = HorizontalBreakdownChart("#34d399")
        fl.addWidget(self._fmt_chart, 1)
        right_col.addWidget(fmt_card, 1)

        hitl_card = QFrame()
        hitl_card.setObjectName("infoCard")
        hl = QVBoxLayout(hitl_card)
        hl.setContentsMargins(14, 12, 14, 12)
        lbl_h = QLabel(tr("Human-in-the-Loop & Page Mix"))
        lbl_h.setObjectName("cardTitle")
        self._lbl_hitl_details = QLabel("")
        self._lbl_hitl_details.setObjectName("mutedLabel")
        self._lbl_hitl_details.setWordWrap(True)
        hl.addWidget(lbl_h)
        hl.addWidget(self._lbl_hitl_details)
        right_col.addWidget(hitl_card, 0)

        dist_lay.addWidget(ent_card, 3)
        dist_lay.addLayout(right_col, 2)
        tabs.addTab(dist_tab, tr("Distributions & Breakdown"))

        # Tab 2: Raw Granular Events Table
        log_tab = QWidget()
        log_lay = QVBoxLayout(log_tab)
        log_lay.setContentsMargins(8, 8, 8, 8)
        self._events_table = QTableWidget(0, 11)
        style_clean_table(self._events_table)
        self._events_table.setHorizontalHeaderLabels([
            tr("Timestamp"),
            tr("Event"),
            tr("Doc Hash"),
            tr("Ext"),
            tr("Pages"),
            tr("Spans"),
            tr("Sentences"),
            "FP / FN",
            tr("Scan (s)"),
            tr("Review (s)"),
            tr("Saved (s)"),
        ])
        self._events_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self._events_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        for col_i in range(2, 11):
            self._events_table.horizontalHeader().setSectionResizeMode(col_i, QHeaderView.ResizeMode.ResizeToContents)
        log_lay.addWidget(self._events_table)
        tabs.addTab(log_tab, tr("Granular Event Log"))

        # Tab 3: Manual Baseline Model Transparency
        model_tab = QWidget()
        ml = QVBoxLayout(model_tab)
        ml.setContentsMargins(16, 14, 16, 14)
        model_card = QFrame()
        model_card.setObjectName("infoCard")
        mcl = QVBoxLayout(model_card)
        mcl.setContentsMargins(16, 14, 16, 14)
        mcl.setSpacing(8)
        m_title = QLabel(tr("Manual Baseline Model (Legacy Screenshot + MS Paint Workflow)"))
        m_title.setObjectName("cardTitle")
        m_body = QLabel(
            tr(
                "Time saved is computed as:  <b>Estimated Manual Time − Actual Time (Scan + Review)</b>.<br><br>"
                "• Document setup &amp; saving: <b>{setup:.0f} s</b> / document<br>"
                "• Per page (screenshot + Paint): <b>{page:.0f} s</b> / page<br>"
                "• Per sensitive detail boxed in Paint: <b>{span:.0f} s</b> / item<br>"
                "• Per full sentence blacked out: <b>{sent:.0f} s</b> / sentence<br><br>"
                "All telemetry is stored locally in JSONL format and contains <b>zero personal data or filenames</b>.",
                setup=MANUAL_DOC_SETUP_SEC,
                page=MANUAL_PAGE_SCREENSHOT_SEC,
                span=MANUAL_SPAN_REDACT_SEC,
                sent=MANUAL_SENTENCE_DROP_SEC,
            )
        )
        m_body.setWordWrap(True)
        mcl.addWidget(m_title)
        mcl.addWidget(m_body)
        ml.addWidget(model_card)
        ml.addStretch(1)
        tabs.addTab(model_tab, tr("Baseline Formula"))

        lay.addWidget(tabs, 1)
        outer.addWidget(body, 1)

    def refresh(self) -> None:
        sessions = self._get_sessions_fn()
        s = self._store.compute_summary(sessions_fallback=sessions)

        self._v_prec.setText(f"{s.auto_precision * 100:.1f}%" if s.auto_precision is not None else "—")
        self._s_prec.setText(tr("FP rejected: {fp}", fp=s.total_fp_rejected))

        self._v_rec.setText(f"{s.auto_recall * 100:.1f}%" if s.auto_recall is not None else "—")
        self._s_rec.setText(tr("FN manual added: {fn}", fn=s.total_fn_manual))

        self._v_f1.setText(f"{s.auto_f1 * 100:.1f}%" if s.auto_f1 is not None else "—")
        zt = f"{s.zero_touch_rate * 100:.0f}%" if s.zero_touch_rate is not None else "—"
        self._s_f1.setText(tr("Zero-touch approvals: {zt}", zt=zt))

        self._v_scan.setText(f"{s.scan_sec_per_page_mean:.2f} s" if s.scan_sec_per_page_mean > 0 else "—")
        self._s_scan.setText(
            f"P50: {s.scan_sec_per_page_p50:.2f}s  •  P90: {s.scan_sec_per_page_p90:.2f}s  •  P95: {s.scan_sec_per_page_p95:.2f}s"
            if s.scan_sec_per_page_mean > 0
            else "—"
        )

        self._v_rev.setText(f"{s.review_sec_mean:.1f} s" if s.review_sec_mean > 0 else "—")
        self._s_rev.setText(
            f"P50: {s.review_sec_p50:.1f}s  •  P90: {s.review_sec_p90:.1f}s"
            if s.review_sec_mean > 0
            else "—"
        )

        self._v_ocr.setText(f"{s.mean_ocr_confidence * 100:.1f}%" if s.mean_ocr_confidence is not None else "—")
        self._s_ocr.setText(
            tr("RL auto-suppressed: {sup}  •  RL auto-added: {add}", sup=s.total_rl_suppressed, add=s.total_rl_added)
        )

        self._ent_chart.set_items(s.entity_totals, max_bars=10)
        self._fmt_chart.set_items(s.file_ext_counts, max_bars=6)

        self._lbl_hitl_details.setText(
            tr(
                "Digital pages: {dig}  •  Scanned OCR pages: {scn}\n"
                "Partial trims: {trim}  •  Exports completed: {exp}  •  Recorded events: {ev}",
                dig=s.total_digital_pages,
                scn=s.total_scanned_pages,
                trim=s.total_trimmed_partial,
                exp=s.total_exports,
                ev=s.event_count,
            )
        )

        events = list(reversed(self._store.load_events()))[:250]
        self._events_table.setRowCount(0)
        for idx, ev in enumerate(events):
            self._events_table.insertRow(idx)
            self._events_table.setItem(idx, 0, QTableWidgetItem(ev.timestamp.replace("T", " ")))
            self._events_table.setItem(idx, 1, QTableWidgetItem(ev.event_type))
            self._events_table.setItem(idx, 2, QTableWidgetItem(ev.doc_hash or "—"))
            self._events_table.setItem(idx, 3, QTableWidgetItem(ev.file_ext.lstrip(".").upper() or "—"))
            self._events_table.setItem(idx, 4, QTableWidgetItem(str(ev.page_count)))
            spans_val = ev.final_spans if ev.event_type != "document_scanned" else ev.auto_spans
            sents_val = ev.final_sentences if ev.event_type != "document_scanned" else ev.auto_sentences
            self._events_table.setItem(idx, 5, QTableWidgetItem(str(spans_val)))
            self._events_table.setItem(idx, 6, QTableWidgetItem(str(sents_val)))
            self._events_table.setItem(idx, 7, QTableWidgetItem(f"{ev.user_rejected_auto} / {ev.user_added_manual}"))
            self._events_table.setItem(idx, 8, QTableWidgetItem(f"{ev.scan_duration_sec:.2f}" if ev.scan_duration_sec else "—"))
            self._events_table.setItem(idx, 9, QTableWidgetItem(f"{ev.review_duration_sec:.1f}" if ev.review_duration_sec else "—"))
            self._events_table.setItem(idx, 10, QTableWidgetItem(f"{ev.time_saved_sec:.0f}" if ev.time_saved_sec else "—"))

    def _open_crash_logs_folder(self) -> None:
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices

        from app.core.crash_reporter import get_crashes_dir

        QDesktopServices.openUrl(QUrl.fromLocalFile(str(get_crashes_dir().resolve())))

    def _export_csv(self) -> None:
        path_str, _ = QFileDialog.getSaveFileName(
            self, tr("Export Analytics CSV"), "doc_anonymizer_analytics.csv", "CSV (*.csv)"
        )
        if not path_str:
            return
        self._store.export_csv(Path(path_str))
        QMessageBox.information(self, tr("Export Complete"), tr("Analytics exported to:\n{path}", path=path_str))

    def _export_json(self) -> None:
        path_str, _ = QFileDialog.getSaveFileName(
            self, tr("Export Analytics JSON"), "doc_anonymizer_analytics.json", "JSON (*.json)"
        )
        if not path_str:
            return
        self._store.export_json(Path(path_str), sessions_fallback=self._get_sessions_fn())
        QMessageBox.information(self, tr("Export Complete"), tr("Analytics exported to:\n{path}", path=path_str))

    def _reset_data(self) -> None:
        ans = QMessageBox.question(
            self,
            tr("Reset Analytics Data"),
            tr("Clear all recorded analytics events? (Your saved sessions and rules stay untouched.)"),
        )
        if ans == QMessageBox.StandardButton.Yes:
            self._store.clear_all()
            self.refresh()


# ---------------------------------------------------------------------------
# Simple, Non-Technical User Analytics Page
# ---------------------------------------------------------------------------

class AnalyticsPage(QWidget):
    """Calm, easy-to-understand Time Saved dashboard for non-technical users."""

    def __init__(
        self,
        store: AnalyticsStore,
        get_sessions_fn: Callable[[], list],
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._store = store
        self._get_sessions_fn = get_sessions_fn
        self._build_ui()

    def _build_ui(self) -> None:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)

        body = QWidget()
        lay = QVBoxLayout(body)
        lay.setContentsMargins(32, 24, 32, 24)
        lay.setSpacing(18)

        # Header
        hdr = QVBoxLayout()
        hdr.setSpacing(4)
        title = QLabel(tr("Time Saved & Impact"))
        title.setObjectName("heroTitle")
        sub = QLabel(
            tr(
                "See how much time Doc Anonymizer has saved compared to manually taking screenshots "
                "and blacking out information in Paint."
            )
        )
        sub.setObjectName("mutedLabel")
        sub.setWordWrap(True)
        hdr.addWidget(title)
        hdr.addWidget(sub)
        lay.addLayout(hdr)

        # 4 Headline KPI Cards (simple, friendly, zero statistical jargon)
        kpi_row = QHBoxLayout()
        kpi_row.setSpacing(12)
        c_time, self._v_saved, self._s_saved = _make_kpi_card(
            tr("Total Time Saved"), "0 min", tr("Compared to manual anonymization"), "#34d399"
        )
        c_speed, self._v_speed, self._s_speed = _make_kpi_card(
            tr("Faster Than Manual"), "—", tr("Average speed boost"), "#38bdf8"
        )
        c_docs, self._v_docs, self._s_docs = _make_kpi_card(
            tr("Documents Processed"), "0", tr("0 pages total"), "#f8fafc"
        )
        c_items, self._v_items, self._s_items = _make_kpi_card(
            tr("Details Hidden Automatically"), "0", tr("0 full sentences"), "#a78bfa"
        )
        for card in (c_time, c_speed, c_docs, c_items):
            kpi_row.addWidget(card, 1)
        lay.addLayout(kpi_row)

        # 2 Visual Charts side by side
        charts_row = QHBoxLayout()
        charts_row.setSpacing(14)

        comp_card = QFrame()
        comp_card.setObjectName("card")
        cl = QVBoxLayout(comp_card)
        cl.setContentsMargins(18, 16, 18, 16)
        cl.setSpacing(10)
        lbl_comp = QLabel(tr("Manual Work vs. Automatic"))
        lbl_comp.setObjectName("cardTitle")
        cl.addWidget(lbl_comp)
        self._comp_chart = TimeComparisonChart()
        cl.addWidget(self._comp_chart, 1)
        charts_row.addWidget(comp_card, 1)

        daily_card = QFrame()
        daily_card.setObjectName("card")
        dl = QVBoxLayout(daily_card)
        dl.setContentsMargins(18, 16, 18, 16)
        dl.setSpacing(10)
        lbl_daily = QLabel(tr("Minutes Saved per Day"))
        lbl_daily.setObjectName("cardTitle")
        dl.addWidget(lbl_daily)
        self._daily_chart = DailySavingsBarChart()
        dl.addWidget(self._daily_chart, 1)
        charts_row.addWidget(daily_card, 1)

        lay.addLayout(charts_row, 1)

        # Discreet footer link for hidden Advanced Analytics (developer/statistician screen)
        foot = QHBoxLayout()
        note = QLabel(tr("Estimates are based on typical manual screenshot & Paint redaction time."))
        note.setObjectName("mutedLabel")
        btn_adv = QPushButton(tr("Advanced Analytics..."))
        btn_adv.setObjectName("iconBtn")
        btn_adv.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_adv.setToolTip(tr("Open detailed statistical telemetry and CSV/JSON export"))
        btn_adv.clicked.connect(self._open_advanced)
        foot.addWidget(note)
        foot.addStretch(1)
        foot.addWidget(btn_adv)
        lay.addLayout(foot)

        scroll.setWidget(body)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll)

    def refresh(self) -> None:
        summary: AnalyticsSummary = self._store.compute_summary(
            sessions_fallback=self._get_sessions_fn()
        )
        lang = get_language()

        self._v_saved.setText(format_duration_friendly(summary.total_time_saved_sec, lang))
        work_days = summary.total_time_saved_sec / (8.0 * 3600.0)
        if work_days >= 0.5:
            self._s_saved.setText(tr("About {days:.1f} workday(s) saved", days=work_days))
        else:
            self._s_saved.setText(tr("Compared to manual anonymization"))

        if summary.total_documents > 0 and summary.speedup_factor > 1.0:
            self._v_speed.setText(f"{summary.speedup_factor:.1f}×")
        else:
            self._v_speed.setText("—")

        self._v_docs.setText(str(summary.total_documents))
        self._s_docs.setText(tr("{pages} page(s) processed", pages=summary.total_pages))

        self._v_items.setText(str(summary.total_items_hidden))
        self._s_items.setText(
            tr("{spans} detail(s)  •  {sents} sentence(s)", spans=summary.total_spans_hidden, sents=summary.total_sentences_hidden)
        )

        self._comp_chart.set_values(summary.total_estimated_manual_sec, summary.total_actual_sec)
        self._daily_chart.set_data(summary.daily_savings)

    def _open_advanced(self) -> None:
        dlg = AdvancedAnalyticsDialog(
            store=self._store,
            get_sessions_fn=self._get_sessions_fn,
            parent=self,
        )
        dlg.exec()
        self.refresh()
