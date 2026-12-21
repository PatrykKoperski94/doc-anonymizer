"""Gear-icon Global Settings & Fine-Tuning Registry dialog with live EN/PL Language switcher."""

from __future__ import annotations

from typing import Callable, Optional

from PySide6.QtCore import QTimer, Signal
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from app.core.analytics_store import AnalyticsStore
from app.core.i18n import tr
from app.core.models import PolicyConfig
from app.core.pipeline import AnonymizerPipeline
from app.ui.analytics_page import AnalyticsPage
from app.ui.pages_settings import (
    DefaultPiiPage,
    ExportOptionsPage,
    LanguageSettingsPage,
    LearnedMemoryPage,
    LogoRulesPage,
    PlaygroundPage,
    SentenceRulesPage,
)
from app.ui.titlebar import (
    CustomTitleBar,
    apply_win11_frameless_polish,
    handle_win32_frameless_native_event,
    make_frameless_window,
)


class GlobalSettingsDialog(QDialog):
    """Global fine-tuning modal opened via the Gear icon (⚙)."""

    policy_changed = Signal(PolicyConfig)
    memory_changed = Signal()
    language_changed = Signal(str)

    def __init__(
        self,
        policy: PolicyConfig,
        pipeline: AnonymizerPipeline,
        get_policy_fn: Callable[[], PolicyConfig],
        analytics_store: Optional[AnalyticsStore] = None,
        get_sessions_fn: Optional[Callable[[], list]] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(tr("Global Settings"))
        self.resize(1080, 720)
        self._edge_resizer = make_frameless_window(self)

        self._policy = policy
        self._pipeline = pipeline
        self._get_policy_fn = get_policy_fn
        self._analytics = analytics_store or AnalyticsStore()
        self._get_sessions_fn = get_sessions_fn or (lambda: [])

        self._outer_layout = QVBoxLayout(self)
        self._outer_layout.setContentsMargins(0, 0, 0, 0)
        self._outer_layout.setSpacing(0)
        self._content_host: Optional[QWidget] = None
        self._build_ui(initial_tab=0)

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

    def _build_ui(self, initial_tab: int = 0) -> None:
        if self._content_host is not None:
            self._outer_layout.removeWidget(self._content_host)
            self._content_host.deleteLater()

        self.setWindowTitle(tr("Global Settings"))
        host = QWidget()
        outer = QVBoxLayout(host)
        outer.setContentsMargins(0, 0, 0, 10)
        outer.setSpacing(0)

        self._title_bar = CustomTitleBar(
            self,
            brand_text="Doc Anonymizer",
            center_title=tr("Global Settings"),
        )
        outer.addWidget(self._title_bar)

        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)

        # Left nav inside settings dialog
        side = QWidget()
        side.setObjectName("sidebarFrame")
        side.setFixedWidth(220)
        side_lay = QVBoxLayout(side)
        side_lay.setContentsMargins(12, 16, 12, 12)
        side_lay.setSpacing(8)

        lbl_head = QLabel(tr("⚙ Global Settings"))
        lbl_head.setStyleSheet("color: #f8fafc; font-size: 16px; font-weight: 700; padding: 2px 6px;")
        lbl_sub = QLabel(tr("Applies to ALL sessions"))
        lbl_sub.setStyleSheet("color: #94a3b8; font-size: 11px; padding: 0 6px 8px 6px;")
        side_lay.addWidget(lbl_head)
        side_lay.addWidget(lbl_sub)

        self._nav = QListWidget()
        self._nav.setObjectName("sidebarList")
        for label in (
            tr("Personal Information"),
            tr("Catch Phrases & Rules"),
            tr("Logos & Visual Rules"),
            tr("Learned Preferences"),
            tr("Export & Performance"),
            tr("Test Your Rules"),
            tr("Analytics"),
            tr("Language"),
        ):
            self._nav.addItem(QListWidgetItem(label))
        side_lay.addWidget(self._nav, 1)
        body.addWidget(side)

        # Right stacked settings pages
        self._stack = QStackedWidget()

        self._pii_page = DefaultPiiPage(policy=self._policy)
        self._pii_page.policy_changed.connect(self._on_policy_updated)
        self._stack.addWidget(self._pii_page)

        self._rules_page = SentenceRulesPage(policy=self._policy)
        self._rules_page.policy_changed.connect(self._on_policy_updated)
        self._stack.addWidget(self._rules_page)

        self._logos_page = LogoRulesPage(policy=self._policy)
        self._logos_page.policy_changed.connect(self._on_policy_updated)
        self._stack.addWidget(self._logos_page)

        self._rl_page = LearnedMemoryPage(pipeline=self._pipeline)
        self._rl_page.memory_changed.connect(self.memory_changed.emit)
        self._stack.addWidget(self._rl_page)

        self._export_page = ExportOptionsPage(policy=self._policy)
        self._export_page.policy_changed.connect(self._on_policy_updated)
        self._stack.addWidget(self._export_page)

        self._playground_page = PlaygroundPage(
            pipeline=self._pipeline,
            get_policy_fn=self._get_policy_fn,
        )
        self._stack.addWidget(self._playground_page)

        self._analytics_page = AnalyticsPage(
            store=self._analytics,
            get_sessions_fn=self._get_sessions_fn,
        )
        self._stack.addWidget(self._analytics_page)

        self._language_page = LanguageSettingsPage()
        self._language_page.language_changed.connect(self._on_language_changed)
        self._stack.addWidget(self._language_page)

        self._nav.currentRowChanged.connect(self._on_nav_changed)
        self._nav.setCurrentRow(initial_tab)
        self._stack.setCurrentIndex(initial_tab)
        body.addWidget(self._stack, 1)
        outer.addLayout(body, 1)

        # Footer note + Done button
        footer = QHBoxLayout()
        footer.setContentsMargins(14, 10, 14, 0)
        note = QLabel(tr("All global changes are saved automatically and apply across all sessions."))
        note.setObjectName("mutedLabel")
        btn_done = QPushButton(tr("Done"))
        btn_done.setObjectName("primaryBtn")
        btn_done.clicked.connect(self.accept)
        footer.addWidget(note)
        footer.addStretch(1)
        footer.addWidget(btn_done)
        outer.addLayout(footer)

        self._content_host = host
        self._outer_layout.addWidget(host)

    def _on_nav_changed(self, idx: int) -> None:
        self._stack.setCurrentIndex(idx)
        if idx == 3:
            self._rl_page.refresh()
        elif idx == 6:
            self._analytics_page.refresh()

    def _on_policy_updated(self, policy: PolicyConfig) -> None:
        self._policy = policy
        self._pii_page.sync_from_policy(policy)
        self._rules_page.sync_from_policy(policy)
        self._logos_page.sync_from_policy(policy)
        self._export_page.sync_from_policy(policy)
        self.policy_changed.emit(policy)

    def _on_language_changed(self, lang: str) -> None:
        self.language_changed.emit(lang)
        # Defer rebuild by one event-loop tick so the triggering QRadioButton finishes safely.
        QTimer.singleShot(0, lambda: self._build_ui(initial_tab=7))
