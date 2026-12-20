"""Card-based, non-technical Global Settings views with language-native grouping."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from app.core.i18n import UiLanguage, get_language, set_language, tr
from app.core.models import (
    ActionType,
    PolicyConfig,
    RuleMatchMode,
    SentenceRule,
)
from app.core.pipeline import AnonymizerPipeline
from app.core.policy_store import load_default_policy, load_policy, save_policy
from app.ui.rules_tab import RuleEditorDialog, _SAMPLE_TEXT_DEFAULT
from app.ui.theme import enable_dialog_maximize, style_clean_table

# Language-native PII grouping (notice doubled '&&' so Qt renders literal '&' instead of underscores!)
_PII_SECTIONS: list[tuple[str, list[tuple[str, str]]]] = [
    (
        "People && Contact Details",
        [
            ("PERSON", "People && Names"),
            ("EMAIL_ADDRESS", "Email Addresses"),
            ("PHONE_NUMBER", "Phone Numbers"),
            ("STREET_ADDRESS", "Street Addresses"),
            ("LOCATION", "Cities, Countries && Regions"),
            ("ORGANIZATION", "Companies && Organizations"),
        ],
    ),
    (
        "Financial && Online Details",
        [
            ("IBAN_CODE", "Bank Accounts (IBAN / NRB)"),
            ("CREDIT_CARD", "Credit Card Numbers"),
            ("IP_ADDRESS", "IP Addresses"),
            ("URL", "Website Links (URLs)"),
        ],
    ),
    (
        "Optional — Kept Visible by Default",
        [
            ("DATE_TIME", "Dates && Times"),
            ("NRP", "Nationalities, Religions && Groups"),
            ("MEDICAL_LICENSE", "Medical License Numbers"),
        ],
    ),
    (
        "Polski — Dokumenty polskie",
        [
            ("PL_PESEL", "Numer PESEL"),
            ("PL_NIP", "Numer NIP"),
            ("PL_REGON", "Numer REGON"),
            ("PL_KRS", "Numer KRS"),
            ("PL_ID_CARD", "Dowód osobisty"),
            ("PL_POSTAL_CODE", "Kody pocztowe (XX-XXX)"),
        ],
    ),
    (
        "English — US / UK Documents",
        [
            ("US_SSN", "Social Security Number (US SSN)"),
            ("UK_POSTCODE", "UK Postcodes"),
            ("US_PASSPORT", "US Passport Numbers"),
            ("US_DRIVER_LICENSE", "US Driver's License"),
            ("UK_NHS", "UK NHS Number"),
        ],
    ),
]

_FRIENDLY_MODE_LABELS: dict[RuleMatchMode, str] = {
    RuleMatchMode.PHRASE: "Exact Phrase",
    RuleMatchMode.WILDCARD: "Template (*)",
    RuleMatchMode.SEMANTIC: "Similar Meaning",
}

_FRIENDLY_ACTION_LABELS: dict[ActionType, str] = {
    ActionType.DROP_SENTENCE: "Hide whole sentence",
    ActionType.REDACT_SPAN: "Hide matched text only",
    ActionType.FLAG_ONLY: "Highlight for review",
}


def _make_page_header(
    title: str,
    subtitle: str,
    badge_text: str = "",
    badge_object_name: str = "scopeBadgeGlobal",
) -> QWidget:
    wrap = QWidget()
    lay = QVBoxLayout(wrap)
    lay.setContentsMargins(0, 0, 0, 6)
    lay.setSpacing(4)

    top_row = QHBoxLayout()
    lbl_t = QLabel(title)
    lbl_t.setObjectName("pageTitle")
    top_row.addWidget(lbl_t)
    if badge_text:
        badge = QLabel(badge_text)
        badge.setObjectName(badge_object_name)
        top_row.addWidget(badge)
    top_row.addStretch(1)
    lay.addLayout(top_row)

    lbl_s = QLabel(subtitle)
    lbl_s.setObjectName("mutedLabel")
    lbl_s.setWordWrap(True)
    lay.addWidget(lbl_s)
    return wrap


class DefaultPiiPage(QWidget):
    """Uncrowded, language-grouped Personal Information settings page."""

    policy_changed = Signal(PolicyConfig)

    def __init__(self, policy: PolicyConfig, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._policy = policy
        self._checks: dict[str, QCheckBox] = {}
        self._sens_buttons: list[tuple[float, QPushButton]] = []
        self._build_ui()
        self.sync_from_policy(policy)

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(20, 16, 20, 14)
        outer.setSpacing(12)

        outer.addWidget(
            _make_page_header(
                tr("Personal Information"),
                tr("Choose which personal details are detected automatically in all new sessions."),
                badge_text=tr("All Sessions"),
            )
        )

        top_controls = QHBoxLayout()
        self._chk_master = QCheckBox(tr("Automatically detect personal information"))
        self._chk_master.setStyleSheet("font-weight: 600; font-size: 14px;")
        self._chk_master.toggled.connect(self._emit_update)
        top_controls.addWidget(self._chk_master)
        top_controls.addStretch(1)
        self._btn_reset_defaults = QPushButton(tr("Reset to Defaults"))
        self._btn_reset_defaults.setToolTip(tr("Restore recommended categories (keeps dates visible by default)"))
        self._btn_reset_defaults.clicked.connect(self._reset_categories_to_defaults)
        top_controls.addWidget(self._btn_reset_defaults)
        outer.addLayout(top_controls)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        body = QWidget()
        body_lay = QVBoxLayout(body)
        body_lay.setSpacing(14)
        body_lay.setContentsMargins(0, 0, 6, 0)

        for section_title, items in _PII_SECTIONS:
            box = QGroupBox(tr(section_title))
            grid = QGridLayout(box)
            grid.setHorizontalSpacing(28)
            grid.setVerticalSpacing(10)
            for idx, (ent, label) in enumerate(items):
                cb = QCheckBox(tr(label))
                cb.toggled.connect(self._emit_update)
                self._checks[ent] = cb
                grid.addWidget(cb, idx // 2, idx % 2)
            body_lay.addWidget(box)

        # Plain-English Sensitivity picker (no raw decimal numbers)
        sens_box = QGroupBox(tr("Detection Thoroughness"))
        sens_lay = QVBoxLayout(sens_box)
        sens_hint = QLabel(tr("Choose how cautious the automatic detector should be before highlighting text."))
        sens_hint.setObjectName("mutedLabel")
        sens_lay.addWidget(sens_hint)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(10)
        for label, threshold in [
            (tr("Light (Fewer highlights)"), 0.60),
            (tr("Balanced (Recommended)"), 0.45),
            (tr("Thorough (Catch more)"), 0.35),
        ]:
            btn = QPushButton(label)
            btn.setObjectName("segmentBtn")
            btn.setProperty("active", False)
            btn.clicked.connect(lambda _=False, v=threshold: self._set_sensitivity(v))
            self._sens_buttons.append((threshold, btn))
            btn_row.addWidget(btn)
        btn_row.addStretch(1)
        sens_lay.addLayout(btn_row)
        body_lay.addWidget(sens_box)
        body_lay.addStretch(1)

        scroll.setWidget(body)
        outer.addWidget(scroll, 1)

    def _refresh_sens_buttons(self) -> None:
        cur = self._policy.pii_confidence_threshold
        # Highlight whichever preset is closest
        closest_val = min(self._sens_buttons, key=lambda pair: abs(pair[0] - cur))[0]
        for val, btn in self._sens_buttons:
            btn.setProperty("active", val == closest_val)
            btn.style().unpolish(btn)
            btn.style().polish(btn)

    def _set_sensitivity(self, value: float) -> None:
        self._policy.pii_confidence_threshold = value
        self._refresh_sens_buttons()
        save_policy(self._policy)
        self.policy_changed.emit(self._policy)

    def sync_from_policy(self, policy: PolicyConfig) -> None:
        self._policy = policy
        self._chk_master.blockSignals(True)
        self._chk_master.setChecked(policy.default_pii_enabled)
        self._chk_master.blockSignals(False)

        enabled = set(policy.enabled_pii_entities)
        for ent, cb in self._checks.items():
            cb.blockSignals(True)
            cb.setChecked(ent in enabled)
            cb.blockSignals(False)

        self._refresh_sens_buttons()

    def _emit_update(self) -> None:
        self._policy.default_pii_enabled = self._chk_master.isChecked()
        self._policy.enabled_pii_entities = [e for e, cb in self._checks.items() if cb.isChecked()]
        save_policy(self._policy)
        self.policy_changed.emit(self._policy)

    def _reset_categories_to_defaults(self) -> None:
        defaults = load_default_policy()
        self._policy.default_pii_enabled = True
        self._policy.enabled_pii_entities = list(defaults.enabled_pii_entities)
        self._policy.pii_confidence_threshold = defaults.pii_confidence_threshold
        self.sync_from_policy(self._policy)
        save_policy(self._policy)
        self.policy_changed.emit(self._policy)


class SentenceRulesPage(QWidget):
    """Card-based Global Catch Phrases & Rules manager (no cramped tables)."""

    policy_changed = Signal(PolicyConfig)

    def __init__(self, policy: PolicyConfig, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._policy = policy
        self._build_ui()
        self.sync_from_policy(policy)

    def _build_ui(self) -> None:
        lay = QVBoxLayout(self)
        lay.setContentsMargins(20, 16, 20, 14)
        lay.setSpacing(12)

        lay.addWidget(
            _make_page_header(
                tr("Catch Phrases & Custom Rules"),
                tr(
                    "Words, templates, or sensitive topics you want hidden across every session. "
                    "For one-off rules, add them inside a specific session."
                ),
                badge_text=tr("All Sessions"),
            )
        )

        # Action toolbar
        bar = QHBoxLayout()
        btn_add = QPushButton(tr("+ Add Rule"))
        btn_add.setObjectName("primaryBtn")
        btn_add.clicked.connect(self._add_rule)

        btn_import = QPushButton(tr("Import..."))
        btn_export = QPushButton(tr("Export..."))
        btn_reset = QPushButton(tr("Reset Defaults"))
        btn_import.clicked.connect(self._import_policy)
        btn_export.clicked.connect(self._export_policy)
        btn_reset.clicked.connect(self._reset_defaults)

        bar.addWidget(btn_add)
        bar.addStretch(1)
        bar.addWidget(btn_import)
        bar.addWidget(btn_export)
        bar.addWidget(btn_reset)
        lay.addLayout(bar)

        # Scrollable list of Rule Cards
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        self._cards_host = QWidget()
        self._cards_lay = QVBoxLayout(self._cards_host)
        self._cards_lay.setContentsMargins(0, 0, 6, 0)
        self._cards_lay.setSpacing(10)
        scroll.setWidget(self._cards_host)
        lay.addWidget(scroll, 2)

        # Clean Allowlist card
        allow_box = QGroupBox(tr("Always Keep Visible (Exceptions — one per line)"))
        allow_lay = QVBoxLayout(allow_box)
        self._txt_allowlist = QPlainTextEdit()
        self._txt_allowlist.setMaximumHeight(88)
        self._txt_allowlist.setPlaceholderText(tr("e.g. Public Product Name, Acme Corp Ltd."))
        self._txt_allowlist.textChanged.connect(self._on_allowlist_changed)
        allow_lay.addWidget(self._txt_allowlist)
        lay.addWidget(allow_box, 0)

    def sync_from_policy(self, policy: PolicyConfig) -> None:
        self._policy = policy
        self._txt_allowlist.blockSignals(True)
        self._txt_allowlist.setPlainText("\n".join(policy.allowlist))
        self._txt_allowlist.blockSignals(False)
        self._rebuild_rule_cards()

    def _rebuild_rule_cards(self) -> None:
        while self._cards_lay.count():
            item = self._cards_lay.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        if not self._policy.sentence_rules:
            empty = QLabel(tr("No global rules yet. Click '+ Add Rule' to catch specific phrases or topics."))
            empty.setObjectName("mutedLabel")
            empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
            empty.setContentsMargins(20, 28, 20, 28)
            self._cards_lay.addWidget(empty)
            self._cards_lay.addStretch(1)
            return

        for idx, rule in enumerate(self._policy.sentence_rules):
            card = self._build_rule_card(idx, rule)
            self._cards_lay.addWidget(card)
        self._cards_lay.addStretch(1)

    def _build_rule_card(self, idx: int, rule: SentenceRule) -> QFrame:
        card = QFrame()
        card.setObjectName("card")
        row = QHBoxLayout(card)
        row.setContentsMargins(14, 12, 14, 12)
        row.setSpacing(12)

        cb = QCheckBox("")
        cb.setChecked(rule.enabled)
        cb.setToolTip(tr("Enable or disable this rule"))
        cb.toggled.connect(lambda checked, i=idx: self._toggle_rule(i, checked))
        row.addWidget(cb, alignment=Qt.AlignmentFlag.AlignTop)

        info = QVBoxLayout()
        info.setSpacing(4)

        title_row = QHBoxLayout()
        lbl_name = QLabel(rule.name)
        lbl_name.setObjectName("cardTitle")
        title_row.addWidget(lbl_name)

        mode_pill = QLabel(tr(_FRIENDLY_MODE_LABELS.get(rule.mode, rule.mode.value)))
        mode_pill.setObjectName("scopeBadgeLocal")
        title_row.addWidget(mode_pill)

        act_pill = QLabel(tr(_FRIENDLY_ACTION_LABELS.get(rule.action, rule.action.value)))
        act_pill.setObjectName("scopeBadgeGlobal")
        title_row.addWidget(act_pill)
        title_row.addStretch(1)
        info.addLayout(title_row)

        preview_txt = "  •  ".join(rule.patterns[:4])
        if len(rule.patterns) > 4:
            preview_txt += tr(" (+{n} more)", n=len(rule.patterns) - 4)
        lbl_pat = QLabel(preview_txt)
        lbl_pat.setObjectName("mutedLabel")
        lbl_pat.setWordWrap(True)
        info.addWidget(lbl_pat)
        row.addLayout(info, 1)

        btn_edit = QPushButton(tr("Edit"))
        btn_del = QPushButton(tr("Delete"))
        btn_edit.clicked.connect(lambda _=False, i=idx: self._edit_rule(i))
        btn_del.clicked.connect(lambda _=False, i=idx: self._delete_rule(i))
        row.addWidget(btn_edit, alignment=Qt.AlignmentFlag.AlignVCenter)
        row.addWidget(btn_del, alignment=Qt.AlignmentFlag.AlignVCenter)
        return card

    def _toggle_rule(self, idx: int, enabled: bool) -> None:
        if 0 <= idx < len(self._policy.sentence_rules):
            self._policy.sentence_rules[idx].enabled = enabled
            self._persist()

    def _on_allowlist_changed(self) -> None:
        self._policy.allowlist = [
            line.strip() for line in self._txt_allowlist.toPlainText().splitlines() if line.strip()
        ]
        self._persist()

    def _persist(self) -> None:
        save_policy(self._policy)
        self.policy_changed.emit(self._policy)

    def _add_rule(self) -> None:
        dlg = RuleEditorDialog(parent=self)
        enable_dialog_maximize(dlg)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self._policy.sentence_rules.append(dlg.build_rule(enabled=True))
            self._rebuild_rule_cards()
            self._persist()

    def _edit_rule(self, idx: int) -> None:
        if not (0 <= idx < len(self._policy.sentence_rules)):
            return
        existing = self._policy.sentence_rules[idx]
        dlg = RuleEditorDialog(rule=existing, parent=self)
        enable_dialog_maximize(dlg)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self._policy.sentence_rules[idx] = dlg.build_rule(enabled=existing.enabled)
            self._rebuild_rule_cards()
            self._persist()

    def _delete_rule(self, idx: int) -> None:
        if not (0 <= idx < len(self._policy.sentence_rules)):
            return
        self._policy.sentence_rules.pop(idx)
        self._rebuild_rule_cards()
        self._persist()

    def _import_policy(self) -> None:
        path_str, _ = QFileDialog.getOpenFileName(self, tr("Import Rules File"), "", tr("JSON Files (*.json)"))
        if not path_str:
            return
        try:
            loaded = load_policy(Path(path_str))
            self.sync_from_policy(loaded)
            self._persist()
        except Exception as exc:
            QMessageBox.critical(self, tr("Import Failed"), tr("Invalid rules file:\n{exc}", exc=exc))

    def _export_policy(self) -> None:
        path_str, _ = QFileDialog.getSaveFileName(self, tr("Export Rules File"), "rules.json", tr("JSON Files (*.json)"))
        if not path_str:
            return
        save_policy(self._policy, Path(path_str))
        QMessageBox.information(self, tr("Exported"), tr("Rules saved to:\n{path}", path=path_str))

    def _reset_defaults(self) -> None:
        loaded = load_default_policy()
        self.sync_from_policy(loaded)
        self._persist()


class LearnedMemoryPage(QWidget):
    """Friendly card-based manager for Learned Number Patterns, Words, and Sentence Examples."""

    memory_changed = Signal()

    def __init__(self, pipeline: AnonymizerPipeline, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._pipeline = pipeline
        self._build_ui()
        self.refresh()

    def _build_ui(self) -> None:
        lay = QVBoxLayout(self)
        lay.setContentsMargins(20, 16, 20, 14)
        lay.setSpacing(12)

        lay.addWidget(
            _make_page_header(
                tr("Learned Preferences"),
                tr("Patterns, words, and example sentences remembered from your previous reviews across all sessions."),
                badge_text=tr("All Sessions"),
            )
        )

        top = QHBoxLayout()
        self._chk_enabled = QCheckBox(tr("Use my learned preferences automatically in new sessions"))
        self._chk_enabled.setStyleSheet("font-weight: 600;")
        self._chk_enabled.toggled.connect(self._on_toggle)
        btn_clear = QPushButton(tr("Clear All Learned"))
        btn_clear.clicked.connect(self._clear_all)
        top.addWidget(self._chk_enabled)
        top.addStretch(1)
        top.addWidget(btn_clear)
        lay.addLayout(top)

        self._tabs = QTabWidget()
        self._pat_lay = self._add_scroll_tab(tr("Number && Code Patterns"))
        self._term_lay = self._add_scroll_tab(tr("Words && Exceptions"))
        self._sem_lay = self._add_scroll_tab(tr("Sentence Examples"))
        lay.addWidget(self._tabs, 1)

    def _add_scroll_tab(self, title: str) -> QVBoxLayout:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        host = QWidget()
        vlay = QVBoxLayout(host)
        vlay.setContentsMargins(8, 10, 8, 10)
        vlay.setSpacing(8)
        scroll.setWidget(host)
        self._tabs.addTab(scroll, title)
        return vlay

    @staticmethod
    def _clear_layout(vlay: QVBoxLayout) -> None:
        while vlay.count():
            item = vlay.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

    def _make_pref_card(self, badge_text: str, badge_obj: str, title: str, subtitle: str, on_remove) -> QFrame:
        card = QFrame()
        card.setObjectName("card")
        row = QHBoxLayout(card)
        row.setContentsMargins(12, 10, 12, 10)
        row.setSpacing(10)

        col = QVBoxLayout()
        col.setSpacing(3)
        head = QHBoxLayout()
        badge = QLabel(badge_text)
        badge.setObjectName(badge_obj)
        lbl = QLabel(title)
        lbl.setObjectName("cardTitle")
        lbl.setWordWrap(True)
        head.addWidget(badge)
        head.addWidget(lbl, 1)
        col.addLayout(head)

        if subtitle:
            sub = QLabel(subtitle)
            sub.setObjectName("mutedLabel")
            sub.setWordWrap(True)
            col.addWidget(sub)
        row.addLayout(col, 1)

        btn_rm = QPushButton(tr("Remove"))
        btn_rm.clicked.connect(on_remove)
        row.addWidget(btn_rm, alignment=Qt.AlignmentFlag.AlignVCenter)
        return card

    def refresh(self) -> None:
        mem = self._pipeline.feedback_learner.memory
        self._chk_enabled.blockSignals(True)
        self._chk_enabled.setChecked(mem.enabled)
        self._chk_enabled.blockSignals(False)

        # 1. Learned Patterns
        self._clear_layout(self._pat_lay)
        if not mem.learned_patterns:
            lbl = QLabel(
                tr(
                    "No number or code patterns learned yet. Draw a box over any missed phone number or ID during review to teach one."
                )
            )
            lbl.setObjectName("mutedLabel")
            lbl.setWordWrap(True)
            lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self._pat_lay.addWidget(lbl)
        else:
            for pat in mem.learned_patterns:
                badge = tr("Active Pattern") if pat.enabled else tr("Paused")
                b_obj = "badgeOk" if pat.enabled else "badgeWarn"
                self._pat_lay.addWidget(
                    self._make_pref_card(
                        badge,
                        b_obj,
                        pat.label,
                        tr(
                            "Format: {shape}   •   Learned from example: \"{ex}\"",
                            shape=pat.human_shape,
                            ex=pat.example,
                        ),
                        lambda _=False, pid=pat.id: self._remove_pattern(pid),
                    )
                )
        self._pat_lay.addStretch(1)

        # 2. Learned Words & Exceptions
        self._clear_layout(self._term_lay)
        active_terms = [rec for rec in mem.terms.values() if rec.reward != 0]
        if not active_terms:
            lbl = QLabel(tr("No individual words remembered yet."))
            lbl.setObjectName("mutedLabel")
            lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self._term_lay.addWidget(lbl)
        else:
            for rec in active_terms:
                is_hide = rec.reward > 0
                self._term_lay.addWidget(
                    self._make_pref_card(
                        tr("Always Hide") if is_hide else tr("Never Hide"),
                        "scopeBadgeLocal" if is_hide else "badgeWarn",
                        rec.display_text,
                        "",
                        lambda _=False, k=rec.key: self._remove_term(k),
                    )
                )
        self._term_lay.addStretch(1)

        # 3. Learned Sentence Examples
        self._clear_layout(self._sem_lay)
        if not mem.semantic_positives and not mem.semantic_negatives:
            lbl = QLabel(tr("No sentence examples remembered yet."))
            lbl.setObjectName("mutedLabel")
            lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self._sem_lay.addWidget(lbl)
        else:
            for s in mem.semantic_positives:
                self._sem_lay.addWidget(
                    self._make_pref_card(
                        tr("Hide Similar"),
                        "scopeBadgeGlobal",
                        s,
                        "",
                        lambda _=False, txt=s: self._remove_sem("pos", txt),
                    )
                )
            for s in mem.semantic_negatives:
                self._sem_lay.addWidget(
                    self._make_pref_card(
                        tr("Keep Similar"),
                        "badgeWarn",
                        s,
                        "",
                        lambda _=False, txt=s: self._remove_sem("neg", txt),
                    )
                )
        self._sem_lay.addStretch(1)

    def _on_toggle(self, checked: bool) -> None:
        self._pipeline.feedback_learner.memory.enabled = checked
        self._pipeline.feedback_learner.save()
        self.memory_changed.emit()

    def _remove_pattern(self, pid: str) -> None:
        self._pipeline.feedback_learner.remove_pattern(pid)
        self.refresh()
        self.memory_changed.emit()

    def _remove_term(self, key: str) -> None:
        self._pipeline.feedback_learner.remove_term(key)
        self.refresh()
        self.memory_changed.emit()

    def _remove_sem(self, kind: str, sentence: str) -> None:
        if kind == "pos":
            self._pipeline.feedback_learner.remove_semantic_positive(sentence)
        else:
            self._pipeline.feedback_learner.remove_semantic_negative(sentence)
        self.refresh()
        self.memory_changed.emit()

    def _clear_all(self) -> None:
        self._pipeline.feedback_learner.clear_all()
        self.refresh()
        self.memory_changed.emit()


class PlaygroundPage(QWidget):
    """Focused sandbox page to test active rules on pasted sample text."""

    def __init__(self, pipeline: AnonymizerPipeline, get_policy_fn, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._pipeline = pipeline
        self._get_policy_fn = get_policy_fn
        self._build_ui()

    def _build_ui(self) -> None:
        lay = QVBoxLayout(self)
        lay.setContentsMargins(20, 16, 20, 14)
        lay.setSpacing(12)

        lay.addWidget(
            _make_page_header(
                tr("Test Your Rules"),
                tr("Paste any sample paragraph below to preview what gets hidden before processing a full batch."),
            )
        )

        split = QHBoxLayout()
        left_col = QVBoxLayout()
        left_col.addWidget(QLabel(tr("<b>Sample Text:</b>")))
        self._txt_in = QPlainTextEdit(_SAMPLE_TEXT_DEFAULT)
        left_col.addWidget(self._txt_in)

        right_col = QVBoxLayout()
        right_col.addWidget(QLabel(tr("<b>Anonymized Preview:</b>")))
        self._txt_out = QPlainTextEdit()
        self._txt_out.setReadOnly(True)
        right_col.addWidget(self._txt_out)

        split.addLayout(left_col, 1)
        split.addLayout(right_col, 1)
        lay.addLayout(split, 2)

        run_row = QHBoxLayout()
        self._btn_run = QPushButton(tr("Run Test"))
        self._btn_run.setObjectName("primaryBtn")
        self._btn_run.clicked.connect(self._run_test)
        self._lbl_summary = QLabel(tr("Click 'Run Test' to preview detections."))
        self._lbl_summary.setObjectName("mutedLabel")
        run_row.addWidget(self._btn_run)
        run_row.addWidget(self._lbl_summary, 1)
        lay.addLayout(run_row)

        self._hits_table = QTableWidget(0, 3)
        style_clean_table(self._hits_table)
        self._hits_table.setHorizontalHeaderLabels([tr("Detected Text"), tr("Category / Rule"), tr("Action")])
        self._hits_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self._hits_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self._hits_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        lay.addWidget(self._hits_table, 1)

    def _run_test(self) -> None:
        sample = self._txt_in.toPlainText()
        if not sample.strip():
            return
        self._btn_run.setEnabled(False)
        try:
            policy = self._get_policy_fn()
            anon, matches = self._pipeline.analyze_sample_text(sample, policy)
            self._txt_out.setPlainText(anon)
            self._hits_table.setRowCount(0)
            for idx, m in enumerate(matches):
                self._hits_table.insertRow(idx)
                snippet = sample[m.start_char : m.end_char].replace("\n", " ")
                self._hits_table.setItem(idx, 0, QTableWidgetItem(snippet))
                self._hits_table.setItem(idx, 1, QTableWidgetItem(m.rule_name))
                self._hits_table.setItem(
                    idx,
                    2,
                    QTableWidgetItem(tr(_FRIENDLY_ACTION_LABELS.get(m.action, m.action.value))),
                )
            self._lbl_summary.setText(tr("Found {n} item(s) to hide.", n=len(matches)))
        except Exception as exc:
            QMessageBox.critical(self, tr("Test Error"), tr("Failed to run test:\n{exc}", exc=exc))
        finally:
            self._btn_run.setEnabled(True)


class ExportOptionsPage(QWidget):
    """Global Export Format preferences (enabled by default, kept out of day-to-day workspace clutter)."""

    policy_changed = Signal(PolicyConfig)

    def __init__(self, policy: PolicyConfig, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._policy = policy
        self._build_ui()
        self.sync_from_policy(policy)

    def _build_ui(self) -> None:
        lay = QVBoxLayout(self)
        lay.setContentsMargins(20, 16, 20, 14)
        lay.setSpacing(14)

        lay.addWidget(
            _make_page_header(
                tr("Export Options"),
                tr(
                    "Choose which additional anonymized formats are bundled inside every exported ZIP archive alongside redacted PDFs."
                ),
                badge_text=tr("All Sessions"),
            )
        )

        box = QGroupBox(tr("Files Included in ZIP Archives"))
        bl = QVBoxLayout(box)
        bl.setSpacing(12)

        self._chk_md = QCheckBox(tr("Include extracted anonymized text (.md)"))
        self._chk_md.setToolTip(tr("Includes a clean post-OCR anonymized Markdown file for every exported document"))
        self._chk_md.toggled.connect(self._emit_update)

        self._chk_docx = QCheckBox(tr("Save scanned images as Word documents (.docx)"))
        self._chk_docx.setToolTip(tr("Transcribes image files (PNG, JPG, TIFF) into anonymized Word (.docx) files"))
        self._chk_docx.toggled.connect(self._emit_update)

        note = QLabel(
            tr(
                "Visually redacted PDFs, instructions, and a privacy-safe summary report are always included automatically."
            )
        )
        note.setObjectName("mutedLabel")
        note.setWordWrap(True)

        bl.addWidget(self._chk_md)
        bl.addWidget(self._chk_docx)
        bl.addWidget(note)
        lay.addWidget(box)
        lay.addStretch(1)

    def sync_from_policy(self, policy: PolicyConfig) -> None:
        self._policy = policy
        self._chk_md.blockSignals(True)
        self._chk_md.setChecked(policy.export_markdown)
        self._chk_md.blockSignals(False)

        self._chk_docx.blockSignals(True)
        self._chk_docx.setChecked(policy.export_docx_images)
        self._chk_docx.blockSignals(False)

    def _emit_update(self) -> None:
        self._policy.export_markdown = self._chk_md.isChecked()
        self._policy.export_docx_images = self._chk_docx.isChecked()
        save_policy(self._policy)
        self.policy_changed.emit(self._policy)


class LanguageSettingsPage(QWidget):
    """Display Language switcher (English / Polski) applying live across the entire app."""

    language_changed = Signal(str)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._build_ui()

    def _build_ui(self) -> None:
        from PySide6.QtWidgets import QButtonGroup, QRadioButton

        lay = QVBoxLayout(self)
        lay.setContentsMargins(20, 16, 20, 14)
        lay.setSpacing(14)

        lay.addWidget(
            _make_page_header(
                tr("Interface Language"),
                tr(
                    "Choose the display language for Doc Anonymizer. "
                    "Document OCR and anonymization always support both English and Polish."
                ),
                badge_text=tr("App Preference"),
            )
        )

        box = QGroupBox(tr("Display Language"))
        bl = QVBoxLayout(box)
        bl.setSpacing(12)

        self._group = QButtonGroup(self)
        self._rad_en = QRadioButton(tr("English"))
        self._rad_pl = QRadioButton(tr("Polski (Polish)"))
        self._group.addButton(self._rad_en, 0)
        self._group.addButton(self._rad_pl, 1)

        cur = get_language()
        if cur == "pl":
            self._rad_pl.setChecked(True)
        else:
            self._rad_en.setChecked(True)

        self._rad_en.toggled.connect(lambda checked: self._choose("en") if checked else None)
        self._rad_pl.toggled.connect(lambda checked: self._choose("pl") if checked else None)

        note = QLabel(tr("Language switches immediately across the entire application."))
        note.setObjectName("mutedLabel")

        bl.addWidget(self._rad_en)
        bl.addWidget(self._rad_pl)
        bl.addWidget(note)
        lay.addWidget(box)
        lay.addStretch(1)

    def _choose(self, lang: UiLanguage) -> None:
        if get_language() == lang:
            return
        set_language(lang)
        self.language_changed.emit(lang)
