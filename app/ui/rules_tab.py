"""Non-technical Rules & Default PII editor tab with live Sample Text playground."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.core.i18n import tr
from app.core.models import (
    DEFAULT_PII_ENTITIES,
    ActionType,
    PolicyConfig,
    RuleMatchMode,
    SentenceRule,
)
from app.core.pipeline import AnonymizerPipeline
from app.core.policy_store import load_default_policy, load_policy, save_policy

_PII_DISPLAY_LABELS: dict[str, str] = {
    "PERSON": "People / Names (EN+PL)",
    "EMAIL_ADDRESS": "Email Addresses",
    "PHONE_NUMBER": "Phone Numbers (EN+PL)",
    "PL_PESEL": "Polish PESEL",
    "PL_NIP": "Polish NIP (Tax ID)",
    "PL_REGON": "Polish REGON",
    "PL_ID_CARD": "Polish ID Card (Dowód)",
    "IBAN_CODE": "Bank Accounts (IBAN / NRB)",
    "CREDIT_CARD": "Credit Card Numbers",
    "PL_POSTAL_CODE": "Polish Postal Codes",
    "LOCATION": "Locations / Cities",
    "ORGANIZATION": "Organizations / Companies",
    "DATE_TIME": "Dates & Times",
    "IP_ADDRESS": "IP Addresses",
    "US_SSN": "US SSN",
}

_MODE_LABELS: dict[RuleMatchMode, str] = {
    RuleMatchMode.PHRASE: "Exact Phrase(s)",
    RuleMatchMode.WILDCARD: "Simple Wildcard (* template)",
    RuleMatchMode.SEMANTIC: "Similar Meaning (AI Offline EN/PL)",
}

_ACTION_LABELS: dict[ActionType, str] = {
    ActionType.DROP_SENTENCE: "Black out entire sentence",
    ActionType.REDACT_SPAN: "Black out matched text only",
    ActionType.FLAG_ONLY: "Flag for manual review",
}

_SAMPLE_TEXT_DEFAULT = (
    "Jan Kowalski (PESEL: 44051401458, tel. +48 600 123 456, jan.kowalski@example.pl) "
    "signed the agreement in Warszawa on 12 May 2026.\n"
    "The client threatened to file a formal complaint with the regulator regarding the delay.\n"
    "Ta sekcja zawiera ściśle poufne warunki finansowe.\n"
    "Standard delivery terms remain unchanged under normal business hours."
)


class RuleEditorDialog(QDialog):
    """Friendly non-technical dialog to add or edit a SentenceRule."""

    def __init__(self, rule: Optional[SentenceRule] = None, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(tr("Edit Sentence Rule") if rule else tr("Add Sentence Rule"))
        self.resize(540, 420)
        self._rule_id = rule.id if rule else f"rule-{uuid.uuid4().hex[:8]}"

        layout = QVBoxLayout(self)
        form = QFormLayout()

        self._txt_name = QLineEdit(rule.name if rule else "")
        self._txt_name.setPlaceholderText(tr("e.g. Confidential legal clause"))
        form.addRow(tr("Rule Name:"), self._txt_name)

        self._cmb_mode = QComboBox()
        for mode, label in _MODE_LABELS.items():
            self._cmb_mode.addItem(tr(label), mode)
        if rule:
            idx = self._cmb_mode.findData(rule.mode)
            if idx >= 0:
                self._cmb_mode.setCurrentIndex(idx)
        self._cmb_mode.currentIndexChanged.connect(self._on_mode_changed)
        form.addRow(tr("Match Type:"), self._cmb_mode)

        self._lbl_hint = QLabel("")
        self._lbl_hint.setWordWrap(True)
        self._lbl_hint.setObjectName("mutedLabel")
        form.addRow("", self._lbl_hint)

        self._cmb_action = QComboBox()
        for act, label in _ACTION_LABELS.items():
            self._cmb_action.addItem(tr(label), act)
        if rule:
            idx = self._cmb_action.findData(rule.action)
            if idx >= 0:
                self._cmb_action.setCurrentIndex(idx)
        form.addRow(tr("Action:"), self._cmb_action)

        self._spin_threshold = QDoubleSpinBox()
        self._spin_threshold.setRange(0.35, 0.95)
        self._spin_threshold.setSingleStep(0.02)
        self._spin_threshold.setValue(rule.threshold if rule else 0.58)
        self._lbl_threshold = QLabel(tr("Similarity Threshold:"))
        form.addRow(self._lbl_threshold, self._spin_threshold)

        self._chk_case = QCheckBox(tr("Case-sensitive matching"))
        self._chk_case.setChecked(rule.case_sensitive if rule else False)
        form.addRow("", self._chk_case)

        self._txt_patterns = QPlainTextEdit()
        self._txt_patterns.setPlaceholderText(
            tr("Enter one phrase, wildcard template, or example sentence per line...")
        )
        if rule:
            self._txt_patterns.setPlainText("\n".join(rule.patterns))
        form.addRow(tr("Phrases / Examples\n(one per line):"), self._txt_patterns)

        layout.addLayout(form)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        btn_cancel = QPushButton(tr("Cancel"))
        btn_ok = QPushButton(tr("Save Rule"))
        btn_ok.setObjectName("primaryBtn")
        btn_ok.setDefault(True)
        btn_cancel.clicked.connect(self.reject)
        btn_ok.clicked.connect(self._on_accept)
        btn_row.addWidget(btn_cancel)
        btn_row.addWidget(btn_ok)
        layout.addLayout(btn_row)

        self._on_mode_changed()

    def _on_mode_changed(self) -> None:
        mode: RuleMatchMode = self._cmb_mode.currentData()
        is_semantic = mode == RuleMatchMode.SEMANTIC
        self._spin_threshold.setVisible(is_semantic)
        self._lbl_threshold.setVisible(is_semantic)
        self._chk_case.setVisible(not is_semantic)

        if mode == RuleMatchMode.PHRASE:
            self._lbl_hint.setText(tr("Catches sentences containing any exact phrase below (ignores extra spaces)."))
        elif mode == RuleMatchMode.WILDCARD:
            self._lbl_hint.setText(
                tr("Use * to match any words in between, e.g. 'approved by * for *' or 'zatwierdził * dnia *'.")
            )
        else:
            self._lbl_hint.setText(
                tr(
                    "Paste 2-5 example sentences (English or Polish). Offline AI catches paraphrased sentences with similar meaning."
                )
            )

    def _on_accept(self) -> None:
        if not self._txt_name.text().strip():
            QMessageBox.warning(self, tr("Missing Name"), tr("Please enter a name for this rule."))
            return
        lines = [line.strip() for line in self._txt_patterns.toPlainText().splitlines() if line.strip()]
        if not lines:
            QMessageBox.warning(self, tr("Missing Patterns"), tr("Please enter at least one phrase or example sentence."))
            return
        self.accept()

    def build_rule(self, enabled: bool = True) -> SentenceRule:
        lines = [line.strip() for line in self._txt_patterns.toPlainText().splitlines() if line.strip()]
        return SentenceRule(
            id=self._rule_id,
            name=self._txt_name.text().strip(),
            enabled=enabled,
            mode=self._cmb_mode.currentData(),
            action=self._cmb_action.currentData(),
            patterns=lines,
            threshold=float(self._spin_threshold.value()),
            case_sensitive=self._chk_case.isChecked(),
        )


class RulesTab(QWidget):
    """Settings tab for Default EN/PL PII, Custom Sentence Rules, Allowlist, and Sample Tester."""

    policy_changed = Signal(PolicyConfig)

    def __init__(
        self,
        policy: PolicyConfig,
        pipeline: AnonymizerPipeline,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._policy = policy.model_copy(deep=True)
        self._pipeline = pipeline
        self._pii_checks: dict[str, QCheckBox] = {}
        self._build_ui()
        self._populate_from_policy()

    def get_policy(self) -> PolicyConfig:
        self._sync_ui_to_policy()
        return self._policy.model_copy(deep=True)

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setSpacing(14)

        # 1. Default Personal Information (EN + PL)
        pii_group = QGroupBox("1. Default Personal Information Catching (English + Polish)")
        pii_layout = QVBoxLayout(pii_group)

        top_pii_row = QHBoxLayout()
        self._chk_default_pii = QCheckBox("Automatically detect && redact personal information by default")
        self._chk_default_pii.setStyleSheet("font-weight: 600;")
        self._chk_default_pii.toggled.connect(self._on_policy_edited)
        top_pii_row.addWidget(self._chk_default_pii)
        top_pii_row.addStretch(1)

        top_pii_row.addWidget(QLabel("Min Confidence:"))
        self._spin_pii_conf = QDoubleSpinBox()
        self._spin_pii_conf.setRange(0.20, 0.90)
        self._spin_pii_conf.setSingleStep(0.05)
        self._spin_pii_conf.valueChanged.connect(self._on_policy_edited)
        top_pii_row.addWidget(self._spin_pii_conf)
        pii_layout.addLayout(top_pii_row)

        grid = QGridLayout()
        for idx, ent in enumerate(DEFAULT_PII_ENTITIES):
            cb = QCheckBox(_PII_DISPLAY_LABELS.get(ent, ent))
            cb.toggled.connect(self._on_policy_edited)
            self._pii_checks[ent] = cb
            grid.addWidget(cb, idx // 3, idx % 3)
        pii_layout.addLayout(grid)
        layout.addWidget(pii_group)

        # 2. User-Defined Sentence Rules
        rules_group = QGroupBox("2. Custom Sentence Rules (No Regex Required)")
        rules_layout = QVBoxLayout(rules_group)

        self._rules_table = QTableWidget(0, 5)
        self._rules_table.setHorizontalHeaderLabels(["Active", "Rule Name", "Match Type", "Action", "Patterns / Examples"])
        self._rules_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self._rules_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self._rules_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self._rules_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        self._rules_table.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
        self._rules_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self._rules_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._rules_table.setMinimumHeight(165)
        rules_layout.addWidget(self._rules_table)

        rule_btns = QHBoxLayout()
        btn_add = QPushButton("+ Add Rule")
        btn_edit = QPushButton("Edit Selected")
        btn_del = QPushButton("Delete Selected")
        btn_add.clicked.connect(self._add_rule)
        btn_edit.clicked.connect(self._edit_rule)
        btn_del.clicked.connect(self._delete_rule)
        rule_btns.addWidget(btn_add)
        rule_btns.addWidget(btn_edit)
        rule_btns.addWidget(btn_del)
        rule_btns.addStretch(1)

        btn_import = QPushButton("Import policy.json...")
        btn_export = QPushButton("Export policy.json...")
        btn_reset = QPushButton("Reset Defaults")
        btn_import.clicked.connect(self._import_policy)
        btn_export.clicked.connect(self._export_policy)
        btn_reset.clicked.connect(self._reset_defaults)
        rule_btns.addWidget(btn_import)
        rule_btns.addWidget(btn_export)
        rule_btns.addWidget(btn_reset)
        rules_layout.addLayout(rule_btns)
        layout.addWidget(rules_group)

        # 3. Allowlist
        allow_group = QGroupBox("3. Allowlist — Never Redact (one word or phrase per line)")
        allow_layout = QVBoxLayout(allow_group)
        self._txt_allowlist = QPlainTextEdit()
        self._txt_allowlist.setMaximumHeight(80)
        self._txt_allowlist.setPlaceholderText("e.g. Public Product Name, Acme Corp Ltd., Warszawa")
        self._txt_allowlist.textChanged.connect(self._on_policy_edited)
        allow_layout.addWidget(self._txt_allowlist)
        layout.addWidget(allow_group)

        # 4. Test Rules on Sample Text
        test_group = QGroupBox("4. Test Your Rules on Sample Text (EN / PL)")
        test_layout = QVBoxLayout(test_group)

        split_row = QHBoxLayout()
        left_col = QVBoxLayout()
        left_col.addWidget(QLabel("Input Sample Text:"))
        self._txt_sample_in = QPlainTextEdit(_SAMPLE_TEXT_DEFAULT)
        self._txt_sample_in.setMinimumHeight(110)
        left_col.addWidget(self._txt_sample_in)

        right_col = QVBoxLayout()
        right_col.addWidget(QLabel("Anonymized Result:"))
        self._txt_sample_out = QPlainTextEdit()
        self._txt_sample_out.setReadOnly(True)
        self._txt_sample_out.setMinimumHeight(110)
        right_col.addWidget(self._txt_sample_out)

        split_row.addLayout(left_col)
        split_row.addLayout(right_col)
        test_layout.addLayout(split_row)

        run_row = QHBoxLayout()
        self._btn_test = QPushButton("Run Sample Test")
        self._btn_test.clicked.connect(self._run_sample_test)
        self._lbl_test_summary = QLabel("Click 'Run Sample Test' to preview which default PII or user rules match.")
        self._lbl_test_summary.setStyleSheet("color: #475569;")
        run_row.addWidget(self._btn_test)
        run_row.addWidget(self._lbl_test_summary, 1)
        test_layout.addLayout(run_row)

        self._test_hits_table = QTableWidget(0, 4)
        self._test_hits_table.setHorizontalHeaderLabels(["Rule / Source", "Action", "Confidence", "Matched Text (Preview Only)"])
        self._test_hits_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self._test_hits_table.setMaximumHeight(140)
        self._test_hits_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        test_layout.addWidget(self._test_hits_table)
        layout.addWidget(test_group)

        # 5. Learned Memory (Local Offline RL Feedback)
        rl_group = QGroupBox("5. Learned from Your Decisions (Offline RL Memory)")
        rl_layout = QVBoxLayout(rl_group)

        rl_top = QHBoxLayout()
        self._chk_rl_enabled = QCheckBox("Apply learned preferences automatically to all documents")
        self._chk_rl_enabled.setChecked(self._pipeline.feedback_learner.memory.enabled)
        self._chk_rl_enabled.toggled.connect(self._on_rl_enabled_toggled)
        rl_top.addWidget(self._chk_rl_enabled)
        rl_top.addStretch(1)

        btn_rl_del = QPushButton("Remove Selected")
        btn_rl_clear = QPushButton("Clear All Learned Memory")
        btn_rl_del.clicked.connect(self._remove_selected_learned)
        btn_rl_clear.clicked.connect(self._clear_all_learned)
        rl_top.addWidget(btn_rl_del)
        rl_top.addWidget(btn_rl_clear)
        rl_layout.addLayout(rl_top)

        self._rl_table = QTableWidget(0, 4)
        self._rl_table.setHorizontalHeaderLabels(["Learned Behavior", "Text / Example Sentence", "Type", "Reward"])
        self._rl_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self._rl_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self._rl_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self._rl_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        self._rl_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self._rl_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._rl_table.setMinimumHeight(130)
        rl_layout.addWidget(self._rl_table)
        layout.addWidget(rl_group)

        scroll.setWidget(container)
        outer.addWidget(scroll)

    def _populate_from_policy(self) -> None:
        self._chk_default_pii.blockSignals(True)
        self._chk_default_pii.setChecked(self._policy.default_pii_enabled)
        self._chk_default_pii.blockSignals(False)

        self._spin_pii_conf.blockSignals(True)
        self._spin_pii_conf.setValue(self._policy.pii_confidence_threshold)
        self._spin_pii_conf.blockSignals(False)

        enabled_set = set(self._policy.enabled_pii_entities)
        for ent, cb in self._pii_checks.items():
            cb.blockSignals(True)
            cb.setChecked(ent in enabled_set)
            cb.blockSignals(False)

        self._txt_allowlist.blockSignals(True)
        self._txt_allowlist.setPlainText("\n".join(self._policy.allowlist))
        self._txt_allowlist.blockSignals(False)

        self._refresh_rules_table()
        self.refresh_learned_memory_table()

    def refresh_learned_memory_table(self) -> None:
        """Reload the RL memory table from feedback_learner."""
        mem = self._pipeline.feedback_learner.memory
        self._chk_rl_enabled.blockSignals(True)
        self._chk_rl_enabled.setChecked(mem.enabled)
        self._chk_rl_enabled.blockSignals(False)

        self._rl_table.setRowCount(0)
        row = 0
        for key, rec in mem.terms.items():
            if rec.reward == 0:
                continue
            self._rl_table.insertRow(row)
            behavior = "Always Redact" if rec.reward > 0 else "Never Redact (Suppress)"
            b_item = QTableWidgetItem(behavior)
            b_item.setData(Qt.ItemDataRole.UserRole, ("term", key))
            self._rl_table.setItem(row, 0, b_item)
            self._rl_table.setItem(row, 1, QTableWidgetItem(rec.display_text))
            self._rl_table.setItem(row, 2, QTableWidgetItem(rec.action.value))
            self._rl_table.setItem(row, 3, QTableWidgetItem(f"{rec.reward:+.1f} (+{rec.approvals}/-{rec.rejections})"))
            row += 1

        for s in mem.semantic_positives:
            self._rl_table.insertRow(row)
            b_item = QTableWidgetItem("AI Semantic: Catch Similar")
            b_item.setData(Qt.ItemDataRole.UserRole, ("sem_pos", s))
            self._rl_table.setItem(row, 0, b_item)
            self._rl_table.setItem(row, 1, QTableWidgetItem(s))
            self._rl_table.setItem(row, 2, QTableWidgetItem("SEMANTIC+"))
            self._rl_table.setItem(row, 3, QTableWidgetItem("+1.0"))
            row += 1

        for s in mem.semantic_negatives:
            self._rl_table.insertRow(row)
            b_item = QTableWidgetItem("AI Semantic: Ignore Similar")
            b_item.setData(Qt.ItemDataRole.UserRole, ("sem_neg", s))
            self._rl_table.setItem(row, 0, b_item)
            self._rl_table.setItem(row, 1, QTableWidgetItem(s))
            self._rl_table.setItem(row, 2, QTableWidgetItem("SEMANTIC-"))
            self._rl_table.setItem(row, 3, QTableWidgetItem("-1.0"))
            row += 1

    def _on_rl_enabled_toggled(self, checked: bool) -> None:
        self._pipeline.feedback_learner.memory.enabled = checked
        self._pipeline.feedback_learner.save()

    def _remove_selected_learned(self) -> None:
        row = self._rl_table.currentRow()
        if row < 0:
            return
        item = self._rl_table.item(row, 0)
        if item is None:
            return
        kind, payload = item.data(Qt.ItemDataRole.UserRole)
        if kind == "term":
            self._pipeline.feedback_learner.remove_term(payload)
        elif kind == "sem_pos":
            self._pipeline.feedback_learner.remove_semantic_positive(payload)
        elif kind == "sem_neg":
            self._pipeline.feedback_learner.remove_semantic_negative(payload)
        self.refresh_learned_memory_table()

    def _clear_all_learned(self) -> None:
        self._pipeline.feedback_learner.clear_all()
        self.refresh_learned_memory_table()

    def _refresh_rules_table(self) -> None:
        self._rules_table.setRowCount(0)
        for idx, rule in enumerate(self._policy.sentence_rules):
            self._rules_table.insertRow(idx)

            chk_wrap = QWidget()
            chk_lay = QHBoxLayout(chk_wrap)
            chk_lay.setAlignment(Qt.AlignmentFlag.AlignCenter)
            chk_lay.setContentsMargins(0, 0, 0, 0)
            cb = QCheckBox()
            cb.setChecked(rule.enabled)
            cb.toggled.connect(lambda checked, r_idx=idx: self._toggle_rule_enabled(r_idx, checked))
            chk_lay.addWidget(cb)
            self._rules_table.setCellWidget(idx, 0, chk_wrap)

            self._rules_table.setItem(idx, 1, QTableWidgetItem(rule.name))
            mode_str = _MODE_LABELS.get(rule.mode, rule.mode.value)
            if rule.mode == RuleMatchMode.SEMANTIC:
                mode_str += f" (≥{rule.threshold:.2f})"
            self._rules_table.setItem(idx, 2, QTableWidgetItem(mode_str))
            self._rules_table.setItem(idx, 3, QTableWidgetItem(_ACTION_LABELS.get(rule.action, rule.action.value)))
            preview = "; ".join(rule.patterns[:3])
            if len(rule.patterns) > 3:
                preview += f" (+{len(rule.patterns) - 3} more)"
            self._rules_table.setItem(idx, 4, QTableWidgetItem(preview))

    def _toggle_rule_enabled(self, row_idx: int, enabled: bool) -> None:
        if 0 <= row_idx < len(self._policy.sentence_rules):
            self._policy.sentence_rules[row_idx].enabled = enabled
            self._persist_and_emit()

    def _sync_ui_to_policy(self) -> None:
        self._policy.default_pii_enabled = self._chk_default_pii.isChecked()
        self._policy.pii_confidence_threshold = float(self._spin_pii_conf.value())
        self._policy.enabled_pii_entities = [
            ent for ent, cb in self._pii_checks.items() if cb.isChecked()
        ]
        self._policy.allowlist = [
            line.strip()
            for line in self._txt_allowlist.toPlainText().splitlines()
            if line.strip()
        ]

    def _on_policy_edited(self) -> None:
        self._sync_ui_to_policy()
        self._persist_and_emit()

    def _persist_and_emit(self) -> None:
        save_policy(self._policy)
        self.policy_changed.emit(self._policy.model_copy(deep=True))

    def _add_rule(self) -> None:
        dlg = RuleEditorDialog(parent=self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self._policy.sentence_rules.append(dlg.build_rule(enabled=True))
            self._refresh_rules_table()
            self._persist_and_emit()

    def _edit_rule(self) -> None:
        row = self._rules_table.currentRow()
        if row < 0 or row >= len(self._policy.sentence_rules):
            QMessageBox.information(self, "Select a Rule", "Select a rule row to edit first.")
            return
        existing = self._policy.sentence_rules[row]
        dlg = RuleEditorDialog(rule=existing, parent=self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self._policy.sentence_rules[row] = dlg.build_rule(enabled=existing.enabled)
            self._refresh_rules_table()
            self._persist_and_emit()

    def _delete_rule(self) -> None:
        row = self._rules_table.currentRow()
        if row < 0 or row >= len(self._policy.sentence_rules):
            return
        self._policy.sentence_rules.pop(row)
        self._refresh_rules_table()
        self._persist_and_emit()

    def _import_policy(self) -> None:
        path_str, _ = QFileDialog.getOpenFileName(self, "Import policy.json", "", "JSON Files (*.json)")
        if not path_str:
            return
        try:
            self._policy = load_policy(Path(path_str))
            self._populate_from_policy()
            self._persist_and_emit()
        except Exception as exc:
            QMessageBox.critical(self, "Import Failed", f"Invalid policy file:\n{exc}")

    def _export_policy(self) -> None:
        self._sync_ui_to_policy()
        path_str, _ = QFileDialog.getSaveFileName(self, "Export policy.json", "policy.json", "JSON Files (*.json)")
        if not path_str:
            return
        save_policy(self._policy, Path(path_str))
        QMessageBox.information(self, "Exported", f"Policy saved to:\n{path_str}")

    def _reset_defaults(self) -> None:
        self._policy = load_default_policy()
        self._populate_from_policy()
        self._persist_and_emit()

    def _run_sample_test(self) -> None:
        self._sync_ui_to_policy()
        sample = self._txt_sample_in.toPlainText()
        if not sample.strip():
            return
        self._btn_test.setEnabled(False)
        self._lbl_test_summary.setText("Running offline EN/PL detectors...")
        try:
            anonymized, matches = self._pipeline.analyze_sample_text(sample, self._policy)
            self._txt_sample_out.setPlainText(anonymized)
            self._test_hits_table.setRowCount(0)
            for idx, m in enumerate(matches):
                self._test_hits_table.insertRow(idx)
                self._test_hits_table.setItem(idx, 0, QTableWidgetItem(m.rule_name))
                self._test_hits_table.setItem(idx, 1, QTableWidgetItem(m.action.value))
                self._test_hits_table.setItem(idx, 2, QTableWidgetItem(f"{m.score:.2f}"))
                snippet = sample[m.start_char : m.end_char].replace("\n", " ")
                self._test_hits_table.setItem(idx, 3, QTableWidgetItem(snippet))
            self._lbl_test_summary.setText(f"Found {len(matches)} match(es) offline.")
        except Exception as exc:
            QMessageBox.critical(self, "Test Error", f"Failed to run sample test:\n{exc}")
            self._lbl_test_summary.setText("Error running test.")
        finally:
            self._btn_test.setEnabled(True)
