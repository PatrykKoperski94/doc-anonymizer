"""Card-based, non-technical Global Settings views with language-native grouping."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Optional

from PIL import Image
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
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

from app.core.encrypted_pack import (
    InvalidPackPasswordError,
    build_pack_payload,
    decrypt_pack,
    encrypt_pack,
    get_bundled_pack_path,
    has_pending_bundled_pack,
    inspect_pack_header,
    is_encrypted_pack_file,
    mark_pack_unlocked,
    merge_pack_into_policy,
)
from app.core.i18n import (
    UiLanguage,
    get_language,
    localize_pattern_label,
    localize_rule_name,
    set_language,
    tr,
)
from app.core.logo_matcher import (
    file_to_logo_template,
    pil_image_to_b64_png,
    pil_image_to_logo_template,
)
from app.core.ocr_engine import compute_auto_worker_count, has_directml_support
from app.core.models import (
    ActionType,
    LogoTemplate,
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
            ("PL_CASE_NUMBER", "Sygnatura sprawy / akt"),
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
        btn_export_enc = QPushButton(tr("🔒 Export Pack..."))
        btn_export_enc.setToolTip(
            tr("Export all global rules and logo templates into a password-protected .anonpack file")
        )
        btn_reset = QPushButton(tr("Reset Defaults"))
        btn_import.clicked.connect(self._import_policy)
        btn_export.clicked.connect(self._export_policy)
        btn_export_enc.clicked.connect(self._export_encrypted_pack)
        btn_reset.clicked.connect(self._reset_defaults)

        self._btn_unlock_bundled = QPushButton(tr("🔓 Unlock Bundled Pack..."))
        self._btn_unlock_bundled.setObjectName("primaryBtn")
        self._btn_unlock_bundled.clicked.connect(self._unlock_bundled_pack)
        self._btn_unlock_bundled.setVisible(has_pending_bundled_pack())

        bar.addWidget(btn_add)
        bar.addWidget(self._btn_unlock_bundled)
        bar.addStretch(1)
        bar.addWidget(btn_import)
        bar.addWidget(btn_export)
        bar.addWidget(btn_export_enc)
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
        lbl_name = QLabel(localize_rule_name(rule.name))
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
        path_str, _ = QFileDialog.getOpenFileName(
            self,
            tr("Import Rules / Encrypted Pack"),
            "",
            tr("Rule Packs & JSON (*.anonpack *.json)"),
        )
        if not path_str:
            return
        p = Path(path_str)
        if is_encrypted_pack_file(p):
            self._unlock_pack_file(p, mark_as_bundled=False)
            return
        try:
            loaded = load_policy(p)
            self.sync_from_policy(loaded)
            self._persist()
        except Exception as exc:
            QMessageBox.critical(self, tr("Import Failed"), tr("Invalid rules file:\n{exc}", exc=exc))

    def _unlock_bundled_pack(self) -> None:
        pack_path = get_bundled_pack_path()
        if pack_path is None:
            self._btn_unlock_bundled.setVisible(False)
            return
        if self._unlock_pack_file(pack_path, mark_as_bundled=True):
            self._btn_unlock_bundled.setVisible(False)

    def _unlock_pack_file(self, pack_path: Path, mark_as_bundled: bool = False) -> bool:
        try:
            raw = pack_path.read_bytes()
            hdr = inspect_pack_header(raw)
        except Exception as exc:
            QMessageBox.critical(self, tr("Import Failed"), tr("Invalid rules file:\n{exc}", exc=exc))
            return False

        pack_name = str(hdr.get("pack_name") or pack_path.name)
        pwd, ok = QInputDialog.getText(
            self,
            tr("Unlock Rule Pack"),
            tr("Enter the passphrase to unlock \"{name}\":", name=pack_name),
            echo=QLineEdit.EchoMode.Password,
        )
        if not ok or not pwd:
            return False

        try:
            payload = decrypt_pack(raw, pwd)
        except InvalidPackPasswordError:
            QMessageBox.warning(
                self,
                tr("Incorrect Password"),
                tr("The passphrase is incorrect or the pack file is damaged."),
            )
            return False
        except Exception as exc:
            QMessageBox.critical(self, tr("Import Failed"), tr("Invalid rules file:\n{exc}", exc=exc))
            return False

        r_cnt, l_cnt = merge_pack_into_policy(self._policy, payload)
        if mark_as_bundled:
            mark_pack_unlocked(pack_path)
        self.sync_from_policy(self._policy)
        self._persist()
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
        return True

    def _export_encrypted_pack(self) -> None:
        pwd1, ok1 = QInputDialog.getText(
            self,
            tr("Set Pack Password"),
            tr("Enter a strong passphrase (at least 6 characters) to encrypt this rule & logo pack:"),
            echo=QLineEdit.EchoMode.Password,
        )
        if not ok1:
            return
        if len(pwd1) < 6:
            QMessageBox.warning(self, tr("Password Too Short"), tr("Please enter a passphrase of at least 6 characters."))
            return
        pwd2, ok2 = QInputDialog.getText(
            self,
            tr("Confirm Pack Password"),
            tr("Re-enter the passphrase to confirm:"),
            echo=QLineEdit.EchoMode.Password,
        )
        if not ok2:
            return
        if pwd1 != pwd2:
            QMessageBox.warning(self, tr("Passwords Do Not Match"), tr("The two passwords did not match. Export cancelled."))
            return

        path_str, _ = QFileDialog.getSaveFileName(
            self,
            tr("Export Encrypted Rule Pack"),
            "firm_rules.anonpack",
            tr("Encrypted Rule Pack (*.anonpack)"),
        )
        if not path_str:
            return

        payload = build_pack_payload(
            sentence_rules=self._policy.sentence_rules,
            logo_templates=self._policy.logo_templates,
            allowlist=self._policy.allowlist,
            enable_auto_letterheads=self._policy.auto_detect_repeating_letterheads,
        )
        Path(path_str).write_bytes(encrypt_pack(payload, password=pwd1, pack_name="Protected Rule Pack"))
        QMessageBox.information(
            self,
            tr("Encrypted Pack Saved"),
            tr(
                "Saved password-protected pack ({r} rule(s), {l} logo(s)) to:\n{path}",
                r=len(self._policy.sentence_rules),
                l=len(self._policy.logo_templates),
                path=path_str,
            ),
        )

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
                        localize_pattern_label(pat.label),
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
                self._hits_table.setItem(idx, 1, QTableWidgetItem(localize_rule_name(m.rule_name)))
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
                tr("Export && Performance"),
                tr(
                    "Choose anonymized formats included in exported ZIP archives and tune processing speed and GPU acceleration."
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

        # Performance & Hardware Acceleration card
        perf_box = QGroupBox(tr("Performance && Hardware Acceleration"))
        pl = QVBoxLayout(perf_box)
        pl.setSpacing(12)

        w_row = QHBoxLayout()
        w_row.setSpacing(10)
        lbl_w = QLabel(tr("Parallel workers:"))
        lbl_w.setFixedWidth(180)
        self._cmb_workers = QComboBox()
        self._cmb_workers.setMinimumWidth(260)
        auto_n = compute_auto_worker_count()
        self._cmb_workers.addItem(tr("Auto (Recommended — {n} workers)", n=auto_n), 0)
        self._cmb_workers.addItem(tr("1 worker (Quiet / Low CPU)"), 1)
        for n in (2, 3, 4, 6, 8):
            self._cmb_workers.addItem(tr("{n} workers", n=n), n)
        self._cmb_workers.currentIndexChanged.connect(self._emit_update)
        w_row.addWidget(lbl_w)
        w_row.addWidget(self._cmb_workers)
        w_row.addStretch(1)
        pl.addLayout(w_row)

        dpi_row = QHBoxLayout()
        dpi_row.setSpacing(10)
        lbl_dpi = QLabel(tr("OCR scan quality:"))
        lbl_dpi.setFixedWidth(180)
        self._cmb_dpi = QComboBox()
        self._cmb_dpi.setMinimumWidth(260)
        self._cmb_dpi.addItem(tr("Balanced / High Accuracy (200 DPI)"), 200)
        self._cmb_dpi.addItem(tr("Fast Scan (150 DPI)"), 150)
        self._cmb_dpi.currentIndexChanged.connect(self._emit_update)
        dpi_row.addWidget(lbl_dpi)
        dpi_row.addWidget(self._cmb_dpi)
        dpi_row.addStretch(1)
        pl.addLayout(dpi_row)

        self._chk_gpu = QCheckBox(tr("Use GPU acceleration when available (DirectML + OpenCL)"))
        self._chk_gpu.setToolTip(
            tr("Delegates OCR and logo matching to Intel, AMD, or NVIDIA GPUs with automatic CPU fallback")
        )
        self._chk_gpu.toggled.connect(self._emit_update)
        pl.addWidget(self._chk_gpu)

        dml_ok = has_directml_support()
        gpu_status = (
            tr("GPU acceleration detected (DirectML ready — falls back to CPU automatically if needed).")
            if dml_ok
            else tr("Running in CPU mode (DirectML GPU not detected on this machine).")
        )
        lbl_gpu_note = QLabel(gpu_status)
        lbl_gpu_note.setObjectName("mutedLabel")
        lbl_gpu_note.setWordWrap(True)
        pl.addWidget(lbl_gpu_note)

        lay.addWidget(perf_box)
        lay.addStretch(1)

    def sync_from_policy(self, policy: PolicyConfig) -> None:
        self._policy = policy
        self._chk_md.blockSignals(True)
        self._chk_md.setChecked(policy.export_markdown)
        self._chk_md.blockSignals(False)

        self._chk_docx.blockSignals(True)
        self._chk_docx.setChecked(policy.export_docx_images)
        self._chk_docx.blockSignals(False)

        self._cmb_workers.blockSignals(True)
        w_idx = self._cmb_workers.findData(int(policy.processing_workers))
        self._cmb_workers.setCurrentIndex(w_idx if w_idx >= 0 else 0)
        self._cmb_workers.blockSignals(False)

        self._cmb_dpi.blockSignals(True)
        d_idx = self._cmb_dpi.findData(150 if int(policy.ocr_dpi) <= 160 else 200)
        self._cmb_dpi.setCurrentIndex(d_idx if d_idx >= 0 else 0)
        self._cmb_dpi.blockSignals(False)

        self._chk_gpu.blockSignals(True)
        self._chk_gpu.setChecked(bool(policy.use_gpu_acceleration))
        self._chk_gpu.blockSignals(False)

    def _emit_update(self) -> None:
        self._policy.export_markdown = self._chk_md.isChecked()
        self._policy.export_docx_images = self._chk_docx.isChecked()
        w_val = self._cmb_workers.currentData()
        if w_val is not None:
            self._policy.processing_workers = int(w_val)
        dpi_val = self._cmb_dpi.currentData()
        if dpi_val is not None:
            self._policy.ocr_dpi = int(dpi_val)
        self._policy.use_gpu_acceleration = self._chk_gpu.isChecked()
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


def qpixmap_from_logo_b64(b64: str, max_w: int = 76, max_h: int = 48) -> QPixmap:
    """Decode a LogoTemplate base64 PNG into a crisp scaled QPixmap for thumbnail preview."""
    pm = QPixmap()
    try:
        raw = base64.b64decode(b64)
        pm.loadFromData(raw, "PNG")
        if not pm.isNull():
            return pm.scaled(
                max_w,
                max_h,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
    except Exception:
        pass
    return pm


def pil_image_from_qimage(qimg: QImage) -> Image.Image:
    """Convert a Qt QImage (e.g. from clipboard screenshot) into a PIL RGB Image."""
    rgb = qimg.convertToFormat(QImage.Format.Format_RGB888)
    w, h = rgb.width(), rgb.height()
    bpl = rgb.bytesPerLine()
    buf = bytes(rgb.constBits())
    return Image.frombytes("RGB", (w, h), buf, "raw", "RGB", bpl, 1).copy()


class LogoRulesPage(QWidget):
    """Global Logos & Visual Screenshot Rules manager (upload file or paste clipboard screenshot)."""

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
                tr("Logos && Visual Rules"),
                tr(
                    "Upload or paste screenshots of company logos, stamps, or letterheads to hide matching visuals automatically across all sessions."
                ),
                badge_text=tr("All Sessions"),
            )
        )

        bar = QHBoxLayout()
        bar.setSpacing(8)
        btn_upload = QPushButton(tr("+ Upload Screenshot..."))
        btn_upload.setObjectName("primaryBtn")
        btn_upload.clicked.connect(self._upload_logo_file)

        btn_paste = QPushButton(tr("📋 Paste Screenshot"))
        btn_paste.setToolTip(tr("Paste a screenshot from clipboard (e.g. captured with Win+Shift+S)"))
        btn_paste.clicked.connect(self._paste_logo_from_clipboard)

        bar.addWidget(btn_upload)
        bar.addWidget(btn_paste)
        bar.addStretch(1)
        lay.addLayout(bar)

        self._chk_auto_letterheads = QCheckBox(
            tr("Automatically detect repeating law-firm letterheads in header/footer")
        )
        self._chk_auto_letterheads.setToolTip(
            tr(
                "Detects repeating embedded header/footer graphics across multi-page documents "
                "while preserving court titles and page numbers"
            )
        )
        self._chk_auto_letterheads.toggled.connect(self._on_auto_letterheads_toggled)
        lay.addWidget(self._chk_auto_letterheads)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        self._cards_host = QWidget()
        self._cards_lay = QVBoxLayout(self._cards_host)
        self._cards_lay.setContentsMargins(0, 0, 6, 0)
        self._cards_lay.setSpacing(10)
        scroll.setWidget(self._cards_host)
        lay.addWidget(scroll, 1)

    def sync_from_policy(self, policy: PolicyConfig) -> None:
        self._policy = policy
        self._chk_auto_letterheads.blockSignals(True)
        self._chk_auto_letterheads.setChecked(bool(policy.auto_detect_repeating_letterheads))
        self._chk_auto_letterheads.blockSignals(False)
        self._rebuild_cards()

    def _rebuild_cards(self) -> None:
        while self._cards_lay.count():
            item = self._cards_lay.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        if not self._policy.logo_templates:
            empty = QLabel(
                tr(
                    "No logo or screenshot rules yet. Click '+ Upload Screenshot...' or copy a snip with Win+Shift+S and click 'Paste Screenshot'."
                )
            )
            empty.setObjectName("mutedLabel")
            empty.setWordWrap(True)
            empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
            empty.setContentsMargins(20, 32, 20, 32)
            self._cards_lay.addWidget(empty)
            self._cards_lay.addStretch(1)
            return

        for idx, tmpl in enumerate(self._policy.logo_templates):
            self._cards_lay.addWidget(self._build_logo_card(idx, tmpl))
        self._cards_lay.addStretch(1)

    def _build_logo_card(self, idx: int, tmpl: LogoTemplate) -> QFrame:
        card = QFrame()
        card.setObjectName("card")
        row = QHBoxLayout(card)
        row.setContentsMargins(12, 10, 12, 10)
        row.setSpacing(12)

        chk = QCheckBox("")
        chk.setChecked(tmpl.enabled)
        chk.setToolTip(tr("Enable or disable this logo rule"))
        chk.toggled.connect(lambda checked, i=idx: self._toggle_logo(i, checked))
        row.addWidget(chk)

        # White-backed thumbnail preview so dark logos remain crisp in Dark Mode
        thumb_lbl = QLabel()
        thumb_lbl.setFixedSize(82, 54)
        thumb_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        thumb_lbl.setStyleSheet(
            "background-color: #f8fafc; border: 1px solid #334155; border-radius: 6px; padding: 3px;"
        )
        pm = qpixmap_from_logo_b64(tmpl.image_b64, 74, 46)
        if not pm.isNull():
            thumb_lbl.setPixmap(pm)
        row.addWidget(thumb_lbl)

        info_col = QVBoxLayout()
        info_col.setSpacing(3)
        lbl_name = QLabel(tmpl.name)
        lbl_name.setStyleSheet("font-weight: 600; font-size: 13px;")
        n_vars = 1 + len(getattr(tmpl, "variant_images_b64", []) or [])
        meta_txt = (
            tr("{w} × {h} px  •  {n} variant(s)", w=tmpl.width_px, h=tmpl.height_px, n=n_vars)
            if n_vars > 1
            else f"{tmpl.width_px} × {tmpl.height_px} px"
        )
        lbl_meta = QLabel(meta_txt)
        lbl_meta.setObjectName("mutedLabel")
        info_col.addWidget(lbl_name)
        info_col.addWidget(lbl_meta)
        row.addLayout(info_col, 1)

        cmb_zone = QComboBox()
        for z_lbl, z_val in (
            (tr("Header & Footer"), "header_footer"),
            (tr("Header (Top)"), "header"),
            (tr("Footer (Bottom)"), "footer"),
            (tr("Full Page"), "full"),
        ):
            cmb_zone.addItem(z_lbl, z_val)
        z_idx = cmb_zone.findData(getattr(tmpl, "zone", "full") or "full")
        if z_idx >= 0:
            cmb_zone.setCurrentIndex(z_idx)
        cmb_zone.setToolTip(
            tr("Where on the page to look for this logo (header/footer is faster and more accurate)")
        )
        cmb_zone.currentIndexChanged.connect(
            lambda _=0, i=idx, c=cmb_zone: self._change_zone(i, str(c.currentData() or "full"))
        )
        row.addWidget(cmb_zone)

        cmb_strict = QComboBox()
        for label, val in (
            (tr("Strict (85%)"), 0.85),
            (tr("Balanced (78%)"), 0.78),
            (tr("Flexible (68%)"), 0.68),
        ):
            cmb_strict.addItem(label, val)
        closest = min(range(cmb_strict.count()), key=lambda k: abs(float(cmb_strict.itemData(k)) - tmpl.threshold))
        cmb_strict.setCurrentIndex(closest)
        cmb_strict.setToolTip(tr("How closely a region must resemble this screenshot to be hidden"))
        cmb_strict.currentIndexChanged.connect(
            lambda _=0, i=idx, c=cmb_strict: self._change_threshold(i, float(c.currentData() or 0.78))
        )
        row.addWidget(cmb_strict)

        btn_var = QPushButton(tr("+ Variant"))
        btn_var.setToolTip(
            tr("Add another sample crop (e.g. grayscale scan or footer version) to improve matching")
        )
        btn_var.clicked.connect(lambda _=False, i=idx: self._add_logo_variant(i))
        row.addWidget(btn_var)

        btn_del = QPushButton(tr("Remove"))
        btn_del.setObjectName("dangerBtn")
        btn_del.clicked.connect(lambda _=False, i=idx: self._delete_logo(i))
        row.addWidget(btn_del)
        return card

    def _upload_logo_file(self) -> None:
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
        self._policy.logo_templates.append(tmpl)
        save_policy(self._policy)
        self._rebuild_cards()
        self.policy_changed.emit(self._policy)

    def _paste_logo_from_clipboard(self) -> None:
        qimg = QApplication.clipboard().image()
        if qimg.isNull():
            QMessageBox.information(
                self,
                tr("No Screenshot in Clipboard"),
                tr("Copy a screenshot first (for example using Win+Shift+S), then click 'Paste Screenshot'."),
            )
            return
        default_name = f"Logo {len(self._policy.logo_templates) + 1}"
        name, ok = QInputDialog.getText(
            self,
            tr("Name This Logo Rule"),
            tr("Give this logo or stamp a short name:"),
            text=default_name,
        )
        if not ok:
            return
        pil_img = pil_image_from_qimage(qimg)
        tmpl = pil_image_to_logo_template(pil_img, name=name.strip() or default_name)
        self._policy.logo_templates.append(tmpl)
        save_policy(self._policy)
        self._rebuild_cards()
        self.policy_changed.emit(self._policy)

    def _toggle_logo(self, idx: int, enabled: bool) -> None:
        if 0 <= idx < len(self._policy.logo_templates):
            self._policy.logo_templates[idx].enabled = enabled
            save_policy(self._policy)
            self.policy_changed.emit(self._policy)

    def _change_threshold(self, idx: int, threshold: float) -> None:
        if 0 <= idx < len(self._policy.logo_templates):
            self._policy.logo_templates[idx].threshold = threshold
            save_policy(self._policy)
            self.policy_changed.emit(self._policy)

    def _on_auto_letterheads_toggled(self, checked: bool) -> None:
        self._policy.auto_detect_repeating_letterheads = bool(checked)
        save_policy(self._policy)
        self.policy_changed.emit(self._policy)

    def _change_zone(self, idx: int, zone: str) -> None:
        if 0 <= idx < len(self._policy.logo_templates):
            self._policy.logo_templates[idx].zone = zone
            save_policy(self._policy)
            self.policy_changed.emit(self._policy)

    def _add_logo_variant(self, idx: int) -> None:
        if not (0 <= idx < len(self._policy.logo_templates)):
            return
        path_str, _ = QFileDialog.getOpenFileName(
            self,
            tr("Add Logo Variant"),
            "",
            tr("Images (*.png *.jpg *.jpeg *.bmp *.webp)"),
        )
        if not path_str:
            return
        try:
            with Image.open(path_str) as img:
                b64, _w, _h = pil_image_to_b64_png(img)
        except Exception as exc:
            QMessageBox.warning(self, tr("Invalid Image"), tr("Could not read image:\n{exc}", exc=exc))
            return
        self._policy.logo_templates[idx].variant_images_b64.append(b64)
        save_policy(self._policy)
        self._rebuild_cards()
        self.policy_changed.emit(self._policy)

    def _delete_logo(self, idx: int) -> None:
        if 0 <= idx < len(self._policy.logo_templates):
            self._policy.logo_templates.pop(idx)
            save_policy(self._policy)
            self._rebuild_cards()
            self.policy_changed.emit(self._policy)
