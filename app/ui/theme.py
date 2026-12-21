"""Unified Dark Mode application theme stylesheet with crisp checkboxes, cards, and clean tables."""

from __future__ import annotations

from typing import Literal

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QDialog, QTableWidget

from app.core.paths import get_assets_dir

ThemeMode = Literal["dark"]


def enable_dialog_maximize(dialog: QDialog) -> None:
    """Ensure a QDialog displays standard Minimize, Maximize/Fullscreen, and Close buttons on Windows."""
    dialog.setWindowFlags(
        dialog.windowFlags()
        | Qt.WindowType.WindowMinimizeButtonHint
        | Qt.WindowType.WindowMaximizeButtonHint
        | Qt.WindowType.WindowCloseButtonHint
    )


def style_clean_table(table: QTableWidget) -> None:
    """Apply clean, modern defaults to any QTableWidget (no row numbers, comfortable row height)."""
    table.verticalHeader().setVisible(False)
    table.verticalHeader().setDefaultSectionSize(38)
    table.setShowGrid(False)
    table.setAlternatingRowColors(True)
    table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
    table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
    table.setFocusPolicy(Qt.FocusPolicy.NoFocus)


def build_stylesheet(_theme: str = "dark") -> str:
    c = {
        "bg": "#0f172a",
        "surface": "#1e293b",
        "surface_alt": "#162032",
        "card_bg": "#1a2538",
        "card_hover": "#223049",
        "sidebar": "#0b1120",
        "border": "#334155",
        "border_subtle": "#243247",
        "border_hover": "#60a5fa",
        "text": "#f1f5f9",
        "text_muted": "#94a3b8",
        "input_bg": "#0f172a",
        "chk_bg": "#0f172a",
        "chk_border": "#64748b",
        "btn_bg": "#273549",
        "btn_hover": "#334155",
        "btn_text": "#f8fafc",
        "primary": "#2563eb",
        "primary_hover": "#3b82f6",
        "success": "#16a34a",
        "success_hover": "#22c55e",
        "danger_text": "#fca5a5",
        "drop_bg": "#162032",
        "drop_active": "#1e3a5f",
        "hint_bg": "#1e293b",
        "rl_bg": "#2e1065",
        "rl_border": "#6d28d9",
        "rl_text": "#e9d5ff",
        "badge_local_bg": "#1e3a8a",
        "badge_local_fg": "#bfdbfe",
        "badge_global_bg": "#3b0764",
        "badge_global_fg": "#e9d5ff",
        "badge_ok_bg": "#14532d",
        "badge_ok_fg": "#bbf7d0",
        "badge_warn_bg": "#78350f",
        "badge_warn_fg": "#fde68a",
        "table_alt": "#162032",
        "table_sel": "#243b61",
        "table_hover": "#1e2e47",
        "header_bg": "#162032",
        "header_text": "#cbd5e1",
        "btn_dis_bg": "#1e293b",
        "btn_dis_text": "#64748b",
        "scroll_handle": "#334155",
        "scroll_hover": "#64748b",
    }

    check_icon = (get_assets_dir() / "checkmark_white.png").resolve().as_posix()
    radio_checked = (get_assets_dir() / "radio_checked.png").resolve().as_posix()
    radio_unchecked = (get_assets_dir() / "radio_unchecked.png").resolve().as_posix()
    chevron_down = (get_assets_dir() / "chevron_down.png").resolve().as_posix()

    return f"""
    QMainWindow, QDialog {{
        background-color: {c['bg']};
        color: {c['text']};
    }}
    QWidget {{
        color: {c['text']};
        font-family: "Segoe UI", sans-serif;
        font-size: 13px;
    }}
    QStackedWidget, QScrollArea, QScrollArea > QWidget > QWidget {{
        background-color: {c['bg']};
    }}
    QLabel {{
        color: {c['text']};
        background: transparent;
    }}
    QLabel#heroTitle {{
        font-size: 26px;
        font-weight: 700;
        color: {c['text']};
    }}
    QLabel#pageTitle {{
        font-size: 18px;
        font-weight: 700;
        color: {c['text']};
    }}
    QLabel#cardTitle {{
        font-size: 14px;
        font-weight: 600;
        color: {c['text']};
    }}
    QLabel#mutedLabel {{
        font-size: 12px;
        color: {c['text_muted']};
    }}
    QLabel#hintBanner {{
        background-color: {c['hint_bg']};
        border: 1px solid {c['border']};
        border-radius: 8px;
        padding: 8px 12px;
        color: {c['text']};
    }}
    QLabel#rlToast {{
        background-color: {c['rl_bg']};
        border: 1px solid {c['rl_border']};
        border-radius: 8px;
        padding: 8px 10px;
        color: {c['rl_text']};
        font-size: 12px;
    }}
    QLabel#scopeBadgeLocal {{
        background-color: {c['badge_local_bg']};
        color: {c['badge_local_fg']};
        font-weight: 600;
        font-size: 11px;
        padding: 3px 10px;
        border-radius: 10px;
    }}
    QLabel#scopeBadgeGlobal {{
        background-color: {c['badge_global_bg']};
        color: {c['badge_global_fg']};
        font-weight: 600;
        font-size: 11px;
        padding: 3px 10px;
        border-radius: 10px;
    }}
    QLabel#badgeOk {{
        background-color: {c['badge_ok_bg']};
        color: {c['badge_ok_fg']};
        font-weight: 600;
        font-size: 11px;
        padding: 3px 9px;
        border-radius: 10px;
    }}
    QLabel#badgeWarn {{
        background-color: {c['badge_warn_bg']};
        color: {c['badge_warn_fg']};
        font-weight: 600;
        font-size: 11px;
        padding: 3px 9px;
        border-radius: 10px;
    }}
    QFrame#card {{
        background-color: {c['card_bg']};
        border: 1px solid {c['border']};
        border-radius: 10px;
    }}
    QFrame#card:hover {{
        border-color: {c['border_hover']};
    }}
    QFrame#infoCard {{
        background-color: {c['surface_alt']};
        border: 1px solid {c['border_subtle']};
        border-radius: 10px;
    }}
    QFrame#sectionPanel {{
        background-color: {c['surface_alt']};
        border: 1px solid {c['border_subtle']};
        border-radius: 12px;
    }}
    QFrame#sectionPanel[dragActive="true"] {{
        border: 2px dashed {c['border_hover']};
        background-color: {c['drop_active']};
    }}
    QFrame#panelDivider {{
        background-color: {c['border_subtle']};
        min-height: 1px;
        max-height: 1px;
        border: none;
    }}
    QScrollArea#transparentScroll,
    QScrollArea#transparentScroll > QWidget > QWidget {{
        background: transparent;
        border: none;
    }}
    QLabel#countPill {{
        background-color: #1e293b;
        color: #93c5fd;
        border: 1px solid #334155;
        font-weight: 600;
        font-size: 11px;
        padding: 1px 8px;
        border-radius: 9px;
    }}
    QFrame#allowChip {{
        background-color: #1e293b;
        border: 1px solid #334155;
        border-radius: 13px;
    }}
    QFrame#allowChip:hover {{
        border-color: #60a5fa;
    }}
    QPushButton#chipRemoveBtn {{
        background: transparent;
        border: none;
        border-radius: 8px;
        color: #94a3b8;
        font-size: 13px;
        font-weight: 700;
        padding: 0px 4px;
        min-width: 18px;
        max-width: 18px;
        min-height: 18px;
        max-height: 18px;
    }}
    QPushButton#chipRemoveBtn:hover {{
        background-color: #334155;
        color: #fca5a5;
    }}
    QPushButton#compactBtn {{
        background-color: {c['btn_bg']};
        color: {c['btn_text']};
        border: 1px solid {c['border']};
        border-radius: 7px;
        padding: 4px 11px;
        font-size: 12px;
        font-weight: 500;
    }}
    QPushButton#compactBtn:hover {{
        background-color: {c['btn_hover']};
        border-color: {c['border_hover']};
    }}
    QPushButton#compactPrimaryBtn {{
        background-color: {c['primary']};
        color: #ffffff;
        border: none;
        border-radius: 7px;
        padding: 5px 12px;
        font-size: 12px;
        font-weight: 600;
    }}
    QPushButton#compactPrimaryBtn:hover {{
        background-color: {c['primary_hover']};
    }}
    QPushButton#subtleLinkBtn {{
        background: transparent;
        color: #94a3b8;
        border: 1px solid transparent;
        border-radius: 6px;
        padding: 4px 9px;
        font-size: 12px;
        font-weight: 500;
    }}
    QPushButton#subtleLinkBtn:hover {{
        background-color: #1e293b;
        color: #f1f5f9;
        border-color: #334155;
    }}
    QFrame#sidebarFrame {{
        background-color: {c['sidebar']};
        border-right: 1px solid {c['border']};
    }}
    QFrame#appTitleBar {{
        background-color: {c['sidebar']};
        border-bottom: 1px solid {c['border_subtle']};
    }}
    QPushButton#winCtrlBtn {{
        background: transparent;
        color: #94a3b8;
        border: none;
        border-radius: 0px;
        font-size: 13px;
        font-weight: 500;
        padding: 0px;
    }}
    QPushButton#winCtrlBtn:hover {{
        background-color: #1e293b;
        color: #f8fafc;
    }}
    QPushButton#winCloseBtn {{
        background: transparent;
        color: #94a3b8;
        border: none;
        border-radius: 0px;
        font-size: 13px;
        font-weight: 500;
        padding: 0px;
    }}
    QPushButton#winCloseBtn:hover {{
        background-color: #dc2626;
        color: #ffffff;
    }}
    QListWidget#sidebarList {{
        background: transparent;
        border: none;
        color: #cbd5e1;
        outline: 0;
    }}
    QListWidget#sidebarList::item {{
        padding: 0px;
        border-radius: 8px;
        margin-bottom: 4px;
        color: #cbd5e1;
    }}
    QListWidget#sidebarList::item:hover {{
        background-color: #1e293b;
        color: #ffffff;
    }}
    QListWidget#sidebarList::item:selected {{
        background-color: {c['primary']};
        color: #ffffff;
        font-weight: 600;
    }}
    QPushButton#sidebarPencilBtn {{
        background: transparent;
        border: none;
        border-radius: 6px;
        color: #94a3b8;
        font-size: 13px;
        padding: 0px;
    }}
    QPushButton#sidebarPencilBtn[rowSelected="true"] {{
        color: rgba(255, 255, 255, 0.85);
    }}
    QPushButton#sidebarPencilBtn:hover {{
        background-color: rgba(255, 255, 255, 0.14);
        color: #ffffff;
    }}
    QFrame#logoEmptyDrop {{
        background-color: rgba(15, 23, 42, 0.45);
        border: 1.5px dashed #334155;
        border-radius: 10px;
    }}
    QFrame#logoEmptyDrop:hover {{
        border-color: #60a5fa;
        background-color: rgba(30, 58, 95, 0.35);
    }}
    QFrame#dropZone {{
        border: 2px dashed {c['border']};
        border-radius: 12px;
        background-color: {c['drop_bg']};
    }}
    QFrame#dropZone[dragActive="true"] {{
        border: 2px dashed {c['border_hover']};
        background-color: {c['drop_active']};
    }}
    QGroupBox {{
        font-weight: 600;
        color: {c['text']};
        background-color: {c['surface']};
        border: 1px solid {c['border']};
        border-radius: 10px;
        margin-top: 14px;
        padding: 16px 14px 14px 14px;
    }}
    QGroupBox::title {{
        subcontrol-origin: margin;
        left: 14px;
        padding: 0 6px;
        color: {c['text']};
    }}
    QLineEdit, QPlainTextEdit, QComboBox, QDoubleSpinBox, QSpinBox {{
        background-color: {c['input_bg']};
        color: {c['text']};
        border: 1px solid {c['border']};
        border-radius: 7px;
        padding: 6px 10px;
        selection-background-color: {c['primary']};
        selection-color: #ffffff;
    }}
    QLineEdit:focus, QPlainTextEdit:focus, QComboBox:focus {{
        border: 1px solid {c['primary']};
    }}
    QLineEdit#sidebarSearch {{
        background-color: #1e293b;
        color: #f8fafc;
        border: 1px solid #334155;
        border-radius: 7px;
        padding: 6px 10px;
        font-size: 12px;
    }}
    QLineEdit#sidebarSearch:focus {{
        border: 1px solid #60a5fa;
    }}
    QComboBox {{
        padding-right: 28px;
    }}
    QComboBox::drop-down {{
        subcontrol-origin: padding;
        subcontrol-position: top right;
        width: 26px;
        border: none;
        background: transparent;
        border-top-right-radius: 7px;
        border-bottom-right-radius: 7px;
    }}
    QComboBox::down-arrow {{
        image: url("{chevron_down}");
        width: 12px;
        height: 12px;
    }}
    QComboBox QAbstractItemView {{
        background-color: {c['surface']};
        color: {c['text']};
        border: 1px solid {c['border']};
        border-radius: 6px;
        selection-background-color: {c['primary']};
        selection-color: #ffffff;
        outline: 0;
    }}

    /* Crisp, unmistakable interactive checkboxes & radio buttons */
    QCheckBox {{
        color: {c['text']};
        spacing: 9px;
        padding: 3px 2px;
        background: transparent;
    }}
    QCheckBox::indicator {{
        width: 18px;
        height: 18px;
        border-radius: 5px;
        border: 2px solid {c['chk_border']};
        background-color: {c['chk_bg']};
    }}
    QCheckBox::indicator:hover {{
        border-color: {c['primary_hover']};
    }}
    QCheckBox::indicator:checked {{
        background-color: {c['primary']};
        border: 2px solid {c['primary_hover']};
        image: url("{check_icon}");
    }}
    QRadioButton {{
        color: {c['text']};
        spacing: 9px;
        padding: 3px 2px;
        background: transparent;
    }}
    QRadioButton::indicator {{
        width: 18px;
        height: 18px;
        border: none;
        background: transparent;
        image: url("{radio_unchecked}");
    }}
    QRadioButton::indicator:checked {{
        image: url("{radio_checked}");
    }}

    QPushButton#iconBtn {{
        background: transparent;
        border: 1px solid transparent;
        border-radius: 6px;
        padding: 3px 7px;
        color: {c['text_muted']};
        font-size: 14px;
    }}
    QPushButton#iconBtn:hover {{
        background-color: {c['btn_hover']};
        color: {c['text']};
    }}

    /* Modern slim scrollbars (replaces legacy Windows 95 style) */
    QScrollBar:vertical {{
        background: transparent;
        width: 10px;
        margin: 2px 0 2px 0;
    }}
    QScrollBar::handle:vertical {{
        background: {c['scroll_handle']};
        min-height: 28px;
        border-radius: 5px;
    }}
    QScrollBar::handle:vertical:hover {{
        background: {c['scroll_hover']};
    }}
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
        height: 0px;
        background: none;
    }}
    QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
        background: none;
    }}
    QScrollBar:horizontal {{
        background: transparent;
        height: 10px;
        margin: 0 2px 0 2px;
    }}
    QScrollBar::handle:horizontal {{
        background: {c['scroll_handle']};
        min-width: 28px;
        border-radius: 5px;
    }}
    QScrollBar::handle:horizontal:hover {{
        background: {c['scroll_hover']};
    }}
    QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{
        width: 0px;
        background: none;
    }}
    QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{
        background: none;
    }}

    QPushButton {{
        background-color: {c['btn_bg']};
        color: {c['btn_text']};
        border: 1px solid {c['border']};
        border-radius: 7px;
        padding: 6px 14px;
        font-weight: 500;
    }}
    QPushButton:hover {{
        background-color: {c['btn_hover']};
        border-color: {c['border_hover']};
    }}
    QPushButton:disabled {{
        background-color: {c['btn_dis_bg']};
        color: {c['btn_dis_text']};
        border-color: {c['border_subtle']};
    }}
    QPushButton::menu-indicator {{
        image: url("{chevron_down}");
        subcontrol-origin: padding;
        subcontrol-position: right center;
        right: 10px;
        width: 12px;
        height: 12px;
    }}
    QPushButton#primaryBtn {{
        background-color: {c['primary']};
        color: #ffffff;
        border: none;
        font-weight: 600;
        padding: 8px 18px;
    }}
    QPushButton#primaryBtn:hover {{
        background-color: {c['primary_hover']};
    }}
    QPushButton#primaryBtn:disabled {{
        background-color: #475569;
        color: #cbd5e1;
    }}
    QPushButton#successBtn {{
        background-color: {c['success']};
        color: #ffffff;
        border: none;
        font-weight: 600;
        padding: 8px 18px;
    }}
    QPushButton#successBtn:hover {{
        background-color: {c['success_hover']};
    }}
    QPushButton#segmentBtn {{
        background-color: {c['surface_alt']};
        color: {c['text']};
        border: 1px solid {c['border']};
        border-radius: 7px;
        padding: 8px 16px;
        font-weight: 500;
    }}
    QPushButton#segmentBtn[active="true"] {{
        background-color: {c['primary']};
        color: #ffffff;
        border: 1px solid {c['primary_hover']};
        font-weight: 600;
    }}
    QPushButton#gearBtn {{
        background-color: #1e293b;
        color: #e2e8f0;
        border: 1px solid #334155;
        font-weight: 600;
        padding: 9px 12px;
        text-align: left;
    }}
    QPushButton#gearBtn:hover {{
        background-color: #334155;
        color: #ffffff;
    }}
    QPushButton#sidebarNavBtn {{
        background-color: transparent;
        color: #cbd5e1;
        border: none;
        border-radius: 7px;
        padding: 8px 10px;
        text-align: left;
        font-weight: 500;
    }}
    QPushButton#sidebarNavBtn:hover {{
        background-color: #1e293b;
        color: #ffffff;
    }}
    QPushButton#sidebarNavBtn[active="true"] {{
        background-color: #1e293b;
        color: #ffffff;
        font-weight: 600;
    }}

    /* Clean, spacious tables without garish full-row neon highlights */
    QTableWidget {{
        background-color: {c['surface']};
        alternate-background-color: {c['table_alt']};
        color: {c['text']};
        border: 1px solid {c['border']};
        border-radius: 8px;
        outline: 0;
        selection-background-color: {c['table_sel']};
        selection-color: {c['text']};
    }}
    QTableWidget::item {{
        padding: 6px 10px;
        border-bottom: 1px solid {c['border_subtle']};
    }}
    QTableWidget::item:hover {{
        background-color: {c['table_hover']};
    }}
    QTableWidget::item:selected {{
        background-color: {c['table_sel']};
        color: {c['text']};
    }}
    QTableWidget::indicator {{
        width: 17px;
        height: 17px;
        border-radius: 4px;
        border: 2px solid {c['chk_border']};
        background-color: {c['chk_bg']};
    }}
    QTableWidget::indicator:checked {{
        background-color: {c['primary']};
        border: 2px solid {c['primary_hover']};
        image: url("{check_icon}");
    }}
    QHeaderView::section {{
        background-color: {c['header_bg']};
        color: {c['header_text']};
        font-size: 12px;
        font-weight: 600;
        border: none;
        border-bottom: 1px solid {c['border']};
        padding: 8px 10px;
        text-align: left;
    }}
    QTabWidget::pane {{
        border: 1px solid {c['border']};
        border-radius: 8px;
        background-color: {c['bg']};
        top: -1px;
    }}
    QTabBar::tab {{
        background-color: {c['surface_alt']};
        color: {c['text_muted']};
        border: 1px solid {c['border']};
        border-bottom: none;
        border-top-left-radius: 7px;
        border-top-right-radius: 7px;
        padding: 8px 16px;
        margin-right: 4px;
        font-weight: 500;
    }}
    QTabBar::tab:selected {{
        background-color: {c['surface']};
        color: {c['text']};
        font-weight: 600;
    }}
    QProgressBar {{
        background-color: {c['surface']};
        color: {c['text']};
        border: 1px solid {c['border']};
        border-radius: 7px;
        text-align: center;
        min-height: 22px;
    }}
    QProgressBar::chunk {{
        background-color: {c['primary']};
        border-radius: 6px;
    }}
    QProgressBar#compactProgress {{
        background-color: {c['surface_alt']};
        border: 1px solid {c['border']};
        border-radius: 5px;
        min-height: 10px;
        max-height: 10px;
        padding: 0px;
        margin: 0px;
    }}
    QProgressBar#compactProgress::chunk {{
        background-color: {c['primary']};
        border-radius: 4px;
    }}
    QStatusBar {{
        background-color: {c['surface']};
        color: {c['text_muted']};
        border-top: 1px solid {c['border']};
    }}
    QMenu {{
        background-color: {c['surface']};
        color: {c['text']};
        border: 1px solid {c['border']};
        border-radius: 6px;
        padding: 4px;
    }}
    QMenu::item {{
        padding: 6px 14px;
        border-radius: 4px;
    }}
    QMenu::item:selected {{
        background-color: {c['primary']};
        color: #ffffff;
    }}
    """


def apply_app_theme(app: QApplication, _mode: str | None = None) -> Literal["dark"]:
    """Apply the unified Dark Mode theme stylesheet globally to the QApplication."""
    app.setProperty("effectiveTheme", "dark")
    app.setStyleSheet(build_stylesheet("dark"))
    return "dark"
