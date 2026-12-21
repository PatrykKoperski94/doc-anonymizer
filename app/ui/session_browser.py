"""Welcome landing page and full-fledged searchable Session Browser."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from app.core.i18n import tr
from app.core.session_store import SessionData


def _format_short_date(iso_str: str) -> str:
    return iso_str.replace("T", " ")[:16]


def _session_status_info(session: SessionData) -> tuple[str, str]:
    scanned = [d for d in session.documents if d.pages]
    if scanned and all(d.result.status in ("approved", "redacted") for d in scanned):
        return tr("Approved"), "badgeOk"
    if scanned:
        return tr("In Review"), "scopeBadgeLocal"
    if session.documents:
        return tr("Ready to Scan"), "badgeWarn"
    return tr("Empty"), "mutedLabel"


class WelcomePage(QWidget):
    """Calm welcome screen shown on app startup when no session is selected yet."""

    new_session_requested = Signal()
    browse_sessions_requested = Signal()
    open_session_requested = Signal(str)  # session_id
    unlock_bundled_pack_requested = Signal()

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._build_ui()

    def _build_ui(self) -> None:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)

        body = QWidget()
        lay = QVBoxLayout(body)
        lay.setContentsMargins(42, 36, 42, 32)
        lay.setSpacing(22)

        # Hero
        hero = QVBoxLayout()
        hero.setSpacing(6)
        lbl_title = QLabel(tr("Ready to anonymize your documents?"))
        lbl_title.setObjectName("heroTitle")
        lbl_sub = QLabel(
            tr(
                "Organize your work into sessions, review every highlight before exporting, "
                "and return anytime to fine-tune and re-export."
            )
        )
        lbl_sub.setObjectName("mutedLabel")
        lbl_sub.setWordWrap(True)
        hero.addWidget(lbl_title)
        hero.addWidget(lbl_sub)
        lay.addLayout(hero)

        # 3-step visual overview cards
        steps_row = QHBoxLayout()
        steps_row.setSpacing(14)
        for num, heading, desc in [
            ("1", tr("Create a Session"), tr("Name your batch and drop PDFs or scanned images into the workspace.")),
            ("2", tr("Review & Adjust"), tr("Click highlights to keep or hide them, draw new boxes, or add session rules.")),
            ("3", tr("Export Safe ZIP"), tr("Save redacted PDFs, clean text files, and Word copies for scanned images.")),
        ]:
            card = QFrame()
            card.setObjectName("infoCard")
            cl = QVBoxLayout(card)
            cl.setContentsMargins(16, 14, 16, 14)
            cl.setSpacing(6)
            pill = QLabel(tr("Step {n}", n=num))
            pill.setObjectName("scopeBadgeLocal")
            pill.setFixedWidth(64)
            pill.setAlignment(Qt.AlignmentFlag.AlignCenter)
            h = QLabel(heading)
            h.setObjectName("cardTitle")
            d = QLabel(desc)
            d.setObjectName("mutedLabel")
            d.setWordWrap(True)
            cl.addWidget(pill)
            cl.addWidget(h)
            cl.addWidget(d)
            cl.addStretch(1)
            steps_row.addWidget(card, 1)
        lay.addLayout(steps_row)

        # Optional one-time Unlock Card for bundled encrypted firm pack (hidden once unlocked)
        self._pack_banner = QFrame()
        self._pack_banner.setObjectName("card")
        pb_lay = QHBoxLayout(self._pack_banner)
        pb_lay.setContentsMargins(16, 12, 16, 12)
        pb_lay.setSpacing(14)
        pb_txt = QVBoxLayout()
        pb_txt.setSpacing(2)
        pb_title = QLabel(tr("Protected Rule Pack Available"))
        pb_title.setObjectName("cardTitle")
        pb_sub = QLabel(
            tr(
                "This app includes an encrypted firm rules & logos pack. "
                "Enter your team passphrase once to activate it locally."
            )
        )
        pb_sub.setObjectName("mutedLabel")
        pb_sub.setWordWrap(True)
        pb_txt.addWidget(pb_title)
        pb_txt.addWidget(pb_sub)
        pb_lay.addLayout(pb_txt, 1)
        btn_unlock = QPushButton(tr("Unlock Once..."))
        btn_unlock.setObjectName("primaryBtn")
        btn_unlock.clicked.connect(self.unlock_bundled_pack_requested.emit)
        pb_lay.addWidget(btn_unlock, alignment=Qt.AlignmentFlag.AlignVCenter)
        self._pack_banner.setVisible(False)
        lay.addWidget(self._pack_banner)

        # Recent Sessions section
        rec_hdr = QHBoxLayout()
        lbl_rec = QLabel(tr("Recent Sessions"))
        lbl_rec.setObjectName("pageTitle")
        btn_all = QPushButton(tr("View All →"))
        btn_all.clicked.connect(self.browse_sessions_requested.emit)
        rec_hdr.addWidget(lbl_rec)
        rec_hdr.addStretch(1)
        rec_hdr.addWidget(btn_all)
        lay.addLayout(rec_hdr)

        self._recent_lay = QVBoxLayout()
        self._recent_lay.setSpacing(10)
        lay.addLayout(self._recent_lay)
        lay.addStretch(1)

        scroll.setWidget(body)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll)

    def set_bundled_pack_available(self, available: bool) -> None:
        self._pack_banner.setVisible(bool(available))

    def refresh_recent(self, sessions: list[SessionData]) -> None:
        while self._recent_lay.count():
            item = self._recent_lay.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        if not sessions:
            empty = QLabel(tr("No sessions yet. Click '+ New Session' on the left to begin."))
            empty.setObjectName("mutedLabel")
            self._recent_lay.addWidget(empty)
            return

        for sess in sessions[:4]:
            card = QFrame()
            card.setObjectName("card")
            row = QHBoxLayout(card)
            row.setContentsMargins(16, 12, 16, 12)
            row.setSpacing(12)

            info = QVBoxLayout()
            info.setSpacing(3)
            top = QHBoxLayout()
            lbl_name = QLabel(sess.name)
            lbl_name.setObjectName("cardTitle")
            status_txt, status_obj = _session_status_info(sess)
            badge = QLabel(status_txt)
            badge.setObjectName(status_obj)
            top.addWidget(lbl_name)
            top.addWidget(badge)
            top.addStretch(1)
            info.addLayout(top)

            meta = QLabel(
                tr("{n} file(s)  •  Updated {dt}", n=len(sess.documents), dt=_format_short_date(sess.updated_at))
            )
            meta.setObjectName("mutedLabel")
            info.addWidget(meta)
            row.addLayout(info, 1)

            btn_open = QPushButton(tr("Open"))
            btn_open.clicked.connect(lambda _=False, sid=sess.id: self.open_session_requested.emit(sid))
            row.addWidget(btn_open)
            self._recent_lay.addWidget(card)


class SessionBrowserPage(QWidget):
    """Full-fledged searchable, filterable Session Browser with Open / Rename / Duplicate / Delete."""

    new_session_requested = Signal()
    open_session_requested = Signal(str)
    rename_session_requested = Signal(str)
    duplicate_session_requested = Signal(str)
    delete_session_requested = Signal(str)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._all_sessions: list[SessionData] = []
        self._build_ui()

    def _build_ui(self) -> None:
        lay = QVBoxLayout(self)
        lay.setContentsMargins(24, 18, 24, 16)
        lay.setSpacing(14)

        # Header
        hdr = QHBoxLayout()
        col = QVBoxLayout()
        col.setSpacing(2)
        title = QLabel(tr("All Sessions"))
        title.setObjectName("pageTitle")
        sub = QLabel(tr("Search, reopen, rename, or manage all your saved document anonymization sessions."))
        sub.setObjectName("mutedLabel")
        col.addWidget(title)
        col.addWidget(sub)
        hdr.addLayout(col, 1)

        btn_new = QPushButton(tr("+ New Session"))
        btn_new.setObjectName("primaryBtn")
        btn_new.clicked.connect(self.new_session_requested.emit)
        hdr.addWidget(btn_new)
        lay.addLayout(hdr)

        # Filter / Search toolbar
        filt_row = QHBoxLayout()
        filt_row.setSpacing(10)

        self._txt_search = QLineEdit()
        self._txt_search.setPlaceholderText(tr("Search by session name or document filename..."))
        self._txt_search.textChanged.connect(self._render_cards)

        self._cmb_status = QComboBox()
        self._cmb_status.addItem(tr("All Statuses"), "all")
        self._cmb_status.addItem(tr("Approved"), "approved")
        self._cmb_status.addItem(tr("In Review"), "in_review")
        self._cmb_status.addItem(tr("Draft / Empty"), "draft")
        self._cmb_status.currentIndexChanged.connect(self._render_cards)

        self._cmb_sort = QComboBox()
        self._cmb_sort.addItem(tr("Newest First"), "updated")
        self._cmb_sort.addItem(tr("Name (A–Z)"), "name")
        self._cmb_sort.addItem(tr("Most Files"), "files")
        self._cmb_sort.currentIndexChanged.connect(self._render_cards)

        filt_row.addWidget(self._txt_search, 1)
        filt_row.addWidget(self._cmb_status)
        filt_row.addWidget(self._cmb_sort)
        lay.addLayout(filt_row)

        # Scrollable Cards Container
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        self._cards_host = QWidget()
        self._cards_lay = QVBoxLayout(self._cards_host)
        self._cards_lay.setContentsMargins(0, 2, 6, 6)
        self._cards_lay.setSpacing(10)
        scroll.setWidget(self._cards_host)
        lay.addWidget(scroll, 1)

    def set_sessions(self, sessions: list[SessionData]) -> None:
        self._all_sessions = list(sessions)
        self._render_cards()

    def _render_cards(self) -> None:
        while self._cards_lay.count():
            item = self._cards_lay.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        query = self._txt_search.text().strip().casefold()
        status_filter = str(self._cmb_status.currentData() or "all")
        sort_by = str(self._cmb_sort.currentData() or "updated")

        filtered: list[SessionData] = []
        for s in self._all_sessions:
            if query:
                file_names = " ".join(Path(d.input_path).name for d in s.documents).casefold()
                if query not in s.name.casefold() and query not in file_names:
                    continue
            scanned = [d for d in s.documents if d.pages]
            is_approved = bool(scanned) and all(d.result.status in ("approved", "redacted") for d in scanned)
            if status_filter == "approved" and not is_approved:
                continue
            if status_filter == "in_review" and (is_approved or not scanned):
                continue
            if status_filter == "draft" and scanned:
                continue
            filtered.append(s)

        if sort_by == "name":
            filtered.sort(key=lambda s: s.name.casefold())
        elif sort_by == "files":
            filtered.sort(key=lambda s: len(s.documents), reverse=True)
        else:
            filtered.sort(key=lambda s: s.updated_at, reverse=True)

        if not filtered:
            empty = QLabel(tr("No sessions match your search."))
            empty.setObjectName("mutedLabel")
            empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
            empty.setContentsMargins(20, 40, 20, 40)
            self._cards_lay.addWidget(empty)
            self._cards_lay.addStretch(1)
            return

        for s in filtered:
            self._cards_lay.addWidget(self._build_session_card(s))
        self._cards_lay.addStretch(1)

    def _build_session_card(self, sess: SessionData) -> QFrame:
        card = QFrame()
        card.setObjectName("card")
        row = QHBoxLayout(card)
        row.setContentsMargins(16, 14, 16, 14)
        row.setSpacing(12)

        left = QVBoxLayout()
        left.setSpacing(4)

        top = QHBoxLayout()
        lbl_name = QLabel(sess.name)
        lbl_name.setObjectName("cardTitle")
        status_txt, status_obj = _session_status_info(sess)
        badge = QLabel(status_txt)
        badge.setObjectName(status_obj)
        top.addWidget(lbl_name)
        top.addWidget(badge)
        if sess.local_rules:
            r_pill = QLabel(tr("{n} local rule(s)", n=len(sess.local_rules)))
            r_pill.setObjectName("scopeBadgeLocal")
            top.addWidget(r_pill)
        top.addStretch(1)
        left.addLayout(top)

        meta = QLabel(
            tr(
                "{n} document(s)  •  Created {created}  •  Last updated {updated}",
                n=len(sess.documents),
                created=_format_short_date(sess.created_at),
                updated=_format_short_date(sess.updated_at),
            )
        )
        meta.setObjectName("mutedLabel")
        left.addWidget(meta)

        if sess.documents:
            names = [Path(d.input_path).name for d in sess.documents[:4]]
            preview = ", ".join(names)
            if len(sess.documents) > 4:
                preview += tr(" (+{n} more)", n=len(sess.documents) - 4)
            lbl_files = QLabel(tr("Files: {preview}", preview=preview))
            lbl_files.setObjectName("mutedLabel")
            lbl_files.setWordWrap(True)
            left.addWidget(lbl_files)

        row.addLayout(left, 1)

        btn_open = QPushButton(tr("Open"))
        btn_open.setObjectName("primaryBtn")
        btn_rename = QPushButton(tr("Rename"))
        btn_dup = QPushButton(tr("Duplicate"))
        btn_del = QPushButton(tr("Delete"))

        btn_open.clicked.connect(lambda _=False, sid=sess.id: self.open_session_requested.emit(sid))
        btn_rename.clicked.connect(lambda _=False, sid=sess.id: self.rename_session_requested.emit(sid))
        btn_dup.clicked.connect(lambda _=False, sid=sess.id: self.duplicate_session_requested.emit(sid))
        btn_del.clicked.connect(lambda _=False, sid=sess.id: self.delete_session_requested.emit(sid))

        row.addWidget(btn_open)
        row.addWidget(btn_rename)
        row.addWidget(btn_dup)
        row.addWidget(btn_del)
        return card
