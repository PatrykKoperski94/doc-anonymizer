"""Discord-style integrated dark titlebar with native Windows 11 Aero Snap, edge-resize, and rounded corners."""

from __future__ import annotations

import ctypes
import sys
from typing import Optional

from PySide6.QtCore import QEvent, QPoint, QSize, Qt
from PySide6.QtGui import QFontMetrics, QIcon, QMouseEvent, QPixmap
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QWidget,
)

from app.core.i18n import tr
from app.core.paths import get_assets_dir


def apply_win11_frameless_polish(window: QWidget) -> None:
    """Enable native Windows 11 rounded corners + shadow and taskbar minimize toggle on a frameless window."""
    if sys.platform != "win32":
        return
    try:
        hwnd = int(window.winId())
        # Native Windows 11 rounded corners & subtle drop shadow
        DWMWA_WINDOW_CORNER_PREFERENCE = 33
        DWMWCP_ROUND = ctypes.c_int(2)
        ctypes.windll.dwmapi.DwmSetWindowAttribute(
            ctypes.c_void_p(hwnd),
            ctypes.c_uint(DWMWA_WINDOW_CORNER_PREFERENCE),
            ctypes.byref(DWMWCP_ROUND),
            ctypes.sizeof(DWMWCP_ROUND),
        )
    except Exception:
        pass


class CustomTitleBar(QFrame):
    """Slim 36px Discord-style header with single app icon, centered context title, and native window controls."""

    def __init__(
        self,
        parent_window: QWidget,
        brand_text: str = "Doc Anonymizer",
        center_title: str = "",
        show_minimize: bool = True,
        show_maximize: bool = True,
    ) -> None:
        super().__init__(parent_window)
        self._win = parent_window
        self.setObjectName("appTitleBar")
        self.setFixedHeight(36)

        lay = QHBoxLayout(self)
        lay.setContentsMargins(12, 0, 0, 0)
        lay.setSpacing(8)

        # Left: single crisp app icon + brand label
        icon_path = get_assets_dir() / "app_icon.png"
        if icon_path.exists():
            lbl_ico = QLabel()
            lbl_ico.setPixmap(
                QPixmap(str(icon_path)).scaled(
                    18, 18, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
                )
            )
            lbl_ico.setFixedSize(18, 18)
            lbl_ico.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
            lay.addWidget(lbl_ico)

        self._lbl_brand = QLabel(brand_text)
        self._lbl_brand.setStyleSheet("color: #cbd5e1; font-size: 12px; font-weight: 700;")
        self._lbl_brand.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        lay.addWidget(self._lbl_brand)

        # Center: subtle current context (active session or dialog title — elided so long names never stretch window!)
        self._full_center_title = center_title
        self._lbl_center = QLabel(center_title)
        self._lbl_center.setStyleSheet("color: #e2e8f0; font-size: 12px; font-weight: 600;")
        self._lbl_center.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._lbl_center.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._lbl_center.setMinimumWidth(0)
        self._lbl_center.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        lay.addWidget(self._lbl_center, 1)

        # Right: sleek flat uniform 46x36 window control buttons with crisp pixel-matched icons
        ctrl_lay = QHBoxLayout()
        ctrl_lay.setContentsMargins(0, 0, 0, 0)
        ctrl_lay.setSpacing(0)

        assets = get_assets_dir()
        self._ico_min = QIcon(str(assets / "win_min.png"))
        self._ico_max = QIcon(str(assets / "win_max.png"))
        self._ico_restore = QIcon(str(assets / "win_restore.png"))
        self._ico_close = QIcon(str(assets / "win_close.png"))
        ico_sz = QSize(12, 12)

        if show_minimize:
            self._btn_min = QPushButton("")
            self._btn_min.setObjectName("winCtrlBtn")
            self._btn_min.setIcon(self._ico_min)
            self._btn_min.setIconSize(ico_sz)
            self._btn_min.setFixedSize(46, 36)
            self._btn_min.setToolTip(tr("Minimize"))
            self._btn_min.clicked.connect(self._win.showMinimized)
            ctrl_lay.addWidget(self._btn_min)

        self._btn_max: Optional[QPushButton] = None
        if show_maximize:
            self._btn_max = QPushButton("")
            self._btn_max.setObjectName("winCtrlBtn")
            self._btn_max.setIcon(self._ico_max)
            self._btn_max.setIconSize(ico_sz)
            self._btn_max.setFixedSize(46, 36)
            self._btn_max.setToolTip(tr("Maximize"))
            self._btn_max.clicked.connect(self._toggle_maximize)
            ctrl_lay.addWidget(self._btn_max)

        self._btn_close = QPushButton("")
        self._btn_close.setObjectName("winCloseBtn")
        self._btn_close.setIcon(self._ico_close)
        self._btn_close.setIconSize(ico_sz)
        self._btn_close.setFixedSize(46, 36)
        self._btn_close.setToolTip(tr("Close"))
        self._btn_close.clicked.connect(self._win.close)
        ctrl_lay.addWidget(self._btn_close)

        lay.addLayout(ctrl_lay)

        self._drag_offset: Optional[QPoint] = None
        self._win.installEventFilter(self)

    def set_center_title(self, text: str) -> None:
        self._full_center_title = text
        self._update_elided_center_title()

    def _update_elided_center_title(self) -> None:
        avail = max(120, self._lbl_center.width() - 8)
        fm = QFontMetrics(self._lbl_center.font())
        elided = fm.elidedText(self._full_center_title, Qt.TextElideMode.ElideMiddle, avail)
        self._lbl_center.setText(elided)

    def resizeEvent(self, event) -> None:  # type: ignore[override]
        super().resizeEvent(event)
        self._update_elided_center_title()

    def _toggle_maximize(self) -> None:
        if self._win.isMaximized():
            self._win.showNormal()
        else:
            self._win.showMaximized()
        self._sync_max_glyph()

    def _sync_max_glyph(self) -> None:
        if self._btn_max is None:
            return
        if self._win.isMaximized():
            self._btn_max.setIcon(self._ico_restore)
            self._btn_max.setToolTip(tr("Restore"))
        else:
            self._btn_max.setIcon(self._ico_max)
            self._btn_max.setToolTip(tr("Maximize"))

    def eventFilter(self, obj, event) -> bool:  # type: ignore[override]
        win = getattr(self, "_win", None)
        if win is not None and obj is win and event.type() == QEvent.Type.WindowStateChange:
            self._sync_max_glyph()
        return super().eventFilter(obj, event)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:  # type: ignore[override]
        if event.button() == Qt.MouseButton.LeftButton and self._btn_max is not None:
            self._toggle_maximize()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:  # type: ignore[override]
        if event.button() == Qt.MouseButton.LeftButton:
            handle = self._win.windowHandle()
            if handle is not None and handle.startSystemMove():
                event.accept()
                return
            self._drag_offset = event.globalPosition().toPoint() - self._win.frameGeometry().topLeft()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # type: ignore[override]
        if self._drag_offset is not None and (event.buttons() & Qt.MouseButton.LeftButton):
            self._win.move(event.globalPosition().toPoint() - self._drag_offset)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # type: ignore[override]
        self._drag_offset = None
        super().mouseReleaseEvent(event)


class FramelessEdgeResizer(QWidget):
    """Event filter enabling native OS edge & corner resizing on any frameless window."""

    _MARGIN = 6

    def __init__(self, window: QWidget) -> None:
        super().__init__(window)
        self._win = window
        self.hide()
        window.setMouseTracking(True)
        window.setAttribute(Qt.WidgetAttribute.WA_Hover, True)
        window.installEventFilter(self)

    def _edges_at(self, pos: QPoint) -> Qt.Edge:
        if self._win.isMaximized():
            return Qt.Edge(0)
        m = self._MARGIN
        w = self._win.width()
        h = self._win.height()
        edges = Qt.Edge(0)
        if pos.x() <= m:
            edges |= Qt.Edge.LeftEdge
        elif pos.x() >= w - m:
            edges |= Qt.Edge.RightEdge
        if pos.y() <= m:
            edges |= Qt.Edge.TopEdge
        elif pos.y() >= h - m:
            edges |= Qt.Edge.BottomEdge
        return edges

    def _update_cursor_for_edges(self, edges: Qt.Edge) -> None:
        if edges in (Qt.Edge.LeftEdge | Qt.Edge.TopEdge, Qt.Edge.RightEdge | Qt.Edge.BottomEdge):
            self._win.setCursor(Qt.CursorShape.SizeFDiagCursor)
        elif edges in (Qt.Edge.RightEdge | Qt.Edge.TopEdge, Qt.Edge.LeftEdge | Qt.Edge.BottomEdge):
            self._win.setCursor(Qt.CursorShape.SizeBDiagCursor)
        elif edges in (Qt.Edge.LeftEdge, Qt.Edge.RightEdge):
            self._win.setCursor(Qt.CursorShape.SizeHorCursor)
        elif edges in (Qt.Edge.TopEdge, Qt.Edge.BottomEdge):
            self._win.setCursor(Qt.CursorShape.SizeVerCursor)
        else:
            self._win.unsetCursor()

    def eventFilter(self, obj, event) -> bool:  # type: ignore[override]
        win = getattr(self, "_win", None)
        if win is None or obj is not win:
            return False
        et = event.type()
        if et == QEvent.Type.HoverMove:
            self._update_cursor_for_edges(self._edges_at(event.position().toPoint()))
        elif et == QEvent.Type.MouseMove and not event.buttons():
            self._update_cursor_for_edges(self._edges_at(event.position().toPoint()))
        elif et in (
            QEvent.Type.HoverLeave,
            QEvent.Type.Leave,
            QEvent.Type.Resize,
            QEvent.Type.MouseButtonRelease,
            QEvent.Type.WindowStateChange,
        ):
            win.unsetCursor()
        elif et == QEvent.Type.MouseButtonPress and event.button() == Qt.MouseButton.LeftButton:
            edges = self._edges_at(event.position().toPoint())
            if edges != Qt.Edge(0):
                handle = win.windowHandle()
                if handle is not None and handle.startSystemResize(edges):
                    win.unsetCursor()
                    return True
        return False


def make_frameless_window(window: QWidget) -> FramelessEdgeResizer:
    """Configure a QMainWindow or QDialog as a frameless native-feel window."""
    window.setWindowFlags(
        window.windowFlags()
        | Qt.WindowType.FramelessWindowHint
        | Qt.WindowType.WindowMinimizeButtonHint
        | Qt.WindowType.WindowMaximizeButtonHint
        | Qt.WindowType.WindowSystemMenuHint
    )
    return FramelessEdgeResizer(window)
