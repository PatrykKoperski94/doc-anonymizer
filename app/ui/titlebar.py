"""Discord-style integrated dark titlebar with native Windows 11 Aero Snap, edge-resize, and rounded corners."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import os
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


class _MARGINS(ctypes.Structure):
    _fields_ = [
        ("cxLeftWidth", ctypes.c_int),
        ("cxRightWidth", ctypes.c_int),
        ("cyTopHeight", ctypes.c_int),
        ("cyBottomHeight", ctypes.c_int),
    ]


class _NCCALCSIZE_PARAMS(ctypes.Structure):
    _fields_ = [
        ("rgrc", wintypes.RECT * 3),
        ("lppos", ctypes.c_void_p),
    ]


_WM_NCCALCSIZE = 0x0083
_WM_NCHITTEST = 0x0084

_HTCAPTION = 2
_HTLEFT = 10
_HTRIGHT = 11
_HTTOP = 12
_HTTOPLEFT = 13
_HTTOPRIGHT = 14
_HTBOTTOM = 15
_HTBOTTOMLEFT = 16
_HTBOTTOMRIGHT = 17

_GWL_STYLE = -16
_WS_CAPTION = 0x00C00000
_WS_THICKFRAME = 0x00040000
_WS_MINIMIZEBOX = 0x00020000
_WS_MAXIMIZEBOX = 0x00010000
_WS_SYSMENU = 0x00080000
_SWP_NOMOVE = 0x0002
_SWP_NOSIZE = 0x0001
_SWP_NOZORDER = 0x0004
_SWP_FRAMECHANGED = 0x0020
_SM_CXSIZEFRAME = 32
_SM_CYSIZEFRAME = 33
_SM_CXPADDEDBORDER = 92


def apply_win11_frameless_polish(window: QWidget) -> None:
    """Enable native Windows 10/11 Aero Snap, rounded corners, shadow, and taskbar minimize on a frameless window."""
    if sys.platform != "win32" or os.environ.get("QT_QPA_PLATFORM") == "offscreen":
        return
    try:
        hwnd = int(window.winId())
        user32 = ctypes.windll.user32

        # Restore native Win32 Aero Snap styles stripped by Qt's FramelessWindowHint so
        # drag-to-edge Snap, Win+Left/Right/Up, and Windows 11 Snap Layouts all work natively.
        if ctypes.sizeof(ctypes.c_void_p) == 8:
            get_style = user32.GetWindowLongPtrW
            set_style = user32.SetWindowLongPtrW
            get_style.argtypes = [wintypes.HWND, ctypes.c_int]
            get_style.restype = ctypes.c_longlong
            set_style.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_longlong]
            set_style.restype = ctypes.c_longlong
        else:
            get_style = user32.GetWindowLongW
            set_style = user32.SetWindowLongW
            get_style.argtypes = [wintypes.HWND, ctypes.c_int]
            get_style.restype = ctypes.c_long
            set_style.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_long]
            set_style.restype = ctypes.c_long

        cur_style = get_style(hwnd, _GWL_STYLE)
        new_style = (
            cur_style
            | _WS_THICKFRAME
            | _WS_CAPTION
            | _WS_MINIMIZEBOX
            | _WS_MAXIMIZEBOX
            | _WS_SYSMENU
        )
        if new_style != cur_style:
            set_style(hwnd, _GWL_STYLE, new_style)
            user32.SetWindowPos(
                wintypes.HWND(hwnd),
                None,
                0,
                0,
                0,
                0,
                _SWP_NOMOVE | _SWP_NOSIZE | _SWP_NOZORDER | _SWP_FRAMECHANGED,
            )

        # Extend DWM frame by 1px to keep native window drop shadow & smooth animations
        margins = _MARGINS(0, 0, 0, 1)
        ctypes.windll.dwmapi.DwmExtendFrameIntoClientArea(
            ctypes.c_void_p(hwnd),
            ctypes.byref(margins),
        )

        # Native Windows 11 rounded corners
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


def handle_win32_frameless_native_event(
    window: QWidget,
    titlebar: Optional["CustomTitleBar"],
    event_type,
    message,
) -> Optional[tuple[bool, int]]:
    """Handle Windows WM_NCCALCSIZE & WM_NCHITTEST so frameless windows support full native Aero Snap."""
    if sys.platform != "win32" or os.environ.get("QT_QPA_PLATFORM") == "offscreen":
        return None
    if event_type not in (b"windows_generic_MSG", "windows_generic_MSG"):
        return None
    try:
        msg = wintypes.MSG.from_address(int(message))
    except Exception:
        return None

    u_msg = int(msg.message)
    hwnd = msg.hWnd

    if u_msg == _WM_NCCALCSIZE:
        if msg.wParam:
            try:
                user32 = ctypes.windll.user32
                if user32.IsZoomed(hwnd):
                    # When maximized, inset client rect by the invisible Win32 resize border so
                    # window contents never clip 8px outside the monitor work area.
                    params = _NCCALCSIZE_PARAMS.from_address(int(msg.lParam))
                    pad = int(user32.GetSystemMetrics(_SM_CXPADDEDBORDER))
                    fx = int(user32.GetSystemMetrics(_SM_CXSIZEFRAME)) + pad
                    fy = int(user32.GetSystemMetrics(_SM_CYSIZEFRAME)) + pad
                    params.rgrc[0].left += fx
                    params.rgrc[0].top += fy
                    params.rgrc[0].right -= fx
                    params.rgrc[0].bottom -= fy
            except Exception:
                pass
            return True, 0
        return None

    if u_msg == _WM_NCHITTEST:
        try:
            user32 = ctypes.windll.user32
            rect = wintypes.RECT()
            if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
                return None

            x = ctypes.c_short(int(msg.lParam) & 0xFFFF).value
            y = ctypes.c_short((int(msg.lParam) >> 16) & 0xFFFF).value
            dpr = max(1.0, float(window.devicePixelRatioF()))
            border = int(round(6 * dpr))

            # 1. Native OS edge & corner resizing (skipped when maximized)
            if not user32.IsZoomed(hwnd):
                on_left = x < rect.left + border
                on_right = x >= rect.right - border
                on_top = y < rect.top + border
                on_bottom = y >= rect.bottom - border
                if on_top and on_left:
                    return True, _HTTOPLEFT
                if on_top and on_right:
                    return True, _HTTOPRIGHT
                if on_bottom and on_left:
                    return True, _HTBOTTOMLEFT
                if on_bottom and on_right:
                    return True, _HTBOTTOMRIGHT
                if on_left:
                    return True, _HTLEFT
                if on_right:
                    return True, _HTRIGHT
                if on_top:
                    return True, _HTTOP
                if on_bottom:
                    return True, _HTBOTTOM

            # 2. Native HTCAPTION over our CustomTitleBar (excluding Min/Max/Close buttons)
            #    enables full Windows Aero Snap (drag to edges, Win+Arrows, double-click maximize).
            if titlebar is not None and titlebar.isVisible():
                lx = int((x - rect.left) / dpr)
                ly = int((y - rect.top) / dpr)
                tb_origin = titlebar.mapTo(window, QPoint(0, 0))
                local_x = lx - tb_origin.x()
                local_y = ly - tb_origin.y()
                if 0 <= local_x < titlebar.width() and 0 <= local_y < titlebar.height():
                    child = titlebar.childAt(QPoint(local_x, local_y))
                    if isinstance(child, QPushButton):
                        return None
                    return True, _HTCAPTION
        except Exception:
            return None

    return None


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
