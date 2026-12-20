"""Application entry point — enforces strict offline mode, crash logging, and Dark/Light theme."""

from __future__ import annotations

import ctypes
import faulthandler
import sys
import traceback

# Must run before any HuggingFace / FastEmbed / ONNX imports.
from app.core.i18n import load_language_preference
from app.core.paths import enforce_offline_env, get_assets_dir, get_user_data_dir

enforce_offline_env()

from PySide6.QtCore import Qt
from PySide6.QtGui import QIcon, QPixmap
from PySide6.QtWidgets import QApplication

from app.ui.main_window import MainWindow
from app.ui.theme import apply_app_theme


def _install_crash_logging() -> None:
    log_path = get_user_data_dir() / "crash.log"
    try:
        crash_fp = log_path.open("a", encoding="utf-8")
        faulthandler.enable(file=crash_fp)
    except OSError:
        crash_fp = None

    def _excepthook(exc_type, exc_val, exc_tb) -> None:
        text = "".join(traceback.format_exception(exc_type, exc_val, exc_tb))
        if sys.stderr is not None:
            try:
                sys.stderr.write(text)
                sys.stderr.flush()
            except OSError:
                pass
        if crash_fp is not None:
            try:
                crash_fp.write(text + "\n")
                crash_fp.flush()
            except OSError:
                pass

    sys.excepthook = _excepthook


def _set_windows_app_id() -> None:
    if sys.platform == "win32":
        try:
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("DocAnonymizer.Desktop.App")
        except Exception:
            pass


def _load_app_icon() -> QIcon:
    """Build a multi-resolution QIcon directly from app_icon.png (guarantees PNG decoding on Windows)."""
    assets = get_assets_dir()
    png_path = assets / "app_icon.png"
    if png_path.exists():
        base = QPixmap(str(png_path))
        if not base.isNull():
            icon = QIcon()
            for sz in (16, 24, 32, 48, 64, 128, 256):
                icon.addPixmap(
                    base.scaled(sz, sz, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
                )
            return icon
    ico_path = assets / "app_icon.ico"
    if ico_path.exists():
        return QIcon(str(ico_path))
    return QIcon()


def _apply_win32_taskbar_icon(window: MainWindow) -> None:
    """Force Windows 10/11 taskbar & titlebar icon via WM_SETICON (overrides python.exe default icon)."""
    if sys.platform != "win32":
        return
    ico_path = (get_assets_dir() / "app_icon.ico").resolve()
    if not ico_path.exists():
        return
    try:
        user32 = ctypes.windll.user32
        hwnd = int(window.winId())
        IMAGE_ICON = 1
        LR_LOADFROMFILE = 0x00000010
        WM_SETICON = 0x0080
        ICON_SMALL = 0
        ICON_BIG = 1

        user32.LoadImageW.argtypes = [
            ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_uint,
            ctypes.c_int, ctypes.c_int, ctypes.c_uint,
        ]
        user32.LoadImageW.restype = ctypes.c_void_p
        user32.SendMessageW.argtypes = [
            ctypes.c_void_p, ctypes.c_uint, ctypes.c_size_t, ctypes.c_void_p,
        ]
        user32.SendMessageW.restype = ctypes.c_ssize_t

        h_big = user32.LoadImageW(None, str(ico_path), IMAGE_ICON, 48, 48, LR_LOADFROMFILE)
        h_small = user32.LoadImageW(None, str(ico_path), IMAGE_ICON, 16, 16, LR_LOADFROMFILE)
        if h_big:
            user32.SendMessageW(hwnd, WM_SETICON, ICON_BIG, h_big)
        if h_small:
            user32.SendMessageW(hwnd, WM_SETICON, ICON_SMALL, h_small)
    except Exception:
        pass


def main() -> int:
    _install_crash_logging()
    _set_windows_app_id()
    load_language_preference()
    app = QApplication(sys.argv)
    app.setApplicationName("Doc Anonymizer")
    app.setStyle("Fusion")
    icon = _load_app_icon()
    if not icon.isNull():
        app.setWindowIcon(icon)
    apply_app_theme(app)

    window = MainWindow()
    if not icon.isNull():
        window.setWindowIcon(icon)
    window.show()
    _apply_win32_taskbar_icon(window)
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
