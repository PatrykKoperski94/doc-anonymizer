"""Hidden, privacy-safe crash reporter capturing Python, thread, Qt, and native C/C++ faults.

Writes structured crash logs silently under `<user_data_dir>/crashes/` (zero user popups,
zero raw PII or document text — only environment metadata, diagnostic breadcrumbs, and stack traces).
"""

from __future__ import annotations

import collections
import faulthandler
import os
import platform
import sys
import threading
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from app import __version__
from app.core.paths import get_user_data_dir

_MAX_BREADCRUMBS = 50
_MAX_CRASH_FILES = 25

_LOCK = threading.Lock()
_BREADCRUMBS: collections.deque[str] = collections.deque(maxlen=_MAX_BREADCRUMBS)
_NATIVE_FAULT_FP = None  # Kept at module scope so faulthandler's file descriptor stays open forever.
_INSTALLED = False
_GPU_INFLIGHT_COUNT = 0


def _gpu_sentinel_path() -> Path:
    return get_user_data_dir() / "gpu_ocr_inflight.sentinel"


def mark_gpu_ocr_enter() -> None:
    """Write a tiny sentinel file while native DirectML GPU code is executing (cleared on clean return)."""
    global _GPU_INFLIGHT_COUNT
    with _LOCK:
        _GPU_INFLIGHT_COUNT += 1
        if _GPU_INFLIGHT_COUNT == 1:
            try:
                _gpu_sentinel_path().write_text(
                    f"pid={os.getpid()} ts={datetime.now().isoformat(timespec='seconds')}\n",
                    encoding="utf-8",
                )
            except OSError:
                pass


def mark_gpu_ocr_exit() -> None:
    """Clear the DirectML in-flight sentinel after clean return from native GPU code."""
    global _GPU_INFLIGHT_COUNT
    with _LOCK:
        _GPU_INFLIGHT_COUNT = max(0, _GPU_INFLIGHT_COUNT - 1)
        if _GPU_INFLIGHT_COUNT == 0:
            try:
                p = _gpu_sentinel_path()
                if p.exists():
                    p.unlink()
            except OSError:
                pass


def consume_previous_gpu_crash_sentinel() -> bool:
    """Return True if a previous run died natively inside DirectML GPU OCR, and clear the sentinel."""
    try:
        p = _gpu_sentinel_path()
        if not p.exists():
            return False
        info = ""
        try:
            info = p.read_text(encoding="utf-8").strip()
        except OSError:
            pass
        try:
            p.unlink()
        except OSError:
            pass
        write_crash_report(
            source="gpu_crash_sentinel",
            extra_message=(
                f"Detected unclean native exit during DirectML GPU OCR ({info}). "
                "Automatically switched policy to rock-solid CPU mode to prevent repeat crashes."
            ),
        )
        return True
    except Exception:
        return False


def get_crashes_dir() -> Path:
    """Return the hidden local crash-reports directory (creating it if needed)."""
    d = get_user_data_dir() / "crashes"
    d.mkdir(parents=True, exist_ok=True)
    return d


def record_breadcrumb(event: str, **meta: Any) -> None:
    """Record a lightweight, privacy-safe operational breadcrumb (never pass document text or PII!)."""
    ts = datetime.now().strftime("%H:%M:%S.%f")[:-3]
    safe_meta = []
    for k, v in meta.items():
        val = str(v)
        if len(val) > 80:
            val = val[:77] + "..."
        safe_meta.append(f"{k}={val}")
    suffix = (" | " + ", ".join(safe_meta)) if safe_meta else ""
    line = f"[{ts}] {event}{suffix}"
    with _LOCK:
        _BREADCRUMBS.append(line)


def _collect_env_summary() -> str:
    lines = [
        f"App Version : Doc Anonymizer v{__version__}",
        f"Timestamp   : {datetime.now().isoformat(timespec='seconds')}",
        f"OS          : {platform.platform()}",
        f"Python      : {sys.version.splitlines()[0]}",
        f"CPU Count   : {os.cpu_count()}",
        f"PID         : {os.getpid()}",
    ]
    try:
        import onnxruntime as ort

        lines.append(f"ORT         : {ort.__version__} | providers={ort.get_available_providers()}")
    except Exception:
        pass
    try:
        import cv2

        ocl_ok = cv2.ocl.haveOpenCL()
        dev_name = cv2.ocl.Device.getDefault().name() if ocl_ok else "none"
        lines.append(f"OpenCV      : {cv2.__version__} | OpenCL={ocl_ok} ({dev_name})")
    except Exception:
        pass
    return "\n".join(lines)


def _collect_all_thread_stacks() -> str:
    chunks: list[str] = []
    try:
        frames = sys._current_frames()
        thread_names = {t.ident: t.name for t in threading.enumerate()}
        for tid, frame in frames.items():
            tname = thread_names.get(tid, f"Thread-{tid}")
            chunks.append(f"--- Thread {tname} (id={tid}) ---")
            chunks.append("".join(traceback.format_stack(frame)))
    except Exception:
        pass
    return "\n".join(chunks)


def _rotate_crash_logs(crashes_dir: Path) -> None:
    try:
        reports = sorted(crashes_dir.glob("crash_*.log"), key=lambda p: p.stat().st_mtime, reverse=True)
        for old in reports[_MAX_CRASH_FILES:]:
            try:
                old.unlink()
            except OSError:
                pass
    except Exception:
        pass


def write_crash_report(
    source: str,
    exc_type: Optional[type[BaseException]] = None,
    exc_val: Optional[BaseException] = None,
    exc_tb: Any = None,
    extra_message: str = "",
) -> Optional[Path]:
    """Write a standalone privacy-safe crash report silently to `<user_data_dir>/crashes/`."""
    try:
        crashes_dir = get_crashes_dir()
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_path = crashes_dir / f"crash_{stamp}_{os.getpid()}.log"

        with _LOCK:
            crumbs = list(_BREADCRUMBS)

        sections = [
            "================ DOC ANONYMIZER CRASH REPORT ================",
            f"Source      : {source}",
            _collect_env_summary(),
            "",
        ]
        if extra_message:
            sections.extend(["--- Message ---", extra_message, ""])
        if exc_type is not None and exc_val is not None:
            tb_text = "".join(traceback.format_exception(exc_type, exc_val, exc_tb))
            sections.extend(["--- Exception Traceback ---", tb_text])
        if crumbs:
            sections.extend(["--- Recent Activity Breadcrumbs (Zero PII) ---", *crumbs, ""])
        sections.extend(["--- Active Thread Stacks ---", _collect_all_thread_stacks()])

        payload = "\n".join(sections) + "\n"
        report_path.write_text(payload, encoding="utf-8")

        # Also append a compact marker to legacy crash.log for quick tailing
        try:
            legacy = get_user_data_dir() / "crash.log"
            with legacy.open("a", encoding="utf-8") as fp:
                fp.write(f"\n[{datetime.now().isoformat(timespec='seconds')}] ({source}) -> {report_path.name}\n")
                if exc_type is not None and exc_val is not None:
                    fp.write("".join(traceback.format_exception(exc_type, exc_val, exc_tb)))
                elif extra_message:
                    fp.write(extra_message + "\n")
                fp.flush()
        except OSError:
            pass

        _rotate_crash_logs(crashes_dir)
        return report_path
    except Exception:
        return None


def log_handled_exception(source: str, exc: BaseException) -> Optional[Path]:
    """Log an unexpected caught exception (e.g. inside a background worker) silently without crashing."""
    return write_crash_report(
        source=source,
        exc_type=type(exc),
        exc_val=exc,
        exc_tb=exc.__traceback__,
    )


def install_crash_logging() -> Path:
    """Install global Python, threading, Qt, and native faulthandler crash hooks (idempotent)."""
    global _NATIVE_FAULT_FP, _INSTALLED
    crashes_dir = get_crashes_dir()
    if _INSTALLED:
        return crashes_dir
    _INSTALLED = True

    # 1. Native C/C++/ONNX/DirectML/PyMuPDF segfault & access-violation handler (all threads!)
    native_log = crashes_dir / "native_fault.log"
    try:
        _NATIVE_FAULT_FP = native_log.open("a", encoding="utf-8")
        _NATIVE_FAULT_FP.write(
            f"\n=== Session started {datetime.now().isoformat(timespec='seconds')} "
            f"(v{__version__}, PID={os.getpid()}) ===\n"
        )
        _NATIVE_FAULT_FP.flush()
        faulthandler.enable(file=_NATIVE_FAULT_FP, all_threads=True)
    except OSError:
        _NATIVE_FAULT_FP = None

    # 2. Main-thread unhandled Python exceptions
    def _sys_excepthook(exc_type, exc_val, exc_tb) -> None:
        if issubclass(exc_type, KeyboardInterrupt):
            return
        write_crash_report("sys.excepthook", exc_type, exc_val, exc_tb)
        if sys.stderr is not None:
            try:
                sys.stderr.write("".join(traceback.format_exception(exc_type, exc_val, exc_tb)))
                sys.stderr.flush()
            except OSError:
                pass

    sys.excepthook = _sys_excepthook

    # 3. Background Python thread unhandled exceptions (ThreadPoolExecutor, threading.Thread)
    def _thread_excepthook(args: threading.ExceptHookArgs) -> None:
        if args.exc_type is not None and issubclass(args.exc_type, SystemExit):
            return
        tname = args.thread.name if args.thread is not None else "unknown"
        write_crash_report(f"threading.excepthook:{tname}", args.exc_type, args.exc_value, args.exc_traceback)

    threading.excepthook = _thread_excepthook

    # 4. Qt critical / fatal log messages
    try:
        from PySide6.QtCore import QtMsgType, qInstallMessageHandler

        def _qt_msg_handler(msg_type, context, message) -> None:
            if msg_type in (QtMsgType.QtCriticalMsg, QtMsgType.QtFatalMsg):
                loc = f"{getattr(context, 'file', '')}:{getattr(context, 'line', 0)}"
                write_crash_report(
                    source=f"Qt.{msg_type.name}",
                    extra_message=f"{message} (at {loc})",
                )

        qInstallMessageHandler(_qt_msg_handler)
    except Exception:
        pass

    record_breadcrumb("app_crash_logging_installed", version=__version__)
    return crashes_dir
