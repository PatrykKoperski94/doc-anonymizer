"""Runtime path resolution and strict offline environment guards."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def enforce_offline_env() -> None:
    """Disable any accidental outbound model downloads at runtime."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    os.environ["DO_NOT_TRACK"] = "1"
    os.environ["ANONYMIZED_TELEMETRY"] = "False"


def get_app_root() -> Path:
    """Return read-only application root (works in dev, portable runtime, and frozen builds)."""
    override = os.environ.get("AUTO_ANONYMIZER_APP_ROOT")
    if override:
        return Path(override).resolve()
    if getattr(sys, "frozen", False):
        # In PyInstaller --onedir, executable lives next to _internal / resources.
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            return Path(meipass)
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[2]


def get_models_dir() -> Path:
    """Return directory containing vendored offline OCR, spaCy, and embedding models."""
    override = os.environ.get("AUTO_ANONYMIZER_MODELS_DIR")
    if override:
        return Path(override)
    root = get_app_root()
    candidate = root / "models"
    if candidate.exists():
        return candidate
    # Fallback next to executable in case models are placed beside _internal.
    if getattr(sys, "frozen", False):
        sibling = Path(sys.executable).resolve().parent / "models"
        if sibling.exists():
            return sibling
    return candidate


def get_assets_dir() -> Path:
    """Return directory containing bundled default policies and assets."""
    return get_app_root() / "assets"


def get_user_data_dir() -> Path:
    """Return user-writable directory for saved policies, logs, and settings."""
    override = os.environ.get("AUTO_ANONYMIZER_DATA_DIR")
    if override:
        base = Path(override)
        base.mkdir(parents=True, exist_ok=True)
        return base

    local_app_data = os.environ.get("LOCALAPPDATA")
    candidates = [
        (Path(local_app_data) / "AutoOCRAnonymizer") if local_app_data else (Path.home() / ".auto_ocr_anonymizer"),
        get_app_root() / ".user_data",
    ]
    for base in candidates:
        try:
            base.mkdir(parents=True, exist_ok=True)
            return base
        except OSError:
            continue
    return candidates[-1]


def get_user_policy_path() -> Path:
    """Return path to the user's persisted policy.json file."""
    return get_user_data_dir() / "policy.json"


def get_feedback_store_path() -> Path:
    """Return path to the user's persisted local RL feedback store (learned_feedback.json)."""
    return get_user_data_dir() / "learned_feedback.json"


def get_sessions_dir() -> Path:
    """Return directory storing persistent OCR/anonymization sessions."""
    d = get_user_data_dir() / "sessions"
    d.mkdir(parents=True, exist_ok=True)
    return d


def get_ui_prefs_path() -> Path:
    """Return path to persisted UI preferences (theme mode, etc.)."""
    return get_user_data_dir() / "ui_prefs.json"
