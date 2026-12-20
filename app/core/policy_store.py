"""Persistence helpers for loading, saving, and resetting PolicyConfig."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional

from app.core.models import PolicyConfig
from app.core.paths import get_assets_dir, get_user_policy_path


def load_default_policy() -> PolicyConfig:
    """Load the bundled default EN/PL policy from assets/default_policy.json."""
    default_path = get_assets_dir() / "default_policy.json"
    if default_path.exists():
        data = json.loads(default_path.read_text(encoding="utf-8"))
        return PolicyConfig.model_validate(data)
    return PolicyConfig()


def load_policy(path: Optional[Path] = None) -> PolicyConfig:
    """Load user policy if present, falling back cleanly to defaults if corrupt."""
    target = path or get_user_policy_path()
    if target.exists():
        try:
            data = json.loads(target.read_text(encoding="utf-8"))
            return PolicyConfig.model_validate(data)
        except Exception:
            return load_default_policy()
    return load_default_policy()


def save_policy(policy: PolicyConfig, path: Optional[Path] = None) -> Path:
    """Save PolicyConfig atomically to JSON (defaults to user data dir)."""
    target = path or get_user_policy_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(
        policy.model_dump_json(indent=2),
        encoding="utf-8",
    )
    os.replace(tmp, target)
    return target
