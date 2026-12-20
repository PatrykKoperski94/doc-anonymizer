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
    """Load user policy if present, migrating legacy v1 policies once and falling back cleanly if corrupt."""
    target = path or get_user_policy_path()
    if target.exists():
        try:
            raw = json.loads(target.read_text(encoding="utf-8"))
            raw_ver = int(raw.get("policy_version", 1)) if isinstance(raw, dict) else 1
            policy = PolicyConfig.model_validate(raw)
            if raw_ver < 2:
                # v2 migration: keep dates visible by default and split out street addresses & UK postcodes
                ents = [e for e in policy.enabled_pii_entities if e != "DATE_TIME"]
                if "LOCATION" in ents:
                    if "STREET_ADDRESS" not in ents:
                        ents.append("STREET_ADDRESS")
                    if "UK_POSTCODE" not in ents:
                        ents.append("UK_POSTCODE")
                if "PL_NIP" in ents and "PL_KRS" not in ents:
                    ents.append("PL_KRS")
                policy.enabled_pii_entities = ents
                policy.policy_version = 2
                try:
                    save_policy(policy, target)
                except OSError:
                    pass
            return policy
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
