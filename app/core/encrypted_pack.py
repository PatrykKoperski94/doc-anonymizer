"""Password-protected encrypted rule & logo packs (.anonpack) using AES-256-GCM + Scrypt.

Allows distributing sensitive firm-specific anonymization rules, identifiers, and logo crops
inside a public installer or shared drive without exposing any firm names or logos in plaintext.
Users enter the passphrase once to unlock & merge the pack into their local profile.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
from pathlib import Path
from typing import Optional

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from app.core.models import LogoTemplate, PolicyConfig, SentenceRule
from app.core.paths import get_assets_dir, get_ui_prefs_path

PACK_FORMAT = "doc_anonymizer_pack"
PACK_VERSION = 1
_SCRYPT_N = 2**15
_SCRYPT_R = 8
_SCRYPT_P = 1
_KEY_LEN = 32


class PackFormatError(ValueError):
    """Raised when a file is not a valid .anonpack archive."""


class InvalidPackPasswordError(ValueError):
    """Raised when the supplied passphrase fails AES-256-GCM authentication."""


def _derive_key(password: str, salt: bytes, n: int = _SCRYPT_N, r: int = _SCRYPT_R, p: int = _SCRYPT_P) -> bytes:
    if not password:
        raise InvalidPackPasswordError("Password cannot be empty.")
    return hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=n,
        r=r,
        p=p,
        maxmem=64 * 1024 * 1024,
        dklen=_KEY_LEN,
    )


def build_pack_payload(
    sentence_rules: list[SentenceRule],
    logo_templates: list[LogoTemplate],
    allowlist: Optional[list[str]] = None,
    enable_auto_letterheads: bool = False,
) -> dict:
    """Serialize rules, logo templates, and allowlist into a clean JSON-ready pack payload."""
    return {
        "sentence_rules": [r.model_dump(mode="json") for r in sentence_rules],
        "logo_templates": [t.model_dump(mode="json") for t in logo_templates],
        "allowlist": list(allowlist or []),
        "enable_auto_letterheads": bool(enable_auto_letterheads),
    }


def encrypt_pack(
    payload: dict,
    password: str,
    pack_name: str = "Protected Rule Pack",
) -> bytes:
    """Encrypt a pack payload with Scrypt + AES-256-GCM into UTF-8 JSON `.anonpack` bytes."""
    salt = os.urandom(16)
    nonce = os.urandom(12)
    key = _derive_key(password, salt)
    aad = f"{PACK_FORMAT}:v{PACK_VERSION}".encode("utf-8")
    plaintext = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ciphertext = AESGCM(key).encrypt(nonce, plaintext, aad)

    envelope = {
        "format": PACK_FORMAT,
        "version": PACK_VERSION,
        "kdf": "scrypt",
        "scrypt_n": _SCRYPT_N,
        "scrypt_r": _SCRYPT_R,
        "scrypt_p": _SCRYPT_P,
        "pack_name": (pack_name or "Protected Rule Pack").strip(),
        "salt_b64": base64.b64encode(salt).decode("ascii"),
        "nonce_b64": base64.b64encode(nonce).decode("ascii"),
        "ciphertext_b64": base64.b64encode(ciphertext).decode("ascii"),
    }
    return json.dumps(envelope, indent=2, ensure_ascii=False).encode("utf-8")


def inspect_pack_header(raw_bytes: bytes) -> dict:
    """Read only the unencrypted envelope metadata (never decrypts payload)."""
    try:
        env = json.loads(raw_bytes.decode("utf-8"))
    except Exception as exc:
        raise PackFormatError("Invalid .anonpack file (not valid JSON).") from exc
    if not isinstance(env, dict) or env.get("format") != PACK_FORMAT:
        raise PackFormatError("File is not a Doc Anonymizer encrypted pack (.anonpack).")
    return env


def is_encrypted_pack_file(path: Path) -> bool:
    """Return True if `path` looks like an encrypted `.anonpack` envelope."""
    if not path.exists() or not path.is_file():
        return False
    if path.suffix.lower() == ".anonpack":
        return True
    try:
        head = path.read_bytes()[:256].decode("utf-8", errors="ignore")
        return PACK_FORMAT in head
    except Exception:
        return False


def decrypt_pack(raw_bytes: bytes, password: str) -> dict:
    """Authenticate and decrypt `.anonpack` bytes using the provided password."""
    env = inspect_pack_header(raw_bytes)
    version = int(env.get("version", 1))
    if version != PACK_VERSION:
        raise PackFormatError(f"Unsupported pack version: {version}")

    try:
        salt = base64.b64decode(env["salt_b64"])
        nonce = base64.b64decode(env["nonce_b64"])
        ciphertext = base64.b64decode(env["ciphertext_b64"])
        scrypt_n = int(env.get("scrypt_n", _SCRYPT_N))
        scrypt_r = int(env.get("scrypt_r", _SCRYPT_R))
        scrypt_p = int(env.get("scrypt_p", _SCRYPT_P))
    except Exception as exc:
        raise PackFormatError("Corrupted encrypted pack fields.") from exc

    key = _derive_key(password, salt, n=scrypt_n, r=scrypt_r, p=scrypt_p)
    aad = f"{PACK_FORMAT}:v{version}".encode("utf-8")
    try:
        plaintext = AESGCM(key).decrypt(nonce, ciphertext, aad)
    except InvalidTag as exc:
        raise InvalidPackPasswordError("Incorrect password or modified pack file.") from exc

    try:
        payload = json.loads(plaintext.decode("utf-8"))
    except Exception as exc:
        raise PackFormatError("Decrypted payload is not valid JSON.") from exc
    if not isinstance(payload, dict):
        raise PackFormatError("Decrypted pack payload must be a JSON object.")
    return payload


def merge_pack_into_policy(policy: PolicyConfig, payload: dict) -> tuple[int, int]:
    """Merge decrypted rules, logos, and allowlist into `policy` cleanly (deduplicated by ID).

    Returns `(added_or_updated_rules, added_or_updated_logos)`.
    """
    added_rules = 0
    added_logos = 0

    existing_rules_by_id = {r.id: idx for idx, r in enumerate(policy.sentence_rules)}
    for raw_r in payload.get("sentence_rules", []) or []:
        rule = SentenceRule.model_validate(raw_r)
        if rule.id in existing_rules_by_id:
            policy.sentence_rules[existing_rules_by_id[rule.id]] = rule
        else:
            existing_rules_by_id[rule.id] = len(policy.sentence_rules)
            policy.sentence_rules.append(rule)
        added_rules += 1

    existing_logos_by_id = {t.id: idx for idx, t in enumerate(policy.logo_templates)}
    for raw_t in payload.get("logo_templates", []) or []:
        tmpl = LogoTemplate.model_validate(raw_t)
        if tmpl.id in existing_logos_by_id:
            policy.logo_templates[existing_logos_by_id[tmpl.id]] = tmpl
        else:
            existing_logos_by_id[tmpl.id] = len(policy.logo_templates)
            policy.logo_templates.append(tmpl)
        added_logos += 1

    existing_allow_low = {t.strip().lower() for t in policy.allowlist if t.strip()}
    for term in payload.get("allowlist", []) or []:
        cleaned = str(term).strip()
        if cleaned and cleaned.lower() not in existing_allow_low:
            policy.allowlist.append(cleaned)
            existing_allow_low.add(cleaned.lower())

    if payload.get("enable_auto_letterheads"):
        policy.auto_detect_repeating_letterheads = True

    return added_rules, added_logos


def get_bundled_pack_path() -> Optional[Path]:
    """Return path to the bundled encrypted firm pack if present in assets/packs/."""
    pack_path = get_assets_dir() / "packs" / "firm_rules.anonpack"
    if pack_path.exists() and pack_path.is_file():
        return pack_path
    return None


def compute_pack_fingerprint(pack_path: Path) -> str:
    return hashlib.sha256(pack_path.read_bytes()).hexdigest()


def _read_ui_prefs() -> dict:
    p = get_ui_prefs_path()
    if p.exists():
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except Exception:
            pass
    return {}


def _write_ui_prefs(data: dict) -> None:
    p = get_ui_prefs_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, p)


def is_pack_already_unlocked(pack_path: Path) -> bool:
    """True when this exact bundled pack fingerprint was already unlocked into the user's profile."""
    if not pack_path.exists():
        return True
    fp = compute_pack_fingerprint(pack_path)
    unlocked = _read_ui_prefs().get("unlocked_packs", [])
    return isinstance(unlocked, list) and fp in unlocked


def mark_pack_unlocked(pack_path: Path) -> None:
    """Record that the user unlocked this bundled pack once so the prompt never reappears."""
    if not pack_path.exists():
        return
    fp = compute_pack_fingerprint(pack_path)
    data = _read_ui_prefs()
    unlocked = data.get("unlocked_packs", [])
    if not isinstance(unlocked, list):
        unlocked = []
    if fp not in unlocked:
        unlocked.append(fp)
    data["unlocked_packs"] = unlocked
    _write_ui_prefs(data)


def has_pending_bundled_pack() -> bool:
    """True when a bundled encrypted pack exists and hasn't been unlocked yet by this user."""
    pack = get_bundled_pack_path()
    if pack is None:
        return False
    return not is_pack_already_unlocked(pack)
