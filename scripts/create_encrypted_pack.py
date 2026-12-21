"""CLI utility to create or re-encrypt a password-protected .anonpack rule & logo archive.

Usage:
    python scripts/create_encrypted_pack.py --input policy_or_rules.json --output assets/packs/firm_rules.anonpack --password "<passphrase>"
"""

from __future__ import annotations

import argparse
import getpass
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.encrypted_pack import build_pack_payload, encrypt_pack
from app.core.models import LogoTemplate, PolicyConfig, SentenceRule


def main() -> None:
    parser = argparse.ArgumentParser(description="Encrypt Doc Anonymizer rules & logos into a .anonpack archive.")
    parser.add_argument("--input", required=True, help="Path to source policy.json or pack payload JSON")
    parser.add_argument("--output", required=True, help="Destination .anonpack file path")
    parser.add_argument("--password", default="", help="Passphrase (omit to enter interactively)")
    parser.add_argument("--name", default="Protected Rule Pack", help="Generic display label in pack header")
    args = parser.parse_args()

    src = Path(args.input)
    raw = json.loads(src.read_text(encoding="utf-8"))
    if "policy_version" in raw or "enabled_pii_entities" in raw:
        pol = PolicyConfig.model_validate(raw)
        payload = build_pack_payload(
            sentence_rules=pol.sentence_rules,
            logo_templates=pol.logo_templates,
            allowlist=pol.allowlist,
            enable_auto_letterheads=pol.auto_detect_repeating_letterheads,
        )
    else:
        rules = [SentenceRule.model_validate(r) for r in raw.get("sentence_rules", [])]
        logos = [LogoTemplate.model_validate(t) for t in raw.get("logo_templates", [])]
        payload = build_pack_payload(
            sentence_rules=rules,
            logo_templates=logos,
            allowlist=raw.get("allowlist", []),
            enable_auto_letterheads=bool(raw.get("enable_auto_letterheads", False)),
        )

    pwd = args.password or getpass.getpass("Passphrase for .anonpack: ")
    if len(pwd) < 6:
        raise SystemExit("Passphrase must be at least 6 characters.")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    enc = encrypt_pack(payload, password=pwd, pack_name=args.name)
    out.write_bytes(enc)
    print(f"Encrypted pack written to {out} ({len(enc)} bytes).")


if __name__ == "__main__":
    main()
