"""Dev-only precision/recall evaluation against a public HuggingFace AI4Privacy PII-Masking slice.

Not used at app runtime (app remains 100% offline). Run on a dev machine with internet access:
    .venv\\Scripts\\python.exe scripts\\eval_ai4privacy.py --samples 150
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.pii_detector import PiiDetector
from app.core.policy_store import load_default_policy

_HF_ROWS_URL = (
    "https://datasets-server.huggingface.co/rows"
    "?dataset=ai4privacy%2Fpii-masking-300k&config=default&split=validation&offset={offset}&length={length}"
)

_TARGET_LABELS = {
    "FIRSTNAME", "LASTNAME", "MIDDLENAME", "FULLNAME", "EMAIL", "PHONENUMBER",
    "STREET", "BUILDINGNUMBER", "SECONDARYADDRESS", "CITY", "ZIPCODE", "POSTCODE",
    "COMPANYNAME", "IBAN", "CREDITCARDNUMBER", "SSN", "IP", "IPV4", "IPV6",
}


def fetch_rows(limit: int) -> list[dict]:
    rows: list[dict] = []
    offset = 0
    while len(rows) < limit:
        batch = min(100, limit - len(rows))
        url = _HF_ROWS_URL.format(offset=offset, length=batch)
        with urllib.request.urlopen(url, timeout=20) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        chunk = [r["row"] for r in data.get("rows", [])]
        if not chunk:
            break
        rows.extend(chunk)
        offset += len(chunk)
    return rows[:limit]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=100)
    args = parser.parse_args()

    rows = fetch_rows(args.samples)
    policy = load_default_policy()
    detector = PiiDetector()

    tp = fp = fn = 0
    sample_fps: list[tuple[str, str]] = []

    for row in rows:
        text = str(row.get("source_text") or "")
        if not text.strip():
            continue
        gold = [
            (int(m["start"]), int(m["end"]), str(m["label"]).upper())
            for m in (row.get("privacy_mask") or [])
            if str(m.get("label", "")).upper() in _TARGET_LABELS
        ]
        preds = detector.analyze_text(text, policy=policy, page_index=0)

        matched_gold = set()
        for p in preds:
            hit_i = None
            for gi, (gs, ge, _gl) in enumerate(gold):
                if min(p.end_char, ge) > max(p.start_char, gs):
                    hit_i = gi
                    break
            if hit_i is not None:
                matched_gold.add(hit_i)
                tp += 1
            else:
                fp += 1
                if len(sample_fps) < 25:
                    sample_fps.append((p.entity_type, text[p.start_char : p.end_char]))
        fn += max(0, len(gold) - len(matched_gold))

    prec = tp / max(1, tp + fp) * 100.0
    rec = tp / max(1, tp + fn) * 100.0
    print(f"AI4Privacy ({len(rows)} samples): TP={tp} FP={fp} FN={fn} | Precision={prec:.1f}% Recall={rec:.1f}%")
    if sample_fps:
        print("Sample unmatched detections (inspect for noise vs. unlabeled PII):")
        for et, sn in sample_fps:
            print(f"  - {et}: {sn!r}")


if __name__ == "__main__":
    main()
