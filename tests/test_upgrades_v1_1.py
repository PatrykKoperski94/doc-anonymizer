"""Automated tests for PL_CASE_NUMBER, scan-resilient zone logo matcher, and encrypted .anonpack."""

from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
import pymupdf as fitz
from PIL import Image, ImageDraw, ImageOps

from app.core.encrypted_pack import (
    InvalidPackPasswordError,
    build_pack_payload,
    decrypt_pack,
    encrypt_pack,
    get_bundled_pack_path,
    is_pack_already_unlocked,
    mark_pack_unlocked,
    merge_pack_into_policy,
)
from app.core.logo_matcher import LogoMatcher, pil_image_to_b64_png, pil_image_to_logo_template
from app.core.models import ActionType, PageContent, PolicyConfig, RuleMatchMode, SentenceRule
from app.core.pii_detector import PiiDetector
from app.core.policy_store import load_default_policy


def test_polish_case_number_recognizer_precision_and_recall() -> None:
    """PL_CASE_NUMBER catches court, SN/NSA/WSA, bailiff, prosecutor & OCR-garbled sygnatura without flagging fractions."""
    policy = load_default_policy()
    assert "PL_CASE_NUMBER" in policy.enabled_pii_entities
    detector = PiiDetector()

    text = (
        "Sygn. akt: I C 1234/24 oraz III 2 GC 45/25 i I Ns-Rej. KRS 128/24.\n"
        "Wyrok SN: I KZP 17/22, II CSKP 410/22. WSA: II SA/Wa 1842/24, NSA: I FSK 20/04.\n"
        "Prokuratura: 4102-1. Ds. 55.2021 oraz PR 1 Ds. 123.2024. Komornik: Km 890/24.\n"
        "OCR skan — Sygn. akt: 1 C 412 / 25 oraz sygnatura sprawy: ll GC 88/24.\n"
        "Bezpieczny tekst: art. 415 k.c., art. 129 § 1 k.p.c., 1/2 kosztów, 3/4 udziału, Strona 2 z 10.\n"
    )
    hits = detector.analyze_text(text, policy=policy, page_index=0)
    case_hits = [text[m.start_char : m.end_char] for m in hits if m.entity_type == "PL_CASE_NUMBER"]
    joined = " | ".join(case_hits)

    for expected in (
        "I C 1234/24",
        "III 2 GC 45/25",
        "I Ns-Rej. KRS 128/24",
        "I KZP 17/22",
        "II CSKP 410/22",
        "II SA/Wa 1842/24",
        "I FSK 20/04",
        "4102-1. Ds. 55.2021",
        "PR 1 Ds. 123.2024",
        "Km 890/24",
        "1 C 412 / 25",
        "ll GC 88/24",
    ):
        assert expected in joined, f"Missing PL_CASE_NUMBER: {expected!r} (got {case_hits})"

    for safe in ("1/2", "3/4", "415", "129", "Strona 2 z 10"):
        assert safe not in joined, f"False positive PL_CASE_NUMBER on {safe!r}: {case_hits}"


def _make_distinctive_logo(size: tuple[int, int] = (140, 70)) -> Image.Image:
    """Create a rich geometric emblem with crisp corners and contrast for multi-signal matching."""
    w, h = size
    img = Image.new("RGB", (w, h), (255, 255, 255))
    d = ImageDraw.Draw(img)
    d.rectangle([4, 4, w - 5, h - 5], outline=(16, 62, 138), width=4)
    d.polygon([(20, h - 14), (42, 14), (64, h - 14)], fill=(16, 130, 95))
    d.ellipse([76, 14, 122, 56], fill=(210, 52, 48), outline=(15, 23, 42), width=3)
    d.line([(16, 36), (126, 36)], fill=(15, 23, 42), width=3)
    return img


def test_zone_scoped_and_grayscale_rotated_logo_matching() -> None:
    """Header zone ignores body matches; edge/ORB fallbacks catch B&W photocopies and skewed scans."""
    logo = _make_distinctive_logo()
    tmpl_header = pil_image_to_logo_template(logo, name="Firm Header", threshold=0.76, zone="header")
    matcher = LogoMatcher(use_gpu=False)

    # Place logo ONLY in the middle body (y=420 of 1000px page) -> zone="header" MUST NOT match!
    page_body = Image.new("RGB", (700, 1000), (255, 255, 255))
    page_body.paste(logo, (260, 420))
    arr_bgr = cv2.cvtColor(np.array(page_body), cv2.COLOR_RGB2BGR)
    arr_gray = cv2.cvtColor(arr_bgr, cv2.COLOR_BGR2GRAY)
    tmpl_bgr = cv2.cvtColor(np.array(logo), cv2.COLOR_RGB2BGR)

    hits_header_only = matcher.match_template_on_image(arr_bgr, arr_gray, tmpl_bgr, threshold=0.76, zone="header")
    assert len(hits_header_only) == 0, "Header-scoped logo rule must not match inside page body"

    # Place color logo in header, then photocopy page to low-contrast grayscale + slight 4° skew!
    page_hdr = Image.new("RGB", (700, 1000), (248, 248, 245))
    page_hdr.paste(logo, (60, 45))
    scan_gray_rgb = ImageOps.grayscale(page_hdr).convert("RGB").rotate(
        3.5, resample=Image.Resampling.BICUBIC, fillcolor=(244, 244, 244)
    )
    scan_bgr = cv2.cvtColor(np.array(scan_gray_rgb), cv2.COLOR_RGB2BGR)
    scan_gray = cv2.cvtColor(scan_bgr, cv2.COLOR_BGR2GRAY)

    hits_scan = matcher.match_template_on_image(scan_bgr, scan_gray, tmpl_bgr, threshold=0.76, zone="header")
    assert len(hits_scan) >= 1, "Scan-resilient matcher must catch B&W + slightly rotated header logo"
    assert hits_scan[0][2] < 220, "Detected logo must be inside the header band"


def test_multipage_repeating_letterhead_detector(tmp_path: Path) -> None:
    """Repeating embedded header graphics across 2 pages are detected while court-only headers stay safe."""
    logo = _make_distinctive_logo((120, 50))
    buf = io.BytesIO()
    logo.save(buf, format="PNG")
    logo_bytes = buf.getvalue()

    pdf_path = tmp_path / "letterhead_2p.pdf"
    doc = fitz.open()
    for pno in range(2):
        page = doc.new_page(width=595, height=842)
        page.insert_image(fitz.Rect(40, 25, 160, 75), stream=logo_bytes)
        page.insert_text((200, 52), "Kancelaria Prawna Demo — NIP 5261040828", fontsize=10)
        page.insert_text((45, 220), f"Treść pisma strona {pno + 1}.", fontsize=11)
    doc.save(str(pdf_path))
    doc.close()

    open_doc = fitz.open(str(pdf_path))
    try:
        pages = [
            PageContent(page_index=0, width=595, height=842, text="Kancelaria Prawna Demo", is_scanned=False),
            PageContent(page_index=1, width=595, height=842, text="Kancelaria Prawna Demo", is_scanned=False),
        ]
        matcher = LogoMatcher(use_gpu=False)
        hits = matcher.detect_repeating_letterhead_boxes(open_doc, pages)
        assert len(hits) == 2
        assert {h.page_index for h in hits} == {0, 1}
    finally:
        open_doc.close()


def test_encrypted_anonpack_roundtrip_and_unlock_once(tmp_path: Path, monkeypatch) -> None:
    """AES-256-GCM .anonpack encrypts rules & logos with zero plaintext leaks and tracks unlock-once."""
    monkeypatch.setenv("AUTO_ANONYMIZER_DATA_DIR", str(tmp_path / "user_data"))

    logo = _make_distinctive_logo((100, 50))
    tmpl = pil_image_to_logo_template(logo, name="Secret Firm Logo", zone="header_footer")
    tmpl.variant_images_b64.append(pil_image_to_b64_png(ImageOps.grayscale(logo).convert("RGB"))[0])
    rule = SentenceRule(
        id="secret-firm-rule-1",
        name="Secret Law Firm",
        mode=RuleMatchMode.PHRASE,
        action=ActionType.REDACT_SPAN,
        patterns=["secret-firm.pl", "Secret Firm Partners"],
    )

    payload = build_pack_payload([rule], [tmpl], allowlist=["Safe Statutory Term"], enable_auto_letterheads=True)
    enc_bytes = encrypt_pack(payload, password="StrongTestPassword123!", pack_name="Team Pack")

    # Zero plaintext leakage inside encrypted archive
    raw_lower = enc_bytes.decode("utf-8").lower()
    assert "secret-firm.pl" not in raw_lower
    assert "secret law firm" not in raw_lower
    assert "secret firm logo" not in raw_lower

    # Wrong password rejected via GCM tag
    try:
        decrypt_pack(enc_bytes, "WrongPassword999")
        raise AssertionError("Expected InvalidPackPasswordError on wrong password")
    except InvalidPackPasswordError:
        pass

    # Correct password decrypts & merges cleanly
    dec = decrypt_pack(enc_bytes, "StrongTestPassword123!")
    pol = PolicyConfig()
    r_cnt, l_cnt = merge_pack_into_policy(pol, dec)
    assert r_cnt == 1 and l_cnt == 1
    assert pol.auto_detect_repeating_letterheads is True
    assert pol.logo_templates[0].zone == "header_footer"
    assert len(pol.logo_templates[0].variant_images_b64) == 1
    assert "Safe Statutory Term" in pol.allowlist

    # Unlock-once fingerprint tracking
    pack_file = tmp_path / "team.anonpack"
    pack_file.write_bytes(enc_bytes)
    assert not is_pack_already_unlocked(pack_file)
    mark_pack_unlocked(pack_file)
    assert is_pack_already_unlocked(pack_file)

    # Bundled encrypted firm pack exists & has zero plaintext firm leaks
    bundled = get_bundled_pack_path()
    assert bundled is not None and bundled.exists()
    bundled_txt = bundled.read_text(encoding="utf-8").lower()
    assert "drabik" not in bundled_txt
    assert "energa" not in bundled_txt


def test_auto_orientation_detects_90_180_270_rotated_scans(tmp_path: Path) -> None:
    """Sideways (90°/270°) and upside-down (180°) scanned pages auto-rotate upright and detect all PII."""
    from PIL import ImageFont
    from app.core.pipeline import AnonymizerPipeline

    font = None
    for c in (r"C:\Windows\Fonts\arial.ttf", r"C:\Windows\Fonts\segoeui.ttf"):
        if Path(c).exists():
            font = ImageFont.truetype(c, 30)
            break
    if font is None:
        font = ImageFont.load_default()

    upright = Image.new("RGB", (1500, 900), (252, 252, 250))
    d = ImageDraw.Draw(upright)
    lines = [
        "NOTATKA SŁUŻBOWA — TEST ORIENTACJI",
        "Klient: Magdalena Grabowska, PESEL 91032204826",
        "E-mail: m.grabowska@doradztwo-demo.pl",
        "Telefon: +48 512 345 678",
        "Sygn. akt: II SA/Wa 1842/24",
    ]
    y = 90
    for ln in lines:
        d.text((80, y), ln, fill=(18, 18, 18), font=font)
        y += 95

    pipe = AnonymizerPipeline(feedback_store_path=tmp_path / "rl.json")
    pol = load_default_policy()

    for pil_rot_ccw, expected_cw in ((90, 90), (180, 180), (270, 270)):
        img_path = tmp_path / f"rotated_{pil_rot_ccw}.png"
        upright.rotate(pil_rot_ccw, expand=True).save(img_path)

        an = pipe.analyze_document(img_path, pol)
        pg = an.pages[0]
        assert pg.rotation == expected_cw, f"Expected cw rotation {expected_cw}, got {pg.rotation}"
        assert pg.ocr_confidence >= 0.85
        found_txt = " | ".join(m.matched_text for m in an.matches)
        assert "Magdalena Grabowska" in found_txt
        assert "91032204826" in found_txt
        assert "512 345 678" in found_txt
        assert "SA/Wa 1842/24" in found_txt

