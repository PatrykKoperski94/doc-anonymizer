"""Generate realistic fictional EN/PL PDFs and scanned images in ./sample_docs/ for testing."""

from __future__ import annotations

import io
from pathlib import Path

import pymupdf as fitz
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DIR = ROOT / "sample_docs"


def _get_windows_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [r"C:\Windows\Fonts\arialbd.ttf", r"C:\Windows\Fonts\segoeuib.ttf"]
        if bold
        else [r"C:\Windows\Fonts\arial.ttf", r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\calibri.ttf"]
    )
    for c in candidates:
        if Path(c).exists():
            return ImageFont.truetype(c, size)
    return ImageFont.load_default()


def _get_pdf_unicode_font() -> tuple[str, str | None]:
    """Return a Windows TTF font path that supports Polish diacritics cleanly in PyMuPDF."""
    for c in (
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\calibri.ttf",
    ):
        if Path(c).exists():
            return "unicode_sans", c
    return "helv", None


def _write_wrapped_lines(
    page: fitz.Page,
    paragraphs: list[tuple[str, float, bool]],
    fontname: str,
    fontfile: str | None,
) -> None:
    y = 58.0
    margin_x = 50.0
    max_width = page.rect.width - 2 * margin_x

    for text, size, is_heading in paragraphs:
        if not text:
            y += size * 0.8
            continue
        # Simple word-wrap for clean readable PDF layout.
        words = text.split(" ")
        lines: list[str] = []
        current = ""
        for w in words:
            trial = f"{current} {w}".strip()
            # Approximate char width (~0.52 * fontsize for Arial).
            if len(trial) * size * 0.52 > max_width and current:
                lines.append(current)
                current = w
            else:
                current = trial
        if current:
            lines.append(current)

        for line in lines:
            kwargs: dict[str, object] = {
                "fontsize": size,
                "fontname": fontname,
                "color": (0.08, 0.12, 0.22) if is_heading else (0.1, 0.1, 0.1),
            }
            if fontfile:
                kwargs["fontfile"] = fontfile
            page.insert_text((margin_x, y), line, **kwargs)
            y += size * 1.45
        y += 8.0


def create_en_digital_contract(out_path: Path) -> None:
    fontname, fontfile = _get_pdf_unicode_font()
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    paragraphs = [
        ("MASTER SERVICES AGREEMENT (FICTIONAL SAMPLE)", 16, True),
        ("Reference No: MSA-2026-0041  |  Prepared for Demo Testing", 10, False),
        ("", 8, False),
        (
            "1. Parties: This agreement is entered into between Northbridge Logistics Ltd. "
            "and fictional client Sarah Jenkins, residing in London, United Kingdom. "
            "Primary contact email is sarah.jenkins@northbridge-demo.example and direct phone "
            "number is +44 20 7946 0958.",
            11,
            False,
        ),
        (
            "2. Payment Details: Monthly invoices will be settled via bank transfer to account "
            "PL61 1090 1014 0000 0712 1981 2874. Backup billing contact is Michael Turner "
            "(m.turner@northbridge-demo.example).",
            11,
            False,
        ),
        (
            "3. Scope of Services: The supplier provides routine warehouse auditing, inventory "
            "labeling, and standard pallet logistics across regional distribution centers. "
            "Standard equipment delivery is included in the base service tier.",
            11,
            False,
        ),
        (
            "4. Special Remarks: This clause is strictly confidential and contains non-public "
            "rebate concessions granted only for Q4.",
            11,
            False,
        ),
        (
            "5. Escalation Note: During the previous review call, the customer warned they will "
            "report our company to the financial supervisory authority if the refund is delayed.",
            11,
            False,
        ),
        (
            "6. Internal Sign-Off: Approved by Sarah Jenkins for 45000 EUR under exception policy.",
            11,
            False,
        ),
        (
            "7. General Provisions: Standard office hours apply to all technical support requests "
            "and routine maintenance windows.",
            11,
            False,
        ),
    ]
    _write_wrapped_lines(page, paragraphs, fontname, fontfile)
    doc.save(str(out_path))
    doc.close()


def create_pl_digital_contract(out_path: Path) -> None:
    fontname, fontfile = _get_pdf_unicode_font()
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    paragraphs = [
        ("UMOWA O ŚWIADCZENIE USŁUG (PRZYKŁAD FIKCYJNY)", 16, True),
        ("Dokument testowy do weryfikacji anonimizacji EN/PL", 10, False),
        ("", 8, False),
        (
            "1. Dane Zamawiającego: Janusz Kowalski, zamieszkały przy ul. Marszałkowskiej 14, "
            "00-590 Warszawa, legitymujący się dowodem osobistym serii ABA 300000, "
            "numer PESEL: 44051401458, telefon kontaktowy: +48 600 123 456, "
            "adres e-mail: janusz.kowalski@przyklad-demo.pl.",
            11,
            False,
        ),
        (
            "2. Dane Wykonawcy: Przykładowe Usługi Doradcze sp. z o.o., "
            "NIP: 123-456-32-18, REGON: 123456785, rachunek bankowy: "
            "PL61 1090 1014 0000 0712 1981 2874. Osobą reprezentującą spółkę jest "
            "Katarzyna Wiśniewska (k.wisniewska@doradztwo-demo.pl).",
            11,
            False,
        ),
        (
            "3. Przedmiot Umowy: Wykonawca zobowiązuje się do przeprowadzenia audytu procesów "
            "magazynowych oraz przygotowania dokumentacji technicznej zgodnie z harmonogramem.",
            11,
            False,
        ),
        (
            "4. Klauzula Poufności: Niniejszy załącznik stanowi ściśle poufne warunki handlowe "
            "oraz tajemnica przedsiębiorstwa niepodlegająca ujawnieniu podmiotom trzecim.",
            11,
            False,
        ),
        (
            "5. Notatka ze spotkania: Obie strony osiągnęły prywatne porozumienie poza sądem "
            "w sprawie wcześniejszego sporu o opóźnienie dostawy.",
            11,
            False,
        ),
        (
            "6. Akceptacja wewnętrzna: Zatwierdził Janusz Kowalski dnia 14 maja 2026 roku.",
            11,
            False,
        ),
        (
            "7. Postanowienia końcowe: Standardowa dostawa sprzętu biurowego odbywa się "
            "w godzinach pracy magazynu centralnego.",
            11,
            False,
        ),
    ]
    _write_wrapped_lines(page, paragraphs, fontname, fontfile)
    doc.save(str(out_path))
    doc.close()


def _render_scan_image(title: str, body_lines: list[str]) -> Image.Image:
    img = Image.new("RGB", (1654, 2339), color=(250, 249, 245))  # A4 @ 200 DPI warm paper tone
    draw = ImageDraw.Draw(img)

    title_font = _get_windows_font(44, bold=True)
    body_font = _get_windows_font(32, bold=False)

    # Subtle top border line like a printed form
    draw.rectangle([90, 90, 1564, 185], outline=(40, 50, 70), width=3)
    draw.text((120, 114), title, fill=(20, 25, 40), font=title_font)

    y = 250
    for line in body_lines:
        if not line:
            y += 30
            continue
        draw.text((110, y), line, fill=(22, 22, 22), font=body_font)
        y += 58

    return img


def create_scanned_pdf(out_path: Path) -> None:
    """Create a realistic image-only scanned PDF (zero text layer -> exercises offline OCR)."""
    img = _render_scan_image(
        "FAKTURA / INVOICE SCAN (FICTIONAL)",
        [
            "Numer dokumentu: FV/2026/08/112",
            "",
            "Nabywca / Buyer: Marek Zielinski",
            "Adres: ul. Kwiatowa 8, 30-001 Krakow",
            "PESEL: 02270803624",
            "NIP: 5261040828",
            "Email: marek.zielinski@skan-demo.pl",
            "Telefon: +48 512 345 678",
            "Konto bankowe: PL61 1090 1014 0000 0712 1981 2874",
            "",
            "Pozycja 1: Przeglad techniczny urzadzen biurowych - 1 szt.",
            "Pozycja 2: Szkolenie stanowiskowe zespolu - 2 godz.",
            "",
            "Uwagi dodatkowe:",
            "Ta sekcja zawiera scisle poufne ustalenia rabatowe dla zarzadu.",
            "The client threatened to file a formal complaint with the regulator.",
            "",
            "Standardowa gwarancja na urzadzenia wynosi dwa lata.",
        ],
    )
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)

    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    page.insert_image(fitz.Rect(0, 0, 595, 842), stream=buf.getvalue())
    doc.save(str(out_path))
    doc.close()


def create_scanned_png(out_path: Path) -> None:
    """Create a standalone PNG scan with Polish diacritics."""
    img = Image.new("RGB", (1500, 950), color=(252, 252, 250))
    draw = ImageDraw.Draw(img)
    title_font = _get_windows_font(40, bold=True)
    body_font = _get_windows_font(32, bold=False)

    draw.text((80, 60), "NOTATKA SŁUŻBOWA — SKAN PNG (FIKCYJNY)", fill=(15, 23, 42), font=title_font)
    lines = [
        "Klient: Łukasz Nowak, zam. 00-120 Warszawa",
        "PESEL: 44051401458   |   Dowód osobisty: ABA 300000",
        "Kontakt: lukasz.nowak@firma-demo.pl, tel. +48 601 987 654",
        "",
        "To zdanie zawiera poufna ugoda finansowa między stronami.",
        "This paragraph is strictly confidential for internal review only.",
        "",
        "Zwykłe godziny odbioru przesyłek w magazynie są bez zmian.",
    ]
    y = 160
    for line in lines:
        if not line:
            y += 28
            continue
        draw.text((80, y), line, fill=(20, 20, 20), font=body_font)
        y += 62
    img.save(str(out_path))


def create_encrypted_pdf(out_path: Path) -> None:
    """Create a password-protected PDF (pw: test123) to verify Needs Review routing."""
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((60, 80), "Protected confidential file — PESEL 44051401458", fontsize=12)
    doc.save(
        str(out_path),
        encryption=fitz.PDF_ENCRYPT_AES_256,
        user_pw="test123",
        owner_pw="owner123",
    )
    doc.close()


def main() -> None:
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    create_en_digital_contract(SAMPLE_DIR / "01_EN_Client_Agreement_Digital.pdf")
    create_pl_digital_contract(SAMPLE_DIR / "02_PL_Umowa_Uslugi_Digital.pdf")
    create_scanned_pdf(SAMPLE_DIR / "03_PL_EN_Skan_Faktury_Scanned.pdf")
    create_scanned_png(SAMPLE_DIR / "04_PL_Notatka_Skan.png")
    create_encrypted_pdf(SAMPLE_DIR / "05_Encrypted_Protected.pdf")
    print(f"Created 5 fictional sample documents in: {SAMPLE_DIR}")


if __name__ == "__main__":
    main()
