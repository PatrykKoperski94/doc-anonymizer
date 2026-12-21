"""Ground-truth benchmark generator & evaluator across 40 diverse EN/PL digital & scanned documents.

Measures:
- Recall (% of ground-truth PII & sensitive sentences actually caught & removed)
- Preservation (% of ordinary benign business phrases kept unredacted — inverse of false positives)
- Prints every single miss and every single false positive for iterative tuning.
"""

from __future__ import annotations

import io
import re
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pymupdf as fitz
from PIL import Image, ImageDraw, ImageFont

from app.core.models import ActionType, PolicyConfig, RuleMatchMode, SentenceRule
from app.core.pipeline import AnonymizerPipeline
from app.core.policy_store import load_default_policy
from app.core.sentence_rules import _fold_diacritics_same_length


@dataclass
class BenchmarkDoc:
    name: str
    kind: str  # "digital_pdf" | "scanned_pdf" | "scanned_png"
    pages_lines: list[list[str]]
    must_redact: list[str]
    must_keep: list[str]
    rotate_deg: float = 0.0


def _get_pdf_font() -> tuple[str, str | None]:
    for c in (r"C:\Windows\Fonts\arial.ttf", r"C:\Windows\Fonts\segoeui.ttf"):
        if Path(c).exists():
            return "sans", c
    return "helv", None


def _get_pil_font(size: int = 30) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for c in (r"C:\Windows\Fonts\arial.ttf", r"C:\Windows\Fonts\segoeui.ttf"):
        if Path(c).exists():
            return ImageFont.truetype(c, size)
    return ImageFont.load_default()


def _render_doc(spec: BenchmarkDoc, out_dir: Path) -> Path:
    if spec.kind == "digital_pdf":
        path = out_dir / f"{spec.name}.pdf"
        fontname, fontfile = _get_pdf_font()
        doc = fitz.open()
        for lines in spec.pages_lines:
            page = doc.new_page(width=595, height=842)
            y = 55.0
            for line in lines:
                if not line:
                    y += 16.0
                    continue
                kwargs: dict[str, object] = {"fontsize": 11, "fontname": fontname}
                if fontfile:
                    kwargs["fontfile"] = fontfile
                page.insert_text((45.0, y), line, **kwargs)
                y += 20.0
        doc.save(str(path))
        doc.close()
        return path

    # Scanned PDF or PNG (200 DPI bitmap with zero digital text layer)
    pil_font = _get_pil_font(30)
    if spec.kind == "scanned_png":
        path = out_dir / f"{spec.name}.png"
        img = Image.new("RGB", (1650, 1400), color=(252, 252, 250))
        draw = ImageDraw.Draw(img)
        y = 60
        for line in spec.pages_lines[0]:
            if not line:
                y += 34
                continue
            draw.text((70, y), line, fill=(18, 18, 18), font=pil_font)
            y += 54
        if spec.rotate_deg:
            img = img.rotate(spec.rotate_deg, resample=Image.Resampling.BICUBIC, fillcolor=(252, 252, 250))
        img.save(str(path))
        return path

    path = out_dir / f"{spec.name}.pdf"
    doc = fitz.open()
    for lines in spec.pages_lines:
        img = Image.new("RGB", (1654, 2339), color=(251, 250, 247))
        draw = ImageDraw.Draw(img)
        y = 90
        for line in lines:
            if not line:
                y += 36
                continue
            draw.text((85, y), line, fill=(20, 20, 20), font=pil_font)
            y += 56
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=92)
        page = doc.new_page(width=595, height=842)
        page.insert_image(fitz.Rect(0, 0, 595, 842), stream=buf.getvalue())
    doc.save(str(path))
    doc.close()
    return path


def build_benchmark_corpus() -> list[BenchmarkDoc]:
    return [
        BenchmarkDoc(
            name="01_en_legal_nda",
            kind="digital_pdf",
            pages_lines=[[
                "NON-DISCLOSURE AGREEMENT",
                "",
                "Disclosing Party: Thomas Anderson, email: t.anderson@meridian-legal.co.uk",
                "Direct telephone: +44 20 7946 0958, US office: (415) 890-3344 or +1-212-555-0199.",
                "Receiving Party: Rachel Green (rachel.green@northstar.io).",
                "",
                "This addendum is strictly confidential and covers private licensing terms.",
                "Routine software maintenance windows occur every Sunday night.",
            ]],
            must_redact=[
                "Thomas Anderson",
                "t.anderson@meridian-legal.co.uk",
                "+44 20 7946 0958",
                "(415) 890-3344",
                "+1-212-555-0199",
                "Rachel Green",
                "rachel.green@northstar.io",
                "strictly confidential",
            ],
            must_keep=[
                "NON-DISCLOSURE AGREEMENT",
                "Routine software maintenance windows",
            ],
        ),
        BenchmarkDoc(
            name="02_en_hr_offer",
            kind="digital_pdf",
            pages_lines=[[
                "EMPLOYMENT OFFER SUMMARY",
                "",
                "Candidate Name: Daniel Carter",
                "Personal Email: daniel.carter88@mail-provider.com",
                "Mobile Phone: +44 7700 900412",
                "Tax / SSN Reference: 123-45-6789",
                "",
                "Standard onboarding equipment includes a laptop and external monitor.",
                "Without prejudice to prior discussions, a private sign-on waiver applies.",
            ]],
            must_redact=[
                "Daniel Carter",
                "daniel.carter88@mail-provider.com",
                "+44 7700 900412",
                "123-45-6789",
                "Without prejudice",
            ],
            must_keep=[
                "EMPLOYMENT OFFER SUMMARY",
                "laptop and external monitor",
            ],
        ),
        BenchmarkDoc(
            name="03_en_banking_wire",
            kind="digital_pdf",
            pages_lines=[[
                "WIRE TRANSFER CONFIRMATION",
                "",
                "Beneficiary: Olivia Bennett",
                "IBAN: DE89 3704 0044 0532 0130 00",
                "Backup PL IBAN: PL61 1090 1014 0000 0712 1981 2874",
                "Corporate Card Backup: 4532-0151-1283-0366",
                "",
                "The customer warned they will report our firm to the financial regulator.",
                "Standard SEPA clearing settlement rules govern routine transfers.",
            ]],
            must_redact=[
                "Olivia Bennett",
                "DE89 3704 0044 0532 0130 00",
                "PL61 1090 1014 0000 0712 1981 2874",
                "4532-0151-1283-0366",
                "financial regulator",
            ],
            must_keep=[
                "WIRE TRANSFER CONFIRMATION",
                "routine transfers",
            ],
        ),
        BenchmarkDoc(
            name="04_en_clinic_note",
            kind="digital_pdf",
            pages_lines=[[
                "CLINICAL FOLLOW-UP SUMMARY",
                "",
                "Patient: Emily Watson",
                "Emergency Phone: +44 7911 123456",
                "Patient Email: emily.watson@health-demo.org",
                "",
                "Standard clinic reception hours remain unchanged for follow-up bookings.",
            ]],
            must_redact=[
                "Emily Watson",
                "+44 7911 123456",
                "emily.watson@health-demo.org",
            ],
            must_keep=[
                "CLINICAL FOLLOW-UP SUMMARY",
                "follow-up bookings",
            ],
        ),
        BenchmarkDoc(
            name="05_pl_umowa_zlecenie",
            kind="digital_pdf",
            pages_lines=[[
                "UMOWA ZLECENIE NR 14/2026",
                "",
                "Zleceniobiorca: Grzegorz Brzęczyszczykiewicz, PESEL: 44051401458",
                "Dowód osobisty: ABA 300000, zam. ul. Słoneczna 12, 00-950 Warszawa",
                "Telefon: +48 601-222-333, e-mail: g.brzeczyszczyk@poczta-demo.pl",
                "Kontrahent: Małgorzata Żółć, NIP: 123-456-32-18, REGON: 123456785",
                "Rachunek: 61 1090 1014 0000 0712 1981 2874",
                "",
                "Niniejszy ustęp zawiera ściśle poufne stawki wynagrodzenia.",
                "Standardowy zakres obowiązków obejmuje przygotowanie raportów miesięcznych.",
            ]],
            must_redact=[
                "Grzegorz Brzęczyszczykiewicz",
                "44051401458",
                "ABA 300000",
                "00-950",
                "+48 601-222-333",
                "g.brzeczyszczyk@poczta-demo.pl",
                "Małgorzata Żółć",
                "123-456-32-18",
                "123456785",
                "61 1090 1014 0000 0712 1981 2874",
                "ściśle poufne",
            ],
            must_keep=[
                "UMOWA ZLECENIE",
                "raportów miesięcznych",
            ],
        ),
        BenchmarkDoc(
            name="06_pl_faktura_vat",
            kind="digital_pdf",
            pages_lines=[[
                "FAKTURA VAT",
                "",
                "Nabywca: Tomasz Majewski",
                "NIP: PL5261040828, REGON: 12345678512347",
                "Telefon stacjonarny: 22 654 32 10, kom.: 501 234 567",
                "Adres e-mail: tomasz.majewski@firma-pol.pl",
                "Nr konta: 61109010140000071219812874",
                "",
                "Usługa: Przegląd okresowy sprzętu klimatyzacyjnego oraz wymiana filtrów.",
            ]],
            must_redact=[
                "Tomasz Majewski",
                "PL5261040828",
                "12345678512347",
                "22 654 32 10",
                "501 234 567",
                "tomasz.majewski@firma-pol.pl",
                "61109010140000071219812874",
            ],
            must_keep=[
                "FAKTURA VAT",
                "wymiana filtrów",
            ],
        ),
        BenchmarkDoc(
            name="07_pl_kwestionariusz_hr",
            kind="digital_pdf",
            pages_lines=[[
                "KWESTIONARIUSZ OSOBOWY KANDYDATA",
                "",
                "Imię i nazwisko: Agnieszka Kowalczyk",
                "PESEL: 02270803624",
                "Telefon kontaktowy: (+48) 600-111-222",
                "Adres e-mail: agnieszka.kowalczyk@kariera.pl",
                "Kod pocztowy: 30-001 Kraków",
                "",
                "Dział kadr przetwarza formularz w ramach standardowej rekrutacji.",
            ]],
            must_redact=[
                "Agnieszka Kowalczyk",
                "02270803624",
                "(+48) 600-111-222",
                "agnieszka.kowalczyk@kariera.pl",
                "30-001",
            ],
            must_keep=[
                "KWESTIONARIUSZ OSOBOWY",
                "standardowej rekrutacji",
            ],
        ),
        BenchmarkDoc(
            name="08_pl_karta_pacjenta",
            kind="digital_pdf",
            pages_lines=[[
                "KARTA INFORMACYJNA PORADNI",
                "",
                "Pacjent: Piotr Dąbrowski, PESEL 44051401458",
                "Telefon: 602-777-888, email: piotr.dabrowski@zdrowie-demo.pl",
                "",
                "Obie strony osiągnęły prywatne porozumienie poza sądem w sprawie reklamacji.",
                "Rejestracja telefoniczna działa od poniedziałku do piątku.",
            ]],
            must_redact=[
                "Piotr Dąbrowski",
                "44051401458",
                "602-777-888",
                "piotr.dabrowski@zdrowie-demo.pl",
                "poza sądem",
            ],
            must_keep=[
                "KARTA INFORMACYJNA",
                "Rejestracja telefoniczna",
            ],
        ),
        BenchmarkDoc(
            name="09_bilingual_memo",
            kind="digital_pdf",
            pages_lines=[[
                "INTERNAL REVIEW MEMO / NOTATKA WEWNĘTRZNA",
                "",
                "English lead: David Miller (david.miller@global-ops.eu, +44 20 7946 0111).",
                "Koordynator PL: Joanna Lewandowska (j.lewandowska@global-ops.pl, +48 509 876 543).",
                "",
                "Ta część stanowi tajemnica przedsiębiorstwa zarządu.",
                "Standard server backup procedures remain fully operational.",
            ]],
            must_redact=[
                "David Miller",
                "david.miller@global-ops.eu",
                "+44 20 7946 0111",
                "Joanna Lewandowska",
                "j.lewandowska@global-ops.pl",
                "+48 509 876 543",
                "tajemnica przedsiębiorstwa",
            ],
            must_keep=[
                "server backup procedures",
            ],
        ),
        BenchmarkDoc(
            name="10_multipage_contract",
            kind="digital_pdf",
            pages_lines=[
                [
                    "SERVICE AGREEMENT - PAGE 1",
                    "",
                    "Primary Contact: Robert Evans, robert.evans@bridge-tech.com",
                    "Phone: +1 212 555 0188",
                    "Equipment inspection checklist is attached to the warehouse manual.",
                ],
                [
                    "SERVICE AGREEMENT - PAGE 2",
                    "",
                    "Signatory: Robert Evans (robert.evans@bridge-tech.com), NIP: 123-456-32-18",
                    "This schedule is strictly confidential between both executives.",
                    "Routine quarterly maintenance visits are included in the plan.",
                ],
            ],
            must_redact=[
                "Robert Evans",
                "robert.evans@bridge-tech.com",
                "+1 212 555 0188",
                "123-456-32-18",
                "strictly confidential",
            ],
            must_keep=[
                "warehouse manual",
                "maintenance visits",
            ],
        ),
        BenchmarkDoc(
            name="11_scanned_pl_invoice",
            kind="scanned_pdf",
            pages_lines=[[
                "FAKTURA VAT - SKAN",
                "",
                "Klient: Marek Zielinski",
                "PESEL: 44051401458",
                "NIP: 5261040828",
                "Email: marek.zielinski@skan-test.pl",
                "Telefon: +48 600 999 888",
                "Konto: PL61 1090 1014 0000 0712 1981 2874",
                "",
                "Ten akapit zawiera scisle poufne warunki rabatowe.",
                "Standardowa dostawa paletowa odbywa sie w dni robocze.",
            ]],
            must_redact=[
                "Marek Zielinski",
                "44051401458",
                "5261040828",
                "marek.zielinski@skan-test.pl",
                "+48 600 999 888",
                "PL61 1090 1014 0000 0712 1981 2874",
                "poufne warunki",
            ],
            must_keep=[
                "dostawa paletowa",
            ],
        ),
        BenchmarkDoc(
            name="12_scanned_en_letter",
            kind="scanned_pdf",
            pages_lines=[[
                "CLIENT CORRESPONDENCE",
                "",
                "Prepared for: Hannah Brooks",
                "Email: hannah.brooks@legal-scan.co.uk",
                "UK Tel: +44 20 7946 0958",
                "US Tel: (212) 555-0147",
                "",
                "This letter is strictly confidential and privileged.",
                "Standard shipping insurance applies to all domestic parcels.",
            ]],
            must_redact=[
                "Hannah Brooks",
                "hannah.brooks@legal-scan.co.uk",
                "+44 20 7946 0958",
                "(212) 555-0147",
                "strictly confidential",
            ],
            must_keep=[
                "domestic parcels",
            ],
        ),
        BenchmarkDoc(
            name="13_scanned_pl_form",
            kind="scanned_pdf",
            pages_lines=[[
                "FORMULARZ ZGLOSZENIOWY",
                "",
                "Imie i nazwisko: Pawel Wozniak",
                "PESEL: 02270803624",
                "Dowod osobisty: ABA 300000",
                "Telefon: 512 345 678",
                "Email: pawel.wozniak@form-demo.pl",
                "",
                "Zwykle godziny pracy biura obslugi pozostaja bez zmian.",
            ]],
            must_redact=[
                "Pawel Wozniak",
                "02270803624",
                "ABA 300000",
                "512 345 678",
                "pawel.wozniak@form-demo.pl",
            ],
            must_keep=[
                "godziny pracy",
            ],
        ),
        BenchmarkDoc(
            name="14_scanned_bilingual_png",
            kind="scanned_png",
            pages_lines=[[
                "PROJECT HANDOVER NOTE",
                "",
                "Client: Anna Nowak, PESEL 44051401458",
                "Email: anna.nowak@handover-demo.pl, tel. +48 605 444 333",
                "",
                "This note is strictly confidential for audit staff.",
                "Regular inventory checks happen at the warehouse.",
            ]],
            must_redact=[
                "Anna Nowak",
                "44051401458",
                "anna.nowak@handover-demo.pl",
                "+48 605 444 333",
                "strictly confidential",
            ],
            must_keep=[
                "inventory checks",
            ],
        ),
        BenchmarkDoc(
            name="15_edge_punctuation_formats",
            kind="digital_pdf",
            pages_lines=[[
                "CONTACT DIRECTORY EDGE CASES",
                "",
                "Angle email: <a.b-c@sub.firma-demo.pl>",
                "Bracket email: [support.lead@company-uk.co.uk]",
                "Compact PL phone: tel.:+48601234567",
                "Zero-zero PL phone: 0048 500 123 456",
                "German phone: +49 30 12345678",
                "Spaced NIP: NIP: PL 123-456-32-18",
                "",
                "Hardware cooling fans operate silently during standard load.",
            ]],
            must_redact=[
                "a.b-c@sub.firma-demo.pl",
                "support.lead@company-uk.co.uk",
                "+48601234567",
                "0048 500 123 456",
                "+49 30 12345678",
                "123-456-32-18",
            ],
            must_keep=[
                "Hardware cooling fans",
            ],
        ),
        BenchmarkDoc(
            name="16_zero_pii_technical_spec",
            kind="digital_pdf",
            pages_lines=[[
                "TECHNICAL SPECIFICATION / SPECYFIKACJA TECHNICZNA",
                "",
                "Power supply: 230V AC, 50 Hz, maximum consumption 450W.",
                "Enclosure dimensions: 120 x 80 x 45 mm, weight 1.45 kg.",
                "Firmware version 2.4.1 supports encrypted local storage and backup.",
                "",
                "Zasilanie sieciowe oraz obudowa przemysłowa spełniają normy bezpieczeństwa.",
                "Instrukcja obsługi opisuje konserwację urządzenia i wymianę bezpieczników.",
            ]],
            must_redact=[],
            must_keep=[
                "230V AC",
                "120 x 80 x 45 mm",
                "Firmware version 2.4.1",
                "obudowa przemysłowa",
                "wymianę bezpieczników",
            ],
        ),
        BenchmarkDoc(
            name="17_pl_scanned_small_font",
            kind="scanned_pdf",
            pages_lines=[[
                "PROTOKOL ODBIORU USLUGI",
                "",
                "Osoba kontaktowa: Krzysztof Kaczmarek",
                "PESEL: 44051401458, NIP: 123-456-32-18",
                "Telefon: +48 691 222 333, stacj.: 22 654 32 10",
                "Email: k.kaczmarek@serwis-demo.pl",
                "",
                "Uwaga: strony zawarly poufna ugoda bez rozglosu medialnego.",
                "Sprzet dostarczono kompletny bez uszkodzen mechanicznych.",
            ]],
            must_redact=[
                "Krzysztof Kaczmarek",
                "44051401458",
                "123-456-32-18",
                "+48 691 222 333",
                "22 654 32 10",
                "k.kaczmarek@serwis-demo.pl",
                "poufna ugoda",
            ],
            must_keep=[
                "uszkodzen mechanicznych",
            ],
        ),
        BenchmarkDoc(
            name="18_bilingual_table_contacts",
            kind="digital_pdf",
            pages_lines=[[
                "SUPPLIER DIRECTORY / LISTA KONTAKTOWA",
                "",
                "Alice Morgan  |  +44 7700 900123  |  alice.morgan@uk-supply.co.uk",
                "Michał Szymański  |  +48 502 888 777  |  m.szymanski@pl-supply.pl",
                "Laura Jenkins  |  (312) 555-0192  |  laura.j@midwest-logistics.com",
                "",
                "Warehouse loading docks operate on standard weekday shifts.",
            ]],
            must_redact=[
                "Alice Morgan",
                "+44 7700 900123",
                "alice.morgan@uk-supply.co.uk",
                "Michał Szymański",
                "+48 502 888 777",
                "m.szymanski@pl-supply.pl",
                "Laura Jenkins",
                "(312) 555-0192",
                "laura.j@midwest-logistics.com",
            ],
            must_keep=[
                "loading docks",
            ],
        ),
        BenchmarkDoc(
            name="19_pl_legal_dispute",
            kind="digital_pdf",
            pages_lines=[[
                "NOTATKA PRAWNA ZE SPOTKANIA",
                "",
                "Pełnomocnik: adw. Barbara Wójcik (b.wojcik@kancelaria-demo.pl, +48 604 111 999).",
                "Dowód osobisty świadka: ABA 300000, PESEL: 02270803624.",
                "",
                "Klient zapowiedział wniesienie oficjalnej skargi do organu nadzorczego.",
                "Harmonogram prac konserwacyjnych budynku nie ulega zmianie.",
            ]],
            must_redact=[
                "Barbara Wójcik",
                "b.wojcik@kancelaria-demo.pl",
                "+48 604 111 999",
                "ABA 300000",
                "02270803624",
                "organu nadzorczego",
            ],
            must_keep=[
                "prac konserwacyjnych",
            ],
        ),
        BenchmarkDoc(
            name="20_tricky_numbers_vs_phones",
            kind="digital_pdf",
            pages_lines=[[
                "QUALITY AUDIT & HELPDESK REFERENCE",
                "",
                "Compliance standard ISO 9001:2015 and screen resolution 1920x1080.",
                "UK support phone: 07700 900412 or +44 20 7946 0958.",
                "Polish helpdesk landline: 22 654 32 10 or +48 600 123 456.",
                "Catalog SKU-8842 and batch voltage 230V / 50Hz remain certified.",
            ]],
            must_redact=[
                "07700 900412",
                "+44 20 7946 0958",
                "22 654 32 10",
                "+48 600 123 456",
            ],
            must_keep=[
                "ISO 9001:2015",
                "1920x1080",
                "230V / 50Hz",
            ],
        ),
        BenchmarkDoc(
            name="21_pl_inflected_names_court",
            kind="digital_pdf",
            pages_lines=[[
                "PISMO PROCESOWE — PROTOKÓŁ",
                "",
                "W imieniu Pana Marka Zielińskiego oraz Pani Agnieszki Kowalczyk stawił się pełnomocnik",
                "mec. Piotr Nowak wraz z biegłym dr hab. Krzysztofem Wiśniewskim.",
                "Adres do doręczeń: ul. Marszałkowska 142/18, 00-061 Warszawa, NIP: PL 525-234-40-78.",
                "",
                "Rozprawa dotyczy standardowego rozliczenia prac budowlanych.",
            ]],
            must_redact=[
                "Marka Zielińskiego",
                "Agnieszki Kowalczyk",
                "Piotr Nowak",
                "Krzysztofem Wiśniewskim",
                "ul. Marszałkowska 142/18",
                "00-061",
                "PL 525-234-40-78",
            ],
            must_keep=[
                "PISMO PROCESOWE",
                "prac budowlanych",
            ],
        ),
        BenchmarkDoc(
            name="22_pl_addresses_and_housing",
            kind="digital_pdf",
            pages_lines=[[
                "UMOWA NAJMU LOKALU MIESZKALNEGO",
                "",
                "Wynajmujący: Katarzyna Dąbrowska, PESEL: 85031204519, tel. +48609112233.",
                "E-mail: k.dabrowska@wynajem-demo.pl.",
                "Lokal: al. Jerozolimskie 65/79 oraz adres korespondencyjny os. Przyjaźni 12 lok. 4, 61-805 Poznań.",
                "Biuro administracji: pl. Defilad 1, ul. Św. Marcina 24.",
                "",
                "Czynsz płatny jest przelewem w terminie ustalonym w umowie.",
            ]],
            must_redact=[
                "Katarzyna Dąbrowska",
                "85031204519",
                "+48609112233",
                "k.dabrowska@wynajem-demo.pl",
                "al. Jerozolimskie 65/79",
                "os. Przyjaźni 12 lok. 4",
                "61-805",
                "pl. Defilad 1",
                "ul. Św. Marcina 24",
            ],
            must_keep=[
                "UMOWA NAJMU",
                "Czynsz płatny jest przelewem",
            ],
        ),
        BenchmarkDoc(
            name="23_en_uk_addresses_postcodes",
            kind="digital_pdf",
            pages_lines=[[
                "RESIDENTIAL TENANCY SCHEDULE",
                "",
                "Tenant: Jonathan Smith, email: j.smith@london-estates.co.uk, phone: 020 7946 0192.",
                "Property Address: 221B Baker Street, London, NW1 6XE.",
                "Forwarding Address: 14 High Street, Flat 3B, SW1A 1AA.",
                "Managing Office Postcode: EC2R 8AH.",
                "",
                "Annual boiler inspection is included in the standard maintenance plan.",
            ]],
            must_redact=[
                "Jonathan Smith",
                "j.smith@london-estates.co.uk",
                "020 7946 0192",
                "221B Baker Street",
                "NW1 6XE",
                "14 High Street",
                "SW1A 1AA",
                "EC2R 8AH",
            ],
            must_keep=[
                "RESIDENTIAL TENANCY SCHEDULE",
                "boiler inspection",
            ],
        ),
        BenchmarkDoc(
            name="24_en_us_addresses_phones",
            kind="digital_pdf",
            pages_lines=[[
                "BENEFITS ENROLLMENT RECORD",
                "",
                "Employee: Samantha Hayes, SSN: 456-78-9012.",
                "Home Address: 742 Evergreen Terrace, Apt 4B.",
                "Office Location: 1600 Market Street.",
                "Phones: 212-555-0148 and +1 (312) 555-0177.",
                "",
                "Dental coverage renews automatically at the start of each plan year.",
            ]],
            must_redact=[
                "Samantha Hayes",
                "456-78-9012",
                "742 Evergreen Terrace",
                "1600 Market Street",
                "212-555-0148",
                "+1 (312) 555-0177",
            ],
            must_keep=[
                "BENEFITS ENROLLMENT RECORD",
                "Dental coverage renews",
            ],
        ),
        BenchmarkDoc(
            name="25_pl_scanned_noisy_form",
            kind="scanned_png",
            pages_lines=[[
                "KARTA PRACOWNIKA",
                "",
                "Imię i nazwisko: Łukasz Piotrowski",
                "PESEL: 81021903354",
                "Telefon: 605-444-333",
                "E-mail: l.piotrowski@firma-demo.pl",
                "Adres: ul. Puławska 88/12, 02-603 Warszawa",
                "",
                "Umowa podlega ogólnym przepisom Kodeksu pracy.",
            ]],
            must_redact=[
                "Łukasz Piotrowski",
                "81021903354",
                "605-444-333",
                "l.piotrowski@firma-demo.pl",
                "ul. Puławska 88/12",
                "02-603",
            ],
            must_keep=[
                "Kodeksu pracy",
            ],
        ),
        BenchmarkDoc(
            name="26_en_scanned_multi_page_contract",
            kind="scanned_pdf",
            pages_lines=[
                [
                    "SERVICE AGREEMENT — PAGE 1",
                    "",
                    "Primary Signatory: Benjamin Clark",
                    "Email: ben.clark@apex-demo.co.uk",
                    "Telephone: +44 7700 900654",
                    "",
                    "Annual maintenance fee is invoiced quarterly in advance.",
                ],
                [
                    "SERVICE AGREEMENT — PAGE 2",
                    "",
                    "Settlement IBAN: GB29 NWBK 6016 1331 9268 19",
                    "Backup Contact: claire.evans@apex-demo.co.uk",
                    "This schedule is strictly confidential and not for distribution.",
                    "",
                    "Standard support response times apply during business hours.",
                ],
            ],
            must_redact=[
                "Benjamin Clark",
                "ben.clark@apex-demo.co.uk",
                "+44 7700 900654",
                "GB29 NWBK 6016 1331 9268 19",
                "claire.evans@apex-demo.co.uk",
                "strictly confidential",
            ],
            must_keep=[
                "Annual maintenance fee",
                "business hours",
            ],
        ),
        BenchmarkDoc(
            name="27_pl_multi_page_invoice_and_annex",
            kind="digital_pdf",
            pages_lines=[
                [
                    "FAKTURA VAT NR FV/2026/019",
                    "",
                    "Nabywca: Joanna Mazur, NIP: PL5260250995, REGON: 012100784",
                    "Konto bankowe: 83 1010 1023 0000 2613 9510 0000",
                    "Kwota netto: 12 450,00 PLN, stawka VAT 23%.",
                ],
                [
                    "ZAŁĄCZNIK NR 1 DO FAKTURY",
                    "",
                    "Osoba kontaktowa: Paweł Krawczyk, tel. +48 22 840 12 34",
                    "E-mail rozliczeniowy: p.krawczyk@ksiegowosc-demo.pl",
                    "Szczegółowa specyfikacja dostawy sprzętu biurowego.",
                ],
            ],
            must_redact=[
                "Joanna Mazur",
                "PL5260250995",
                "012100784",
                "83 1010 1023 0000 2613 9510 0000",
                "Paweł Krawczyk",
                "+48 22 840 12 34",
                "p.krawczyk@ksiegowosc-demo.pl",
            ],
            must_keep=[
                "12 450,00 PLN",
                "VAT 23%",
                "sprzętu biurowego",
            ],
        ),
        BenchmarkDoc(
            name="28_pl_medical_discharge_note",
            kind="digital_pdf",
            pages_lines=[[
                "KARTA INFORMACYJNA LECZENIA",
                "",
                "Pacjent: Tomasz Lewandowski, PESEL: 77092108834.",
                "Telefon kontaktowy: 512 345 678.",
                "Adres zamieszkania: ul. Krakowskie Przedmieście 15, 00-071 Warszawa.",
                "",
                "Zalecana dawka 500 mg oraz standardowe nawodnienie organizmu.",
            ]],
            must_redact=[
                "Tomasz Lewandowski",
                "77092108834",
                "512 345 678",
                "ul. Krakowskie Przedmieście 15",
                "00-071",
            ],
            must_keep=[
                "dawka 500 mg",
                "nawodnienie organizmu",
            ],
        ),
        BenchmarkDoc(
            name="29_en_medical_referral",
            kind="digital_pdf",
            pages_lines=[[
                "CLINICAL REFERRAL LETTER",
                "",
                "Referring Physician: Dr. Hannah Brooks",
                "Patient Name: Christopher Hughes, Phone: 415-555-0163",
                "Email: c.hughes@patient-demo.org, Address: 48 Oakwood Avenue.",
                "",
                "Please perform a standard laboratory panel and routine blood pressure check.",
            ]],
            must_redact=[
                "Hannah Brooks",
                "Christopher Hughes",
                "415-555-0163",
                "c.hughes@patient-demo.org",
                "48 Oakwood Avenue",
            ],
            must_keep=[
                "standard laboratory panel",
                "blood pressure",
            ],
        ),
        BenchmarkDoc(
            name="30_pl_bank_statement_formats",
            kind="digital_pdf",
            pages_lines=[[
                "POTWIERDZENIE DANYCH BANKOWYCH",
                "",
                "Posiadacz rachunku: Dorota Kamińska (d.kaminska@bank-demo.pl).",
                "NRB bez spacji: 61109010140000071219812874",
                "IBAN z myślnikami: PL61-1090-1014-0000-0712-1981-2874",
                "Karta służbowa: 5425 2334 3010 9903",
                "",
                "Opłata za prowadzenie rachunku zgodnie z tabelą prowizji.",
            ]],
            must_redact=[
                "Dorota Kamińska",
                "d.kaminska@bank-demo.pl",
                "61109010140000071219812874",
                "PL61-1090-1014-0000-0712-1981-2874",
                "5425 2334 3010 9903",
            ],
            must_keep=[
                "tabelą prowizji",
            ],
        ),
        BenchmarkDoc(
            name="31_en_it_incident_log",
            kind="digital_pdf",
            pages_lines=[[
                "SECURITY INCIDENT TICKET",
                "",
                "Reported By: Marcus Webb (m.webb@secops-demo.net, +1 650 555 0144).",
                "Source Host IP: 192.168.14.88, Relay IP: 10.42.199.7.",
                "",
                "Gateway returned HTTP 502 error over TLS 1.3 certificate on port 443.",
            ]],
            must_redact=[
                "Marcus Webb",
                "m.webb@secops-demo.net",
                "+1 650 555 0144",
                "192.168.14.88",
                "10.42.199.7",
            ],
            must_keep=[
                "HTTP 502 error",
                "TLS 1.3",
                "port 443",
            ],
        ),
        BenchmarkDoc(
            name="32_pl_legal_clauses_zero_pii",
            kind="digital_pdf",
            pages_lines=[[
                "OGÓLNE WARUNKI UMOWY",
                "",
                "Niniejsze postanowienia stosuje się zgodnie z przepisami Kodeksu cywilnego (art. 471 k.c.).",
                "Przetwarzanie danych odbywa się na podstawie rozporządzenia RODO.",
                "Spółka z ograniczoną odpowiedzialnością stosuje standardową stawkę VAT 23%.",
                "Faktury wystawiane są w walucie PLN zgodnie z § 4 ust. 2 regulaminu.",
            ]],
            must_redact=[],
            must_keep=[
                "Kodeksu cywilnego",
                "art. 471",
                "RODO",
                "VAT 23%",
            ],
        ),
        BenchmarkDoc(
            name="33_en_legal_clauses_zero_pii",
            kind="digital_pdf",
            pages_lines=[[
                "GENERAL TERMS AND CONDITIONS",
                "",
                "All technical controls align with GDPR and ISO/IEC 27001 frameworks.",
                "Section 4.2 outlines standard force majeure exclusions and governing law.",
                "Service credits apply automatically after verified downtime incidents.",
            ]],
            must_redact=[],
            must_keep=[
                "GDPR",
                "ISO/IEC 27001",
                "Section 4.2",
                "force majeure",
            ],
        ),
        BenchmarkDoc(
            name="34_pl_ocr_spaces_and_diacritics",
            kind="scanned_png",
            pages_lines=[[
                "NOTATKA ZE SPOTKANIA",
                "",
                "Rozmowca: Pan Andrzej Kowalczyk",
                "PESEL: 69011502216",
                "Telefon: 608 999 111",
                "E-mail: a.kowalczyk@biuro-demo.pl",
                "Adres: ul. Swietokrzyska 30, 00-116 Warszawa",
                "",
                "Zwykle dostawy materialow biurowych realizowane sa w piatki.",
            ]],
            must_redact=[
                "Andrzej Kowalczyk",
                "69011502216",
                "608 999 111",
                "a.kowalczyk@biuro-demo.pl",
                "ul. Swietokrzyska 30",
                "00-116",
            ],
            must_keep=[
                "materialow biurowych",
            ],
        ),
        BenchmarkDoc(
            name="35_en_ocr_rotated_receipt",
            kind="scanned_png",
            rotate_deg=1.5,
            pages_lines=[[
                "CUSTOMER SERVICE RECEIPT",
                "",
                "Customer: Victoria Morales",
                "Email: v.morales@client-demo.com",
                "Mobile: +44 7700 900881",
                "Card Used: 4111 1111 1111 1111",
                "",
                "Standard warranty terms cover hardware defects.",
            ]],
            must_redact=[
                "Victoria Morales",
                "v.morales@client-demo.com",
                "+44 7700 900881",
                "4111 1111 1111 1111",
            ],
            must_keep=[
                "warranty terms",
            ],
        ),
        BenchmarkDoc(
            name="36_pl_hr_payroll_confidential",
            kind="digital_pdf",
            pages_lines=[[
                "NOTATKA KADROWA",
                "",
                "Pracownik: Katarzyna Jabłońska, PESEL: 91040805421, tel. 501-888-222.",
                "Adres: ul. Mokotowska 49/6, 00-542 Warszawa.",
                "",
                "Klient zagroził złożeniem skargi do organu nadzorczego w sprawie sporu.",
                "Urlop wypoczynkowy udzielany jest zgodnie z ogólnym harmonogramem.",
            ]],
            must_redact=[
                "Katarzyna Jabłońska",
                "91040805421",
                "501-888-222",
                "ul. Mokotowska 49/6",
                "00-542",
                "organu nadzorczego",
            ],
            must_keep=[
                "Urlop wypoczynkowy",
            ],
        ),
        BenchmarkDoc(
            name="37_en_whistleblower_semantic",
            kind="digital_pdf",
            pages_lines=[[
                "COMPLIANCE ESCALATION MEMO",
                "",
                "Lead Auditor: Robert Davies (r.davies@audit-demo.co.uk).",
                "",
                "The client threatened to take legal action and file a regulatory complaint.",
                "Quarterly inventory checks were completed on schedule.",
            ]],
            must_redact=[
                "Robert Davies",
                "r.davies@audit-demo.co.uk",
                "regulatory complaint",
            ],
            must_keep=[
                "Quarterly inventory checks",
            ],
        ),
        BenchmarkDoc(
            name="38_pl_bilingual_executive_bio",
            kind="digital_pdf",
            pages_lines=[[
                "BOARD CONTACT SUMMARY / KONTAKTY ZARZĄDU",
                "",
                "Członek Zarządu: Paweł Kamiński, p.kaminski@zarzad-demo.pl, +48 660 123 987.",
                "Managing Director: Sarah Mitchell, s.mitchell@board-demo.com, +44 20 7946 0321.",
                "",
                "Annual operational review covers warehouse capacity and fleet utilization.",
            ]],
            must_redact=[
                "Paweł Kamiński",
                "p.kaminski@zarzad-demo.pl",
                "+48 660 123 987",
                "Sarah Mitchell",
                "s.mitchell@board-demo.com",
                "+44 20 7946 0321",
            ],
            must_keep=[
                "warehouse capacity",
            ],
        ),
        BenchmarkDoc(
            name="39_pl_nip_regon_dowod_variants",
            kind="digital_pdf",
            pages_lines=[[
                "REJESTR DANYCH IDENTYFIKACYJNYCH",
                "",
                "NIP bez myślników: PL 5252344078 oraz z myślnikami: 525-234-40-78.",
                "Numer REGON: 012100784, PESEL: 44051401458.",
                "Seria i numer dowodu osobistego: ABA300000.",
                "",
                "Dokument archiwizowany jest w repozytorium działu operacyjnego.",
            ]],
            must_redact=[
                "PL 5252344078",
                "525-234-40-78",
                "012100784",
                "44051401458",
                "ABA300000",
            ],
            must_keep=[
                "działu operacyjnego",
            ],
        ),
        BenchmarkDoc(
            name="40_en_us_international_phones_mix",
            kind="digital_pdf",
            pages_lines=[[
                "INTERNATIONAL DESK CONTACTS",
                "",
                "New York Desk: 212-555-0194 | Boston Desk: (617) 555-0133",
                "Berlin Office: +49 30 901820 | Paris Office: +33 1 42 68 53 00",
                "Warsaw Emergency: 0048 509 876 543",
                "",
                "Order #ORD-99412 for Model X-200 passed quality inspection.",
            ]],
            must_redact=[
                "212-555-0194",
                "(617) 555-0133",
                "+49 30 901820",
                "+33 1 42 68 53 00",
                "0048 509 876 543",
            ],
            must_keep=[
                "Order #ORD-99412",
                "Model X-200",
            ],
        ),
        # ===================================================================
        # DOCS 41-48: POLISH COURT & PROSECUTOR CASE NUMBERS (SYGNATURA SPRAWY)
        # ===================================================================
        BenchmarkDoc(
            name="41_pl_court_civil_lawsuit",
            kind="digital_pdf",
            pages_lines=[[
                "POZEW O ZAPŁATĘ",
                "Sygn. akt: I C 1234/24",
                "",
                "Powód: Tomasz Zieliński, PESEL 82041502315, zam. ul. Długa 14/3, 31-147 Kraków",
                "Pozwany: Delta Budownictwo Sp. z o.o., NIP 5261040828, KRS 0000123456",
                "",
                "Na podstawie art. 415 k.c. oraz art. 129 § 1 k.p.c. wnoszę o zasądzenie 1/2 kosztów.",
                "Uzasadnienie: Kwota roszczenia wynosi 18 500,00 PLN zgodnie z Załącznikiem nr 1.",
            ]],
            must_redact=[
                "I C 1234/24",
                "Tomasz Zieliński",
                "82041502315",
                "ul. Długa 14/3",
                "Delta Budownictwo Sp. z o.o.",
                "5261040828",
                "0000123456",
            ],
            must_keep=[
                "POZEW O ZAPŁATĘ",
                "art. 415 k.c.",
                "1/2 kosztów",
                "Uzasadnienie",
                "18 500,00 PLN",
            ],
        ),
        BenchmarkDoc(
            name="42_pl_court_commercial_krs_and_sn",
            kind="digital_pdf",
            pages_lines=[[
                "POSTANOWIENIE SĄDU",
                "Sygnatura akt: III 2 GC 45/25 oraz sprawa rejestrowa I Ns-Rej. KRS 128/24",
                "W związku z uchwałą Sądu Najwyższego sygn. I KZP 17/22 oraz wyrokiem II CSKP 410/22.",
                "",
                "Pełnomocnik: adw. Agnieszka Kamińska, tel. +48 602 888 999, biuro@kaminska-lex.pl",
                "Pouczenie: Zgodnie z Dz. U. z 2024 r. poz. 1061 zażalenie przysługuje w terminie 7 dni.",
            ]],
            must_redact=[
                "III 2 GC 45/25",
                "I Ns-Rej. KRS 128/24",
                "I KZP 17/22",
                "II CSKP 410/22",
                "Agnieszka Kamińska",
                "+48 602 888 999",
                "biuro@kaminska-lex.pl",
            ],
            must_keep=[
                "POSTANOWIENIE SĄDU",
                "Pouczenie",
                "Dz. U. z 2024 r. poz. 1061",
                "terminie 7 dni",
            ],
        ),
        BenchmarkDoc(
            name="43_pl_admin_court_wsa_nsa",
            kind="digital_pdf",
            pages_lines=[[
                "SKARGA KASACYJNA",
                "Sygn. akt WSA: II SA/Wa 1842/24",
                "Poprzednie orzeczenie NSA: I FSK 20/04 oraz III OSK 512/23",
                "",
                "Skarżący: Marek Lewandowski, ul. Słoneczna 9, 80-299 Gdańsk",
                "Podstawę prawną stanowią przepisy Ordynacji podatkowej oraz rozdział 3/4 ustawy.",
            ]],
            must_redact=[
                "II SA/Wa 1842/24",
                "I FSK 20/04",
                "III OSK 512/23",
                "Marek Lewandowski",
                "ul. Słoneczna 9",
            ],
            must_keep=[
                "SKARGA KASACYJNA",
                "Ordynacji podatkowej",
                "3/4 ustawy",
            ],
        ),
        BenchmarkDoc(
            name="44_pl_prosecutor_and_bailiff",
            kind="digital_pdf",
            pages_lines=[[
                "ZAWIADOMIENIE O WSZCZĘCIU POSTĘPOWANIA",
                "Sygnatura sprawy: 4102-1. Ds. 55.2021",
                "Akta powiązane: PR 1 Ds. 123.2024 oraz egzekucja komornicza Km 890/24",
                "",
                "Pokrzywdzony: Paweł Wójcik, e-mail: p.wojcik@poczta-demo.pl",
                "Postępowanie prowadzone jest na podstawie przepisów Kodeksu postępowania karnego.",
            ]],
            must_redact=[
                "4102-1. Ds. 55.2021",
                "PR 1 Ds. 123.2024",
                "Km 890/24",
                "Paweł Wójcik",
                "p.wojcik@poczta-demo.pl",
            ],
            must_keep=[
                "ZAWIADOMIENIE O WSZCZĘCIU POSTĘPOWANIA",
                "Kodeksu postępowania karnego",
            ],
        ),
        BenchmarkDoc(
            name="45_pl_court_scanned_ocr_case_id",
            kind="scanned_pdf",
            pages_lines=[[
                "PROTOKÓŁ ROZPRAWY",
                "Sygn. akt: IV Pa 78/25",
                "Sprawa z powództwa: Joanna Dąbrowska",
                "Przeciwko: Nordik Logistyka S.A.",
                "Strona 1 z 2 — Protokół sporządzono bez uwag.",
            ]],
            must_redact=[
                "IV Pa 78/25",
                "Joanna Dąbrowska",
                "Nordik Logistyka S.A.",
            ],
            must_keep=[
                "PROTOKÓŁ ROZPRAWY",
                "Strona 1 z 2",
            ],
        ),
        BenchmarkDoc(
            name="46_pl_court_ocr_typo_case_id",
            kind="digital_pdf",
            pages_lines=[[
                "WEZWANIE NA TERMIN",
                "Sygn. akt: 1 C 412 / 25",
                "Sygnatura sprawy: ll GC 88/24",
                "Wezwany świadek: Michał Kaczmarek, tel. 609 333 444",
                "Należy stawić się osobiście w sali rozpraw nr 12.",
            ]],
            must_redact=[
                "1 C 412 / 25",
                "ll GC 88/24",
                "Michał Kaczmarek",
                "609 333 444",
            ],
            must_keep=[
                "WEZWANIE NA TERMIN",
                "sali rozpraw nr 12",
            ],
        ),
        BenchmarkDoc(
            name="47_pl_multipage_coref_lawsuit",
            kind="digital_pdf",
            pages_lines=[
                [
                    "ODPOWIEDŹ NA POZEW",
                    "Sygn. akt: VII AGa 512/23",
                    "Pozwany: Krzysztof Mazur reprezentowany przez pełnomocnika.",
                    "Uzasadnienie merytoryczne zostało podzielone na trzy sekcje.",
                ],
                [
                    "Ciąg dalszy uzasadnienia — Strona 2 z 2",
                    "W dniu rozprawy Mazur przedstawił dokumenty rozliczeniowe.",
                    "Wnosimy o oddalenie powództwa w całości oraz zasądzenie kosztów procesu.",
                ],
            ],
            must_redact=[
                "VII AGa 512/23",
                "Krzysztof Mazur",
                "Mazur",
            ],
            must_keep=[
                "ODPOWIEDŹ NA POZEW",
                "Strona 2 z 2",
                "oddalenie powództwa w całości",
            ],
        ),
        BenchmarkDoc(
            name="48_pl_utility_bill_with_energy_bait",
            kind="digital_pdf",
            pages_lines=[[
                "FAKTURA ZA ENERGIĘ ELEKTRYCZNĄ",
                "Taryfa G11 — Rozliczenie roczne energii czynnej i opłaty dystrybucyjnej",
                "",
                "Odbiorca: Ewa Szymańska, ul. Lipowa 22/7, 50-120 Wrocław",
                "Numer konta do wpłaty: PL61 1090 1014 0000 0712 1981 2874",
                "Telefon kontaktowy: +48 71 345 67 89",
                "",
                "Zużycie: 1 240 kWh. Energia czynna całodobowa oraz opłata sieciowa zmienna.",
                "Moc umowna: 12 kW. Licznik dwutaryfowy — odczyt zdalny.",
            ]],
            must_redact=[
                "Ewa Szymańska",
                "ul. Lipowa 22/7",
                "PL61 1090 1014 0000 0712 1981 2874",
                "+48 71 345 67 89",
            ],
            must_keep=[
                "Taryfa G11",
                "Energia czynna całodobowa",
                "Moc umowna: 12 kW",
                "Licznik dwutaryfowy",
            ],
        ),
        # ===================================================================
        # DOCS 49-58: ZERO-PII HEAVY FALSE-POSITIVE BAIT CORPUS (MUST BE 0 HITS!)
        # ===================================================================
        BenchmarkDoc(
            name="49_pl_invoice_headers_zero_pii",
            kind="digital_pdf",
            pages_lines=[[
                "FAKTURA VAT — ZESTAWIENIE POZYCJI",
                "Lp. | Nazwa towaru lub usługi | Jednostka | Ilość | Cena netto | Stawka VAT | Wartość brutto",
                "1 | Usługa doradcza standardowa | szt. | 2 | 1 000,00 PLN | 23% | 2 460,00 PLN",
                "Razem do zapłaty: 2 460,00 PLN (słownie: dwa tysiące czterysta sześćdziesiąt złotych).",
                "Sposób zapłaty: Przelew bankowy. Termin płatności: 14 dni od daty wystawienia.",
                "Data wystawienia | Data sprzedaży | Uwagi | Podpis osoby upoważnionej do odbioru",
            ]],
            must_redact=[],
            must_keep=[
                "FAKTURA VAT",
                "Wartość brutto",
                "Przelew bankowy",
                "Termin płatności",
            ],
        ),
        BenchmarkDoc(
            name="50_pl_court_boilerplate_zero_pii",
            kind="digital_pdf",
            pages_lines=[[
                "POUCZENIE PROCESOWE — POSTANOWIENIA OGÓLNE",
                "Zgodnie z przepisami Kodeksu postępowania cywilnego oraz Kodeksu cywilnego",
                "strony postępowania (Powód, Pozwany, Pełnomocnik, Świadek, Biegły) mają obowiązek",
                "przedstawiać dowody zgodnie z art. 98 § 1 k.p.c. oraz art. 415 k.c.",
                "Załącznik nr 1 stanowi wzór wniosku o uzasadnienie orzeczenia.",
                "Ustawa z dnia publikacji w Dzienniku Ustaw poz. 1061. Strona 1 z 4.",
            ]],
            must_redact=[],
            must_keep=[
                "Kodeksu postępowania cywilnego",
                "Powód, Pozwany, Pełnomocnik",
                "art. 98 § 1 k.p.c.",
                "Strona 1 z 4",
            ],
        ),
        BenchmarkDoc(
            name="51_pl_utility_tariff_zero_pii",
            kind="digital_pdf",
            pages_lines=[[
                "TARYFA DLA ENERGII ELEKTRYCZNEJ — INFORMACJA OGÓLNA",
                "Grupa taryfowa G11 oraz G12: Strefa dzienna i Strefa nocna.",
                "Energia elektryczna czynna rozliczana jest według stawek netto i brutto.",
                "Opłata dystrybucyjna stała, opłata jakościowa, opłata OZE oraz opłata mocowa.",
                "Faktura prognozowa oraz Rozliczenie roczne na podstawie odczytu licznika.",
                "Moc umowna określona w warunkach przyłączenia dla gospodarstw domowych.",
            ]],
            must_redact=[],
            must_keep=[
                "Energia elektryczna czynna",
                "Strefa dzienna",
                "Opłata dystrybucyjna stała",
                "Faktura prognozowa",
            ],
        ),
        BenchmarkDoc(
            name="52_pl_hr_regulations_zero_pii",
            kind="digital_pdf",
            pages_lines=[[
                "REGULAMIN PRACY I WYNAGRADZANIA",
                "Rozdział I. Postanowienia ogólne i Czas pracy.",
                "Pracownikowi przysługuje Urlop wypoczynkowy zgodnie z Kodeksem pracy.",
                "Wynagrodzenie zasadnicze wypłacane jest raz w miesiącu z dołu.",
                "Bezpieczeństwo i Higiena Pracy (BHP) obowiązuje na wszystkich stanowiskach.",
                "Składki na ubezpieczenia społeczne regulują odrębne przepisy ZUS oraz NFZ.",
            ]],
            must_redact=[],
            must_keep=[
                "REGULAMIN PRACY",
                "Urlop wypoczynkowy",
                "Wynagrodzenie zasadnicze",
                "ZUS oraz NFZ",
            ],
        ),
        BenchmarkDoc(
            name="53_pl_medical_guidelines_zero_pii",
            kind="digital_pdf",
            pages_lines=[[
                "ZALECENIA PO ZABIEGU — INSTRUKCJA OGÓLNA",
                "Rozpoznanie wstępne wymaga regularnej kontroli parametrów życiowych.",
                "Dawkowanie podstawowe: Paracetamol 500 mg co 8 godzin w razie bólu.",
                "Alternatywnie Ibuprofen 400 mg po posiłku, maksymalnie 3 razy na dobę.",
                "Badanie kontrolne oraz pomiar ciśnienia tętniczego po upływie 14 dni.",
                "Karta wypisowa i Wynik badania do wglądu podczas wizyty kontrolnej.",
            ]],
            must_redact=[],
            must_keep=[
                "ZALECENIA PO ZABIEGU",
                "Paracetamol 500 mg",
                "Ibuprofen 400 mg",
                "Badanie kontrolne",
            ],
        ),
        BenchmarkDoc(
            name="54_en_saas_terms_zero_pii",
            kind="digital_pdf",
            pages_lines=[[
                "STANDARD TERMS AND CONDITIONS",
                "Section 1. Definitions, Scope, and Deliverables.",
                "Section 2. Intellectual Property, Confidential Information, and License Grant.",
                "Section 3. Indemnification, Limitation of Liability, and Force Majeure.",
                "Section 4. Governing Law, Arbitration, Severability, and Counterparts.",
                "Exhibit A: Statement of Work, Milestones, and Service Level Objectives.",
            ]],
            must_redact=[],
            must_keep=[
                "STANDARD TERMS AND CONDITIONS",
                "Intellectual Property",
                "Force Majeure",
                "Limitation of Liability",
                "Statement of Work",
            ],
        ),
        BenchmarkDoc(
            name="55_en_invoice_table_zero_pii",
            kind="digital_pdf",
            pages_lines=[[
                "COMMERCIAL INVOICE TEMPLATE",
                "Item | Description | Qty | Unit Price | Tax Rate | Line Total",
                "1 | Annual Maintenance Subscription | 1 | 500.00 USD | 0% | 500.00 USD",
                "Subtotal: 500.00 USD | Tax: 0.00 USD | Total Due: 500.00 USD",
                "Payment Terms: Net 30 Days. Shipping Method: Standard Freight.",
                "Packing Slip and Purchase Order reference attached on Page 1 of 1.",
            ]],
            must_redact=[],
            must_keep=[
                "COMMERCIAL INVOICE TEMPLATE",
                "Unit Price",
                "Net 30 Days",
                "Standard Freight",
                "Purchase Order",
            ],
        ),
        BenchmarkDoc(
            name="56_en_tech_architecture_zero_pii",
            kind="digital_pdf",
            pages_lines=[[
                "SYSTEM ARCHITECTURE SPECIFICATION",
                "Primary components: Load Balancer, REST API Gateway, and Relational Database.",
                "Caching layer runs in-memory with automated nightly snapshots and Backup Schedule.",
                "Security controls: TLS 1.3 encryption, Firewall Rules, and SSL Certificate rotation.",
                "Disaster Recovery objectives and Release Notes are reviewed quarterly.",
            ]],
            must_redact=[],
            must_keep=[
                "SYSTEM ARCHITECTURE SPECIFICATION",
                "Load Balancer",
                "Firewall Rules",
                "Disaster Recovery",
                "Release Notes",
            ],
        ),
        BenchmarkDoc(
            name="57_pl_scanned_blank_form_zero_pii",
            kind="scanned_pdf",
            pages_lines=[[
                "FORMULARZ WNIOSKU — WZÓR",
                "Imię i nazwisko:",
                "Adres zamieszkania:",
                "Numer PESEL:",
                "Telefon kontaktowy:",
                "Podpis wnioskodawcy:",
                "Załączniki i Uwagi dodatkowe:",
            ]],
            must_redact=[],
            must_keep=[
                "FORMULARZ WNIOSKU",
                "Imię i nazwisko",
                "Podpis wnioskodawcy",
            ],
        ),
        BenchmarkDoc(
            name="58_en_scanned_blank_form_zero_pii",
            kind="scanned_pdf",
            pages_lines=[[
                "CUSTOMER ONBOARDING FORM",
                "Full Name:",
                "Billing Address:",
                "Account Number:",
                "Authorized Signature:",
                "Standard Terms and Conditions — Appendix B — Page 1 of 3",
            ]],
            must_redact=[],
            must_keep=[
                "CUSTOMER ONBOARDING FORM",
                "Authorized Signature",
                "Appendix B",
            ],
        ),
        # ===================================================================
        # DOCS 59-70: MIXED REAL-WORLD STRESS, HYPHENATION, SCANS & BILINGUAL
        # ===================================================================
        BenchmarkDoc(
            name="59_pl_hyphenated_linebreaks",
            kind="digital_pdf",
            pages_lines=[[
                "NOTATKA ZE SPOTKANIA",
                "Osoba odpowiedzialna: Katarzyna Wiś-\nniewska, kontakt: k.wisniewska@doradztwo-\ndemo.pl",
                "Numer telefonu bezpośredniego: +48 501 222 333.",
                "Spotkanie dotyczyło harmonogramu wdrożenia i wymagań technicznych.",
            ]],
            must_redact=[
                "k.wisniewska@doradztwo",
                "+48 501 222 333",
            ],
            must_keep=[
                "NOTATKA ZE SPOTKANIA",
                "harmonogramu wdrożenia",
            ],
        ),
        BenchmarkDoc(
            name="60_pl_law_firm_engagement_letter",
            kind="digital_pdf",
            pages_lines=[[
                "UMOWA O ŚWIADCZENIE USŁUG PRAWNYCH",
                "Zawarta pomiędzy: Kancelaria Prawna Nowak i Wspólnicy Sp. k., NIP 5252344078, KRS 0000445566",
                "reprezentowaną przez radcę prawnego: dr hab. Adam Piotrowski",
                "a Klientem: Vektor Przemysł S.A., ul. Przemysłowa 40, 40-020 Katowice.",
                "Dotyczy sprawy sądowej o sygn. akt: X GC 901/24.",
                "Wynagrodzenie godzinowe rozliczane jest na podstawie zestawienia czynności (Netto + 23% VAT).",
            ]],
            must_redact=[
                "Kancelaria Prawna Nowak i Wspólnicy Sp. k.",
                "5252344078",
                "0000445566",
                "Adam Piotrowski",
                "Vektor Przemysł S.A.",
                "ul. Przemysłowa 40",
                "X GC 901/24",
            ],
            must_keep=[
                "UMOWA O ŚWIADCZENIE USŁUG PRAWNYCH",
                "Wynagrodzenie godzinowe",
                "23% VAT",
            ],
        ),
        BenchmarkDoc(
            name="61_en_legal_dispute_bilingual_parties",
            kind="digital_pdf",
            pages_lines=[[
                "ARBITRATION NOTICE",
                "Section 1. Parties and Counsel",
                "Claimant: Horizon Manufacturing Ltd., represented by Jonathan Brooks (j.brooks@horizon-law.co.uk).",
                "Respondent: Baltic Energy Solutions Sp. z o.o., contact phone +48 22 654 32 10.",
                "Section 2. Relief Sought and Standard Procedural Timetable.",
                "Governing Law: Arbitration Rules and Limitation of Liability provisions apply.",
            ]],
            must_redact=[
                "Horizon Manufacturing Ltd.",
                "Jonathan Brooks",
                "j.brooks@horizon-law.co.uk",
                "Baltic Energy Solutions Sp. z o.o.",
                "+48 22 654 32 10",
            ],
            must_keep=[
                "ARBITRATION NOTICE",
                "Limitation of Liability",
                "Standard Procedural Timetable",
            ],
        ),
        BenchmarkDoc(
            name="62_pl_scanned_medical_referral",
            kind="scanned_pdf",
            pages_lines=[[
                "SKIEROWANIE NA BADANIE",
                "Pacjent: Magdalena Grabowska",
                "PESEL: 91032204826",
                "Adres: ul. Kwiatowa 5, 61-881 Poznań",
                "Zalecenia: Badanie kontrolne oraz pomiar ciśnienia tętniczego.",
            ]],
            must_redact=[
                "Magdalena Grabowska",
                "91032204826",
                "ul. Kwiatowa 5",
            ],
            must_keep=[
                "SKIEROWANIE NA BADANIE",
                "Badanie kontrolne",
            ],
        ),
        BenchmarkDoc(
            name="63_en_scanned_hr_termination",
            kind="scanned_png",
            pages_lines=[[
                "SEPARATION NOTICE",
                "Employee Name: Benjamin Hughes",
                "Personal Email: b.hughes@personal-mail.org",
                "Mobile: +44 7911 123456",
                "Standard equipment return instructions are listed in Appendix A.",
            ]],
            must_redact=[
                "Benjamin Hughes",
                "b.hughes@personal-mail.org",
                "+44 7911 123456",
            ],
            must_keep=[
                "SEPARATION NOTICE",
                "Appendix A",
            ],
        ),
        BenchmarkDoc(
            name="64_pl_scanned_court_summons_rotated",
            kind="scanned_png",
            rotate_deg=1.5,
            pages_lines=[[
                "WEZWANIE SĄDOWE",
                "Sygn. akt: II K 315/24",
                "Świadek: Łukasz Pawłowski",
                "Telefon: +48 660 777 888",
                "Pouczenie o kosztach podróży — Załącznik nr 2.",
            ]],
            must_redact=[
                "II K 315/24",
                "Łukasz Pawłowski",
                "+48 660 777 888",
            ],
            must_keep=[
                "WEZWANIE",
                "kosztach",
            ],
        ),
        BenchmarkDoc(
            name="65_pl_real_estate_lease_scanned",
            kind="scanned_pdf",
            pages_lines=[[
                "UMOWA NAJMU LOKALU",
                "Wynajmujący: Robert Krawczyk, dowód osobisty ABA 300000",
                "Najemca: Natalia Dudek, e-mail: natalia.dudek@example.pl",
                "Przedmiot najmu: lokal przy ul. Ogrodowa 18/4, 90-001 Łódź",
                "Czynsz miesięczny: 3 200,00 PLN płatny przelewem do 10 dnia miesiąca.",
            ]],
            must_redact=[
                "Robert Krawczyk",
                "ABA 300000",
                "Natalia Dudek",
                "natalia.dudek@example.pl",
                "ul. Ogrodowa 18/4",
            ],
            must_keep=[
                "UMOWA NAJMU LOKALU",
                "3 200,00 PLN",
            ],
        ),
        BenchmarkDoc(
            name="66_en_insurance_claim_multipage",
            kind="digital_pdf",
            pages_lines=[
                [
                    "INSURANCE CLAIM REPORT",
                    "Policyholder: Claire Henderson, phone (312) 555-0198, email claire.henderson@demo.net",
                    "Property Address: 742 Evergreen Terrace, Chicago",
                    "Section 1. Incident Summary and Standard Policy Coverage.",
                ],
                [
                    "Page 2 of 2 — Claim Assessment Notes",
                    "Following inspection, Henderson submitted repair estimates from contractors.",
                    "Deductible and Standard Terms apply per Section 4.",
                ],
            ],
            must_redact=[
                "Claire Henderson",
                "(312) 555-0198",
                "claire.henderson@demo.net",
                "742 Evergreen Terrace",
                "Henderson",
            ],
            must_keep=[
                "INSURANCE CLAIM REPORT",
                "Standard Policy Coverage",
                "Page 2 of 2",
            ],
        ),
        BenchmarkDoc(
            name="67_pl_accounting_invoice_dense_table",
            kind="digital_pdf",
            pages_lines=[[
                "FAKTURA VAT nr FV/2026/11/042",
                "Sprzedawca: Alfa Konsulting Sp. z o.o. | NIP: 5213017228 | REGON: 140182840",
                "Nabywca: Grzegorz Jankowski | ul. Leśna 3, 20-001 Lublin | tel. 505 404 303",
                "Lp. | Opis | Ilość | Netto | VAT | Brutto",
                "1 | Audyt finansowy | 1 | 6 000,00 PLN | 23% | 7 380,00 PLN",
                "Razem do zapłaty: 7 380,00 PLN. Przelew bankowy w terminie 14 dni.",
            ]],
            must_redact=[
                "Alfa Konsulting Sp. z o.o.",
                "5213017228",
                "140182840",
                "Grzegorz Jankowski",
                "ul. Leśna 3",
                "505 404 303",
            ],
            must_keep=[
                "FAKTURA VAT",
                "Audyt finansowy",
                "7 380,00 PLN",
                "Przelew bankowy",
            ],
        ),
        BenchmarkDoc(
            name="68_en_uk_tenancy_postcode_and_bank",
            kind="digital_pdf",
            pages_lines=[[
                "RESIDENTIAL TENANCY SCHEDULE",
                "Tenant: Oliver Bennett, email o.bennett@uk-mail.co.uk, phone +44 7700 900123",
                "Premises: 18 Kensington Road, SW1A 1AA, London",
                "Landlord Company: Thames Property Holdings Ltd.",
                "Monthly rent payable via bank transfer; Standard Terms and Maintenance Clauses apply.",
            ]],
            must_redact=[
                "Oliver Bennett",
                "o.bennett@uk-mail.co.uk",
                "+44 7700 900123",
                "18 Kensington Road",
                "SW1A 1AA",
                "Thames Property Holdings Ltd.",
            ],
            must_keep=[
                "RESIDENTIAL TENANCY SCHEDULE",
                "Standard Terms",
            ],
        ),
        BenchmarkDoc(
            name="69_pl_criminal_appeal_multiple_cases",
            kind="digital_pdf",
            pages_lines=[[
                "APELACJA OBROŃCY",
                "Sygn. akt: II AKa 144/24 (poprzednio III K 72/23)",
                "Oskarżony: Dawid Król, PESEL 85071203511",
                "Obrońca: r.pr. Karolina Wieczorek, kontakt@wieczorek-kancelaria.pl",
                "Zarzuty naruszenia przepisów postępowania oraz wniosek o zmianę wyroku.",
            ]],
            must_redact=[
                "II AKa 144/24",
                "III K 72/23",
                "Dawid Król",
                "85071203511",
                "Karolina Wieczorek",
                "kontakt@wieczorek-kancelaria.pl",
            ],
            must_keep=[
                "APELACJA OBROŃCY",
                "wniosek o zmianę wyroku",
            ],
        ),
        BenchmarkDoc(
            name="70_pl_en_mixed_audit_report",
            kind="digital_pdf",
            pages_lines=[[
                "QUARTERLY COMPLIANCE SUMMARY / PODSUMOWANIE KWARTALNE",
                "Lead Auditor: Sophia Clark (s.clark@global-audit.com, +1-415-555-0182)",
                "Polish Liaison: Piotr Kowalczyk (+48 601 999 111)",
                "Reviewed Entity: Vistula Tech Sp. z o.o., KRS 0000654321",
                "All Backup Schedules, Firewall Rules, and Standard Operating Procedures passed review.",
                "Uwagi końcowe: Brak zastrzeżeń formalnych. Załącznik nr 1 zawiera zestawienie zbiorcze.",
            ]],
            must_redact=[
                "Sophia Clark",
                "s.clark@global-audit.com",
                "+1-415-555-0182",
                "Piotr Kowalczyk",
                "+48 601 999 111",
                "Vistula Tech Sp. z o.o.",
                "0000654321",
            ],
            must_keep=[
                "QUARTERLY COMPLIANCE SUMMARY",
                "PODSUMOWANIE KWARTALNE",
                "Firewall Rules",
                "Załącznik nr 1",
            ],
        ),
    ]


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", _fold_diacritics_same_length(s)).casefold().strip()


def run_benchmark() -> tuple[float, float, list[str], list[str]]:
    policy = load_default_policy()
    # Enable the semantic dispute rule too so we benchmark semantic matching alongside PII & phrases!
    for r in policy.sentence_rules:
        if r.mode == RuleMatchMode.SEMANTIC:
            r.enabled = True
            r.threshold = 0.58

    corpus = build_benchmark_corpus()
    tmp = Path(tempfile.mkdtemp(prefix="ocr_bench_"))
    pipeline = AnonymizerPipeline(feedback_store_path=tmp / "empty_rl.json")

    total_must_redact = 0
    caught_must_redact = 0
    total_must_keep = 0
    preserved_must_keep = 0
    zero_pii_docs = 0
    zero_pii_clean_docs = 0
    zero_pii_total_chars = 0
    zero_pii_kept_chars = 0
    misses: list[str] = []
    false_positives: list[str] = []

    for spec in corpus:
        in_path = _render_doc(spec, tmp)
        analysis = pipeline.analyze_document(in_path, policy)

        # Build anonymized text representation across all pages from approved matches.
        from app.core.exporter_text import anonymize_text_with_tokens

        by_page: dict[int, list] = {}
        for m in analysis.matches:
            by_page.setdefault(m.page_index, []).append(m)

        raw_all = "\n".join(p.text for p in analysis.pages)
        anon_all = "\n".join(
            anonymize_text_with_tokens(p.text, by_page.get(p.page_index, []))
            for p in analysis.pages
        )

        norm_anon = _norm(anon_all)
        norm_raw = _norm(raw_all)

        for target in spec.must_redact:
            total_must_redact += 1
            nt = _norm(target)
            # Check both exact substring removal AND partial survival (e.g., half a phone number left behind!).
            survived = nt in norm_anon
            # Also check if a phone/ID was only PARTIALLY redacted (e.g. >4 consecutive digits of it survived)
            partial_leak = False
            digits = re.sub(r"\D", "", nt)
            if not survived and len(digits) >= 7:
                # Check if >= 5 consecutive digits from the target remain in anonymized text
                anon_digits_runs = re.findall(r"\d{4,}", anon_all)
                for run in anon_digits_runs:
                    if run in digits:
                        partial_leak = True
                        break

            if survived or partial_leak:
                reason = "PARTIAL LEAK" if partial_leak else "MISSED"
                if nt not in norm_raw:
                    reason += " (OCR text mismatch)"
                misses.append(f"[{spec.name}] {reason}: {target!r}")
            else:
                caught_must_redact += 1

        for keep in spec.must_keep:
            total_must_keep += 1
            nk = _norm(keep)
            if nk in norm_anon:
                preserved_must_keep += 1
            else:
                # Find which match hit it
                culprits = [
                    f"{m.entity_type}({m.matched_text!r})"
                    for m in analysis.matches
                    if m.approved and any(w in _norm(m.matched_text) for w in nk.split() if len(w) > 3)
                ]
                false_positives.append(f"[{spec.name}] OVER-REDACTED: {keep!r}  <- {culprits}")

        # Also flag any spurious detections on zero-PII doc & compute exact Non-PII character retention
        if not spec.must_redact:
            zero_pii_docs += 1
            raw_len = max(1, len(raw_all.strip()))
            redacted_len = sum(max(0, m.end_char - m.start_char) for m in analysis.matches if m.approved)
            zero_pii_total_chars += raw_len
            zero_pii_kept_chars += max(0, raw_len - redacted_len)
            spurious = [(m.entity_type, m.matched_text) for m in analysis.matches if m.approved]
            if spurious:
                false_positives.append(f"[{spec.name}] ZERO-PII FALSE POSITIVES: {spurious}")
            else:
                zero_pii_clean_docs += 1

    recall = (caught_must_redact / total_must_redact * 100.0) if total_must_redact else 100.0
    preservation = (preserved_must_keep / total_must_keep * 100.0) if total_must_keep else 100.0
    retention = (zero_pii_kept_chars / zero_pii_total_chars * 100.0) if zero_pii_total_chars else 100.0

    print(f"\n================ BENCHMARK SUMMARY ({len(corpus)} EN/PL DOCS) ================")
    print(f"Recall (must_redact caught):      {caught_must_redact}/{total_must_redact} ({recall:.1f}%)")
    print(f"Preservation (must_keep intact):  {preserved_must_keep}/{total_must_keep} ({preservation:.1f}%)")
    print(f"Zero-PII Bait Docs 100% Clean:    {zero_pii_clean_docs}/{zero_pii_docs} (Char retention: {retention:.2f}%)")
    print(f"-------------------------------------------------------------------")
    print(f"MISSES / PARTIAL LEAKS ({len(misses)}):")
    for m in misses:
        print(f"  - {m}")
    print(f"\nFALSE POSITIVES / OVER-REDACTIONS ({len(false_positives)}):")
    for fp in false_positives:
        print(f"  - {fp}")
    print(f"===================================================================\n")
    return recall, preservation, misses, false_positives


if __name__ == "__main__":
    run_benchmark()
