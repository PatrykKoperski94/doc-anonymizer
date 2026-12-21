"""Custom high-precision EN/PL Presidio recognizers with mathematical checksum validation."""

from __future__ import annotations

import re
from typing import Optional

from presidio_analyzer import EntityRecognizer, Pattern, PatternRecognizer, RecognizerResult


# ---------------------------------------------------------------------------
# Checksum validators (pure functions — easy to unit test directly)
# ---------------------------------------------------------------------------

def is_valid_pesel(raw: str) -> bool:
    """Validate an 11-digit Polish PESEL (date encoding + weighted checksum)."""
    digits = re.sub(r"\D", "", raw)
    if len(digits) != 11:
        return False
    nums = [int(c) for c in digits]

    # Validate weighted checksum.
    weights = [1, 3, 7, 9, 1, 3, 7, 9, 1, 3]
    total = sum(w * d for w, d in zip(weights, nums[:10]))
    check = (10 - (total % 10)) % 10
    if check != nums[10]:
        return False

    # Validate encoded month & day (supports 1800-2299 century offsets).
    year_two = nums[0] * 10 + nums[1]
    raw_month = nums[2] * 10 + nums[3]
    day = nums[4] * 10 + nums[5]

    if 1 <= raw_month <= 12:
        century, month = 1900, raw_month
    elif 21 <= raw_month <= 32:
        century, month = 2000, raw_month - 20
    elif 41 <= raw_month <= 52:
        century, month = 2100, raw_month - 40
    elif 61 <= raw_month <= 72:
        century, month = 2200, raw_month - 60
    elif 81 <= raw_month <= 92:
        century, month = 1800, raw_month - 80
    else:
        return False

    year = century + year_two
    is_leap = (year % 4 == 0 and year % 100 != 0) or (year % 400 == 0)
    days_in_month = [31, 29 if is_leap else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    return 1 <= day <= days_in_month[month - 1]


def is_valid_nip(raw: str) -> bool:
    """Validate a 10-digit Polish NIP tax identification number."""
    cleaned = re.sub(r"^PL", "", raw.strip(), flags=re.IGNORECASE)
    digits = re.sub(r"\D", "", cleaned)
    if len(digits) != 10:
        return False
    nums = [int(c) for c in digits]
    if all(d == 0 for d in nums):
        return False
    weights = [6, 5, 7, 2, 3, 4, 5, 6, 7]
    total = sum(w * d for w, d in zip(weights, nums[:9]))
    check = total % 11
    return check != 10 and check == nums[9]


def is_valid_regon(raw: str) -> bool:
    """Validate a 9-digit or 14-digit Polish REGON business number."""
    digits = re.sub(r"\D", "", raw)
    if len(digits) not in (9, 14):
        return False
    nums = [int(c) for c in digits]
    if all(d == 0 for d in nums):
        return False

    w9 = [8, 9, 2, 3, 4, 5, 6, 7]
    c9 = sum(w * d for w, d in zip(w9, nums[:8])) % 11
    if c9 == 10:
        c9 = 0
    if c9 != nums[8]:
        return False

    if len(digits) == 9:
        return True

    w14 = [2, 4, 8, 5, 0, 9, 7, 3, 6, 1, 2, 4, 8]
    c14 = sum(w * d for w, d in zip(w14, nums[:13])) % 11
    if c14 == 10:
        c14 = 0
    return c14 == nums[13]


def is_valid_polish_id_card(raw: str) -> bool:
    """Validate Polish national ID card number (Dowod osobisty: 3 letters + 6 digits)."""
    cleaned = re.sub(r"[\s\-]", "", raw.strip().upper())
    if not re.fullmatch(r"[A-Z]{3}\d{6}", cleaned):
        return False
    letter_vals = {chr(ord("A") + i): 10 + i for i in range(26)}
    weights = [7, 3, 1, 9, 7, 3, 1, 7, 3]
    values = [letter_vals[c] for c in cleaned[:3]] + [int(c) for c in cleaned[3:]]
    total = sum(w * v for w, v in zip(weights, values))
    return total % 10 == 0


def is_valid_polish_nrb_or_iban(raw: str) -> bool:
    """Validate Polish 26-digit NRB or PL + 26-digit IBAN via ISO 7064 MOD-97."""
    cleaned = re.sub(r"[\s\-]", "", raw.strip().upper())
    if re.fullmatch(r"\d{26}", cleaned):
        iban = "PL" + cleaned
    elif re.fullmatch(r"PL\d{26}", cleaned):
        iban = cleaned
    else:
        return False

    rearranged = iban[4:] + iban[:4]
    numeric_str = "".join(str(ord(ch) - 55) if ch.isalpha() else ch for ch in rearranged)
    remainder = 0
    for ch in numeric_str:
        remainder = (remainder * 10 + int(ch)) % 97
    return remainder == 1


# ---------------------------------------------------------------------------
# Presidio PatternRecognizer subclasses
# ---------------------------------------------------------------------------

class PolishPeselRecognizer(PatternRecognizer):
    """Detects and checksum-validates Polish PESEL numbers."""

    def __init__(self, supported_language: str = "pl") -> None:
        patterns = [
            Pattern(
                name="pesel_11_digits",
                regex=r"(?<!\d)\d{11}(?!\d)",
                score=0.85,
            )
        ]
        super().__init__(
            supported_entity="PL_PESEL",
            supported_language=supported_language,
            patterns=patterns,
            context=["pesel", "nr pesel", "numer pesel", "personal id", "national id"],
            name=f"PolishPeselRecognizer_{supported_language}",
        )

    def validate_result(self, pattern_text: str) -> Optional[bool]:
        return is_valid_pesel(pattern_text)


class PolishNipRecognizer(PatternRecognizer):
    """Detects and checksum-validates Polish NIP tax numbers."""

    def __init__(self, supported_language: str = "pl") -> None:
        patterns = [
            Pattern(
                name="nip_formatted",
                regex=r"(?i)\b(?:PL\s?)?(?:\d{3}[-\s]\d{3}[-\s]\d{2}[-\s]\d{2}|\d{3}[-\s]\d{2}[-\s]\d{2}[-\s]\d{3}|\d{10})\b",
                score=0.75,
            )
        ]
        super().__init__(
            supported_entity="PL_NIP",
            supported_language=supported_language,
            patterns=patterns,
            context=["nip", "vat", "tax id", "podatnika", "vat-ue", "numer nip"],
            name=f"PolishNipRecognizer_{supported_language}",
        )

    def validate_result(self, pattern_text: str) -> Optional[bool]:
        return is_valid_nip(pattern_text)


class PolishRegonRecognizer(PatternRecognizer):
    """Detects and checksum-validates Polish REGON numbers (9 or 14 digits)."""

    def __init__(self, supported_language: str = "pl") -> None:
        patterns = [
            Pattern(
                name="regon_14",
                regex=r"(?<!\d)\d{14}(?!\d)",
                score=0.65,
            ),
            Pattern(
                name="regon_9_labeled",
                regex=r"(?i)(?<=REGON[:\s]{1,4})\d{9}(?!\d)",
                score=0.85,
            ),
            Pattern(
                name="regon_9_raw",
                regex=r"(?<!\d)\d{9}(?!\d)",
                score=0.25,  # Requires context boost so 9-digit phones aren't flagged as REGON
            ),
        ]
        super().__init__(
            supported_entity="PL_REGON",
            supported_language=supported_language,
            patterns=patterns,
            context=["regon", "nr regon", "numer regon", "statystyczny"],
            name=f"PolishRegonRecognizer_{supported_language}",
        )

    def validate_result(self, pattern_text: str) -> Optional[bool]:
        return is_valid_regon(pattern_text)


class PolishIdCardRecognizer(PatternRecognizer):
    """Detects and checksum-validates Polish ID card numbers (Dowod osobisty)."""

    def __init__(self, supported_language: str = "pl") -> None:
        # In English-only text require context (prevents random 3-letter+6-digit serial codes);
        # in Polish text checksum-validated AAA123456 is high-confidence.
        base_score = 0.85 if supported_language == "pl" else 0.35
        patterns = [
            Pattern(
                name="pl_id_card",
                regex=r"\b[A-Z]{3}[\s\-]?\d{6}\b",
                score=base_score,
            )
        ]
        super().__init__(
            supported_entity="PL_ID_CARD",
            supported_language=supported_language,
            patterns=patterns,
            context=["dowód", "dowod", "osobisty", "seria", "nr dowodu", "id card", "identity card"],
            name=f"PolishIdCardRecognizer_{supported_language}",
        )

    def validate_result(self, pattern_text: str) -> Optional[bool]:
        return is_valid_polish_id_card(pattern_text)


class PolishNrbIbanRecognizer(PatternRecognizer):
    """Detects Polish 26-digit NRB / PL IBAN bank account numbers with MOD-97 validation."""

    def __init__(self, supported_language: str = "pl") -> None:
        patterns = [
            Pattern(
                name="pl_nrb_iban_grouped",
                regex=r"(?i)\b(?:PL\s?)?\d{2}(?:[\s\-]?\d{4}){6}\b",
                score=0.90,
            ),
        ]
        super().__init__(
            supported_entity="IBAN_CODE",
            supported_language=supported_language,
            patterns=patterns,
            context=["iban", "konto", "rachunek", "nr konta", "account", "bank", "nrb", "przelew"],
            name=f"PolishNrbIbanRecognizer_{supported_language}",
        )

    def validate_result(self, pattern_text: str) -> Optional[bool]:
        return is_valid_polish_nrb_or_iban(pattern_text)


class PolishPostalCodeRecognizer(PatternRecognizer):
    """Detects Polish postal codes (XX-XXX) when supported by address/location context."""

    def __init__(self, supported_language: str = "pl") -> None:
        patterns = [
            Pattern(
                name="pl_postal_code",
                regex=r"(?<![\d\-])\d{2}-\d{3}(?![\d\-])",
                score=0.30,  # Requires address/city context boost so bare XX-XXX codes don't false-trigger
            )
        ]
        super().__init__(
            supported_entity="PL_POSTAL_CODE",
            supported_language=supported_language,
            patterns=patterns,
            context=[
                "ul.", "al.", "os.", "pl.", "kod", "pocztowy", "adres", "zam.", "siedziba",
                "warszawa", "kraków", "krakow", "wrocław", "wroclaw", "gdańsk", "lublin",
                "gdansk", "poznań", "poznan", "łódź", "lodz", "katowice", "szczecin",
                "bydgoszcz", "białystok", "bialystok", "rzeszów", "rzeszow", "poland", "polska",
            ],
            name=f"PolishPostalCodeRecognizer_{supported_language}",
        )


class PolishPhoneRecognizer(PatternRecognizer):
    """Detects Polish, UK, US, and international EU phone numbers as complete unbroken spans."""

    def __init__(self, supported_language: str = "pl") -> None:
        patterns = [
            # International format: +44 20 7946 0958, +33 1 42 68 53 00, +1-212-555-0199, (+48) 600-111-222, +48601234567
            Pattern(
                name="intl_phone_full",
                regex=r"(?<![\dA-Za-z])(?:\(?(?:\+|00)\d{1,3}\)?[\s\-\.]?)(?:\(\d{1,4}\)[\s\-\.]?)?(?:\d{1,4}[\s\-\.]?){2,5}\d{2,4}(?!\d)",
                score=0.92,
            ),
            # Parenthesized area code: (212) 555-0147, (415) 890-3344, (022) 654-32-10
            Pattern(
                name="paren_area_phone",
                regex=r"(?<!\d)\(\d{2,4}\)[\s\-\.]?\d{3,4}[\s\-\.]?\d{2,4}(?:[\s\-\.]?\d{2})?(?!\d)",
                score=0.90,
            ),
            # Polish landline: 22 654 32 10, 22-654-32-10, 22/654-32-10
            Pattern(
                name="pl_landline",
                regex=r"(?<!\d)\d{2}[\s\-/]\d{3}[\s\-]\d{2}[\s\-]\d{2}(?!\d)",
                score=0.82,
            ),
            # Polish 9-digit mobile grouped: 501 234 567, 602-777-888, 601.234.567
            Pattern(
                name="pl_phone_local_grouped",
                regex=r"(?<!\d)\d{3}[\s\-\.]\d{3}[\s\-\.]\d{3}(?!\d)",
                score=0.78,
            ),
            # US / North American 10-digit local phone: 212-555-0194 or 415.555.0163
            Pattern(
                name="us_local_phone",
                regex=r"(?<!\d)[2-9]\d{2}[\-\.]\d{3}[\-\.]\d{4}(?!\d)",
                score=0.82,
            ),
            # UK local mobile/landline: 07700 900412 or 020 7946 0958
            Pattern(
                name="uk_local_phone",
                regex=r"(?<!\d)(?:07\d{3}[\s\-]?\d{6}|0\d{2,3}[\s\-]\d{3,4}[\s\-]\d{4})(?!\d)",
                score=0.82,
            ),
        ]
        super().__init__(
            supported_entity="PHONE_NUMBER",
            supported_language=supported_language,
            patterns=patterns,
            context=[
                "tel", "tel.", "telefon", "kom", "kom.", "phone", "mobile", "kontakt",
                "call", "office", "direct", "emergency", "stacjonarny", "fax",
            ],
            name=f"PolishPhoneRecognizer_{supported_language}",
        )

    def validate_result(self, pattern_text: str) -> Optional[bool]:
        digits = re.sub(r"\D", "", pattern_text)
        # Reject too-short numbers, dates (YYYY-MM-DD / DD-MM-YYYY), and overly long bank accounts.
        if not (9 <= len(digits) <= 15):
            return False
        if re.fullmatch(r"\d{4}[\-\./]\d{2}[\-\./]\d{2}", pattern_text.strip()):
            return False
        if re.fullmatch(r"\d{2}[\-\./]\d{2}[\-\./]\d{4}", pattern_text.strip()):
            return False
        return True


class RobustSsnRecognizer(PatternRecognizer):
    """Detects US SSN (XXX-XX-XXXX) reliably when labeled or in standard dashed format."""

    def __init__(self, supported_language: str = "en") -> None:
        patterns = [
            Pattern(
                name="us_ssn_dashed",
                regex=r"(?<!\d)(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}(?!\d)",
                score=0.75,
            )
        ]
        super().__init__(
            supported_entity="US_SSN",
            supported_language=supported_language,
            patterns=patterns,
            context=["ssn", "social security", "tax", "tin"],
            name=f"RobustSsnRecognizer_{supported_language}",
        )


class RobustEmailRecognizer(PatternRecognizer):
    """High-recall offline email recognizer for EN+PL (handles parentheses, hyphens, & OCR quirks)."""

    def __init__(self, supported_language: str = "pl") -> None:
        patterns = [
            Pattern(
                name="robust_email",
                regex=r"(?<![A-Za-z0-9._%+\-])[A-Za-z0-9._%+\-]+@[A-Za-z0-9][A-Za-z0-9.\-]*\.[A-Za-z]{2,}(?![A-Za-z0-9])",
                score=0.95,
            )
        ]
        super().__init__(
            supported_entity="EMAIL_ADDRESS",
            supported_language=supported_language,
            patterns=patterns,
            context=["email", "e-mail", "mail", "adres", "kontakt", "contact"],
            name=f"RobustEmailRecognizer_{supported_language}",
        )


class LabeledPolishPeselRecognizer(EntityRecognizer):
    """OCR-resilient recognizer for explicitly labeled 'PESEL: <11 digits>' even if OCR misreads 1 digit."""

    _RE = re.compile(r"(?i)\bPESEL\s*(?:nr|no\.?)?\s*[:\-]?\s*(\d{11})(?!\d)")

    def __init__(self, supported_language: str = "pl") -> None:
        super().__init__(
            supported_entities=["PL_PESEL"],
            supported_language=supported_language,
            name=f"LabeledPolishPeselRecognizer_{supported_language}",
        )

    def load(self) -> None:
        return None

    def analyze(self, text: str, entities: list[str], nlp_artifacts=None) -> list[RecognizerResult]:
        if "PL_PESEL" not in entities:
            return []
        hits: list[RecognizerResult] = []
        for m in self._RE.finditer(text):
            score = 0.95 if is_valid_pesel(m.group(1)) else 0.80
            hits.append(
                RecognizerResult(
                    entity_type="PL_PESEL",
                    start=m.start(1),
                    end=m.end(1),
                    score=score,
                )
            )
        return hits


class StreetAddressRecognizer(PatternRecognizer):
    """Detects Polish (ul./al./pl./os.) and English (Street/Avenue/Road/Terrace/etc.) street addresses."""

    def __init__(self, supported_language: str = "en") -> None:
        patterns = [
            # Polish street / estate / avenue / square address: ul. Marszałkowska 142/18, os. Przyjaźni 12 lok. 4
            Pattern(
                name="pl_street_address",
                regex=(
                    r"(?<!\w)(?:ul\.|al\.|pl\.|os\.)\s+"
                    r"[A-ZĄĆĘŁŃÓŚŹŻ][A-Za-zĄĆĘŁŃÓŚŹŻąćęłńóśźż.\-]*"
                    r"(?:\s+[A-ZĄĆĘŁŃÓŚŹŻ][A-Za-zĄĆĘŁŃÓŚŹŻąćęłńóśźż.\-]*){0,3}"
                    r"\s+\d+[A-Za-z]?(?:[/\-]\d+[A-Za-z]?)?"
                    r"(?:\s*(?:lok\.|m\.)\s*\d+[A-Za-z]?)?"
                ),
                score=0.88,
            ),
            # English street address: 221B Baker Street, 14 High Street, Flat 3B, 742 Evergreen Terrace, Apt 4B
            Pattern(
                name="en_street_address",
                regex=(
                    r"(?<!\w)\d{1,5}[A-Za-z]?\s+"
                    r"(?:[A-Z][a-zA-Z0-9'\-]+\s+){1,3}"
                    r"(?:Street|St\.?|Avenue|Ave\.?|Road|Rd\.?|Boulevard|Blvd\.?|Drive|Dr\.?|"
                    r"Lane|Ln\.?|Terrace|Court|Ct\.?|Way|Place|Square|Sq\.?|Crescent|Close|Gardens|Parkway)\b"
                    r"(?:,\s*(?:Apt\.?|Flat|Suite|Ste\.?|Unit)\s*[A-Za-z0-9\-]+)?"
                ),
                score=0.85,
            ),
        ]
        super().__init__(
            supported_entity="STREET_ADDRESS",
            supported_language=supported_language,
            patterns=patterns,
            context=["adres", "address", "zam.", "zamieszkania", "property", "home", "office", "doręczeń", "lokal"],
            name=f"StreetAddressRecognizer_{supported_language}",
        )


class UkPostcodeRecognizer(PatternRecognizer):
    """Detects standard UK Royal Mail postcodes (e.g. SW1A 1AA, EC2R 8AH, NW1 6XE)."""

    def __init__(self, supported_language: str = "en") -> None:
        patterns = [
            Pattern(
                name="uk_postcode",
                regex=r"\b(?:[A-Z]{1,2}\d[A-Z\d]?|ASCN|STHL|TDCU|BBND|BIQQ|FIQQ|PCRN|SIQQ|TKCA)\s+\d[ABD-HJLNP-UW-Z]{2}\b",
                score=0.85,
            )
        ]
        super().__init__(
            supported_entity="UK_POSTCODE",
            supported_language=supported_language,
            patterns=patterns,
            context=["postcode", "london", "uk", "united kingdom", "address", "street", "road", "flat"],
            name=f"UkPostcodeRecognizer_{supported_language}",
        )


class LabeledPhoneRecognizer(EntityRecognizer):
    """Catches phone numbers right after explicit labels (even unspaced 9-digit mobile or country-code without '+')."""

    _RE = re.compile(
        r"(?i)\b(?:tel\.?|telefon|kom\.?|komórkowy|phone|mobile|mob\.?|fax|direct|call)\s*"
        r"(?:nr\.?|no\.?)?\s*[:\-]?\s*"
        r"((?:\+?\d{1,3}[\s\-\./]?)?(?:\(\d{2,4}\)[\s\-\./]?)?\d[\d\s\-\./]{7,16}\d)(?!\d)"
    )

    def __init__(self, supported_language: str = "pl") -> None:
        super().__init__(
            supported_entities=["PHONE_NUMBER"],
            supported_language=supported_language,
            name=f"LabeledPhoneRecognizer_{supported_language}",
        )

    def load(self) -> None:
        return None

    def analyze(self, text: str, entities: list[str], nlp_artifacts=None) -> list[RecognizerResult]:
        if "PHONE_NUMBER" not in entities:
            return []
        hits: list[RecognizerResult] = []
        for m in self._RE.finditer(text):
            raw = m.group(1).strip()
            digits = re.sub(r"\D", "", raw)
            if not (9 <= len(digits) <= 15):
                continue
            if re.fullmatch(r"\d{4}[\-\./]\d{2}[\-\./]\d{2}", raw) or re.fullmatch(r"\d{2}[\-\./]\d{2}[\-\./]\d{4}", raw):
                continue
            hits.append(
                RecognizerResult(
                    entity_type="PHONE_NUMBER",
                    start=m.start(1),
                    end=m.end(1),
                    score=0.92,
                )
            )
        return hits


class PolishKrsRecognizer(EntityRecognizer):
    """Detects explicitly labeled Polish KRS company registration numbers (e.g. KRS: 0000123456)."""

    _RE = re.compile(r"(?i)\b(?:nr\.?\s*)?KRS\s*[:\-]?\s*(\d{10})(?!\d)")

    def __init__(self, supported_language: str = "pl") -> None:
        super().__init__(
            supported_entities=["PL_KRS"],
            supported_language=supported_language,
            name=f"PolishKrsRecognizer_{supported_language}",
        )

    def load(self) -> None:
        return None

    def analyze(self, text: str, entities: list[str], nlp_artifacts=None) -> list[RecognizerResult]:
        if "PL_KRS" not in entities:
            return []
        return [
            RecognizerResult(
                entity_type="PL_KRS",
                start=m.start(1),
                end=m.end(1),
                score=0.92,
            )
            for m in self._RE.finditer(text)
        ]


class CompanyNameRecognizer(EntityRecognizer):
    """High-precision recognizer for Polish, English, and European company names with legal suffixes/prefixes."""

    _NAME_WORD = r"[A-ZĄĆĘŁŃÓŚŹŻ0-9][A-Za-zĄĆĘŁŃÓŚŹŻąćęłńóśźż0-9&'\.\-]{0,30}"
    _CONN_WORD = r"(?:&|of|the|w|z|na|dla|von|der|und|de|du|des)"
    _HWS = r"[ \t]+"
    _SUFFIX_RE = re.compile(
        rf"(?<![A-Za-zĄĆĘŁŃÓŚŹŻąćęłńóśźż0-9])"
        rf"(?P<company>"
        rf"(?:(?:P\.?P\.?H\.?U\.?|F\.?H\.?U\.?|P\.?H\.?U\.?|Grupa|Kancelaria|Biuro|Zakład|Firma){_HWS})?"
        rf"{_NAME_WORD}(?:{_HWS}(?:{_NAME_WORD}|{_CONN_WORD})){{0,5}}"
        rf"(?:,?{_HWS})"
        rf"(?:"
        rf"Sp\.?[ \t]*z[ \t]*o\.?[ \t]*o\.?(?:[ \t]*Sp\.?[ \t]*k\.?)?|"
        rf"Spółka[ \t]+z[ \t]+ograniczoną[ \t]+odpowiedzialnością|"
        rf"Spółka[ \t]+Akcyjna|"
        rf"Sp\.?[ \t]*[jkpc]\.|"
        rf"S\.?[ \t]*K\.?[ \t]*A\.?|"
        rf"P\.?[ \t]*S\.?[ \t]*A\.?|"
        rf"S\.A\.|"
        rf"Ltd\.?|Limited|LLC|L\.L\.C\.|Inc\.?|Corp\.?|Corporation|PLC|LLP|GmbH|A\.?G\.?|"
        rf"B\.V\.|N\.V\.|S\.à[ \t]*r\.l\.|S\.A\.R\.L\.|S\.r\.l\."
        rf")"
        rf")(?![A-Za-zĄĆĘŁŃÓŚŹŻąćęłńóśźż0-9])"
    )
    _PREFIX_RE = re.compile(
        rf"(?<![A-Za-zĄĆĘŁŃÓŚŹŻąćęłńóśźż0-9])"
        rf"(?P<company>(?:P\.P\.H\.U\.|F\.H\.U\.|P\.H\.U\.){_HWS}{_NAME_WORD}(?:{_HWS}{_NAME_WORD}){{0,4}})"
        rf"(?![A-Za-zĄĆĘŁŃÓŚŹŻąćęłńóśźż0-9])"
    )
    # Trim leading sentence glue words if regex started on e.g. "Between Northbridge Logistics Ltd."
    _LEADING_GLUE = re.compile(
        r"^(?:Between|From|To|For|By|With|At|In|On|The|This|That|Our|Your|Client|Vendor|Supplier|Contractor|"
        r"Pomiędzy|Między|Przez|Dla|Od|Do|W|Z|Na|Firma|Spółka|Sprzedawca|Nabywca|Zleceniodawca|Zleceniobiorca|"
        r"Zamawiający|Wykonawca|Wynajmujący|Najemca|Klient|Strona)\s+",
        re.IGNORECASE,
    )

    def __init__(self, supported_language: str = "pl") -> None:
        super().__init__(
            supported_entities=["ORGANIZATION"],
            supported_language=supported_language,
            name=f"CompanyNameRecognizer_{supported_language}",
        )

    def load(self) -> None:
        return None

    def analyze(self, text: str, entities: list[str], nlp_artifacts=None) -> list[RecognizerResult]:
        if "ORGANIZATION" not in entities:
            return []
        hits: list[RecognizerResult] = []
        seen: set[tuple[int, int]] = set()
        for rx in (self._SUFFIX_RE, self._PREFIX_RE):
            for m in rx.finditer(text):
                start, end = m.start("company"), m.end("company")
                span = text[start:end]
                # Iteratively trim leading sentence glue words (e.g. "Between Acme Corp.")
                while True:
                    gm = self._LEADING_GLUE.match(span)
                    if not gm:
                        break
                    start += gm.end()
                    span = text[start:end]
                if len(span.strip()) < 4 or " " not in span.strip():
                    continue
                if (start, end) not in seen:
                    seen.add((start, end))
                    hits.append(
                        RecognizerResult(
                            entity_type="ORGANIZATION",
                            start=start,
                            end=end,
                            score=0.90,
                        )
                    )
        return hits


class LabeledPersonNameRecognizer(EntityRecognizer):
    """Catches Title-Case and ALL-CAPS person names right after explicit EN/PL form/signature labels."""

    _RE = re.compile(
        r"(?i)\b(?:imię\s+i\s+nazwisko|wnioskodawca|pacjent|pracownik|pełnomocnik|"
        r"reprezentowan[yae]\s+przez|osoba\s+kontaktowa|podpis|sporządził[a]?|"
        r"full\s+name|patient\s+name|employee\s+name|candidate\s+name|contact\s+person|"
        r"signed\s+by|prepared\s+by|attention|attn\.?)\s*[:\-]\s*"
        r"(?:(?:dr|prof\.|mgr|inż\.|hab\.|mr\.?|mrs\.?|ms\.?|pan|pani)\s+){0,2}"
        r"([A-ZĄĆĘŁŃÓŚŹŻ][A-Za-zĄĆĘŁŃÓŚŹŻąćęłńóśźż'\-]+(?:\s+[A-ZĄĆĘŁŃÓŚŹŻ][A-Za-zĄĆĘŁŃÓŚŹŻąćęłńóśźż'\-]+){1,2})"
    )

    def __init__(self, supported_language: str = "pl") -> None:
        super().__init__(
            supported_entities=["PERSON"],
            supported_language=supported_language,
            name=f"LabeledPersonNameRecognizer_{supported_language}",
        )

    def load(self) -> None:
        return None

    def analyze(self, text: str, entities: list[str], nlp_artifacts=None) -> list[RecognizerResult]:
        if "PERSON" not in entities:
            return []
        hits: list[RecognizerResult] = []
        for m in self._RE.finditer(text):
            name_txt = m.group(1).strip()
            # Guard against matching company suffix as a person name
            if re.search(r"(?i)\b(?:sp\.|ltd|llc|inc|corp|gmbh|s\.a\.)\b", name_txt):
                continue
            hits.append(
                RecognizerResult(
                    entity_type="PERSON",
                    start=m.start(1),
                    end=m.end(1),
                    score=0.88,
                )
            )
        return hits


class PolishCaseNumberRecognizer(EntityRecognizer):
    """Detects Polish court & prosecutor case numbers (sygnatura sprawy / sygnatura akt).

    Covers:
    - Common courts (sądy powszechne): 'I C 123/24', 'III 2 GC 45/25', 'I. C. 123/24',
      'I Ns-Rej. KRS 12/23', 'IV Pa 18/25', 'VII AGa 512/23', 'II K 90/24', 'Km 1234/24'
    - Supreme / Administrative courts (SN / NSA / WSA): 'I KZP 17/22', 'II FSK 20/04',
      'III OSK 142/23', 'II SA/Wa 1234/24', 'I SA/Kr 88/25', 'II CSKP 410/22'
    - Prosecutor's office (prokuratura): '4102-1. Ds. 55.2021', 'PR 1 Ds. 123.2024',
      'PO II Ds 45/23', '1 Ds 456/24'
    - Context-gated OCR typo recovery: 'Sygn. akt: 1 C 123 / 24' or 'Sygn. akt: l C 45/25'
      (only when preceded by sygn./sygnatura/nr sprawy).
    """

    # Official Polish judicial repertorium codes (strict allowlist prevents fraction/bullet false positives).
    _REPERTORIA = (
        r"Ns\-Rej\.?\s*KRS|Dz\.?\s*Kw|"
        r"CSKP|CSK|CN|CZP|CZ|KZP|KK|KS|FSK|OSK|GSK|SAB|SA(?:/[A-ZŁŚŻŹ][a-ząćęłńóśźż]{1,2})?|"
        r"ACa|ACz|AGa|AGz|AKa|AKz|GNc|GCo|GC|Ga|GUp|GU|GRp|GRz|GRs|GR|GZ|GKm|"
        r"RNsm|RCz|RC|Nsm|Nc|Ns|Ca|Cz|Co|Pa|Pz|Np|Ua|Uz|Kp|Ko|Ka|Kmp|Kms|Km|Ws|"
        r"C|K|P|U|R|W"
    )

    # 1. Standard court case number with Roman division: e.g. 'I C 123/24', 'III 2 GC 45/25', 'II SA/Wa 1234/24'
    _COURT_RE = re.compile(
        rf"(?<![A-Za-z0-9ĄĆĘŁŃÓŚŹŻąćęłńóśźż])"
        rf"(?P<case>"
        rf"(?:[IVXLCDM]{{1,5}}\.?)"
        rf"(?:\s+\d{{1,2}}\.?)?"
        rf"\s+(?:{_REPERTORIA})\.?"
        rf"\s+\d{{1,6}}\s*/\s*(?P<yr>\d{{2,4}})"
        rf"(?:\s*\([A-Za-z0-9\-]+\))?"
        rf")"
        rf"(?![A-Za-z0-9/])"
    )

    # 2. Bailiff / single-register codes without Roman division (requires sygn. context or specific prefix like Km/GUp/SA/Wa)
    _BAILIFF_OR_WSA_RE = re.compile(
        r"(?<![A-Za-z0-9ĄĆĘŁŃÓŚŹŻąćęłńóśźż])"
        r"(?P<case>(?:Km|Kmp|Kms|GKm|GUp|GRp|GRs)\s+\d{1,6}\s*/\s*(?P<yr>\d{2,4}))"
        r"(?![A-Za-z0-9/])"
    )

    # 3. Prosecutor's office: '4102-1. Ds. 55.2021', 'PR 1 Ds. 123.2024', 'PO II Ds 45/23', '1 Ds 456/24'
    _PROSECUTOR_RE = re.compile(
        r"(?<![A-Za-z0-9])"
        r"(?P<case>"
        r"(?:\d{4}\-\d{1,2}\.?|(?:PR|PO|PK)\s+(?:[IVX]{1,4}|\d{1,2})\.?|\d{1,2})\s+"
        r"(?:Ds|Ko|Oz|Pa|Pc|Pn|Po|Dsn|WZ)\.?\s+"
        r"\d{1,6}\s*[./]\s*(?P<yr>\d{2,4})"
        r")"
        r"(?![A-Za-z0-9/])"
    )

    # 4. Context-gated OCR-garbled leading Roman numeral ('1'/'l' for 'I', '11'/'ll' for 'II')
    # ONLY triggered immediately after 'sygn.', 'sygn. akt', 'sygnatura', 'nr sprawy', 'akt sprawy'.
    _OCR_LABELED_RE = re.compile(
        rf"(?i)\b(?:sygn(?:\.|atura)?(?:\s+(?:akt|sprawy))?|nr\s+sprawy|akt\s+sprawy)\s*[:\-]?\s*"
        rf"(?P<case>"
        rf"(?:[IVXLCDM1l]{{1,5}}\.?)"
        rf"(?:\s+\d{{1,2}}\.?)?"
        rf"\s+(?:{_REPERTORIA})\.?"
        rf"\s+\d{{1,6}}\s*[/|]\s*(?P<yr>\d{{2,4}})"
        rf")"
        rf"(?![A-Za-z0-9/])"
    )

    def __init__(self, supported_language: str = "pl") -> None:
        super().__init__(
            supported_entities=["PL_CASE_NUMBER"],
            supported_language=supported_language,
            name=f"PolishCaseNumberRecognizer_{supported_language}",
        )

    def load(self) -> None:
        return None

    @staticmethod
    def _is_realistic_year(yr_str: str) -> bool:
        if len(yr_str) == 2:
            y = int(yr_str)
            return (0 <= y <= 35) or (80 <= y <= 99)
        if len(yr_str) == 4:
            y = int(yr_str)
            return 1980 <= y <= 2035
        return False

    def analyze(self, text: str, entities: list[str], nlp_artifacts=None) -> list[RecognizerResult]:
        if "PL_CASE_NUMBER" not in entities:
            return []
        hits: list[RecognizerResult] = []
        seen: set[tuple[int, int]] = set()

        for rx, score in (
            (self._PROSECUTOR_RE, 0.92),
            (self._COURT_RE, 0.90),
            (self._BAILIFF_OR_WSA_RE, 0.85),
            (self._OCR_LABELED_RE, 0.88),
        ):
            for m in rx.finditer(text):
                yr = m.group("yr")
                if not self._is_realistic_year(yr):
                    continue
                s, e = m.start("case"), m.end("case")
                if (s, e) in seen:
                    continue
                seen.add((s, e))
                hits.append(
                    RecognizerResult(
                        entity_type="PL_CASE_NUMBER",
                        start=s,
                        end=e,
                        score=score,
                    )
                )
        return hits


def build_custom_recognizers(languages: list[str]) -> list[EntityRecognizer]:
    """Instantiate custom EN/PL recognizers registered for every active language."""
    recognizers: list[EntityRecognizer] = []
    for lang in languages:
        recognizers.extend([
            RobustEmailRecognizer(supported_language=lang),
            RobustSsnRecognizer(supported_language=lang),
            PolishPeselRecognizer(supported_language=lang),
            LabeledPolishPeselRecognizer(supported_language=lang),
            PolishNipRecognizer(supported_language=lang),
            PolishRegonRecognizer(supported_language=lang),
            PolishKrsRecognizer(supported_language=lang),
            PolishIdCardRecognizer(supported_language=lang),
            PolishNrbIbanRecognizer(supported_language=lang),
            PolishCaseNumberRecognizer(supported_language=lang),
            PolishPostalCodeRecognizer(supported_language=lang),
            PolishPhoneRecognizer(supported_language=lang),
            LabeledPhoneRecognizer(supported_language=lang),
            CompanyNameRecognizer(supported_language=lang),
            LabeledPersonNameRecognizer(supported_language=lang),
            StreetAddressRecognizer(supported_language=lang),
            UkPostcodeRecognizer(supported_language=lang),
        ])
    return recognizers
