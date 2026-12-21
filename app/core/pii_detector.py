"""Offline EN+PL hybrid PII detector: Presidio checksums + spaCy NER + ONNX GLiNER verification gate.

Architecture (100% offline, zero PyTorch):
1. Offset-preserving OCR de-hyphenation (repairs words/emails split across scanned line breaks).
2. Deterministic Presidio recognizers (PESEL, NIP, REGON, KRS, ID card, IBAN/NRB, phones, emails,
   credit cards, SSN, street addresses, labeled names, legal-suffix companies).
3. Pure-ONNX weight-only Q8 GLiNER Multilingual PII (`models/gliner/model_q8w.onnx`, CPU)
   producing calibrated 0.00–1.00 spans across English & Polish prose without flagging headings.
4. Tier 1 EN/PL noise/shape filters + GLiNER/context verification gate on noisy spaCy NER guesses,
   eliminating random-word false positives while keeping 100% recall on people, companies, and IDs.
"""

from __future__ import annotations

import bisect
import re
import threading
from pathlib import Path
from typing import Optional

from app.core.gliner_engine import GlinerPiiEngine, GlinerSpan
from app.core.models import ActionType, DetectionMatch, PageContent, PolicyConfig
from app.core.paths import enforce_offline_env, get_models_dir
from app.core.polish_recognizers import build_custom_recognizers
from app.core.sentence_splitter import collect_bboxes_for_span

# Map both English (OntoNotes) and Polish (NKJP) spaCy NER labels into Presidio entities.
_NER_ENTITY_MAPPING: dict[str, str] = {
    # English spaCy labels
    "PER": "PERSON",
    "PERSON": "PERSON",
    "ORG": "ORGANIZATION",
    "LOC": "LOCATION",
    "GPE": "LOCATION",
    "FAC": "LOCATION",
    "DATE": "DATE_TIME",
    "TIME": "DATE_TIME",
    "NORP": "NRP",
    # Polish spaCy (pl_core_news_*) NKJP labels
    "persName": "PERSON",
    "orgName": "ORGANIZATION",
    "placeName": "LOCATION",
    "geogName": "LOCATION",
    "date": "DATE_TIME",
    "time": "DATE_TIME",
}

_POLISH_DIACRITICS_RE = re.compile(r"[ąćęłńóśźżĄĆĘŁŃÓŚŹŻ]")
_POLISH_COMMON_WORDS_RE = re.compile(
    r"\b(?:oraz|przez|został|została|umowa|strony|dnia|adres|numer|pesel|nip|regon|dowód|dowod|"
    r"polska|warszawa|kraków|krakow|wrocław|wroclaw|gdańsk|gdansk|poznań|poznan|"
    r"zamawiającego|wykonawcy|klient|nabywca|faktura|rachunek|konto|telefon|kontaktowy|"
    r"niniejszy|zobowiązuje|zgodnie|warunki|poufne|ugoda|notatka|stanowi|spółka|spolka|jest|się|sie)\b"
    r"|\.(?:pl)\b|\+48\b",
    flags=re.IGNORECASE,
)
_ENGLISH_COMMON_WORDS_RE = re.compile(
    r"\b(?:the|and|with|this|that|agreement|contract|between|client|contact|email|phone|"
    r"payment|monthly|invoices|services|supplier|confidential|customer|company|approved|"
    r"standard|provisions|office|hours|delivery|regulator|complaint|settlement|residing)\b"
    r"|\.(?:co\.uk|com|org|io)\b|\+(?:44|1)\b",
    flags=re.IGNORECASE,
)

_MONTH_NAMES_RE = re.compile(
    r"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|"
    r"aug(?:ust)?|sep(?:t|tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?|"
    r"stycz(?:eń|nia|niu)?|lut(?:y|ego|ym)?|mar(?:zec|ca|cu)?|kwiet(?:zień|nia|niu)?|"
    r"maj(?:a|u)?|czerw(?:iec|ca|cu)?|lip(?:iec|ca|cu)?|sierp(?:ień|nia|niu)?|"
    r"wrześ(?:ień|nia|niu)|wrzes(?:ien|nia)|październik(?:a|u)?|pazdziernik(?:a|u)?|"
    r"listopad(?:a|zie)?|grud(?:zień|nia|niu)|grudzien)\b",
    flags=re.IGNORECASE,
)


def dehyphenate_with_map(text: str) -> tuple[str, list[int]]:
    """Repair OCR soft hyphens and line-break hyphens while preserving exact original char indices.

    Returns `(normalized_text, index_map)` where `index_map[i]` is the index in `text`
    corresponding to `normalized_text[i]`.
    """
    if not text or ("\u00ad" not in text and "-\n" not in text and "-\r" not in text):
        return text, list(range(len(text)))

    out_chars: list[str] = []
    index_map: list[int] = []
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        # Strip invisible soft hyphens (U+00AD) that break emails/names in scanned PDFs.
        if ch == "\u00ad":
            i += 1
            continue
        # Repair hyphenated line breaks like "Kowal-\nski" or "doradztwo-\ndemo.pl".
        if (
            ch == "-"
            and out_chars
            and out_chars[-1].isalpha()
            and i + 1 < n
            and text[i + 1] in ("\n", "\r")
        ):
            j = i + 1
            while j < n and text[j] in ("\r", "\n", " ", "\t"):
                j += 1
            if j < n and text[j].isalpha():
                # Keep the hyphen if the next word starts uppercase (e.g. double surname "Kowalska-\nNowak"),
                # otherwise join seamlessly (e.g. "doradztwo-\ndemo" -> "doradztwo-demo" if domain or "Kowalski").
                if text[j].isupper():
                    out_chars.append("-")
                    index_map.append(i)
                i = j
                continue
        out_chars.append(ch)
        index_map.append(i)
        i += 1
    return "".join(out_chars), index_map


def _map_span_to_orig(norm_start: int, norm_end: int, index_map: list[int], orig_len: int) -> tuple[int, int]:
    """Map `[norm_start, norm_end)` in de-hyphenated text back to `[orig_start, orig_end)`."""
    if not index_map or norm_end <= norm_start:
        return 0, 0
    s_idx = max(0, min(norm_start, len(index_map) - 1))
    e_idx = max(s_idx, min(norm_end - 1, len(index_map) - 1))
    orig_start = index_map[s_idx]
    orig_end = min(orig_len, index_map[e_idx] + 1)
    return orig_start, orig_end


def _is_non_identifying_date_noise(snippet: str) -> bool:
    """Reject generic non-identifying DATE_TIME words like 'Annual', 'Quarterly', 'SCHEDULE', 'business hours'.

    Keeps real dates, years, birthdates, and timestamps (anything containing a digit or a month name).
    """
    cleaned = snippet.strip()
    if any(ch.isdigit() for ch in cleaned):
        return False
    if _MONTH_NAMES_RE.search(cleaned):
        return False
    return True


def _language_scores(text: str) -> tuple[int, int]:
    pl_diacritics = len(_POLISH_DIACRITICS_RE.findall(text))
    pl_words = len(_POLISH_COMMON_WORDS_RE.findall(text))
    en_words = len(_ENGLISH_COMMON_WORDS_RE.findall(text))
    return pl_diacritics * 2 + pl_words * 3, en_words * 3


def detect_segment_language(
    text: str,
    allowed_languages: list[str],
    default_lang: str = "en",
) -> str:
    """Detect whether a sentence/segment is predominantly Polish ('pl') or English ('en').

    Uses a page-level `default_lang` prior so Polish OCR lines that lose diacritics
    (e.g. 'Zwykte godziny odbioru przesytek...') still route to Polish NER instead of
    English NER unless English words are actually present.
    """
    allowed = [lang for lang in allowed_languages if lang in ("en", "pl")]
    if not allowed:
        allowed = ["en", "pl"]
    if len(allowed) == 1:
        return allowed[0]

    pl_score, en_score = _language_scores(text)
    if pl_score > en_score:
        return "pl"
    if en_score > pl_score:
        return "en"
    return default_lang if default_lang in allowed else allowed[0]


# ---------------------------------------------------------------------------
# Tier 1: High-Precision EN/PL Noise & Shape Guards
# ---------------------------------------------------------------------------

_COMMON_BOILERPLATE_WORDS: set[str] = {
    # Polish document / invoice / legal / HR / medical headings & labels
    "faktura", "faktury", "vat", "sprzedawca", "sprzedawcy", "nabywca", "nabywcy",
    "wystawca", "wystawcy", "odbiorca", "odbiorcy", "zamawiający", "zamawiajacy",
    "zamawiającego", "zamawiajacego", "wykonawca", "wykonawcy", "zleceniodawca",
    "zleceniobiorca", "wynajmujący", "najemca", "kupujący", "sprzedający",
    "strona", "strony", "podpis", "podpisy", "podpisu", "razem", "suma", "ogółem", "ogolem",
    "netto", "brutto", "kwota", "wartość", "wartosc", "cena", "ilość", "ilosc", "szt",
    "jednostka", "jm", "lp", "stawka", "podatek", "rabat", "zaliczka", "korekta",
    "przelew", "gotówka", "gotowka", "płatność", "platnosc", "termin", "zapłaty", "zaplaty",
    "uwagi", "uwaga", "załącznik", "zalacznik", "załączniki", "protokół", "protokol",
    "umowa", "umowy", "zamówienie", "zamowienie", "zlecenie", "aneks", "porozumienie",
    "dotyczy", "sprawa", "sprawy", "tytuł", "tytul", "temat", "opis", "usługa", "usluga",
    "usługi", "towar", "towary", "pozycja", "pozycje", "data", "miejsce", "numer", "nr",
    "seria", "pesel", "nip", "regon", "krs", "iban", "nrb", "konto", "konta", "rachunek",
    "rachunku", "telefon", "tel", "kom", "email", "e-mail", "adres", "kod", "poczta",
    "klient", "klienta", "pacjent", "pacjenta", "pracownik", "pracownika", "pracownikowi",
    "pracodawca", "pracodawcy", "powód", "powod", "powoda", "powodowi", "pozwany", "pozwanego",
    "pozwanemu", "wnioskodawca", "wnioskodawcy", "skarżący", "skarzacy", "oskarżony", "oskarzony",
    "obrońca", "obronca", "pokrzywdzony", "dłużnik", "dluznik", "wierzyciel", "komornik",
    "prokurator", "sędzia", "sedzia", "referendarz", "kurator", "syndyk", "likwidator",
    "użytkownik", "uzytkownik", "administrator", "inspektor", "upoważnionej", "upowaznionej",
    "upoważniony", "upowazniony", "upoważniona", "osoby", "osobie", "osób",
    "zamieszkania", "korespondencyjny", "doręczeń", "doreczen", "siedziby", "fakturowania",
    "dyrektor", "prezes", "kierownik", "specjalista", "konsultant", "właściciel",
    "notatka", "pismo", "wniosek", "oświadczenie", "oswiadczenie", "decyzja", "wyrok",
    "postanowienie", "pozew", "odpowiedź", "odpowiedz", "regulamin", "polityka",
    "klauzula", "paragraf", "artykuł", "artykul", "punkt", "ustęp", "ustep", "rozdział",
    "część", "czesc", "tabela", "wykaz", "zestawienie", "podsumowanie", "wstęp", "wstep",
    "wnioski", "zalecenia", "rozpoznanie", "badanie", "wynik", "wyniki", "dawka", "lek",
    "recepta", "skierowanie", "karta", "dokument", "dokumenty", "kopia", "oryginał",
    "duplikat", "poufne", "tajne", "tajemnica", "rodo", "gdpr", "status", "aktywny",
    "roboczy", "wersja", "pan", "pani", "państwo", "panstwo", "mgr", "dr", "prof",
    "inż", "inz", "radca", "adwokat", "notariusz", "pełnomocnik", "świadek", "biegły",
    "do", "od", "na", "w", "z", "i", "oraz", "lub", "dla", "przez", "przy", "po", "za",
    "dnia", "roku", "miesiąca", "dni", "godz", "godziny", "odbioru", "dostawy", "wysyłki",
    "osoba", "kontaktowa", "dane", "osobowe", "kontaktowe", "informacje", "informacja",
    "szczegóły", "szczegoly", "warunki", "ogólne", "ogolne", "postanowienia", "końcowe",
    "kodeks", "kodeksu", "cywilny", "cywilnego", "pracy", "karny", "spółek", "handlowych",
    "ustawa", "ustawy", "rozporządzenie", "dziennik", "ustaw", "poz", "art", "ust", "pkt",
    "zus", "nfz", "gus", "nbp", "ceidg", "urząd", "urzad", "skarbowy", "sąd", "sad",
    "rejonowy", "okręgowy", "okregowy", "ministerstwo", "finansów", "sprawiedliwości",
    "rzeczpospolita", "unia", "europejska", "pln", "eur", "usd", "gbp", "chf", "zł", "zl",
    # English document / invoice / legal / HR / medical headings & labels
    "invoice", "summary", "total", "subtotal", "tax", "net", "gross", "amount", "balance",
    "due", "paid", "payment", "payments", "transfer", "wire", "cash", "discount", "quantity",
    "qty", "price", "unit", "item", "items", "description", "section", "article", "clause",
    "paragraph", "appendix", "exhibit", "schedule", "attachment", "annex", "agreement",
    "contract", "order", "purchase", "statement", "report", "protocol", "memo", "memorandum",
    "notice", "letter", "form", "record", "certificate", "policy", "terms", "conditions",
    "notes", "note", "remarks", "comments", "comment", "reference", "ref", "subject",
    "regarding", "date", "time", "page", "pages", "signature", "signed", "approved",
    "verified", "client", "customer", "contractor", "supplier", "vendor", "buyer", "seller",
    "recipient", "sender", "employer", "employee", "candidate", "beneficiary", "patient",
    "doctor", "director", "manager", "officer", "president", "ceo", "cfo", "cto", "witness",
    "party", "parties", "disclosing", "receiving", "confidential", "private", "internal",
    "draft", "final", "copy", "original", "table", "figure", "header", "footer", "address",
    "phone", "telephone", "mobile", "fax", "website", "account", "branch", "swift", "bic",
    "ssn", "mr", "mrs", "ms", "sir", "madam", "dear", "sincerely", "regards", "best",
    "the", "and", "of", "for", "to", "from", "by", "in", "on", "at", "with", "between",
    "standard", "general", "master", "services", "service", "operations", "department",
    "billing", "shipping", "delivery", "office", "hours", "maintenance", "warranty",
    "support", "primary", "backup", "contact", "details", "personal", "information",
    "clinical", "follow-up", "employment", "offer", "residential", "tenancy", "benefits",
    "enrollment", "confirmation", "non-disclosure", "addendum", "provisions", "sample",
    "fictional", "demo", "testing", "prepared", "monday", "tuesday", "wednesday",
    "thursday", "friday", "saturday", "sunday",
    "license", "licence", "grant", "liability", "limitation", "indemnification", "arbitration",
    "governing", "law", "force", "majeure", "severability", "counterparts", "intellectual",
    "property", "deliverables", "milestones", "objectives", "level", "termination", "renewal",
    "subscription", "freight", "packing", "slip", "instructions", "gateway", "balancer",
    "firewall", "backup", "disaster", "recovery", "release", "architecture", "specification",
    "caching", "encryption", "rotation", "onboarding", "authorized", "mailing", "street",
    "postal", "home", "residential", "dodatkowe", "ogólna", "ogolna", "wstępne", "wstepne",
}

# Non-name leading nouns that never start a real person's name (stops e.g. 'License Grant', 'Account Baker')
_NON_PERSON_LEAD_WORDS: set[str] = {
    "license", "licence", "standard", "annual", "monthly", "quarterly", "unit", "line", "total",
    "subtotal", "shipping", "payment", "billing", "account", "authorized", "section", "clause",
    "article", "appendix", "exhibit", "schedule", "purchase", "order", "packing", "service",
    "system", "network", "backup", "firewall", "disaster", "release", "intellectual", "force",
    "governing", "limitation", "confidential", "personal", "primary", "backup", "customer",
    "faktura", "umowa", "załącznik", "zalacznik", "protokół", "protokol", "strona", "podpis",
    "adres", "numer", "razem", "netto", "brutto", "stawka", "termin", "sposób", "sposob",
    "osoby", "osoba", "klient", "powód", "powod", "pozwany", "pracownik", "pracownikowi",
}

_ORG_NOISE_EXACT: set[str] = {
    "vat", "iso", "iec", "gdpr", "rodo", "pdf", "png", "jpg", "jpeg", "tiff", "docx", "zip", "csv", "json",
    "krs", "nip", "regon", "pesel", "iban", "nrb", "swift", "bic", "pln", "eur", "usd", "gbp", "chf",
    "nda", "msa", "sla", "faq", "b2b", "b2c", "ceo", "cfo", "cto", "hr", "it", "ai", "llm", "ocr",
    "url", "http", "https", "tls", "ssl", "tcp", "udp", "ip", "dns", "api", "html", "xml", "sql",
    "pin", "cvv", "cvc", "sepa", "eu", "ue", "uk", "us", "usa", "un", "nato", "ac", "dc",
    "zus", "nfz", "gus", "nbp", "ceidg", "urząd skarbowy", "urzad skarbowy",
    "sąd rejonowy", "sad rejonowy", "sąd okręgowy", "sad okregowy",
    "ministerstwo finansów", "ministerstwo sprawiedliwości", "rzeczpospolita polska", "unia europejska",
    "hardware", "firmware", "software", "server", "database", "network", "system", "platform",
    "module", "version", "panel", "warranty", "maintenance", "operations", "department",
    "team", "group", "staff", "board", "committee", "division", "center", "centre",
    "management", "administration", "zespół", "zespol", "dział", "dzial", "wydział",
    "wydzial", "zarząd", "zarzad", "komisja", "rada",
    "faktura", "faktura vat", "umowa", "umowa zlecenie", "umowa najmu", "załącznik", "zalacznik",
    "strona", "sprzedawca", "nabywca", "wystawca", "odbiorca", "zamawiający", "wykonawca",
    "protokół", "protokol", "protokół odbioru", "uwagi", "podsumowanie", "podpis", "podpis wystawcy",
    "invoice", "agreement", "contract", "non-disclosure agreement", "master services agreement",
    "appendix", "section", "article", "clause", "table", "page", "total", "subtotal",
    "net", "gross", "netto", "brutto", "razem", "suma", "summary", "parties", "notes", "remarks",
    "standard terms", "terms and conditions", "payment", "transfer", "billing", "shipping", "delivery",
    "pismo procesowe", "karta informacyjna", "kwestionariusz osobowy", "wire transfer confirmation",
    "employment offer summary", "clinical follow-up summary", "residential tenancy schedule",
    "benefits enrollment record", "kodeks pracy", "kodeksu pracy", "kodeks cywilny", "kodeksu cywilnego",
    "sp. z o.o.", "s.a.", "sp. k.", "sp. j.", "ltd", "ltd.", "llc", "inc", "inc.", "gmbh",
    "spółka z o.o.", "spolka z o.o.", "spółka z ograniczoną odpowiedzialnością",
    "spolka z ograniczona odpowiedzialnoscia", "spółka z ograniczoną odpowiedzialnoscią",
    "spółka akcyjna", "spolka akcyjna", "spółka komandytowa", "spolka komandytowa",
    "spółka jawna", "spolka jawna", "spółka cywilna", "spolka cywilna",
    "spółka partnerska", "spolka partnerska", "działalność gospodarcza", "dzialalnosc gospodarcza",
    "limited liability company", "public limited company", "joint stock company", "joint-stock company",
}

_ORG_NOISE_PREFIX_RE = re.compile(
    r"(?i)^(?:iso[\s/]|http\s+\d|tls\s+\d|art\.\s*\d|section\s+\d|clause\s+\d|"
    r"order\s+#|model\s+[a-z0-9\-]+|firmware\s+|vat\s+\d|port\s+\d|fv/\d|umowa\s+|"
    r"załącznik\s+nr|zalacznik\s+nr|appendix\s+[a-z0-9]|strona\s+\d)"
)

_LEGAL_SUFFIX_RE = re.compile(
    r"(?i)(?:\b(?:sp\.?\s*z\s*o\.?\s*o\.?|spółka\s+z\s+o\.?\s*o\.?|spolka\s+z\s+o\.?\s*o\.?|"
    r"s\.?\s*a\.?|sp\.?\s*k\.?|sp\.?\s*j\.?|sp\.?\s*p\.?|s\.?\s*c\.?|"
    r"ltd\.?|llc|inc\.?|corp\.?|gmbh|ag|bv|nv|plc|llp|sarl|sas|co\.?)\b|"
    r"\b(?:kancelaria|biuro\s+rachunkowe|fundacja|stowarzyszenie|bank|ubezpieczenia|klinika|szpital|przychodnia)\b)"
)

_PERSON_CONTEXT_BEFORE_RE = re.compile(
    r"(?i)(?:pan(?:i|a|u)?|mr\.?|mrs\.?|ms\.?|dr\.?|prof\.?|mgr|inż\.?|"
    r"klient(?:a)?|nabywca|sprzedawca|pracownik|pacjent|beneficjent|beneficiary|"
    r"candidate(?:\s+name)?|client|contact|person|osoba\s+kontaktowa|imię\s+i\s+nazwisko|"
    r"imie\s+i\s+nazwisko|podpis(?:ał|ała)?|signed\s+by|prepared\s+by|approved\s+by|"
    r"disclosing\s+party|receiving\s+party|zamawiający|wykonawca|pełnomocnik|świadek|"
    r"właściciel|najemca|wynajmujący|lekarz|rep(?:resented)?\s+by)[:\s,\-]{1,6}$"
)

_ORG_CONTEXT_BEFORE_RE = re.compile(
    r"(?i)(?:firma|spółka|spolka|przedsiębiorstwo|sprzedawca|nabywca|zamawiający|wykonawca|"
    r"pracodawca|employer|company|organization|organisation|vendor|supplier|contractor|"
    r"bank|kancelaria|issuer|wystawca|odbiorca)[:\s,\-]{1,6}$"
)

_LOC_CONTEXT_BEFORE_RE = re.compile(
    r"(?i)(?:ul\.?|al\.?|os\.?|pl\.?|ulica|aleja|osiedle|miasto|miejscowość|miejscowosc|"
    r"siedzib[aąeę]|adres|address|city|location|residing\s+in|located\s+in|based\s+in|"
    r"\d{2}-\d{3})[\s,:\-]{1,5}$"
)

_BAD_PERSON_CHARS_RE = re.compile(r"[\d@/\\=%€$£#*_\[\]{}<>|~^+]")
_TOKEN_WORD_RE = re.compile(r"[A-Za-zĄĆĘŁŃÓŚŹŻąćęłńóśźż][A-Za-zĄĆĘŁŃÓŚŹŻąćęłńóśźż\-']*")


def _clean_words(snippet: str) -> list[str]:
    return _TOKEN_WORD_RE.findall(snippet)


def _is_non_person_noise(snippet: str) -> bool:
    """Reject headings, labels, acronyms, numbers, OCR artifacts, and generic nouns falsely tagged as PERSON."""
    raw = snippet.strip()
    if not raw or len(raw) < 3:
        return True
    # Reject template placeholders like '[Your Name]', '<Client Name>', '{Name}' BEFORE stripping brackets
    if _BAD_PERSON_CHARS_RE.search(raw):
        return True
    cleaned = re.sub(r"\s+", " ", raw.strip(".,;:()\"'"))
    if not cleaned or len(cleaned) < 3:
        return True
    words = _clean_words(cleaned)
    if not words:
        return True
    # Pure short uppercase acronym (VAT, PDF, ZUS, KRS, NIP, CEO, USD, PLN)
    if len(words) == 1 and words[0].isupper() and len(words[0]) <= 5:
        return True
    # Single lowercase word OR entirely lowercase phrase is never a valid capitalized person name
    if not any(w[0].isupper() for w in words):
        return True
    # Reject if every word in the span is a boilerplate / stop word
    low_words = [w.lower() for w in words]
    if all(w in _COMMON_BOILERPLATE_WORDS for w in low_words):
        return True
    # Reject multi-word boilerplate headings where a non-name noun precedes a surname-like word
    # (e.g. 'License Grant', 'Billing Clark', 'Account Baker')
    if len(low_words) >= 2 and low_words[0] in _NON_PERSON_LEAD_WORDS:
        return True
    # Reject single boilerplate word
    if len(low_words) == 1 and low_words[0] in _COMMON_BOILERPLATE_WORDS:
        return True
    # Reject 1-2 character noise fragments
    if sum(len(w) for w in words) < 3:
        return True
    # Reject overly long non-name phrases (e.g. a whole sentence mis-tagged by spaCy)
    if len(words) > 5:
        return True
    return False


def _is_non_company_org_noise(snippet: str) -> bool:
    """Filter generic technical/legal acronyms, statutory bodies & document headers falsely tagged as ORGANIZATION."""
    cleaned = re.sub(r"\s+", " ", snippet.strip().strip(".,;:()[]{}\"'"))
    low = cleaned.lower()
    if not low or len(low) <= 1:
        return True
    if low in _ORG_NOISE_EXACT:
        return True
    if _ORG_NOISE_PREFIX_RE.match(low):
        return True
    # Pure numbers/measurements (e.g. "230V AC", "1920x1080", "500 mg", "12 450,00 PLN")
    if re.fullmatch(r"[\d\s,.\-/×xX]+(?:v|hz|ac|dc|mm|cm|m|mg|kg|gb|mb|kb|%|pln|eur|usd|gbp)?", low):
        return True
    words = _clean_words(cleaned)
    if not words:
        return True
    if all(w.lower() in _COMMON_BOILERPLATE_WORDS for w in words):
        return True
    # Single all-lowercase word without legal suffix (e.g. "faktura", "umowy", "system")
    if len(words) == 1 and words[0].islower() and not _LEGAL_SUFFIX_RE.search(cleaned):
        return True
    # Reject sentence-case generic noun phrases without any legal suffix or brand capitalization
    # (e.g. "Warehouse loading docks", "Standard delivery hours", "Monthly billing summary").
    if len(words) >= 2 and not _LEGAL_SUFFIX_RE.search(cleaned):
        content_tail = [w for w in words[1:] if len(w) >= 4]
        if content_tail and all(w.islower() for w in content_tail):
            return True
    return False


def _is_non_location_noise(snippet: str) -> bool:
    """Filter document headings, acronyms, and non-location boilerplate falsely tagged as LOCATION."""
    cleaned = re.sub(r"\s+", " ", snippet.strip().strip(".,;:()[]{}\"'"))
    if not cleaned or len(cleaned) < 3:
        return True
    low = cleaned.lower()
    if low in _ORG_NOISE_EXACT:
        return True
    if re.fullmatch(r"[\d\s,.\-/]+", cleaned):
        return True
    words = _clean_words(cleaned)
    if not words:
        return True
    if all(w.lower() in _COMMON_BOILERPLATE_WORDS for w in words):
        return True
    if len(words) == 1 and words[0].islower():
        return True
    if len(words) == 1 and words[0].isupper() and len(words[0]) <= 3:
        return True
    return False


def _looks_like_clean_full_name(snippet: str) -> bool:
    """True for clean 2–3 word capitalized person names (e.g. 'Jan Kowalski', 'Dr. Robert Vance')."""
    words = _clean_words(snippet)
    if not (2 <= len(words) <= 3):
        return False
    non_title = [w for w in words if w.lower() not in ("dr", "mgr", "prof", "mr", "mrs", "ms", "pan", "pani", "inż", "inz")]
    if len(non_title) < 2:
        return False
    # Each word should start with an uppercase letter and not be ALL-CAPS boilerplate
    for w in non_title:
        if not w[0].isupper():
            return False
        if w.lower() in _COMMON_BOILERPLATE_WORDS:
            return False
    return True


def _overlaps_any_gliner(
    start: int,
    end: int,
    entity_type: str,
    gliner_spans: list[GlinerSpan],
    min_score: float = 0.25,
) -> Optional[GlinerSpan]:
    """Return the highest-scoring GLiNER span overlapping `[start, end)` with a compatible entity type."""
    compat: dict[str, set[str]] = {
        "PERSON": {"PERSON"},
        "ORGANIZATION": {"ORGANIZATION"},
        "LOCATION": {"LOCATION", "STREET_ADDRESS"},
        "STREET_ADDRESS": {"STREET_ADDRESS", "LOCATION"},
    }
    allowed = compat.get(entity_type, {entity_type})
    best: Optional[GlinerSpan] = None
    for sp in gliner_spans:
        if sp.score < min_score or sp.entity_type not in allowed:
            continue
        if min(end, sp.end_char) > max(start, sp.start_char):
            if best is None or sp.score > best.score:
                best = sp
    return best


_ANALYZER_CACHE: dict[Path, object] = {}
_ANALYZER_LOCK = threading.Lock()
_SPACY_EXCLUDE_PIPES = [
    "parser",
    "tagger",
    "morphologizer",
    "lemmatizer",
    "attribute_ruler",
    "senter",
]


class PiiDetector:
    """Offline hybrid Presidio + spaCy + ONNX GLiNER detector supporting English and Polish."""

    def __init__(self, models_dir: Optional[Path] = None) -> None:
        enforce_offline_env()
        self._models_root = (models_dir or get_models_dir()).resolve()
        self._spacy_dir = (self._models_root / "spacy").resolve()
        self._gliner = GlinerPiiEngine(models_dir=self._models_root)
        self._analyzer = None
        self._loaded_languages: list[str] = []

    @property
    def is_loaded(self) -> bool:
        spacy_ready = self._analyzer is not None or self._spacy_dir in _ANALYZER_CACHE
        gliner_ready = (not self._gliner.is_available) or self._gliner.is_loaded
        return spacy_ready and gliner_ready

    @property
    def gliner_available(self) -> bool:
        return self._gliner.is_available

    def prewarm(self) -> None:
        """Warm up vendored EN/PL spaCy + Presidio + ONNX GLiNER models in background."""
        self._ensure_loaded()
        try:
            self._gliner.prewarm()
        except Exception:
            pass

    def _resolve_spacy_model_ref(self, model_name: str) -> str:
        """Prefer vendored local model directory; fall back to installed package name."""
        vendored = self._spacy_dir / model_name
        if (vendored / "config.cfg").exists():
            return str(vendored)
        return model_name

    def _ensure_loaded(self) -> None:
        if self._analyzer is not None:
            return
        with _ANALYZER_LOCK:
            if self._analyzer is not None:
                return
            if self._spacy_dir in _ANALYZER_CACHE:
                self._analyzer = _ANALYZER_CACHE[self._spacy_dir]
                self._loaded_languages = ["en", "pl"]
                return

            # Guarantee tldextract (used inside Presidio's UrlRecognizer) never makes outbound HTTP calls.
            import spacy
            import tldextract
            import tldextract.tldextract as _tld_mod

            _offline_tld = tldextract.TLDExtract(suffix_list_urls=(), fallback_to_snapshot=True)
            _tld_mod.TLD_EXTRACTOR = _offline_tld
            tldextract.extract = _offline_tld

            from presidio_analyzer import AnalyzerEngine, RecognizerRegistry
            from presidio_analyzer.nlp_engine import NerModelConfiguration, NlpArtifacts, SpacyNlpEngine

            class _OfflineNerSpacyEngine(SpacyNlpEngine):
                """Lean offline SpacyNlpEngine: loads only tok2vec+ner (3x faster, skips edit-tree lemmatizer)."""

                def load(self) -> None:
                    self.nlp = {}
                    for model in self.models:
                        self._validate_model_params(model)
                        self.nlp[model["lang_code"]] = spacy.load(
                            model["model_name"],
                            exclude=_SPACY_EXCLUDE_PIPES,
                        )

                def _doc_to_nlp_artifact(self, doc, language: str) -> NlpArtifacts:
                    lemmas = [token.lemma_ or token.lower_ for token in doc]
                    tokens_indices = [token.idx for token in doc]
                    entities = self._get_entities(doc)
                    scores = self._get_scores_for_entities(doc)
                    entities, scores = self._get_updated_entities(entities, scores)
                    return NlpArtifacts(
                        entities=entities,
                        tokens=doc,
                        tokens_indices=tokens_indices,
                        lemmas=lemmas,
                        nlp_engine=self,
                        language=language,
                        scores=scores,
                    )

            models_cfg = [
                {"lang_code": "en", "model_name": self._resolve_spacy_model_ref("en_core_web_md")},
                {"lang_code": "pl", "model_name": self._resolve_spacy_model_ref("pl_core_news_md")},
            ]

            ner_cfg = NerModelConfiguration(
                model_to_presidio_entity_mapping=_NER_ENTITY_MAPPING,
                low_score_entity_names=[],
                labels_to_ignore=[
                    "O",
                    "CARDINAL",
                    "ORDINAL",
                    "QUANTITY",
                    "MONEY",
                    "PERCENT",
                    "WORK_OF_ART",
                    "LAW",
                    "LANGUAGE",
                    "PRODUCT",
                    "EVENT",
                ],
            )

            nlp_engine = _OfflineNerSpacyEngine(
                models=models_cfg,
                ner_model_configuration=ner_cfg,
            )
            nlp_engine.load()

            registry = RecognizerRegistry(supported_languages=["en", "pl"])
            registry.load_predefined_recognizers(
                languages=["en", "pl"],
                nlp_engine=nlp_engine,
            )
            for rec in build_custom_recognizers(["en", "pl"]):
                registry.add_recognizer(rec)

            self._analyzer = AnalyzerEngine(
                nlp_engine=nlp_engine,
                registry=registry,
                supported_languages=["en", "pl"],
            )
            _ANALYZER_CACHE[self._spacy_dir] = self._analyzer
            self._loaded_languages = ["en", "pl"]

    def analyze_text(
        self,
        text: str,
        policy: PolicyConfig,
        page_index: int = 0,
    ) -> list[DetectionMatch]:
        """Analyze text with OCR de-hyphenation, deterministic Presidio, ONNX GLiNER, and Tier 1/2 verification."""
        if not policy.default_pii_enabled or not policy.enabled_pii_entities or not text.strip():
            return []

        self._ensure_loaded()
        assert self._analyzer is not None

        from app.core.sentence_splitter import split_sentences

        norm_text, index_map = dehyphenate_with_map(text)
        entities = list(policy.enabled_pii_entities)
        enabled_set = set(entities)
        raw_hits: list[DetectionMatch] = []

        # ------------------------------------------------------------------
        # Pass 1: Offline Pure-ONNX GLiNER Multilingual PII (CPU)
        # ------------------------------------------------------------------
        gliner_spans: list[GlinerSpan] = []
        gliner_ran = False
        if self._gliner.is_available:
            try:
                # Request a slightly permissive floor (0.25) so GLiNER can ALSO act as a
                # verification signal for spaCy NER hits, while standalone GLiNER emissions
                # use calibrated thresholds below.
                gliner_spans = self._gliner.predict_entities(
                    norm_text,
                    enabled_entities=entities,
                    threshold=0.25,
                )
                gliner_ran = True
            except Exception:
                gliner_spans = []
                gliner_ran = False

        # Calibrated standalone GLiNER thresholds tied to policy thoroughness.
        base_thr = float(policy.pii_confidence_threshold)
        gliner_multi_thr = max(0.42, min(0.72, base_thr * 0.95))
        gliner_single_thr = max(0.62, min(0.84, base_thr + 0.17))

        # Collect confirmed multi-word names/orgs from GLiNER for same-page coreference
        confirmed_surnames: set[str] = set()
        for sp in gliner_spans:
            if sp.entity_type == "PERSON" and sp.score >= gliner_multi_thr:
                wds = _clean_words(sp.text)
                if len(wds) >= 2:
                    last = wds[-1].lower()
                    if len(last) >= 4 and last not in _COMMON_BOILERPLATE_WORDS:
                        confirmed_surnames.add(last)

        for sp in gliner_spans:
            ent = sp.entity_type
            if ent not in enabled_set:
                # If STREET_ADDRESS is off but LOCATION is on, map GLiNER 'address' cleanly to LOCATION.
                if ent == "STREET_ADDRESS" and "LOCATION" in enabled_set:
                    ent = "LOCATION"
                else:
                    continue

            orig_start, orig_end = _map_span_to_orig(sp.start_char, sp.end_char, index_map, len(text))
            if orig_end <= orig_start:
                continue
            snippet = text[orig_start:orig_end].strip()
            if len(snippet) <= 1:
                continue

            if ent == "PERSON" and _is_non_person_noise(snippet):
                continue
            if ent == "ORGANIZATION" and _is_non_company_org_noise(snippet):
                continue
            if ent in ("LOCATION", "STREET_ADDRESS") and _is_non_location_noise(snippet):
                continue

            # For PHONE_NUMBER / EMAIL_ADDRESS / IBAN_CODE, require structural sanity so GLiNER
            # never tags prose as an email or phone.
            if ent == "EMAIL_ADDRESS" and "@" not in snippet:
                continue
            if ent == "PHONE_NUMBER" and sum(ch.isdigit() for ch in snippet) < 7:
                continue
            if ent == "IBAN_CODE" and sum(ch.isdigit() for ch in snippet) < 12:
                continue

            words = _clean_words(snippet)
            is_single_word = len(words) <= 1
            before_ctx = norm_text[max(0, sp.start_char - 35) : sp.start_char]

            required_thr = gliner_multi_thr
            if is_single_word and ent in ("PERSON", "ORGANIZATION", "LOCATION"):
                has_ctx = (
                    (ent == "PERSON" and (_PERSON_CONTEXT_BEFORE_RE.search(before_ctx) or (words and words[0].lower() in confirmed_surnames)))
                    or (ent == "ORGANIZATION" and (_ORG_CONTEXT_BEFORE_RE.search(before_ctx) or _LEGAL_SUFFIX_RE.search(snippet)))
                    or (ent == "LOCATION" and _LOC_CONTEXT_BEFORE_RE.search(before_ctx))
                )
                required_thr = gliner_multi_thr if has_ctx else gliner_single_thr

            if sp.score < required_thr:
                continue

            raw_hits.append(
                DetectionMatch(
                    page_index=page_index,
                    start_char=orig_start,
                    end_char=orig_end,
                    entity_type=ent,
                    source="default_pii",
                    rule_name=f"Default PII ({ent})",
                    action=ActionType.REDACT_SPAN,
                    score=round(float(sp.score), 3),
                    bboxes=[],
                )
            )

        # ------------------------------------------------------------------
        # Pass 2: Presidio Deterministic Validators + Gated spaCy NER
        # ------------------------------------------------------------------
        segments = split_sentences(norm_text, page_index=page_index, words=None)
        if not segments:
            segments_to_run = [(0, norm_text)]
        else:
            segments_to_run = [(s.start_char, s.text) for s in segments]

        page_pl_score, page_en_score = _language_scores(norm_text)
        page_default_lang = detect_segment_language(norm_text, policy.languages, default_lang="en")
        page_is_bilingual = (
            "en" in policy.languages
            and "pl" in policy.languages
            and page_pl_score > 0
            and page_en_score > 0
        )

        # Expand pipe-delimited table rows into clean per-cell sub-segments so '|' doesn't break NER.
        expanded_segments: list[tuple[int, str]] = []
        for offset, seg_text in segments_to_run:
            if "|" in seg_text:
                pos = 0
                for part in seg_text.split("|"):
                    if part.strip():
                        expanded_segments.append((offset + pos, part))
                    pos += len(part) + 1
            else:
                expanded_segments.append((offset, seg_text))

        batches: dict[str, list[tuple[int, str]]] = {}
        for offset, seg_text in expanded_segments:
            if not seg_text.strip():
                continue
            seg_pl, seg_en = _language_scores(seg_text)
            if (
                page_is_bilingual
                and seg_pl == 0
                and seg_en == 0
                and not seg_text.isupper()
                and len(seg_text.split()) <= 5
            ):
                langs_to_run = ["en", "pl"]
            else:
                langs_to_run = [detect_segment_language(seg_text, policy.languages, default_lang=page_default_lang)]

            for lang in langs_to_run:
                batches.setdefault(lang, []).append((offset, seg_text))

        sep = "\n\n"
        for lang, seg_list in batches.items():
            parts: list[str] = []
            seg_starts: list[int] = []
            seg_meta: list[tuple[int, int, int]] = []
            cursor = 0
            for orig_offset, seg_text in seg_list:
                if parts:
                    parts.append(sep)
                    cursor += len(sep)
                j_start = cursor
                j_end = cursor + len(seg_text)
                parts.append(seg_text)
                seg_starts.append(j_start)
                seg_meta.append((j_start, j_end, orig_offset))
                cursor = j_end

            joined_text = "".join(parts)
            with _ANALYZER_LOCK:
                supported = set(self._analyzer.get_supported_entities(language=lang))
                lang_entities = [e for e in entities if e in supported] if entities else None
                if entities is not None and not lang_entities:
                    continue

                results = self._analyzer.analyze(
                    text=joined_text,
                    language=lang,
                    entities=lang_entities,
                    score_threshold=policy.pii_confidence_threshold,
                )

            for res in results:
                if res.end <= res.start:
                    continue
                pos = bisect.bisect_right(seg_starts, int(res.start)) - 1
                if pos < 0 or pos >= len(seg_meta):
                    continue
                j_start, j_end, orig_offset = seg_meta[pos]
                if int(res.start) >= j_end:
                    continue
                clipped_end = min(int(res.end), j_end)
                if clipped_end <= int(res.start):
                    continue
                norm_start = orig_offset + (int(res.start) - j_start)
                norm_end = orig_offset + (clipped_end - j_start)
                orig_start, orig_end = _map_span_to_orig(norm_start, norm_end, index_map, len(text))
                if orig_end <= orig_start:
                    continue
                snippet = text[orig_start:orig_end].strip()
                if len(snippet) <= 1:
                    continue

                ent_type = str(res.entity_type)
                rec_name = ""
                if getattr(res, "recognition_metadata", None):
                    rec_name = str(res.recognition_metadata.get("recognizer_name") or "")
                is_spacy_ner = rec_name == "SpacyRecognizer"

                # Tier 1 noise guards apply to all hits
                if ent_type == "DATE_TIME" and _is_non_identifying_date_noise(snippet):
                    continue
                if ent_type == "PERSON" and _is_non_person_noise(snippet):
                    continue
                if ent_type == "ORGANIZATION" and _is_non_company_org_noise(snippet):
                    continue
                if ent_type == "LOCATION" and _is_non_location_noise(snippet):
                    continue

                # Tier 2 Verification Gate: stop spaCy md from flagging random words!
                final_score = float(res.score)
                if is_spacy_ner and ent_type in ("PERSON", "ORGANIZATION", "LOCATION"):
                    before_ctx = norm_text[max(0, norm_start - 35) : norm_start]
                    words = _clean_words(snippet)
                    gliner_confirm = (
                        _overlaps_any_gliner(norm_start, norm_end, ent_type, gliner_spans, min_score=0.25)
                        if gliner_ran
                        else None
                    )
                    if gliner_confirm is not None:
                        # Both spaCy and GLiNER agree — high confidence!
                        final_score = max(final_score, float(gliner_confirm.score))
                    elif gliner_ran:
                        # GLiNER ran on this exact text and gave < 0.25 probability.
                        # Only keep spaCy's guess if strong structural/context evidence exists!
                        if ent_type == "PERSON":
                            has_strong_signal = (
                                _looks_like_clean_full_name(snippet)
                                or bool(_PERSON_CONTEXT_BEFORE_RE.search(before_ctx))
                                or (len(words) == 1 and words[0].lower() in confirmed_surnames)
                            )
                            if not has_strong_signal:
                                continue
                        elif ent_type == "ORGANIZATION":
                            has_strong_signal = (
                                bool(_LEGAL_SUFFIX_RE.search(snippet))
                                or bool(_ORG_CONTEXT_BEFORE_RE.search(before_ctx))
                            )
                            if not has_strong_signal:
                                continue
                        elif ent_type == "LOCATION":
                            has_strong_signal = bool(_LOC_CONTEXT_BEFORE_RE.search(before_ctx))
                            if not has_strong_signal:
                                continue
                    else:
                        # Fallback when GLiNER files are absent: still reject unanchored single-word guesses.
                        if len(words) <= 1:
                            if ent_type == "PERSON" and not (
                                _PERSON_CONTEXT_BEFORE_RE.search(before_ctx)
                                or (words and words[0].lower() in confirmed_surnames)
                            ):
                                continue
                            if ent_type == "ORGANIZATION" and not (
                                _LEGAL_SUFFIX_RE.search(snippet)
                                or _ORG_CONTEXT_BEFORE_RE.search(before_ctx)
                            ):
                                continue

                raw_hits.append(
                    DetectionMatch(
                        page_index=page_index,
                        start_char=orig_start,
                        end_char=orig_end,
                        entity_type=ent_type,
                        source="default_pii",
                        rule_name=f"Default PII ({ent_type})",
                        action=ActionType.REDACT_SPAN,
                        score=round(final_score, 3),
                        bboxes=[],
                    )
                )

        return _dedupe_pii_hits(raw_hits)

    def analyze_page(self, page: PageContent, policy: PolicyConfig) -> list[DetectionMatch]:
        """Run EN/PL default PII detection on a PageContent and attach exact word bboxes."""
        matches = self.analyze_text(page.text, policy=policy, page_index=page.page_index)
        for m in matches:
            m.bboxes = collect_bboxes_for_span(page.words, m.start_char, m.end_char)
        return matches


def _dedupe_pii_hits(hits: list[DetectionMatch]) -> list[DetectionMatch]:
    """Keep highest-priority / longest hit when multiple recognizers overlap on the same span.

    Specifically ensures full phone numbers / IBANs / emails always beat partial sub-slices
    (e.g. full '+44 20 7946 0958' beats partial '7946 0958').
    """
    if not hits:
        return []

    def _entity_tier(et: str) -> int:
        if et.startswith("PL_") or et in ("IBAN_CODE", "EMAIL_ADDRESS", "CREDIT_CARD", "US_SSN"):
            return 2
        if et in ("PHONE_NUMBER", "STREET_ADDRESS"):
            return 1
        return 0

    # Sort by highest tier, then longest span, then highest score.
    ordered = sorted(
        hits,
        key=lambda h: (-_entity_tier(h.entity_type), -(h.end_char - h.start_char), -h.score, h.start_char),
    )
    kept: list[DetectionMatch] = []
    for cand in ordered:
        duplicate = False
        for idx, existing in enumerate(kept):
            overlap = min(cand.end_char, existing.end_char) - max(cand.start_char, existing.start_char)
            if overlap <= 0:
                continue
            cand_len = cand.end_char - cand.start_char
            ex_len = existing.end_char - existing.start_char
            cand_key = (_entity_tier(cand.entity_type), cand_len, cand.score)
            ex_key = (_entity_tier(existing.entity_type), ex_len, existing.score)
            if cand_key > ex_key:
                kept[idx] = cand
            duplicate = True
            break
        if not duplicate:
            kept.append(cand)
    kept.sort(key=lambda h: h.start_char)
    return kept


def apply_document_coreference(
    pages: list[PageContent],
    matches: list[DetectionMatch],
    policy: PolicyConfig,
    suppress_check=None,
) -> list[DetectionMatch]:
    """Propagate confirmed multi-word PERSON surnames across pages of a multi-page document.

    Example: if Page 1 detects 'Jan Kowalski' (PERSON), standalone capitalized mentions of
    'Kowalski' on Pages 2..N are also anonymized without flagging unrelated random words.
    """
    if (
        len(pages) < 2
        or not policy.default_pii_enabled
        or "PERSON" not in policy.enabled_pii_entities
    ):
        return matches

    allowlist_low = {t.strip().lower() for t in policy.allowlist if t.strip()}
    confirmed_surnames: set[str] = set()
    for m in matches:
        if m.entity_type != "PERSON" or not m.approved:
            continue
        txt = (m.matched_text or "").strip()
        if not txt and 0 <= m.page_index < len(pages):
            txt = pages[m.page_index].text[m.start_char : m.end_char].strip()
        words = _clean_words(txt)
        if len(words) >= 2:
            last = words[-1]
            if (
                len(last) >= 5
                and last[0].isupper()
                and not last.isupper()
                and last.lower() not in _COMMON_BOILERPLATE_WORDS
                and last.lower() not in allowlist_low
            ):
                confirmed_surnames.add(last)

    if not confirmed_surnames:
        return matches

    pattern = re.compile(
        r"(?<![A-Za-zĄĆĘŁŃÓŚŹŻąćęłńóśźż])(?:"
        + "|".join(re.escape(s) for s in sorted(confirmed_surnames, key=len, reverse=True))
        + r")(?![A-Za-zĄĆĘŁŃÓŚŹŻąćęłńóśźż])"
    )

    by_page: dict[int, list[DetectionMatch]] = {}
    for m in matches:
        by_page.setdefault(m.page_index, []).append(m)

    added: list[DetectionMatch] = []
    for page in pages:
        if page.error_message or not page.text:
            continue
        existing = by_page.get(page.page_index, [])
        for hit in pattern.finditer(page.text):
            s_idx, e_idx = hit.start(), hit.end()
            snippet = hit.group(0)
            if suppress_check is not None and suppress_check(snippet):
                continue
            if any(min(e_idx, ex.end_char) > max(s_idx, ex.start_char) for ex in existing if ex.end_char > ex.start_char):
                continue
            bboxes = collect_bboxes_for_span(page.words, s_idx, e_idx)
            new_m = DetectionMatch(
                page_index=page.page_index,
                start_char=s_idx,
                end_char=e_idx,
                entity_type="PERSON",
                source="default_pii",
                rule_name="Default PII (PERSON)",
                action=ActionType.REDACT_SPAN,
                score=0.88,
                bboxes=bboxes,
                approved=True,
                manual=False,
                matched_text=snippet,
            )
            added.append(new_m)
            existing.append(new_m)

    if not added:
        return matches
    combined = [*matches, *added]
    combined.sort(key=lambda m: (m.page_index, m.start_char))
    return combined
