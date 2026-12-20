"""Offline EN+PL Presidio PII detector backed by vendored spaCy models + custom checksum validators."""

from __future__ import annotations

import bisect
import re
import threading
from pathlib import Path
from typing import Optional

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


_ORG_NOISE_EXACT: set[str] = {
    "vat", "iso", "iec", "gdpr", "rodo", "pdf", "png", "jpg", "jpeg", "tiff", "docx", "zip", "csv", "json",
    "krs", "nip", "regon", "pesel", "iban", "nrb", "swift", "bic", "pln", "eur", "usd", "gbp", "chf",
    "nda", "msa", "sla", "faq", "b2b", "b2c", "ceo", "cfo", "cto", "hr", "it", "ai", "llm", "ocr",
    "url", "http", "https", "tls", "ssl", "tcp", "udp", "ip", "dns", "api", "html", "xml", "sql",
    "pin", "cvv", "cvc", "iban", "sepa", "eu", "ue", "uk", "us", "usa", "un", "nato", "ac", "dc",
    "hardware", "firmware", "software", "server", "database", "network", "system", "platform",
    "module", "version", "panel", "warranty", "maintenance", "operations", "department",
    "faktura", "faktura vat", "umowa", "umowa zlecenie", "umowa najmu", "załącznik", "strona",
    "invoice", "agreement", "contract", "non-disclosure agreement", "appendix", "section", "article",
    "clause", "table", "page", "total", "subtotal", "net", "gross", "netto", "brutto", "razem", "suma",
    "pismo procesowe", "karta informacyjna", "kwestionariusz osobowy", "wire transfer confirmation",
    "employment offer summary", "clinical follow-up summary", "residential tenancy schedule",
    "benefits enrollment record", "kodeks pracy", "kodeksu pracy", "kodeks cywilny", "kodeksu cywilnego",
    "sp. z o.o.", "s.a.", "sp. k.", "sp. j.", "ltd", "ltd.", "llc", "inc", "inc.", "gmbh",
}

_ORG_NOISE_PREFIX_RE = re.compile(
    r"(?i)^(?:iso[\s/]|http\s+\d|tls\s+\d|art\.\s*\d|section\s+\d|clause\s+\d|"
    r"order\s+#|model\s+[a-z0-9\-]+|firmware\s+|vat\s+\d|port\s+\d|fv/\d|umowa\s+)"
)


def _is_non_company_org_noise(snippet: str) -> bool:
    """Filter generic technical/legal acronyms & document headers falsely tagged as ORGANIZATION by NER."""
    low = re.sub(r"\s+", " ", snippet.strip().strip(".,;:()[]{}\"'")).lower()
    if not low or len(low) <= 1:
        return True
    if low in _ORG_NOISE_EXACT:
        return True
    if _ORG_NOISE_PREFIX_RE.match(low):
        return True
    # Pure numbers/measurements (e.g. "230V AC", "1920x1080", "500 mg", "12 450,00 PLN")
    if re.fullmatch(r"[\d\s,.\-/×xX]+(?:v|hz|ac|dc|mm|cm|m|mg|kg|gb|mb|kb|%|pln|eur|usd|gbp)?", low):
        return True
    return False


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
    """Offline Presidio analyzer supporting English and Polish documents seamlessly."""

    def __init__(self, models_dir: Optional[Path] = None) -> None:
        enforce_offline_env()
        self._spacy_dir = ((models_dir or get_models_dir()) / "spacy").resolve()
        self._analyzer = None
        self._loaded_languages: list[str] = []

    @property
    def is_loaded(self) -> bool:
        return self._analyzer is not None or self._spacy_dir in _ANALYZER_CACHE

    def prewarm(self) -> None:
        """Warm up vendored EN/PL spaCy + Presidio models in background."""
        self._ensure_loaded()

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
        """Analyze raw text using sentence-level EN/PL language routing (zero cross-language NER noise)."""
        if not policy.default_pii_enabled or not policy.enabled_pii_entities or not text.strip():
            return []

        self._ensure_loaded()
        assert self._analyzer is not None

        from app.core.sentence_splitter import split_sentences

        entities = list(policy.enabled_pii_entities)
        raw_hits: list[DetectionMatch] = []

        # Route each sentence/line-block to the matching EN or PL NER model so English NER
        # never hallucinates on Polish prose and Polish NER never hallucinates on English prose.
        segments = split_sentences(text, page_index=page_index, words=None)
        if not segments:
            segments_to_run = [(0, text)]
        else:
            segments_to_run = [(s.start_char, s.text) for s in segments]

        # Compute page-level language prior and detect whether this page is genuinely bilingual.
        page_pl_score, page_en_score = _language_scores(text)
        page_default_lang = detect_segment_language(text, policy.languages, default_lang="en")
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

        # Group segments by routed language so we run ONE batched Presidio/spaCy pass per
        # language per page (~2x faster NER) while preserving exact per-segment character offsets.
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
            seg_meta: list[tuple[int, int, int]] = []  # (joined_start, joined_end, orig_offset)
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
                abs_start = orig_offset + (int(res.start) - j_start)
                abs_end = orig_offset + (clipped_end - j_start)
                snippet = text[abs_start:abs_end].strip()
                if len(snippet) <= 1:
                    continue
                if str(res.entity_type) == "DATE_TIME" and _is_non_identifying_date_noise(snippet):
                    continue
                if str(res.entity_type) == "ORGANIZATION" and _is_non_company_org_noise(snippet):
                    continue
                raw_hits.append(
                    DetectionMatch(
                        page_index=page_index,
                        start_char=abs_start,
                        end_char=abs_end,
                        entity_type=str(res.entity_type),
                        source="default_pii",
                        rule_name=f"Default PII ({res.entity_type})",
                        action=ActionType.REDACT_SPAN,
                        score=float(res.score),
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
        if et == "PHONE_NUMBER":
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
