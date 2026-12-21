"""Offline English / Polish UI localization with atomic persistence."""

from __future__ import annotations

import json
import os
import re
from typing import Literal

from app.core.paths import get_ui_prefs_path

UiLanguage = Literal["en", "pl"]

_CURRENT_LANG: UiLanguage = "pl"
_LOADED: bool = False


def load_language_preference() -> UiLanguage:
    global _CURRENT_LANG, _LOADED
    path = get_ui_prefs_path()
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            val = data.get("language", "pl")
            if val in ("en", "pl"):
                _CURRENT_LANG = val
                _LOADED = True
                return val
        except Exception:
            pass
    _CURRENT_LANG = "pl"
    _LOADED = True
    return "pl"


def get_language() -> UiLanguage:
    if not _LOADED:
        return load_language_preference()
    return _CURRENT_LANG


def set_language(lang: UiLanguage) -> UiLanguage:
    global _CURRENT_LANG, _LOADED
    chosen: UiLanguage = "pl" if lang == "pl" else "en"
    _CURRENT_LANG = chosen
    _LOADED = True
    path = get_ui_prefs_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    data: dict = {}
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                data = {}
        except Exception:
            data = {}
    data["language"] = chosen
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)
    return chosen


# Complete idiomatic Polish UI dictionary (every user-visible string across the app).
PL_TRANSLATIONS: dict[str, str] = {
    # --- Titlebar & Window Controls ---
    "Minimize": "Minimalizuj",
    "Maximize": "Maksymalizuj",
    "Restore": "Przywróć",
    "Close": "Zamknij",
    "Ready": "Gotowy",

    # --- Sidebar & Navigation ---
    "+ New Session": "+ Nowa sesja",
    "Home": "Strona główna",
    "All Sessions": "Wszystkie sesje",
    "SESSIONS": "SESJE",
    "Search sessions...": "Szukaj sesji...",
    "⚙  Settings": "⚙  Ustawienia",
    "Open Global Settings & Rules": "Otwórz ustawienia globalne i reguły",
    "{n} file(s)": "{n} plik(ów)",

    # --- Welcome Page ---
    "Ready to anonymize your documents?": "Gotowy do anonimizacji dokumentów?",
    "Organize your work into sessions, review every highlight before exporting, and return anytime to fine-tune and re-export.": (
        "Organizuj pracę w sesjach, przeglądaj każde zaznaczenie przed eksportem "
        "i wracaj w dowolnym momencie, aby wprowadzić poprawki i ponownie wyeksportować pliki."
    ),
    "Step {n}": "Krok {n}",
    "Create a Session": "Utwórz sesję",
    "Name your batch and drop PDFs or scanned images into the workspace.": (
        "Nazwij swoją paczkę dokumentów i upuść pliki PDF lub skany w oknie roboczym."
    ),
    "Review & Adjust": "Przejrzyj i dopasuj",
    "Click highlights to keep or hide them, draw new boxes, or add session rules.": (
        "Klikaj zaznaczenia, aby je ukryć lub zachować, rysuj własne ramki lub dodaj reguły sesji."
    ),
    "Export Safe ZIP": "Eksportuj bezpieczny ZIP",
    "Save redacted PDFs, clean text files, and Word copies for scanned images.": (
        "Zapisz zanonimizowane pliki PDF, oczyszczony tekst oraz dokumenty Word dla skanów."
    ),
    "Recent Sessions": "Ostatnie sesje",
    "View All →": "Zobacz wszystkie →",
    "No sessions yet. Click '+ New Session' on the left to begin.": (
        "Brak sesji. Kliknij „+ Nowa sesja” po lewej stronie, aby rozpocząć."
    ),
    "{n} file(s)  •  Updated {dt}": "{n} plik(ów)  •  Zaktualizowano {dt}",
    "Open": "Otwórz",

    # --- Session Browser ---
    "Search, reopen, rename, or manage all your saved document anonymization sessions.": (
        "Wyszukuj, otwieraj ponownie, zmieniaj nazwy i zarządzaj wszystkimi zapisanymi sesjami."
    ),
    "Search by session name or document filename...": "Szukaj po nazwie sesji lub pliku...",
    "All Statuses": "Wszystkie statusy",
    "Approved": "Zatwierdzony",
    "In Review": "W trakcie przeglądu",
    "Draft / Empty": "Szkic / Pusta",
    "Ready to Scan": "Gotowa do analizy",
    "Empty": "Pusta",
    "Newest First": "Od najnowszych",
    "Name (A–Z)": "Nazwa (A–Z)",
    "Most Files": "Najwięcej plików",
    "No sessions match your search.": "Brak sesji pasujących do wyszukiwania.",
    "{n} local rule(s)": "{n} reguł(y) sesji",
    "{n} document(s)  •  Created {created}  •  Last updated {updated}": (
        "{n} dokument(ów)  •  Utworzono {created}  •  Ostatnia zmiana {updated}"
    ),
    "Files: {preview}": "Pliki: {preview}",
    " (+{n} more)": " (+{n} więcej)",
    "Rename": "Zmień nazwę",
    "Duplicate": "Duplikuj",
    "Delete": "Usuń",

    # --- Session Prompts & Management ---
    "Scan in Progress": "Trwa analiza",
    "Please wait for the current scan to finish.": "Poczekaj na zakończenie bieżącej analizy.",
    "New Session": "Nowa sesja",
    "Give this session a name (or press Enter to keep the default):": (
        "Nadaj nazwę tej sesji (lub naciśnij Enter, aby zachować domyślną):"
    ),
    "Session {dt}": "Sesja {dt}",
    "Rename Session": "Zmień nazwę sesji",
    "Session name:": "Nazwa sesji:",
    "{name} (Copy)": "{name} (Kopia)",
    "Delete Session": "Usuń sesję",
    "Delete session \"{name}\"?\n(Your original files and any exported ZIPs on disk stay untouched.)": (
        "Usunąć sesję „{name}”?\n(Oryginalne pliki oraz wyeksportowane archiwa ZIP na dysku pozostaną nienaruszone.)"
    ),

    # --- Active Session Workspace ---
    "Session:": "Sesja:",
    "Documents": "Dokumenty",
    "Rules for This Session": "Reguły dla tej sesji",
    "Drop documents or folders here": "Upuść dokumenty lub foldery tutaj",
    "Click or double-click to select files or folders  •  PDF, PNG, JPG, TIFF": (
        "Kliknij lub kliknij dwukrotnie, aby wybrać pliki lub foldery  •  PDF, PNG, JPG, TIFF"
    ),
    "Select Files...": "Wybierz pliki...",
    "Select Folder...": "Wybierz folder...",
    "Select Documents": "Wybierz dokumenty",
    "Select Folder": "Wybierz folder",
    "Documents (*.pdf *.png *.jpg *.jpeg *.tif *.tiff *.bmp *.webp)": (
        "Dokumenty (*.pdf *.png *.jpg *.jpeg *.tif *.tiff *.bmp *.webp)"
    ),
    "Document": "Dokument",
    "Status": "Status",
    "Pages": "Strony",
    "Hidden Details": "Ukryte dane",
    "Hidden Sentences": "Ukryte zdania",
    "Notes": "Uwagi",
    "Actions": "Akcje",
    "Not Scanned": "Niezeskanowany",
    "Ready to Review": "Do przeglądu",
    "Needs Attention": "Wymaga uwagi",
    "Could Not Read": "Błąd odczytu",
    "Scanning...": "Analizowanie...",
    "Scanning documents...": "Analizowanie dokumentów...",
    "Scan complete — ready for review.": "Analiza zakończona — gotowe do przeglądu.",
    "Review document": "Przejrzyj dokument",
    "Remove document from session": "Usuń dokument z sesji",
    "Review Document": "Przejrzyj dokument",
    "Approve Selected ({n})": "Zatwierdź zaznaczone ({n})",
    "Approve Document": "Zatwierdź dokument",
    "Mark Selected as Pending ({n})": "Oznacz zaznaczone jako oczekujące ({n})",
    "Mark as Pending": "Oznacz jako oczekujący",
    "Cancel": "Anuluj",
    "Analyze Documents": "Analizuj dokumenty",
    "Detect personal information and rules across your documents": (
        "Wykryj dane osobowe oraz reguły we wszystkich dokumentach"
    ),
    "Review All Documents": "Przejrzyj wszystkie dokumenty",
    "Open the interactive document reviewer": "Otwórz interaktywny przegląd dokumentów",
    "Export Approved ({n}) (.zip)...": "Eksportuj zatwierdzone ({n}) (.zip)...",
    "Export Approved (.zip)...": "Eksportuj zatwierdzone (.zip)...",
    "Export all {n} approved document(s) into one ZIP archive": (
        "Wyeksportuj wszystkie ({n}) zatwierdzone dokumenty do jednego archiwum ZIP"
    ),
    "Approve at least one document in Review before exporting": (
        "Zatwierdź co najmniej jeden dokument w przeglądzie przed eksportem"
    ),
    "No Documents": "Brak dokumentów",
    "Drop or click above to add at least one document first.": (
        "Upuść lub kliknij powyżej, aby najpierw dodać co najmniej jeden dokument."
    ),
    "Analyze First": "Najpierw przeanalizuj",
    "Click 'Analyze Documents' once before re-scanning with rules.": (
        "Kliknij najpierw „Analizuj dokumenty”, zanim ponownie zastosujesz reguły."
    ),
    "Nothing to Export": "Brak dokumentów do eksportu",
    "Scan at least one document before exporting.": "Przeanalizuj co najmniej jeden dokument przed eksportem.",
    "No Approved Documents": "Brak zatwierdzonych dokumentów",
    "Only approved documents are included in the ZIP export.\n\nOpen a document in 'Review Document' (or 'Scan & Review') and click 'Approve Document' for each file you want to export.": (
        "Eksport ZIP obejmuje wyłącznie zatwierdzone dokumenty.\n\n"
        "Otwórz dokument w przeglądzie i kliknij „Zatwierdź” dla każdego pliku, który chcesz wyeksportować."
    ),
    "Choose Destination Folder for Exported ZIP": "Wybierz folder docelowy dla archiwum ZIP",
    "Export Failed": "Błąd eksportu",
    "Could not create export archive:\n{exc}": "Nie udało się utworzyć archiwum eksportu:\n{exc}",
    "Exported {n} approved document(s): {name}": "Wyeksportowano {n} zatwierdzonych dokumentów: {name}",
    "Export Complete": "Eksport zakończony",
    "\n({n} unapproved document(s) were not included.)": "\n({n} niezatwierdzonych dokumentów pominięto.)",
    "Saved anonymized archive ({n} approved document(s)):\n{path}{skip_note}\n\nIncludes redacted PDFs, extracted anonymized text (.md), Word copies for scanned images, and a summary report.\n\nYou can reopen this session anytime to adjust highlights and re-export.": (
        "Zapisano zanonimizowane archiwum ({n} zatwierdzonych dokumentów):\n{path}{skip_note}\n\n"
        "Zawiera zanonimizowane pliki PDF, wyodrębniony tekst (.md), kopie Word dla skanów oraz raport zbiorczy.\n\n"
        "Możesz w każdej chwili wrócić do tej sesji, poprawić zaznaczenia i wyeksportować ponownie."
    ),
    "Open Folder": "Otwórz folder",
    "Done": "Gotowe",
    "Original File Not Found": "Nie znaleziono pliku źródłowego",
    "Some Original Files Missing": "Brakuje części plików źródłowych",
    "The original document file(s) could not be found on disk (moved or deleted):\n\n": (
        "Nie znaleziono oryginalnych plików na dysku (zostały przeniesione lub usunięte):\n\n"
    ),
    "Skipped missing file(s) that were moved or deleted from disk:\n\n": (
        "Pominięto brakujące pliki, które zostały przeniesione lub usunięte z dysku:\n\n"
    ),

    # --- Rules for This Session Tab ---
    "Applies Only to This Session": "Dotyczy tylko tej sesji",
    "Add phrases or topics to hide only inside this session. Click 'Promote to Global' on any rule if you want it to apply to all future sessions.": (
        "Dodaj frazy lub tematy do ukrycia wyłącznie w tej sesji. "
        "Kliknij „Przenieś do globalnych” na dowolnej regule, aby stosować ją we wszystkich przyszłych sesjach."
    ),
    "+ Add Session Rule": "+ Dodaj regułę sesji",
    "Apply Rules to Documents": "Zastosuj reguły do dokumentów",
    "No session-specific rules yet. Click '+ Add Session Rule' to add phrases or topics for this session only.": (
        "Brak reguł dla tej sesji. Kliknij „+ Dodaj regułę sesji”, aby dodać frazy lub tematy tylko dla tej sesji."
    ),
    "↑ Make Global": "↑ Ustaw jako globalną",
    "Copy this rule into Global Settings so it applies to all future sessions": (
        "Skopiuj tę regułę do Ustawień globalnych, aby działała we wszystkich przyszłych sesjach"
    ),
    "Edit": "Edytuj",
    "Always Keep Visible in This Session (one per line)": "Zawsze pozostawiaj widoczne w tej sesji (po jednym w wierszu)",
    "Words or phrases to keep visible in this session": "Słowa lub frazy, które mają pozostać widoczne w tej sesji",
    "Add Rule for This Session": "Dodaj regułę dla tej sesji",
    "Edit Session Rule": "Edytuj regułę sesji",
    "Added \"{name}\" to Global Settings.": "Dodano „{name}” do Ustawień globalnych.",
    "Added to Global Settings": "Dodano do Ustawień globalnych",
    "\"{name}\" will now apply automatically to all future sessions.": (
        "Reguła „{name}” będzie teraz stosowana automatycznie we wszystkich przyszłych sesjach."
    ),

    # --- Document Review Studio ---
    "Document Review": "Przegląd dokumentu",
    "Document Review  •  {fname}": "Przegląd dokumentu  •  {fname}",
    "DOCUMENTS": "DOKUMENTY",
    "{done} of {total} ready for export": "{done} z {total} gotowych do eksportu",
    "Approve All": "Zatwierdź wszystkie",
    "All Approved ✓": "Wszystkie zatwierdzone ✓",
    "Approve all documents in this session at once": "Zatwierdź jednocześnie wszystkie dokumenty w tej sesji",
    "Export (.zip)": "Eksportuj (.zip)",
    "Export this document or all approved documents in the session": (
        "Wyeksportuj ten dokument lub wszystkie zatwierdzone dokumenty w sesji"
    ),
    "Export This Document (.zip)": "Eksportuj ten dokument (.zip)",
    "Export All Approved (.zip)": "Eksportuj wszystkie zatwierdzone (.zip)",
    "Export All Approved ({n}) (.zip)": "Eksportuj wszystkie zatwierdzone ({n}) (.zip)",
    "Export All Approved (none approved yet)": "Eksportuj wszystkie zatwierdzone (brak zatwierdzonych)",
    "ⓘ  Tips && Legend": "ⓘ  Wskazówki i legenda",
    "Show how to interact with highlights and color legend": "Pokaż instrukcję obsługi zaznaczeń i legendę kolorów",
    "Approve": "Zatwierdź",
    "✓ Approved": "✓ Zatwierdzony",
    "Approve this document (click again to undo)": "Zatwierdź ten dokument (kliknij ponownie, aby cofnąć)",
    "Page {cur} / {total}": "Strona {cur} / {total}",
    "Zoom:": "Powiększenie:",
    "Preview Solid Black Boxes": "Podgląd czarnych ramek",
    "Items on Page": "Elementy na stronie",
    "Anonymized Text": "Zanonimizowany tekst",
    "Anonymize": "Ukryj",
    "Text": "Tekst",
    "Type": "Typ",
    "Coverage": "Zakres",
    "Whole Sentence": "Całe zdanie",
    "Word / Phrase": "Słowo / fraza",
    "Anonymize All on Page": "Ukryj wszystko na stronie",
    "Keep All on Page": "Zachowaj wszystko na stronie",
    "<b>{approved}</b> anonymized  •  <b>{kept}</b> kept visible": (
        "<b>{approved}</b> ukrytych  •  <b>{kept}</b> widocznych"
    ),
    "Click to keep visible  •  Right-click for options": "Kliknij, aby pozostawić widoczne  •  PPM — więcej opcji",
    "Click to anonymize again  •  Right-click for options": "Kliknij, aby ponownie ukryć  •  PPM — więcej opcji",
    "Click & drag to anonymize an area": "Kliknij i przeciągnij, aby zaznaczyć obszar do ukrycia",
    "Keep Visible": "Pozostaw widoczne",
    "Anonymize Only Part of This...": "Ukryj tylko fragment tego tekstu...",
    "Split Into {n} Separate Lines": "Podziel na {n} osobnych wierszy",
    "Delete Manual Box": "Usuń ręczną ramkę",
    "Delete this manual box": "Usuń tę ręczną ramkę",
    "Review Tips & Color Legend": "Wskazówki i legenda kolorów",
    "<b>How to review a document:</b><br>• <b>Click</b> any highlight to keep it visible or anonymize it again.<br>• <b>Right-click</b> any highlight (or double-click a row) to anonymize only part of it or split lines.<br>• <b>Click &amp; drag</b> anywhere on the page to draw a new anonymization box.<br><br><b>Highlight colors:</b><br><span style='color:#60a5fa;'>■ Blue</span> — Personal information<br><span style='color:#f87171;'>■ Red</span> — Full sentence rule<br><span style='color:#38bdf8;'>■ Sky Blue</span> — Added by you / learned pattern<br><span style='color:#94a3b8;'>□ Dashed Gray</span> — Kept visible (will not be hidden)": (
        "<b>Jak przeglądać dokument:</b><br>"
        "• <b>Kliknij</b> dowolne zaznaczenie, aby je zachować lub ponownie ukryć.<br>"
        "• <b>Kliknij prawym przyciskiem</b> zaznaczenie (lub kliknij dwukrotnie wiersz), aby ukryć tylko fragment lub rozdzielić wiersze.<br>"
        "• <b>Kliknij i przeciągnij</b> w dowolnym miejscu strony, aby narysować nową ramkę.<br><br>"
        "<b>Kolory zaznaczeń:</b><br>"
        "<span style='color:#60a5fa;'>■ Niebieski</span> — Dane osobowe<br>"
        "<span style='color:#f87171;'>■ Czerwony</span> — Reguła całego zdania<br>"
        "<span style='color:#38bdf8;'>■ Błękitny</span> — Dodane ręcznie / wyuczony wzorzec<br>"
        "<span style='color:#94a3b8;'>□ Szary przerywany</span> — Pozostawione widoczne"
    ),
    "Choose Destination Folder for {stem}_anonymized.zip": "Wybierz folder docelowy dla {stem}_anonymized.zip",
    "Export Error": "Błąd eksportu",
    "Failed to create ZIP archive:\n{exc}": "Nie udało się utworzyć archiwum ZIP:\n{exc}",
    "Pending review": "Oczekuje na przegląd",

    # --- Review Studio Interactive Sub-Dialogs ---
    "Keep Visible": "Pozostaw widoczne",
    "Keep \"<b>{preview}</b>\" visible for:": "Pozostaw „<b>{preview}</b>” widoczne dla:",
    "Just this one highlight": "Tylko tego jednego zaznaczenia",
    "All occurrences in this session": "Wszystkich wystąpień w tej sesji",
    "Always (this session and all future sessions)": "Zawsze (w tej i wszystkich przyszłych sesjach)",
    "Remember my choice for this session (don't ask again)": "Zapamiętaj mój wybór w tej sesji (nie pytaj ponownie)",
    "Apply": "Zastosuj",
    "Add Anonymization": "Dodaj anonimizację",
    "What should be hidden?": "Co powinno zostać ukryte?",
    "Hide only the selected text": "Ukryj tylko zaznaczony tekst",
    "Hide the whole sentence": "Ukryj całe zdanie",
    "Black out only this box (visual area)": "Zaczernij tylko tę ramkę (obszar wizualny)",
    "Selected text (you can edit it to trim):": "Zaznaczony tekst (możesz go przyciąć):",
    "Leave the rest of the larger highlight visible (replace it with just this part)": (
        "Pozostaw resztę większego zaznaczenia widoczną (zastąp je tylko tym fragmentem)"
    ),
    "Where should this apply?": "Gdzie ma to obowiązywać?",
    "Only this highlight": "Tylko to zaznaczenie",
    "All occurrences in this session": "Wszystkie wystąpienia w tej sesji",
    "Always (this session and all future sessions)": "Zawsze (w tej i przyszłych sesjach)",
    "Also detect similar formats automatically (e.g. {label})": (
        "Automatycznie wykrywaj także podobne formaty (np. {label})"
    ),
    "Also hide sentences with a similar meaning": "Ukrywaj także zdania o podobnym znaczeniu",
    "Hide Text": "Ukryj tekst",
    "Anonymize Only Part of Selection": "Ukryj tylko fragment zaznaczenia",
    "Highlight the exact part you want to hide below. Everything else in this block will stay visible:": (
        "Zaznacz poniżej dokładny fragment, który chcesz ukryć. Pozostała część pozostanie widoczna:"
    ),
    "Also hide this exact fragment everywhere in this session": (
        "Ukrywaj ten dokładny fragment wszędzie w tej sesji"
    ),
    "Select Text": "Zaznacz tekst",
    "Please highlight the exact words or characters you want to hide.": (
        "Zaznacz dokładne słowa lub znaki, które chcesz ukryć."
    ),
    "Hide Selected Part": "Ukryj zaznaczony fragment",

    # --- Global Settings Dialog ---
    "Global Settings": "Ustawienia globalne",
    "⚙ Global Settings": "⚙ Ustawienia globalne",
    "Applies to ALL sessions": "Dotyczy WSZYSTKICH sesji",
    "Personal Information": "Dane osobowe",
    "Catch Phrases & Rules": "Frazy i reguły",
    "Learned Preferences": "Zapamiętane preferencje",
    "Export Options": "Opcje eksportu",
    "Test Your Rules": "Przetestuj reguły",
    "Language": "Język",
    "All global changes are saved automatically and apply across all sessions.": (
        "Wszystkie zmiany globalne są zapisywane automatycznie i obowiązują we wszystkich sesjach."
    ),

    # --- Personal Information Settings Page ---
    "Choose which personal details are detected automatically in all new sessions.": (
        "Wybierz, jakie dane osobowe mają być wykrywane automatycznie we wszystkich nowych sesjach."
    ),
    "Automatically detect personal information": "Automatycznie wykrywaj dane osobowe",
    "General — All Documents": "Ogólne — Wszystkie dokumenty",
    "People && Names": "Osoby i nazwiska",
    "Email Addresses": "Adresy e-mail",
    "Phone Numbers": "Numery telefonów",
    "Bank Accounts (IBAN)": "Konta bankowe (IBAN / NRB)",
    "Credit Card Numbers": "Numery kart płatniczych",
    "Locations && Cities": "Adresy i miejscowości",
    "Organizations && Companies": "Organizacje i firmy",
    "Dates && Times": "Daty i godziny",
    "IP Addresses": "Adresy IP",
    "English — US / UK Documents": "Angielski — Dokumenty US / UK",
    "Social Security Number (US SSN)": "Numer ubezpieczenia (US SSN)",
    "Detection Thoroughness": "Dokładność wykrywania",
    "Choose how cautious the automatic detector should be before highlighting text.": (
        "Określ, jak ostrożnie automatyczny detektor ma zaznaczać potencjalne dane."
    ),
    "Light (Fewer highlights)": "Lekka (mniej zaznaczeń)",
    "Balanced (Recommended)": "Zrównoważona (zalecana)",
    "Thorough (Catch more)": "Dokładna (wykryj więcej)",

    # --- Sentence Rules Settings Page ---
    "Catch Phrases & Custom Rules": "Frazy i własne reguły",
    "Rules listed here apply to ALL sessions automatically. Toggle any rule on/off with one click.": (
        "Reguły z tej listy działają automatycznie we WSZYSTKICH sesjach. Włączaj lub wyłączaj je jednym kliknięciem."
    ),
    "+ Add Global Rule": "+ Dodaj regułę globalną",
    "Import...": "Importuj...",
    "Export...": "Eksportuj...",
    "Reset Defaults": "Przywróć domyślne",
    "No global rules yet. Click '+ Add Global Rule' to create one.": (
        "Brak reguł globalnych. Kliknij „+ Dodaj regułę globalną”, aby utworzyć nową."
    ),
    "Always Keep Visible — Never Hide (one word or phrase per line)": (
        "Zawsze pozostawiaj widoczne — nigdy nie ukrywaj (po jednym w wierszu)"
    ),
    "Words or phrases that should never be anonymized across any session": (
        "Słowa lub frazy, które nigdy nie powinny być anonimizowane w żadnej sesji"
    ),
    "Exact Phrase": "Dokładna fraza",
    "Template (*)": "Szablon (*)",
    "Similar Meaning": "Podobne znaczenie",
    "Hide whole sentence": "Ukryj całe zdanie",
    "Hide matched text only": "Ukryj tylko dopasowany tekst",
    "Highlight for review": "Zaznacz do przeglądu",
    "Import Rules": "Importuj reguły",
    "Export Rules": "Eksportuj reguły",
    "Import Error": "Błąd importu",
    "Could not load rules file:\n{exc}": "Nie udało się wczytać pliku reguł:\n{exc}",
    "Reset Global Rules": "Przywróć domyślne reguły",
    "Reset global personal info and catch phrase rules back to defaults?": (
        "Przywrócić globalne ustawienia danych osobowych oraz reguł do wartości domyślnych?"
    ),

    # --- Rule Editor Dialog ---
    "Custom Catch Rule": "Własna reguła wykrywania",
    "Rule Name:": "Nazwa reguły:",
    "e.g. Confidential settlement / Tajemnica": "np. Poufna ugoda / Tajemnica przedsiębiorstwa",
    "Match Mode:": "Tryb dopasowania:",
    "Exact Phrase(s) — case-insensitive": "Dokładna fraza — bez rozróżniania wielkości liter",
    "Simple Wildcard (* template)": "Prosty szablon ze znakiem *",
    "Similar Meaning (Offline EN/PL AI)": "Podobne znaczenie (AI offline EN/PL)",
    "Action:": "Akcja:",
    "Drop Entire Sentence (black out full sentence)": "Ukryj całe zdanie",
    "Redact Matched Text Only (black out phrase)": "Ukryj tylko dopasowany fragment",
    "Flag Only (highlight for human review)": "Tylko zaznacz (do przeglądu)",
    "Similarity:": "Podobieństwo:",
    "Patterns / Example Sentences (one per line):": "Wzorce / przykładowe zdania (po jednym w wierszu):",
    "Enter one phrase, wildcard template (e.g. 'approved by * for *'), or example sentence per line.": (
        "Wpisz po jednej frazie, szablonie (np. „zatwierdził * dnia *”) lub przykładowym zdaniu w każdym wierszu."
    ),
    "Save Rule": "Zapisz regułę",
    "Missing Information": "Brakujące dane",
    "Please enter a rule name and at least one phrase or example sentence.": (
        "Podaj nazwę reguły oraz co najmniej jedną frazę lub przykładowe zdanie."
    ),

    # --- Learned Memory Settings Page ---
    "Saved automatically when you choose 'Always' while reviewing documents. Applies across all future sessions.": (
        "Zapisywane automatycznie, gdy wybierzesz opcję „Zawsze” podczas przeglądu dokumentów. Działa we wszystkich przyszłych sesjach."
    ),
    "Automatically apply learned preferences during scans": (
        "Automatycznie stosuj zapamiętane preferencje podczas analizy"
    ),
    "Clear All": "Wyczyść wszystko",
    "Patterns ({n})": "Wzorce ({n})",
    "Always Hide ({n})": "Zawsze ukrywaj ({n})",
    "Always Keep ({n})": "Zawsze zachowuj ({n})",
    "No learned formats yet. When you highlight a missed phone number, ID, or code and choose 'Always', its format appears here.": (
        "Brak wyuczonych wzorców. Gdy zaznaczysz pominięty numer telefonu, identyfikator lub kod i wybierzesz „Zawsze”, jego wzorzec pojawi się tutaj."
    ),
    "No saved words or phrases to hide yet.": "Brak zapisanych słów lub fraz do ukrywania.",
    "No saved words or phrases to keep visible yet.": "Brak zapisanych słów lub fraz do pozostawiania widocznych.",
    "Example: {ex}  •  Format: {shape}": "Przykład: {ex}  •  Format: {shape}",
    "Similar meaning sentence": "Zdanie o podobnym znaczeniu",
    "Exact word / phrase": "Dokładne słowo / fraza",
    "Clear Learned Preferences": "Wyczyść zapamiętane preferencje",
    "Remove all saved patterns, phrases, and kept items?": (
        "Usunąć wszystkie zapisane wzorce, frazy oraz wyjątki?"
    ),

    # --- Export Options Settings Page ---
    "Choose which additional anonymized formats are bundled inside every exported ZIP archive alongside redacted PDFs.": (
        "Wybierz, jakie dodatkowe zanonimizowane formaty mają być dołączane do każdego eksportowanego archiwum ZIP obok zanonimizowanych plików PDF."
    ),
    "Files Included in ZIP Archives": "Pliki dołączane do archiwów ZIP",
    "Include extracted anonymized text (.md)": "Dołącz wyodrębniony zanonimizowany tekst (.md)",
    "Includes a clean post-OCR anonymized Markdown file for every exported document": (
        "Dołącza czysty zanonimizowany plik tekstowy Markdown dla każdego wyeksportowanego dokumentu"
    ),
    "Save scanned images as Word documents (.docx)": "Zapisuj skany obrazów jako dokumenty Word (.docx)",
    "Transcribes image files (PNG, JPG, TIFF) into anonymized Word (.docx) files": (
        "Konwertuje pliki graficzne (PNG, JPG, TIFF) do zanonimizowanych dokumentów Word (.docx)"
    ),
    "Visually redacted PDFs, instructions, and a privacy-safe summary report are always included automatically.": (
        "Zanonimizowane pliki PDF, instrukcje oraz bezpieczny raport podsumowujący są zawsze dołączane automatycznie."
    ),

    # --- Playground / Test Your Rules Page ---
    "Paste any sample paragraph below to preview what gets hidden before processing a full batch.": (
        "Wklej poniżej przykładowy akapit, aby sprawdzić, co zostanie ukryte przed uruchomieniem analizy."
    ),
    "<b>Sample Text:</b>": "<b>Przykładowy tekst:</b>",
    "<b>Anonymized Preview:</b>": "<b>Podgląd po anonimizacji:</b>",
    "Run Test": "Uruchom test",
    "Click 'Run Test' to preview detections.": "Kliknij „Uruchom test”, aby zobaczyć wykryte elementy.",
    "Detected Text": "Wykryty tekst",
    "Category / Rule": "Kategoria / Reguła",
    "Action": "Akcja",
    "Found {n} item(s) to hide.": "Znaleziono {n} element(ów) do ukrycia.",
    "Test Error": "Błąd testu",
    "Failed to run test:\n{exc}": "Nie udało się uruchomić testu:\n{exc}",

    # --- Language Settings Page ---
    "Interface Language": "Język interfejsu",
    "Choose the display language for Doc Anonymizer. Document OCR and anonymization always support both English and Polish.": (
        "Wybierz język interfejsu aplikacji Doc Anonymizer. OCR oraz wykrywanie danych zawsze obsługują jednocześnie język angielski i polski."
    ),
    "App Preference": "Ustawienie aplikacji",
    "Display Language": "Język wyświetlania",
    "English": "English (Angielski)",
    "Polski (Polish)": "Polski",
    "Language switches immediately across the entire application.": (
        "Język przełącza się natychmiast w całej aplikacji."
    ),
    # --- Additional exact labels from Review sub-dialogs, Settings & Rule Editor ---
    "Keep Text Visible": "Pozostaw tekst widoczny",
    "Keep <b>\"{preview}\"</b> visible for:": "Pozostaw <b>„{preview}”</b> widoczne dla:",
    "Use this choice automatically for the rest of this review": "Stosuj ten wybór automatycznie do końca tego przeglądu",
    "<b>Highlight with your mouse</b> just the exact words below you want to anonymize. Everything else will stay visible.": (
        "<b>Zaznacz myszką</b> dokładne słowa poniżej, które chcesz ukryć. Pozostała treść pozostanie widoczna."
    ),
    "Apply this exact phrase across the rest of this session": "Zastosuj tę dokładną frazę w całej bieżącej sesji",
    "Anonymize Only Highlighted Part": "Ukryj tylko zaznaczony fragment",
    "Nothing Highlighted": "Nic nie zaznaczono",
    "Highlight at least one word in the text box above first.": "Zaznacz najpierw co najmniej jedno słowo w polu tekstowym powyżej.",
    "<b>Text to anonymize:</b>": "<b>Tekst do ukrycia:</b>",
    "No text detected — will place a black box over this area": "Nie wykryto tekstu — w tym miejscu zostanie umieszczona czarna ramka",
    "<b>What should be anonymized?</b>": "<b>Co powinno zostać ukryte?</b>",
    "Only the selected text": "Tylko zaznaczony tekst",
    "The entire sentence": "Całe zdanie",
    "Just the drawn area (logo, stamp, or signature)": "Tylko narysowany obszar (logo, pieczątka lub podpis)",
    "Replace the larger highlight behind this box": "Zastąp większe zaznaczenie znajdujące się pod tą ramką",
    "<b>Where should this apply?</b>": "<b>Gdzie ma to obowiązywać?</b>",
    "Only here": "Tylko tutaj",
    "Everywhere in this session": "Wszędzie w tej sesji",
    "Match all numbers/codes with this format ({shape})": "Dopasuj wszystkie numery/kody w tym formacie ({shape})",
    "Also catch sentences with similar meaning": "Ukrywaj także zdania o podobnym znaczeniu",
    "Words, templates, or sensitive topics you want hidden across every session. For one-off rules, add them inside a specific session.": (
        "Słowa, szablony lub wrażliwe tematy ukrywane automatycznie w każdej sesji. Jednorazowe reguły możesz dodawać wewnątrz konkretnej sesji."
    ),
    "+ Add Rule": "+ Dodaj regułę",
    "Always Keep Visible (Exceptions — one per line)": "Zawsze widoczne (wyjątki — po jednym w wierszu)",
    "e.g. Public Product Name, Acme Corp Ltd.": "np. Nazwa produktu publicznego, Nazwa firmy",
    "No global rules yet. Click '+ Add Rule' to catch specific phrases or topics.": (
        "Brak reguł globalnych. Kliknij „+ Dodaj regułę”, aby wykrywać wybrane frazy lub tematy."
    ),
    "Enable or disable this rule": "Włącz lub wyłącz tę regułę",
    "Import Rules File": "Importuj plik reguł",
    "JSON Files (*.json)": "Pliki JSON (*.json)",
    "Import Failed": "Błąd importu",
    "Invalid rules file:\n{exc}": "Nieprawidłowy plik reguł:\n{exc}",
    "Export Rules File": "Eksportuj plik reguł",
    "Exported": "Wyeksportowano",
    "Rules saved to:\n{path}": "Zapisano reguły do:\n{path}",
    "Patterns, words, and example sentences remembered from your previous reviews across all sessions.": (
        "Wzorce, słowa i przykładowe zdania zapamiętane z Twoich wcześniejszych przeglądów we wszystkich sesjach."
    ),
    "Use my learned preferences automatically in new sessions": "Automatycznie używaj zapamiętanych preferencji w nowych sesjach",
    "Clear All Learned": "Wyczyść wszystko",
    "Number && Code Patterns": "Wzorce numerów i kodów",
    "Words && Exceptions": "Słowa i wyjątki",
    "Sentence Examples": "Przykładowe zdania",
    "Remove": "Usuń",
    "No number or code patterns learned yet. Draw a box over any missed phone number or ID during review to teach one.": (
        "Brak wyuczonych wzorców numerów lub kodów. Narysuj ramkę na pominiętym numerze telefonu lub identyfikatorze podczas przeglądu, aby dodać wzorzec."
    ),
    "Active Pattern": "Aktywny wzorzec",
    "Paused": "Wstrzymany",
    "Format: {shape}   •   Learned from example: \"{ex}\"": "Format: {shape}   •   Wyuczony z przykładu: „{ex}”",
    "No individual words remembered yet.": "Brak zapamiętanych słów.",
    "Always Hide": "Zawsze ukrywaj",
    "Never Hide": "Nigdy nie ukrywaj",
    "No sentence examples remembered yet.": "Brak zapamiętanych przykładów zdań.",
    "Hide Similar": "Ukrywaj podobne",
    "Keep Similar": "Zachowuj podobne",
    "Edit Sentence Rule": "Edytuj regułę",
    "Add Sentence Rule": "Dodaj regułę",
    "e.g. Confidential legal clause": "np. Poufna klauzula prawna",
    "Match Type:": "Typ dopasowania:",
    "Similarity Threshold:": "Próg podobieństwa:",
    "Case-sensitive matching": "Uwzględniaj wielkość liter",
    "Enter one phrase, wildcard template, or example sentence per line...": (
        "Wpisz po jednej frazie, szablonie z * lub przykładowym zdaniu w wierszu..."
    ),
    "Phrases / Examples\n(one per line):": "Frazy / Przykłady\n(po jednej w wierszu):",
    "Catches sentences containing any exact phrase below (ignores extra spaces).": (
        "Wykrywa zdania zawierające dowolną z poniższych fraz (ignoruje dodatkowe spacje)."
    ),
    "Use * to match any words in between, e.g. 'approved by * for *' or 'zatwierdził * dnia *'.": (
        "Użyj znaku *, aby dopasować dowolne słowa pomiędzy, np. „zatwierdził * dnia *” lub „approved by * for *”."
    ),
    "Paste 2-5 example sentences (English or Polish). Offline AI catches paraphrased sentences with similar meaning.": (
        "Wklej 2–5 przykładowych zdań (po polsku lub angielsku). Offline AI wykryje zdania o zbliżonym znaczeniu."
    ),
    "Missing Name": "Brak nazwy",
    "Please enter a name for this rule.": "Wpisz nazwę tej reguły.",
    "Missing Patterns": "Brak wzorców",
    "Please enter at least one phrase or example sentence.": "Wpisz co najmniej jedną frazę lub przykładowe zdanie.",
    "Exact Phrase(s)": "Dokładna fraza",
    "Simple Wildcard (* template)": "Prosty szablon (*)",
    "Similar Meaning (AI Offline EN/PL)": "Podobne znaczenie (AI Offline EN/PL)",
    "Black out entire sentence": "Ukryj całe zdanie",
    "Black out matched text only": "Ukryj tylko dopasowany tekst",
    "Flag for review (highlight only)": "Zaznacz do przeglądu",

    # --- Analytics Page (Simple Non-Technical View) ---
    "Analytics": "Statystyki",
    "Time Saved & Impact": "Zaoszczędzony czas i efekty",
    "See how much time Doc Anonymizer has saved compared to manually taking screenshots and blacking out information in Paint.": (
        "Sprawdź, ile czasu zaoszczędził Doc Anonymizer w porównaniu z ręcznym robieniem zrzutów ekranu "
        "i zamazywaniem danych w programie Paint."
    ),
    "Total Time Saved": "Zaoszczędzony czas",
    "Compared to manual anonymization": "W porównaniu z ręczną anonimizacją",
    "About {days:.1f} workday(s) saved": "Około {days:.1f} dnia(i) roboczego zaoszczędzone",
    "Faster Than Manual": "Szybciej niż ręcznie",
    "Average speed boost": "Średnie przyspieszenie pracy",
    "Documents Processed": "Przetworzone dokumenty",
    "0 pages total": "Łącznie 0 stron",
    "{pages} page(s) processed": "Przetworzono {pages} stron(y)",
    "Details Hidden Automatically": "Automatycznie ukryte dane",
    "0 full sentences": "0 całych zdań",
    "{spans} detail(s)  •  {sents} sentence(s)": "{spans} danych  •  {sents} zdań",
    "Manual Work vs. Automatic": "Praca ręczna vs. Automatyczna",
    "Minutes Saved per Day": "Zaoszczędzone minuty dziennie",
    "Manual work (Screenshots + Paint)": "Praca ręczna (Zrzuty ekranu + Paint)",
    "With Doc Anonymizer": "Z Doc Anonymizer",
    "You saved approximately {pct:.0f}% of manual redaction time.": (
        "Zaoszczędzono około {pct:.0f}% czasu ręcznej anonimizacji."
    ),
    "Analyze your first document to see time savings here.": (
        "Przeanalizuj pierwszy dokument, aby zobaczyć tutaj zaoszczędzony czas."
    ),
    "Daily time-saved trend will appear after you process documents.": (
        "Wykres dziennych oszczędności czasu pojawi się po przetworzeniu dokumentów."
    ),
    "Estimates are based on typical manual screenshot & Paint redaction time.": (
        "Szacunki opierają się na typowym czasie ręcznej anonimizacji za pomocą zrzutów ekranu i programu Paint."
    ),
    "Advanced Analytics...": "Zaawansowane statystyki...",
    "Open detailed statistical telemetry and CSV/JSON export": (
        "Otwórz szczegółową telemetrię statystyczną oraz eksport CSV/JSON"
    ),

    # --- Hidden Advanced Analytics (Developer & Statistician Screen) ---
    "Advanced Analytics": "Zaawansowane statystyki",
    "Developer & Statistical Telemetry": "Telemetria statystyczna i deweloperska",
    "Granular quality, latency percentiles, entity distributions, and raw zero-PII event logs.": (
        "Szczegółowa jakość wykrywania, percentyle opóźnień, rozkłady kategorii oraz surowe logi zdarzeń (bez danych osobowych)."
    ),
    "Export CSV...": "Eksportuj CSV...",
    "Export JSON...": "Eksportuj JSON...",
    "Reset Data": "Wyczyść dane",
    "Auto Precision": "Precyzja (Precision)",
    "Auto Recall": "Czułość (Recall)",
    "F1 / Zero-Touch": "F1 / Bez poprawek",
    "Scan Latency / Page": "Czas skanowania / str.",
    "Review Time / Doc": "Czas przeglądu / dok.",
    "OCR Confidence & RL": "Pewność OCR i RL",
    "FP rejected: {fp}": "Odrzucone FP: {fp}",
    "FN manual added: {fn}": "Ręcznie dodane FN: {fn}",
    "Zero-touch approvals: {zt}": "Zatwierdzenia bez poprawek: {zt}",
    "RL auto-suppressed: {sup}  •  RL auto-added: {add}": "RL wyciszone: {sup}  •  RL dodane: {add}",
    "Detected Entity Categories": "Wykryte kategorie danych",
    "Document Formats": "Formaty dokumentów",
    "Human-in-the-Loop & Page Mix": "Korekty użytkownika i struktura stron",
    "Digital pages: {dig}  •  Scanned OCR pages: {scn}\nPartial trims: {trim}  •  Exports completed: {exp}  •  Recorded events: {ev}": (
        "Strony cyfrowe: {dig}  •  Skany OCR: {scn}\n"
        "Przycięcia fragmentów: {trim}  •  Eksporty: {exp}  •  Zapisane zdarzenia: {ev}"
    ),
    "Distributions & Breakdown": "Rozkłady i podsumowanie",
    "Granular Event Log": "Dziennik zdarzeń (surowe dane)",
    "Baseline Formula": "Model bazowy",
    "Timestamp": "Czas",
    "Event": "Zdarzenie",
    "Doc Hash": "Hash dok.",
    "Ext": "Format",
    "Spans": "Dane",
    "Sentences": "Zdania",
    "Scan (s)": "Skan (s)",
    "Review (s)": "Przegląd (s)",
    "Saved (s)": "Zysk (s)",
    "No data collected yet.": "Brak zebranych danych.",
    "Manual Baseline Model (Legacy Screenshot + MS Paint Workflow)": (
        "Model bazowy czasu ręcznego (Zrzuty ekranu + MS Paint)"
    ),
    "Time saved is computed as:  <b>Estimated Manual Time − Actual Time (Scan + Review)</b>.<br><br>• Document setup &amp; saving: <b>{setup:.0f} s</b> / document<br>• Per page (screenshot + Paint): <b>{page:.0f} s</b> / page<br>• Per sensitive detail boxed in Paint: <b>{span:.0f} s</b> / item<br>• Per full sentence blacked out: <b>{sent:.0f} s</b> / sentence<br><br>All telemetry is stored locally in JSONL format and contains <b>zero personal data or filenames</b>.": (
        "Zaoszczędzony czas obliczany jest jako: <b>Szacowany czas ręczny − Rzeczywisty czas (Skan + Przegląd)</b>.<br><br>"
        "• Przygotowanie i zapis pliku: <b>{setup:.0f} s</b> / dokument<br>"
        "• Strona (zrzut ekranu + Paint): <b>{page:.0f} s</b> / stronę<br>"
        "• Zakrycie pojedynczej danej w Paint: <b>{span:.0f} s</b> / element<br>"
        "• Zakrycie całego zdania w Paint: <b>{sent:.0f} s</b> / zdanie<br><br>"
        "Cała telemetria jest przechowywana lokalnie w formacie JSONL i zawiera <b>zero danych osobowych ani nazw plików</b>."
    ),
    "Export Analytics CSV": "Eksportuj statystyki CSV",
    "Export Analytics JSON": "Eksportuj statystyki JSON",
    "Analytics exported to:\n{path}": "Wyeksportowano statystyki do:\n{path}",
    "Reset Analytics Data": "Wyczyść dane statystyczne",
    "Clear all recorded analytics events? (Your saved sessions and rules stay untouched.)": (
        "Wyczyścić wszystkie zapisane zdarzenia statystyczne? (Twoje sesje i reguły pozostaną nienaruszone.)"
    ),

    # --- Review Studio Power UX (Undo/Redo, Search, Resize/Move, Fit Width, Rotate, Copy, Shortcuts) ---
    "Drag corner to resize box": "Przeciągnij narożnik, aby zmienić rozmiar ramki",
    "Click to toggle  •  Drag to move  •  Drag corners to resize  •  Right-click for options": (
        "Kliknij, aby przełączyć  •  Przeciągnij, aby przesunąć  •  Przeciągnij narożniki, aby zmienić rozmiar  •  Prawy przycisk: opcje"
    ),
    "Undo (Ctrl+Z)": "Cofnij (Ctrl+Z)",
    "Redo (Ctrl+Y)": "Ponów (Ctrl+Y)",
    "Find text in document (Ctrl+F)": "Znajdź tekst w dokumencie (Ctrl+F)",
    "Approve this document (Ctrl+Enter to approve and move to next)": (
        "Zatwierdź ten dokument (Ctrl+Enter: zatwierdź i przejdź do kolejnego)"
    ),
    "Find text in document...": "Znajdź tekst w dokumencie...",
    "Previous match": "Poprzednie trafienie",
    "Next match": "Następne trafienie",
    "Hide in Document": "Ukryj w dokumencie",
    "Anonymize all matches of this text in the current document": (
        "Ukryj wszystkie wystąpienia tego tekstu w bieżącym dokumencie"
    ),
    "Hide in Session": "Ukryj w sesji",
    "Anonymize all matches across every document in this session and remember for this session": (
        "Ukryj wszystkie wystąpienia w każdym dokumencie tej sesji i zapamiętaj regułę dla sesji"
    ),
    "Close search (Esc)": "Zamknij wyszukiwanie (Esc)",
    "↻ 90°": "↻ 90°",
    "Rotate this page 90° clockwise and re-analyze text": (
        "Obróć tę stronę o 90° w prawo i ponownie rozpoznaj tekst"
    ),
    "Fit Width": "Dopasuj szerokość",
    "Automatically fit page width to the preview area (or use Ctrl+Scroll)": (
        "Automatycznie dopasuj szerokość strony do podglądu (lub użyj Ctrl+Kółko myszy)"
    ),
    "Copy Page": "Kopiuj stronę",
    "Copy anonymized text from this page to clipboard": "Skopiuj zanonimizowany tekst tej strony do schowka",
    "Copy Full Document": "Kopiuj cały dokument",
    "Copy anonymized text from all pages of this document to clipboard": (
        "Skopiuj zanonimizowany tekst ze wszystkich stron dokumentu do schowka"
    ),
    "✓ Copied": "✓ Skopiowano",
    "Search Redaction": "Ukryte z wyszukiwania",
    "Page Rotation Failed": "Nie udało się obrócić strony",
    "Could not rotate this page:\n{exc}": "Nie udało się obrócić tej strony:\n{exc}",
    "Document is approved (locked) — click '✓ Approved' to unlock and edit": (
        "Dokument jest zatwierdzony (zablokowany) — kliknij „✓ Zatwierdzono”, aby odblokować edycję"
    ),
    "Drag to move  •  Drag corners to resize  •  Right-click for options": (
        "Przeciągnij, aby przesunąć  •  Przeciągnij narożniki, aby zmienić rozmiar  •  Prawy przycisk: opcje"
    ),
    "Click to select & resize  •  Right-click for options": (
        "Kliknij, aby zaznaczyć i zmienić rozmiar  •  Prawy przycisk: opcje"
    ),
    "🔒 This document is approved and locked. Click '✓ Approved' to unlock and make changes.": (
        "🔒 Ten dokument jest zatwierdzony i zablokowany. Kliknij „✓ Zatwierdzono”, aby go odblokować i wprowadzić zmiany."
    ),
    "↻ Rotate": "↻ Obróć",
    "Rotate this page or all pages 90° clockwise and re-scan text": (
        "Obróć tę stronę lub wszystkie strony o 90° w prawo i ponownie przeskanuj tekst"
    ),
    "Rotate This Page (+90°)": "Obróć tę stronę (+90°)",
    "Rotate All Pages (+90°)": "Obróć wszystkie strony (+90°)",
    "Rotate All Pages ({n}) (+90°)": "Obróć wszystkie strony ({n}) (+90°)",
    "Approved (locked for editing) — click to unlock and make changes": (
        "Zatwierdzono (zablokowano edycję) — kliknij, aby odblokować i wprowadzić zmiany"
    ),
    "Unlock document to delete": "Odblokuj dokument, aby usunąć",
    "🔒 Approved — click '✓ Approved' to unlock and edit": (
        "🔒 Zatwierdzono — kliknij „✓ Zatwierdzono”, aby odblokować edycję"
    ),
    "Keep Visible...": "Pozostaw widoczne...",
    "Rotating & re-scanning page {p}...": "Obracanie i ponowne skanowanie strony {p}...",
    "Rotating & re-scanning {n} pages...": "Obracanie i ponowne skanowanie {n} stron...",
    "Running OCR on rotated page {p}...": "Rozpoznawanie tekstu (OCR) na obróconej stronie {p}...",
    "Detecting sensitive data on page {p}...": "Wykrywanie wrażliwych danych na stronie {p}...",
    "Finished page {p}.": "Zakończono stronę {p}.",

    # --- Expanded Personal Information Categories (Dates Visible by Default) ---
    "People && Contact Details": "Osoby i dane kontaktowe",
    "Street Addresses": "Adresy ulic",
    "Cities, Countries && Regions": "Miasta, kraje i regiony",
    "Companies && Organizations": "Firmy i organizacje",
    "Financial && Online Details": "Dane finansowe i sieciowe",
    "Bank Accounts (IBAN / NRB)": "Konta bankowe (IBAN / NRB)",
    "Website Links (URLs)": "Linki i adresy stron (URL)",
    "Optional — Kept Visible by Default": "Opcjonalne — domyślnie pozostawiane widoczne",
    "Nationalities, Religions && Groups": "Narodowość, wyznanie i przynależność",
    "Medical License Numbers": "Numery praw wykonywania zawodu medycznego",
    "UK Postcodes": "Kody pocztowe UK",
    "US Passport Numbers": "Numery paszportu USA",
    "US Driver's License": "Prawo jazdy USA",
    "UK NHS Number": "Numer NHS (UK)",
    "Numer KRS": "Numer KRS",
    "Reset to Defaults": "Przywróć domyślne",
    "Restore recommended categories (keeps dates visible by default)": (
        "Przywróć zalecane kategorie (daty pozostają domyślnie widoczne)"
    ),

    # --- Logos & Visual Screenshot Matching ---
    "Logos && Visual Rules": "Logo i elementy graficzne",
    "Logos & Visual Rules": "Logo i elementy graficzne",
    "Upload or paste screenshots of company logos, stamps, or letterheads to hide matching visuals automatically across all sessions.": (
        "Wgraj lub wklej zrzuty ekranu logotypów firm, pieczątek lub nagłówków, aby automatycznie ukrywać podobne elementy we wszystkich sesjach."
    ),
    "+ Upload Screenshot...": "+ Wgraj zrzut ekranu...",
    "📋 Paste Screenshot": "📋 Wklej ze schowka",
    "Paste a screenshot from clipboard (e.g. captured with Win+Shift+S)": (
        "Wklej zrzut ekranu ze schowka (np. wycięty skrótem Win+Shift+S)"
    ),
    "No logo or screenshot rules yet. Click '+ Upload Screenshot...' or copy a snip with Win+Shift+S and click 'Paste Screenshot'.": (
        "Brak reguł graficznych. Kliknij „+ Wgraj zrzut ekranu...” albo wytnij fragment skrótem Win+Shift+S i kliknij „Wklej ze schowka”."
    ),
    "Enable or disable this logo rule": "Włącz lub wyłącz tę regułę graficzną",
    "Strict (85%)": "Ścisłe (85%)",
    "Balanced (78%)": "Zrównoważone (78%)",
    "Flexible (68%)": "Elastyczne (68%)",
    "How closely a region must resemble this screenshot to be hidden": (
        "Jak dokładnie fragment strony musi przypominać ten zrzut, aby został ukryty"
    ),
    "Select Logo or Screenshot Image": "Wybierz obraz logo lub zrzut ekranu",
    "Images (*.png *.jpg *.jpeg *.bmp *.webp)": "Obrazy (*.png *.jpg *.jpeg *.bmp *.webp)",
    "Name This Logo Rule": "Nazwij tę regułę graficzną",
    "Give this logo or stamp a short name:": "Nadaj temu logo lub pieczątce krótką nazwę:",
    "Invalid Image": "Nieprawidłowy obraz",
    "Could not read image:\n{exc}": "Nie udało się odczytać obrazu:\n{exc}",
    "No Screenshot in Clipboard": "Brak zrzutu w schowku",
    "Copy a screenshot first (for example using Win+Shift+S), then click 'Paste Screenshot'.": (
        "Najpierw skopiuj zrzut ekranu (np. skrótem Win+Shift+S), a następnie kliknij „Wklej ze schowka”."
    ),
    "Logos && Screenshots for This Session": "Logo i zrzuty ekranu dla tej sesji",
    "No session logos yet. Upload or paste a logo screenshot to hide matching visuals in this session.": (
        "Brak logotypów dla tej sesji. Wgraj lub wklej zrzut ekranu, aby ukrywać pasujące elementy w tej sesji."
    ),
    "Save Globally": "Zapisz globalnie",
    "Copy this logo rule into Global Settings so it applies to all future sessions": (
        "Skopiuj tę regułę graficzną do Ustawień globalnych, aby działała we wszystkich przyszłych sesjach"
    ),
    "Logo / stamp name (e.g. Company Logo)": "Nazwa logo / pieczątki (np. Logo firmy)",
    "Drawn Box": "Narysowana ramka",
    # --- Parallel Processing, Live Heartbeat Progress & Multi-Session Queue ---
    "+ Add to Queue": "+ Dodaj do kolejki",
    "Queue this session to analyze automatically right after the current scan finishes": (
        "Dodaj tę sesję do kolejki — analiza ruszy automatycznie po zakończeniu bieżącego skanowania"
    ),
    "⏳ Queued (#{pos}) — Remove": "⏳ W kolejce (#{pos}) — Usuń",
    "Click to remove this session from the processing queue": "Kliknij, aby usunąć tę sesję z kolejki przetwarzania",
    "Added \"{name}\" to processing queue (#{pos}).": "Dodano sesję „{name}” do kolejki przetwarzania (#{pos}).",
    "Removed \"{name}\" from processing queue.": "Usunięto sesję „{name}” z kolejki przetwarzania.",
    "Queue ({n})": "Kolejka ({n})",
    "Clear Queue": "Wyczyść kolejkę",
    "Remove \"{name}\" from Queue": "Usuń „{name}” z kolejki",
    "Open": "Otwórz",
    "Switch to the currently scanning session": "Przejdź do aktualnie skanowanej sesji",
    "Loading offline AI && OCR models...": "Ładowanie lokalnych modeli AI i OCR...",
    "Loading models...": "Ładowanie modeli...",
    "Reading page {cur}/{tot}...": "Odczyt strony {cur}/{tot}...",
    "OCR page {cur}/{tot}...": "OCR strony {cur}/{tot}...",
    "Detecting info {cur}/{tot}...": "Wykrywanie danych {cur}/{tot}...",
    "Matching logos {cur}/{tot}...": "Dopasowywanie logo {cur}/{tot}...",
    "OCR {cur}/{tot}": "OCR {cur}/{tot}",
    "Reading {cur}/{tot}": "Odczyt {cur}/{tot}",
    "Detecting {cur}/{tot}": "Wykrywanie {cur}/{tot}",
    "Logos {cur}/{tot}": "Logo {cur}/{tot}",
    "Scanning \"{name}\"  •  {detail}": "Skanowanie „{name}”  •  {detail}",
    "Scanning \"{name}\"  •  {done}/{total} file(s)": "Skanowanie „{name}”  •  {done}/{total} plik(ów)",
    "Finished \"{name}\" — ready for review.": "Zakończono „{name}” — gotowe do przeglądu.",
    "Finished \"{name}\" — starting next queued session...": (
        "Zakończono „{name}” — uruchamianie kolejnej sesji z kolejki..."
    ),
    "Scan cancelled for \"{name}\".": "Anulowano skanowanie sesji „{name}”.",
    "Session Currently Scanning": "Sesja jest w trakcie skanowania",
    "\"{name}\" is currently being scanned. Cancel the scan first before deleting it.": (
        "Sesja „{name}” jest właśnie skanowana. Najpierw anuluj skanowanie, zanim ją usuniesz."
    ),
    "Queued #{pos}": "W kolejce #{pos}",
    "Scanning {pct}%": "Skanowanie {pct}%",
    "Starting...": "Uruchamianie...",
    # --- Performance & Hardware Acceleration Settings ---
    "Export & Performance": "Eksport i wydajność",
    "Export && Performance": "Eksport i wydajność",
    "Choose anonymized formats included in exported ZIP archives and tune processing speed and GPU acceleration.": (
        "Wybierz dodatkowe zanonimizowane formaty w archiwach ZIP oraz dostosuj szybkość przetwarzania i akcelerację GPU."
    ),
    "Performance && Hardware Acceleration": "Wydajność i akceleracja sprzętowa",
    "Parallel workers:": "Równoległe wątki:",
    "Auto (Recommended — {n} workers)": "Automatycznie (Zalecane — {n} wątki)",
    "1 worker (Quiet / Low CPU)": "1 wątek (Tryb cichy / niskie zużycie CPU)",
    "{n} workers": "{n} wątki",
    "OCR scan quality:": "Jakość skanowania OCR:",
    "Balanced / High Accuracy (200 DPI)": "Zrównoważona / Wysoka dokładność (200 DPI)",
    "Fast Scan (150 DPI)": "Szybkie skanowanie (150 DPI)",
    "Use GPU acceleration when available (DirectML + OpenCL)": (
        "Użyj akceleracji GPU, gdy jest dostępna (DirectML + OpenCL)"
    ),
    "Delegates OCR and logo matching to Intel, AMD, or NVIDIA GPUs with automatic CPU fallback": (
        "Przekazuje OCR i dopasowywanie logo do karty graficznej Intel, AMD lub NVIDIA z automatycznym powrotem na CPU"
    ),
    "GPU acceleration detected (DirectML ready — falls back to CPU automatically if needed).": (
        "Wykryto akcelerację GPU (DirectML gotowy — w razie potrzeby automatycznie przełączy się na CPU)."
    ),
    "Running in CPU mode (DirectML GPU not detected on this machine).": (
        "Praca w trybie CPU (nie wykryto układu GPU DirectML na tym komputerze)."
    ),
    # --- Per-Page Error Isolation & Safe Retry ---
    "Go to Failed Page": "Przejdź do strony z błędem",
    "↻ Retry This Page": "↻ Ponów tę stronę",
    "Retry OCR on this page in safe CPU mode (150 DPI)": "Ponów OCR na tej stronie w bezpiecznym trybie CPU (150 DPI)",
    "↻ Retry All Failed": "↻ Ponów wszystkie błędne",
    "↻ Retry All Failed ({n})": "↻ Ponów błędne ({n})",
    "Retry OCR on all failed pages in this document in safe CPU mode": (
        "Ponów OCR dla wszystkich stron z błędem w tym dokumencie w bezpiecznym trybie CPU"
    ),
    "⚠ Page {p} could not be read automatically: {reason}": (
        "⚠ Strona {p} nie mogła zostać odczytana automatycznie: {reason}"
    ),
    "⚠ {n} page(s) in this document had read errors (p. {pages}). Other pages are ready.": (
        "⚠ Liczba stron z błędem odczytu w tym dokumencie: {n} (str. {pages}). Pozostałe strony są gotowe."
    ),
    "Retrying page {p} in safe CPU mode...": "Ponowne odczytywanie strony {p} w bezpiecznym trybie CPU...",
    "Retrying {n} failed page(s) in safe CPU mode...": "Ponowne odczytywanie {n} stron(y) z błędem w bezpiecznym trybie CPU...",
    "Retrying OCR on page {p} (CPU mode)...": "Ponawianie OCR na stronie {p} (tryb CPU)...",
    "Retry Summary": "Podsumowanie ponowienia",
    (
        "Recovered {ok} page(s). {fail} page(s) still could not be read automatically — "
        "you can still review the page image and draw manual redaction boxes."
    ): (
        "Odzyskano stron: {ok}. Nadal nie udało się automatycznie odczytać stron: {fail} — "
        "możesz jednak obejrzeć podgląd strony i ręcznie narysować czarne ramki."
    ),
    "Page Retry Failed": "Ponowienie strony nie powiodło się",
    "Could not retry failed page(s):\n{exc}": "Nie udało się ponowić stron(y) z błędem:\n{exc}",
    "Retry failed page(s) in safe CPU mode": "Ponów strony z błędem w bezpiecznym trybie CPU",
    "Retry reading this document in safe CPU mode": "Ponów odczyt tego dokumentu w bezpiecznym trybie CPU",
    "Page {p}: {msg}": "Strona {p}: {msg}",
    "No detailed error message recorded.": "Brak szczegółowego komunikatu błędu.",
    "Document Read Error": "Błąd odczytu dokumentu",
    "Could not fully read \"{name}\":\n\n{body}": "Nie udało się w pełni odczytać „{name}”:\n\n{body}",
    "↻ Retry (Safe CPU Mode)": "↻ Ponów (bezpieczny tryb CPU)",
    "↻ Retry Selected ({n}) (Safe CPU Mode)": "↻ Ponów zaznaczone ({n}) (bezpieczny tryb CPU)",
    "↻ Retry Failed Pages / Document (Safe CPU Mode)": "↻ Ponów błędne strony / dokument (bezpieczny tryb CPU)",
    "View Error Details...": "Pokaż szczegóły błędu...",
    "Crash Logs": "Logi awarii",
    "Open the hidden local folder containing diagnostic crash reports": (
        "Otwórz ukryty lokalny folder z raportami diagnostycznymi awarii"
    ),
    "OCR {o}/{t} • Info {a}/{t}": "OCR {o}/{t} • Analiza {a}/{t}",
    "OCR: {o}/{p} p.  •  Analyzed: {a}/{p} p.  ({fd}/{ft} files)": (
        "OCR: {o}/{p} str.  •  Przeanalizowano: {a}/{p} str.  ({fd}/{ft} plików)"
    ),
    (
        "<b>How to review a document:</b><br>"
        "• <b>Click</b> any highlight to select it and show its corner resize handles.<br>"
        "• <b>Drag a selected box</b> to move it, or <b>drag its corner handles</b> to resize it.<br>"
        "• <b>Right-click</b> any highlight to keep it visible, anonymize only part of it, split lines, or delete.<br>"
        "• <b>Click &amp; drag</b> on empty page area to draw a new anonymization box.<br>"
        "• <b>Approved documents are locked</b> — click <i>✓ Approved</i> again to unlock and edit.<br><br>"
        "<b>Useful shortcuts:</b><br>"
        "• <b>Ctrl+Z / Ctrl+Y</b> — Undo / Redo<br>"
        "• <b>Ctrl+F</b> — Find text &amp; hide all occurrences<br>"
        "• <b>Ctrl+Scroll</b> — Zoom in / out<br>"
        "• <b>← / →</b> — Previous / Next page<br>"
        "• <b>Delete</b> — Delete selected manual box<br>"
        "• <b>Ctrl+Enter</b> — Approve document &amp; jump to next unapproved<br><br>"
        "<b>Highlight colors:</b><br>"
        "<span style='color:#60a5fa;'>■ Blue</span> — Personal information<br>"
        "<span style='color:#f87171;'>■ Red</span> — Full sentence rule<br>"
        "<span style='color:#2dd4bf;'>■ Teal</span> — Logo / screenshot visual match<br>"
        "<span style='color:#38bdf8;'>■ Sky Blue</span> — Added by you / learned pattern<br>"
        "<span style='color:#94a3b8;'>□ Dashed Gray</span> — Kept visible (will not be hidden)"
    ): (
        "<b>Jak przeglądać dokument:</b><br>"
        "• <b>Kliknij</b> dowolne zaznaczenie, aby je wybrać i wyświetlić uchwyty zmiany rozmiaru.<br>"
        "• <b>Przeciągnij zaznaczoną ramkę</b>, aby ją przesunąć, lub <b>uchwyty w narożnikach</b>, aby zmienić jej rozmiar.<br>"
        "• <b>Kliknij prawym przyciskiem</b> na zaznaczenie, aby pozostawić je widoczne, ukryć tylko fragment, rozdzielić linie lub usunąć.<br>"
        "• <b>Kliknij i przeciągnij</b> na pustym obszarze strony, aby narysować nową ramkę.<br>"
        "• <b>Zatwierdzone dokumenty są zablokowane</b> — kliknij ponownie <i>✓ Zatwierdzono</i>, aby odblokować edycję.<br><br>"
        "<b>Przydatne skróty klawiszowe:</b><br>"
        "• <b>Ctrl+Z / Ctrl+Y</b> — Cofnij / Ponów<br>"
        "• <b>Ctrl+F</b> — Znajdź tekst i ukryj wszystkie wystąpienia<br>"
        "• <b>Ctrl+Kółko myszy</b> — Powiększenie / pomniejszenie<br>"
        "• <b>← / →</b> — Poprzednia / Następna strona<br>"
        "• <b>Delete</b> — Usuń zaznaczoną ręczną ramkę<br>"
        "• <b>Ctrl+Enter</b> — Zatwierdź dokument i przejdź do następnego niezatwierdzonego<br><br>"
        "<b>Kolory zaznaczeń:</b><br>"
        "<span style='color:#60a5fa;'>■ Niebieski</span> — Dane osobowe<br>"
        "<span style='color:#f87171;'>■ Czerwony</span> — Reguła pełnego zdania<br>"
        "<span style='color:#2dd4bf;'>■ Morski</span> — Dopasowanie wizualne logo / zrzutu ekranu<br>"
        "<span style='color:#38bdf8;'>■ Błękitny</span> — Dodane przez Ciebie / wyuczony wzorzec<br>"
        "<span style='color:#94a3b8;'>□ Szara przerywana</span> — Pozostawione widoczne (nie zostanie ukryte)"
    ),
    # --- Review Studio Toasts, Rule Names & Statuses ---
    "Added by You": "Dodane przez Ciebie",
    "Added Sentence": "Dodane zdanie",
    "Trimmed Selection": "Przycięte zaznaczenie",
    "Split Line": "Rozdzielony wiersz",
    "(Drawn Box)": "(Narysowana ramka)",
    "(Line Box)": "(Ramka wiersza)",
    "Learned from your feedback (AI Semantic)": "Zapamiętane z Twoich decyzji (AI)",
    "Confidential Settlement / Legal Dispute": "Poufna ugoda / spór prawny",
    "Privileged Legal Advice": "Poufna porada prawna",
    "Explicitly Marked Confidential": "Oznaczone jako poufne",
    "Anonymized only \"{snippet}\" and saved for this session.": "Zanonimizowano tylko „{snippet}” i zapisano dla tej sesji.",
    "Anonymized only \"{snippet}\" (rest kept visible).": "Zanonimizowano tylko „{snippet}” (reszta pozostała widoczna).",
    "Split into {n} individual lines.": "Podzielono na {n} osobnych wierszy.",
    "Kept only this highlight visible: \"{snippet}\".": "Pozostawiono widoczne tylko to zaznaczenie: „{snippet}”.",
    "Kept \"{snippet}\" visible across this session ({n} highlight(s)).": "Pozostawiono „{snippet}” widoczne w całej sesji ({n} zaznaczeń).",
    "Remembered for all future sessions: keep \"{snippet}\" visible.": "Zapamiętano dla przyszłych sesji: pozostawiaj „{snippet}” widoczne.",
    "Will anonymize: \"{snippet}\".": "Zostanie ukryte: „{snippet}”.",
    "Saved for this session: \"{snippet}\" (+{n} match(es)).": "Zapisano dla tej sesji: „{snippet}” (+{n} dopasowań).",
    "Saved reusable pattern: {label} (+{n} match(es)).": "Zapisano wzorzec wielokrotnego użytku: {label} (+{n} dopasowań).",
    "Saved for all future sessions: \"{snippet}\" (+{n} match(es)).": "Zapisano dla wszystkich przyszłych sesji: „{snippet}” (+{n} dopasowań).",
    "Exported this document: {name}": "Wyeksportowano ten dokument: {name}",
    "Exported all approved documents: {name}": "Wyeksportowano wszystkie zatwierdzone dokumenty: {name}",
    "Approved all {n} document(s) in this session.": "Zatwierdzono wszystkie dokumenty ({n}) w tej sesji.",
    "Marked this document as pending review.": "Oznaczono ten dokument jako oczekujący na przegląd.",
    "All documents in this session are approved. Close this window to export the full session ZIP.": (
        "Wszystkie dokumenty w tej sesji są zatwierdzone. Zamknij to okno, aby wyeksportować pełne archiwum ZIP."
    ),
    "Document approved ({done} of {total} reviewed). Pick another document from the left list to continue.": (
        "Dokument zatwierdzony ({done} z {total} sprawdzonych). Wybierz kolejny dokument z listy po lewej."
    ),
    # --- Polish Court Cases, Zone-Scoped Logos & Encrypted .anonpack ---
    "Sygnatura sprawy / akt": "Sygnatura sprawy / akt",
    "Repeating Letterhead": "Powtarzający się nagłówek / logo",
    "[Repeating Letterhead]": "[Powtarzający się nagłówek / logo]",
    "Full Page": "Cała strona",
    "Header (Top)": "Nagłówek (góra)",
    "Footer (Bottom)": "Stopka (dół)",
    "Header && Footer": "Nagłówek i stopka",
    "Header & Footer": "Nagłówek i stopka",
    "Where on the page to look for this logo (header/footer is faster and more accurate)": (
        "Gdzie na stronie szukać tego logo (nagłówek/stopka działa szybciej i dokładniej)"
    ),
    "+ Variant": "+ Wariant",
    "Add another sample crop (e.g. grayscale scan or footer version) to improve matching": (
        "Dodaj kolejny wzorzec (np. skan czarno-biały lub wersję ze stopki), aby poprawić dopasowanie"
    ),
    "Add Logo Variant": "Dodaj wariant logo",
    "{w} × {h} px  •  {n} variant(s)": "{w} × {h} px  •  {n} wariant(y)",
    "Automatically detect repeating law-firm letterheads in header/footer": (
        "Automatycznie wykrywaj powtarzające się logotypy firmowe w nagłówku i stopce"
    ),
    "Detects repeating embedded header/footer graphics across multi-page documents while preserving court titles and page numbers": (
        "Wykrywa powtarzające się grafiki firmowe w nagłówku/stopce dokumentów wielostronicowych, chroniąc nazwy sądów i numery stron"
    ),
    "Import Rules / Encrypted Pack": "Importuj reguły / zaszyfrowany pakiet",
    "Rule Packs & JSON (*.anonpack *.json)": "Pakiety reguł i JSON (*.anonpack *.json)",
    "🔒 Export Pack...": "🔒 Eksportuj pakiet...",
    "Export all global rules and logo templates into a password-protected .anonpack file": (
        "Wyeksportuj wszystkie reguły globalne i szablony logo do zaszyfrowanego pliku .anonpack"
    ),
    "Export Encrypted Rule Pack": "Eksportuj zaszyfrowany pakiet reguł",
    "Encrypted Rule Pack (*.anonpack)": "Zaszyfrowany pakiet reguł (*.anonpack)",
    "Set Pack Password": "Ustaw hasło pakietu",
    "Enter a strong passphrase (at least 6 characters) to encrypt this rule & logo pack:": (
        "Wpisz silne hasło (co najmniej 6 znaków), aby zaszyfrować ten pakiet reguł i logo:"
    ),
    "Confirm Pack Password": "Potwierdź hasło pakietu",
    "Re-enter the passphrase to confirm:": "Wpisz ponownie hasło, aby potwierdzić:",
    "Password Too Short": "Hasło jest za krótkie",
    "Please enter a passphrase of at least 6 characters.": "Wpisz hasło składające się z co najmniej 6 znaków.",
    "Passwords Do Not Match": "Hasła nie są takie same",
    "The two passwords did not match. Export cancelled.": "Wpisane hasła nie zgadzają się. Eksport anulowany.",
    "Encrypted Pack Saved": "Zapisano zaszyfrowany pakiet",
    "Saved password-protected pack ({r} rule(s), {l} logo(s)) to:\n{path}": (
        "Zapisano zaszyfrowany pakiet ({r} reguł, {l} logo) w:\n{path}"
    ),
    "Unlock Rule Pack": "Odblokuj pakiet reguł",
    "Enter the passphrase to unlock \"{name}\":": "Wpisz hasło, aby odblokować „{name}”:",
    "Incorrect Password": "Nieprawidłowe hasło",
    "The passphrase is incorrect or the pack file is damaged.": "Podane hasło jest nieprawidłowe lub plik pakietu jest uszkodzony.",
    "Rule Pack Unlocked": "Pakiet reguł odblokowany",
    "Unlocked and activated {r} rule(s) and {l} logo template(s) in your local profile.\nYou won't need to enter this password again.": (
        "Odblokowano i aktywowano {r} reguł oraz {l} szablonów logo w Twoim lokalnym profilu.\nNie będzie już trzeba wpisywać tego hasła ponownie."
    ),
    "🔓 Unlock Bundled Pack...": "🔓 Odblokuj wbudowany pakiet...",
    "Protected Rule Pack Available": "Dostępny chroniony pakiet reguł",
    "This app includes an encrypted firm rules & logos pack. Enter your team passphrase once to activate it locally.": (
        "Aplikacja zawiera zaszyfrowany pakiet reguł i logotypów firmowych. Wpisz hasło zespołu jeden raz, aby aktywować go lokalnie."
    ),
    "Unlock Once...": "Odblokuj raz...",
    # --- Integrated Table Drop Zone ---
    "Drag PDFs or scanned images directly onto this list  •  PDF, PNG, JPG, TIFF": (
        "Przeciągnij pliki PDF lub skany bezpośrednio na tę listę  •  PDF, PNG, JPG, TIFF"
    ),
    "⬇ Drop files or folders here to add them": "⬇ Upuść pliki lub foldery tutaj, aby je dodać",
    "⬇ Drag more documents or folders directly onto the list above  •  PDF, PNG, JPG, TIFF": (
        "⬇ Upuść kolejne dokumenty lub foldery bezpośrednio na listę powyżej  •  PDF, PNG, JPG, TIFF"
    ),
    "⬇ Drag & drop files or folders directly onto the table": (
        "⬇ Przeciągnij i upuść pliki lub foldery bezpośrednio na tabelę"
    ),
    "+ Add Documents": "+ Dodaj dokumenty",
    # --- Redesigned Session Rules Workspace ---
    "Extra phrases, logos, and exceptions for this session only — global rules remain active.": (
        "Dodatkowe frazy, logotypy i wyjątki tylko dla tej sesji — reguły globalne pozostają aktywne."
    ),
    "⚙ Global Settings": "⚙ Ustawienia globalne",
    "Phrases & Topics to Hide": "Frazy i tematy do ukrycia",
    "No custom phrase rules yet": "Brak własnych reguł fraz",
    "Hide extra words, wildcard templates, or topics in this session.": (
        "Ukrywaj dodatkowe słowa, szablony lub tematy w tej sesji."
    ),
    "↑ Global": "↑ Globalna",
    "Logos & Visual Stamps": "Logotypy i pieczęcie",
    "+ Upload": "+ Wgraj",
    "📋 Paste": "📋 Wklej",
    "Drop a logo image here, upload a file, or paste a screenshot (Win+Shift+S)": (
        "Upuść tutaj obraz logo, wgraj plik lub wklej zrzut ekranu (Win+Shift+S)"
    ),
    "Drop a logo image here": "Upuść tutaj obraz logo",
    "or use Upload / Paste (Win+Shift+S) above": "lub użyj Wgraj / Wklej (Win+Shift+S) powyżej",
    "Always Keep Visible": "Zawsze zostawiaj widoczne",
    "Clear All": "Wyczyść",
    "Type a word or phrase and press Enter...": "Wpisz słowo lub frazę i naciśnij Enter...",
    "+ Add": "+ Dodaj",
    "Words listed here will never be hidden in this session.": (
        "Słowa z tej listy nigdy nie zostaną ukryte w tej sesji."
    ),
    "{r} rules • {l} logos • {e} exceptions": "Reguły: {r} • Logotypy: {l} • Wyjątki: {e}",
    "Click Apply to update documents": "Kliknij Zastosuj, aby zaktualizować dokumenty",
    "Header": "Nagłówek",
    "Footer": "Stopka",
    "Header & Footer": "Nagłówek i stopka",
    "Full Page": "Cała strona",
}


_ENTITY_LABELS_PL: dict[str, str] = {
    "PERSON": "Osoba",
    "ORGANIZATION": "Firma / Organizacja",
    "PHONE_NUMBER": "Numer telefonu",
    "EMAIL_ADDRESS": "Adres e-mail",
    "STREET_ADDRESS": "Adres ulicy",
    "LOCATION": "Lokalizacja",
    "DATE_TIME": "Data / Godzina",
    "IBAN_CODE": "Konto bankowe",
    "CREDIT_CARD": "Karta płatnicza",
    "IP_ADDRESS": "Adres IP",
    "URL": "Link (URL)",
    "NRP": "Narodowość / Grupa",
    "MEDICAL_LICENSE": "Nr prawa wyk. zawodu",
    "PL_PESEL": "PESEL",
    "PL_NIP": "NIP",
    "PL_REGON": "REGON",
    "PL_KRS": "KRS",
    "PL_ID_CARD": "Dowód osobisty",
    "PL_CASE_NUMBER": "Sygnatura sprawy",
    "US_SSN": "US SSN",
    "UK_POSTCODE": "Kod pocztowy UK",
    "UK_NHS": "Numer NHS",
    "US_PASSPORT": "Paszport USA",
    "US_DRIVER_LICENSE": "Prawo jazdy USA",
    "LOGO_MATCH": "Logo",
    "MANUAL_SPAN": "Dodane ręcznie",
    "MANUAL_SENTENCE": "Dodane zdanie",
    "MANUAL_VISUAL": "Narysowana ramka",
    "LEARNED_TERM": "Zapamiętane słowo",
    "LEARNED_PATTERN": "Wyuczony wzorzec",
    "LEARNED_NUMBER_PATTERN": "Wyuczony wzorzec numeru",
    "LEARNED_ID_PATTERN": "Wyuczony wzorzec kodu",
    "LEARNED_SEMANTIC": "Zapamiętane zdanie",
    "USER_RULE": "Własna reguła",
    "USER_RULE_SEMANTIC": "Własna reguła AI",
}

_ENTITY_LABELS_EN: dict[str, str] = {
    "PERSON": "Person",
    "ORGANIZATION": "Company / Organization",
    "PHONE_NUMBER": "Phone Number",
    "EMAIL_ADDRESS": "Email Address",
    "STREET_ADDRESS": "Street Address",
    "LOCATION": "Location",
    "DATE_TIME": "Date / Time",
    "IBAN_CODE": "Bank Account",
    "CREDIT_CARD": "Credit Card",
    "IP_ADDRESS": "IP Address",
    "URL": "Website Link",
    "NRP": "Nationality / Group",
    "MEDICAL_LICENSE": "Medical License",
    "PL_PESEL": "PESEL",
    "PL_NIP": "NIP",
    "PL_REGON": "REGON",
    "PL_KRS": "KRS",
    "PL_ID_CARD": "Polish ID Card",
    "PL_CASE_NUMBER": "Court Case Number",
    "US_SSN": "US SSN",
    "UK_POSTCODE": "UK Postcode",
    "UK_NHS": "UK NHS",
    "US_PASSPORT": "US Passport",
    "US_DRIVER_LICENSE": "US Driver's License",
    "LOGO_MATCH": "Logo",
    "MANUAL_SPAN": "Added by You",
    "MANUAL_SENTENCE": "Added Sentence",
    "MANUAL_VISUAL": "Drawn Box",
    "LEARNED_TERM": "Learned Term",
    "LEARNED_PATTERN": "Learned Pattern",
    "LEARNED_NUMBER_PATTERN": "Learned Number Pattern",
    "LEARNED_ID_PATTERN": "Learned ID Pattern",
    "LEARNED_SEMANTIC": "Learned Sentence",
    "USER_RULE": "Custom Rule",
    "USER_RULE_SEMANTIC": "Custom AI Rule",
}

_RE_DEFAULT_PII = re.compile(r"^Default PII \(([^)]+)\)$")
_RE_LEARNED_TERM = re.compile(r"^Learned term \((.+)\)$")
_RE_LEARNED_PATTERN = re.compile(r"^Learned Pattern:\s*(.+)$")
_RE_LOCAL_RULE = re.compile(r"^Local:\s*(.+)$")
_RE_PAT_PHONE = re.compile(r"^Phone / Number pattern \((.+)\)$")
_RE_PAT_NUM = re.compile(r"^Numeric ID pattern \((.+)\)$")
_RE_PAT_ID = re.compile(r"^Structured ID pattern \((.+)\)$")

_RE_PAGES_FAILED = re.compile(r"^(\d+) page\(s\) failed \(p\. ([^)]+)\):\s*(.*)$")
_RE_LOW_OCR = re.compile(r"^Low OCR confidence \((\d+%)\s*<\s*(\d+%)\)$")
_RE_FLAGGED = re.compile(r"^(\d+) flagged sentence\(s\) awaiting approval$")
_RE_SRC_NOT_FOUND = re.compile(r"^Source file not found:\s*(.+)$")
_RE_EMPTY_FILE = re.compile(r"^File is empty \(0 bytes\):\s*(.+)$")
_RE_UNSUP_FMT = re.compile(r"^Unsupported file format:\s*(.+)$")
_RE_OPEN_PDF = re.compile(r"^Failed to open PDF:\s*(.+)$")
_RE_READ_IMG = re.compile(r"^Failed to read image:\s*(.+)$")


def localize_entity_type(entity_type: str) -> str:
    """Return a clean human-friendly entity label in the active UI language."""
    key = (entity_type or "").strip()
    if get_language() == "pl":
        return _ENTITY_LABELS_PL.get(key, key)
    return _ENTITY_LABELS_EN.get(key, key)


def localize_pattern_label(label: str) -> str:
    """Translate auto-inferred learned pattern labels (e.g. 'Phone / Number pattern (...)') into PL/EN."""
    raw = (label or "").strip()
    if get_language() != "pl" or not raw:
        return raw
    if raw == "Email address pattern":
        return "Wzorzec adresu e-mail"
    m = _RE_PAT_PHONE.match(raw)
    if m:
        return f"Wzorzec telefonu / numeru ({m.group(1)})"
    m = _RE_PAT_NUM.match(raw)
    if m:
        return f"Wzorzec identyfikatora liczbowego ({m.group(1)})"
    m = _RE_PAT_ID.match(raw)
    if m:
        return f"Wzorzec kodu / identyfikatora ({m.group(1)})"
    return raw


def _localize_single_rule_name(part: str) -> str:
    raw = (part or "").strip()
    if not raw:
        return raw
    lang = get_language()

    m = _RE_DEFAULT_PII.match(raw)
    if m:
        ent_lbl = localize_entity_type(m.group(1))
        return f"Dane osobowe ({ent_lbl})" if lang == "pl" else f"Personal Info ({ent_lbl})"

    m = _RE_LEARNED_TERM.match(raw)
    if m:
        return f"Zapamiętane słowo ({m.group(1)})" if lang == "pl" else raw

    m = _RE_LEARNED_PATTERN.match(raw)
    if m:
        pat_lbl = localize_pattern_label(m.group(1))
        return f"Wyuczony wzorzec: {pat_lbl}" if lang == "pl" else f"Learned Pattern: {pat_lbl}"

    m = _RE_LOCAL_RULE.match(raw)
    if m:
        return f"Sesja: {m.group(1)}" if lang == "pl" else f"Session: {m.group(1)}"

    if raw in PL_TRANSLATIONS:
        return tr(raw)
    return raw


def localize_rule_name(rule_name: str) -> str:
    """Translate stored internal rule names (including ' + ' merged names) for UI display.

    Works on BOTH newly scanned detections and previously saved session snapshots!
    """
    raw = (rule_name or "").strip()
    if not raw:
        return raw
    if " + " in raw:
        seen: list[str] = []
        for piece in raw.split(" + "):
            loc = _localize_single_rule_name(piece)
            if loc and loc not in seen:
                seen.append(loc)
        return " + ".join(seen)
    return _localize_single_rule_name(raw)


def localize_matched_text(text: str) -> str:
    """Translate synthetic placeholder text like '(Drawn Box)' or '(Line Box)' for display."""
    raw = (text or "").strip()
    if not raw or raw == "(Drawn Box)":
        return tr("(Drawn Box)")
    if raw == "(Line Box)":
        return tr("(Line Box)")
    return raw


def localize_review_reason(reason: str) -> str:
    """Translate pipeline / ingestion review reasons and error messages into the active UI language."""
    raw = (reason or "").strip()
    if not raw or get_language() != "pl":
        return raw

    if raw == "No text detected on any page (blank or unreadable scan)":
        return "Nie wykryto tekstu na żadnej stronie (pusty lub nieczytelny skan)"
    if raw == "PDF is password-protected / encrypted.":
        return "Plik PDF jest chroniony hasłem / zaszyfrowany."
    if raw == "PDF contains 0 pages.":
        return "Plik PDF nie zawiera żadnych stron."
    if raw == "Image file contains no readable frames.":
        return "Plik obrazu nie zawiera czytelnych klatek."

    m = _RE_PAGES_FAILED.match(raw)
    if m:
        cnt, pages, err = m.group(1), m.group(2), localize_review_reason(m.group(3))
        return f"Błąd odczytu {cnt} str. (str. {pages}): {err}" if err else f"Błąd odczytu {cnt} str. (str. {pages})"
    m = _RE_LOW_OCR.match(raw)
    if m:
        return f"Niska pewność OCR ({m.group(1)} < {m.group(2)})"
    m = _RE_FLAGGED.match(raw)
    if m:
        return f"Zaznaczone zdania do zatwierdzenia: {m.group(1)}"
    m = _RE_SRC_NOT_FOUND.match(raw)
    if m:
        return f"Nie znaleziono pliku źródłowego: {m.group(1)}"
    m = _RE_EMPTY_FILE.match(raw)
    if m:
        return f"Plik jest pusty (0 bajtów): {m.group(1)}"
    m = _RE_UNSUP_FMT.match(raw)
    if m:
        return f"Nieobsługiwany format pliku: {m.group(1)}"
    m = _RE_OPEN_PDF.match(raw)
    if m:
        return f"Nie udało się otworzyć pliku PDF: {m.group(1)}"
    m = _RE_READ_IMG.match(raw)
    if m:
        return f"Nie udało się odczytać obrazu: {m.group(1)}"
    return raw


def tr(text: str, **kwargs) -> str:
    """Translate an English UI string into the active language and format any placeholders."""
    lang = get_language()
    translated = PL_TRANSLATIONS.get(text, text) if lang == "pl" else text
    if kwargs:
        return translated.format(**kwargs)
    return translated
