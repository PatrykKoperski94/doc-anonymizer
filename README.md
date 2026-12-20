# Doc Anonymizer v1.0.0 (Offline EN/PL)

A **100% offline Windows desktop application** for non-technical users to OCR, review, and bulk-anonymize digital PDFs, scanned PDFs, and images (PNG/JPG/TIFF/BMP/WEBP) into **destructively redacted PDFs**, **extracted anonymized Markdown (`.md`)**, and **Word (`.docx`) transcriptions** packaged in `.zip` archives with `LLM_INSTRUCTIONS.txt`.

Available in **Polish (default)** and **English** (switchable live in **⚙ Settings → Language**).

---

## Download (Windows 10/11, 64-bit — Zero Runtime Downloads)

Open the **[Releases](../../releases/latest)** page and choose one of the two offline builds:

1. **Portable Version (No Installation Required):** `DocAnonymizer-Portable-1.0.0-win64.zip`
   - Download → Right-click → **Extract All...** → Double-click `DocAnonymizer\DocAnonymizer.exe`.
2. **Windows Setup Installer (Start Menu + Desktop Shortcut):** `DocAnonymizer-Setup-1.0.0.exe`
   - Double-click and follow the Polish/English wizard (installs without admin rights).

Both builds include the full isolated Python runtime and all offline EN/PL OCR, NER, and semantic models — nothing is ever downloaded or sent over the internet.

---

## Key Features

- **Persistent Sessions:** Name, search, browse, reopen, edit, and re-export batches of documents anytime.
- **True Destructive Visual Redaction:**
  - *Digital PDFs:* Strips underlying text inside redaction boxes using PyMuPDF and scrubs document & XMP XML metadata.
  - *Scanned PDFs & Images:* Offline ONNX OCR (RapidOCR Latin EN/PL), burns solid black rectangles directly into pixels with zero hidden text behind boxes, and exports anonymized `.docx` transcriptions for images.
- **Default Personal Information (EN + PL):**
  - Vendored `en_core_web_md` & `pl_core_news_md` spaCy NER models + Presidio.
  - Checksum-validated recognizers for **PESEL**, **NIP**, **REGON**, **Polish ID Card**, **NRB / IBAN**, **EN/PL/US/UK phones**, **street addresses**, **postal codes**, emails, credit cards, and SSNs.
- **Interactive Document Review Studio:**
  - Left document tray with approval status icons, bulk **Approve All**, and **Export (.zip)** dropdown (*This Document* or *All Approved*).
  - **Click** any highlight to select & show 4 corner drag-handles (resize or drag-move); **right-click** to keep visible, trim to a sub-phrase, split multi-line boxes, or delete.
  - **Approved documents are locked (read-only)** until approval is reverted.
  - **Power UX:** Per-document **Undo / Redo** (`Ctrl+Z` / `Ctrl+Y`), **Quick Search & Hide in Document/Session** (`Ctrl+F`), **`Ctrl+Scroll` Zoom & Fit Width**, **Per-page / All-pages `↻ Rotate (+90°)`** with live OCR progress bar, **1-Click Copy Anonymized Text**, and keyboard shortcuts (`←`/`→`, `Delete`, `Ctrl+Enter`).
- **Scoped Rules & Local Learning:**
  - Session-scoped rules inside each session vs. global rules & learned preferences under **⚙ Settings**.
  - Built-in **Analytics** (time saved vs. manual screenshot + Paint workflow) with a hidden developer **Advanced Analytics** view & CSV/JSON export (zero PII logged).

---

## Development & Building from Source

```powershell
# 1. Create virtual environment & install dependencies
python -m venv .venv
.venv\Scripts\pip.exe install -e ".[dev]"

# 2. Download & vendor all offline EN/PL models into ./models/ (one-time)
.venv\Scripts\python.exe scripts\download_models.py

# 3. Launch the desktop app (runs 100% offline)
.venv\Scripts\python.exe -m app.main

# 4. Run automated offline test suite
.venv\Scripts\python.exe -m pytest -v

# 5. Build standalone offline folder + Windows Setup installer
powershell -ExecutionPolicy Bypass -File scripts\build_installer.ps1
```
