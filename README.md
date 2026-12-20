# Doc Anonymizer v1.0.0 (Offline EN/PL)

A **100% offline Windows desktop application** for non-technical users to OCR, review, and bulk-anonymize digital PDFs, scanned PDFs, and images (PNG/JPG/TIFF/BMP/WEBP) into **destructively redacted PDFs**, **extracted anonymized Markdown (`.md`)**, and **Word (`.docx`) transcriptions** packaged in `.zip` archives with `LLM_INSTRUCTIONS.txt`.

Available in **Polish (default)** and **English** (switchable live in **⚙ Settings → Language**).

---

## Download (Windows 10/11, 64-bit — Zero Installation, Zero Runtime Downloads)

Open the **[Releases](../../releases/latest)** page and download:

- **`DocAnonymizer-Portable-1.0.0-win64.zip`**
  1. Download the `.zip` file.
  2. Right-click → **Extract All...** (Wyodrębnij wszystkie...).
  3. Open the `DocAnonymizer` folder and double-click **`Start Doc Anonymizer.bat`**.

All included executables (`pythonw.exe` and Qt/ONNX libraries) are official digitally signed upstream binaries (zero custom unsigned `.exe` files). Everything runs 100% offline — nothing is ever downloaded or sent over the internet.

---

## Key Features

- **Persistent Sessions & Multi-Session Background Queue:** Name, search, browse, reopen, edit, and re-export batches anytime. Queue multiple sessions to process automatically back-to-back while you set up new batches or review finished sessions — with a live spinner, per-page stage readout (model load, OCR, PII detection, logo matching), smooth sub-file progress bar, and elapsed timer.
- **GPU-Accelerated & Parallelized Offline Processing:**
  - *Hybrid GPU + CPU OCR (`DirectML` + `OpenCL`):* Runs offline OCR on Windows DirectX 12 GPUs (Intel Iris Xe / Arc, AMD Radeon, or NVIDIA — zero CUDA/driver installs) paired with tuned CPU workers in a priority pool, with automatic silent CPU fallback.
  - *Coarse-to-Fine OpenCL Logo Matching & Batched NER:* 2-stage pyramid OpenCL logo detection (~5–10× faster), batched same-language EN/PL NER (~2× faster), parallel multi-page **Rotate All Pages**, silent startup model pre-warming, and configurable **Parallel Workers**, **OCR DPI (150/200)**, and **GPU Acceleration** toggle in **⚙ Settings → Export & Performance**.
  - *Digital PDFs:* Strips underlying text inside redaction boxes using PyMuPDF and scrubs document & XMP XML metadata.
  - *Scanned PDFs & Images:* Offline ONNX OCR (RapidOCR Latin EN/PL), burns solid black rectangles directly into pixels with zero hidden text behind boxes, and exports anonymized `.docx` transcriptions for images.
- **Default Personal Information (EN + PL):**
  - Vendored `en_core_web_md` & `pl_core_news_md` spaCy NER models + Presidio.
  - High-recall detection for **people's names**, **company names** (`Sp. z o.o.`, `S.A.`, `Ltd.`, `Inc.`, `GmbH`, etc.), **phone numbers** (EN/PL/EU/US/UK), **KRS**, **PESEL**, **NIP**, **REGON**, **Polish ID Card**, **NRB / IBAN**, **street addresses**, **postal codes**, emails, credit cards, and SSNs.
  - **Dates stay visible by default** and every category can be toggled on or off in **⚙ Settings → Personal Information**.
- **Logo & Screenshot Visual Matching (Offline):**
  - Upload a logo image or paste a clipboard screenshot (`Win+Shift+S`) in **⚙ Settings → Logos & Visual Rules** (global) or inside **Rules for This Session** (session-scoped, with 1-click **Save Globally**).
  - Or draw a box directly over any logo, stamp, or letterhead during **Document Review** and choose **Everywhere in this session** or **Always** — the app automatically crops the logo and detects & hides similar-looking occurrences across scales on both color and scanned grayscale pages.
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
