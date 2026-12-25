# ParsiOCR — Scanned Persian Mathematics Textbook Digitizer

Convert scanned Persian mathematics textbooks (e.g., *نظریه مجموعه‌ها و کاربردهای آن* / *Set Theory with Applications*, ~244 pages) into clean, searchable, flowing digital PDFs using the **Google Gemini API** (multimodal structured OCR), **OpenCV** (diagram cropping & scan cleanup), **HTML5 + CSS + KaTeX** (offline RTL Persian + LTR math rendering), and **Playwright Chromium** (reliable PDF printing).

---

## Key Features

- **Configurable Multi-Page Gemini API Batching (`google-genai`):**
  - Default model: `gemini-helium`, with selectable presets for `gemini-4-hydrogen`, `gemini-3.5-flash-lite`, `gemini-4-neon`, and `gemini-4-carbon`.
  - Bundle `1` to `15` scanned pages per API request (`--pages-per-request`, default `5`), with explicit image labels (`Image 1 = PDF Page 12`) and strict Pydantic `response_schema` structured outputs.
  - Adjustable parallel workers (`--concurrency`, `1` to `5`).
- **Automatic Sub-Batch Splitting & Rate-Limit Resilience:**
  - If a multi-page batch fails due to JSON truncation, `MAX_TOKENS`, validation errors, or missing pages, it automatically splits in half and retries recursively down to `1` page per request.
  - Exponential-backoff retries with jitter for HTTP 429 / 503 rate limits.
- **Per-Page Checkpointing & Error Recovery:**
  - Every extracted page is immediately saved as `output/<book_name>/pages/page_001.json`, `page_002.json`, etc.
  - Resume cleanly regardless of batch size (`--resume`), re-process only failed pages (`--retry-failed`), or re-run any single page from the GUI.
  - Extraction, JSON validation, figure cropping, and KaTeX rendering errors are recorded in `output/<book_name>/errors.log`.
- **OpenCV Diagram Cropping & Cleanup:**
  - Crops Venn diagrams, logic gate circuits, coordinate graphs, and arrow mappings directly from 300 DPI PNGs using Gemini's normalized `[ymin, xmin, ymax, xmax]` (0–1000) bounding boxes.
  - Removes uneven scan shadows and dust while preserving crisp ink and shaded Venn regions on a pure white background.
- **Flowing RTL Persian + LTR Math Typography:**
  - Semantic HTML5 + CSS with global `dir="rtl" lang="fa"`, **B Nazanin** primary typeface (with **Vazirmatn** fallback), strict `dir="ltr"` + `unicode-bidi: isolate` on math and Latin runs, CSS Grid two-column proofs, styled truth tables, and local offline **KaTeX** rendering.

---

## Project Structure

```text
ParsiOCR/
├── main.py                      # Root CLI entrypoint
├── requirements.txt             # Python dependencies
├── .env.example                 # Template for GEMINI_API_KEY
├── prompts/
│   └── page_extraction.txt      # Engineered multi-page Persian math OCR prompt
├── assets/
│   ├── fonts/                   # Place BNazanin.ttf (+ optional BNazaninBold.ttf) here
│   └── katex/                   # Local offline KaTeX bundle (via download_assets.py)
├── scripts/
│   └── download_assets.py       # Downloads offline KaTeX & Vazirmatn fallback fonts
├── src/
│   ├── config.py                # Models, paths, .env key management
│   ├── schemas.py               # Strict Pydantic schemas for Gemini Structured Outputs
│   ├── pdf_loader.py            # 300 DPI PyMuPDF rasterization & page range parser
│   ├── gemini_ocr.py            # Multi-page Gemini OCR, sub-batch fallback, checkpointing
│   ├── figure_cropper.py        # OpenCV bounding-box cropping & diagram cleanup
│   ├── html_renderer.py         # Semantic RTL HTML5 + CSS + KaTeX renderer
│   ├── pdf_builder.py           # Headless Chromium (Playwright) PDF printer & KaTeX audit
│   ├── error_tracker.py         # Persistent errors.log / errors.json tracker
│   ├── pipeline.py              # End-to-end pipeline & single-page re-run orchestrator
│   ├── cli.py                   # Typer + Rich CLI
│   └── app.py                   # Local Streamlit web GUI
└── tests/
    └── dry_run.py               # End-to-end synthetic dry-run verification script
```

---

## Setup Instructions

### 1. Install Python Dependencies
Python 3.10+ is recommended.

```bash
pip install -r requirements.txt
```

### 2. Install Playwright Chromium Browser
Playwright uses headless Chromium to print the rendered HTML5 + KaTeX document into a searchable digital PDF:

```bash
playwright install chromium
```

### 3. Download Local Offline KaTeX & Fallback Font
Bundle KaTeX locally (for 100% offline math rendering) and download the fallback `Vazirmatn` font:

```bash
python scripts/download_assets.py
```

### 4. Add the **B Nazanin** Persian Font
Copy your `BNazanin.ttf` (and optionally `BNazaninBold.ttf`) into:

```text
assets/fonts/BNazanin.ttf
assets/fonts/BNazaninBold.ttf
```

ParsiOCR automatically detects `BNazanin.ttf`, `B Nazanin.ttf`, or `B-Nazanin.ttf` and binds it via `@font-face`, falling back gracefully to `Vazirmatn` if B Nazanin is absent.

### 5. Configure Your Gemini API Key
Copy `.env.example` to `.env` and set your key (or enter and save it directly in the GUI sidebar):

```bash
copy .env.example .env
# Edit .env and set: GEMINI_API_KEY=your_actual_key
```

---

## Usage

### Command-Line Interface (CLI)

Test a short page range first (e.g., pages 10–20):

```bash
python main.py digitize path/to/book.pdf --pages 10-20 --pages-per-request 5 --concurrency 2 --model gemini-helium
```

Digitize the entire book (resumes automatically from existing checkpoints):

```bash
python main.py digitize path/to/book.pdf --pages all --pages-per-request 5 --concurrency 3 --resume
```

Re-process only failed pages logged in `errors.log`:

```bash
python main.py digitize path/to/book.pdf --retry-failed
```

Rebuild the HTML5 and digital PDF from saved checkpoints (0 API calls, e.g., after adding `BNazanin.ttf` or manually tweaking a page JSON):

```bash
python main.py rebuild path/to/book.pdf
```

### Local Web GUI (Streamlit)

Launch the interactive desktop/local web interface:

```bash
python main.py gui
# or directly:
streamlit run src/app.py
```

Inside the GUI you can:
- Select or upload a scanned PDF and choose the output directory.
- Enter/save `GEMINI_API_KEY` to `.env` and switch between `gemini-helium`, `gemini-4-hydrogen`, `gemini-3.5-flash-lite`, `gemini-4-neon`, and `gemini-4-carbon`.
- Adjust **Pages per Request (1–15)** and **Parallel Requests (1–5)**.
- Monitor live progress (completed pages, active batches, ETA, extracted figures, errors).
- Preview the rendered RTL HTML + KaTeX or Digital PDF directly in-browser, inspect individual page JSONs/figures, and re-run single pages on demand.

---

## Verification (Dry-Run Test)

Run the built-in end-to-end dry-run test (no API key or external PDF required):

```bash
python tests/dry_run.py
```

This verifies:
1. `google-genai` structured-output compatibility with `BatchExtractionResult`.
2. Synthetic 4-page PDF rasterization at 300 DPI.
3. Multi-page batching, automatic sub-batch splitting fallback (4 → 2 + 2), exponential-backoff retry on simulated HTTP 429, and per-page checkpointing/resume.
4. OpenCV diagram cropping & background cleanup on Venn and logic-gate diagrams.
5. RTL Persian + BiDi + KaTeX rendering (truth tables, two-column proofs, piecewise functions, theorem boxes, exercises, footnotes).
6. Headless Chromium Playwright PDF generation, text searchability, and KaTeX error logging to `errors.log`.
