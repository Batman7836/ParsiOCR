Place your Persian TrueType font files in this directory:

Primary font (recommended):
  - BNazanin.ttf        (B Nazanin Regular)
  - BNazaninBold.ttf    (B Nazanin Bold, optional)

Fallback font (auto-downloaded by `python scripts/download_assets.py`):
  - Vazirmatn-Regular.ttf
  - Vazirmatn-Bold.ttf

ParsiOCR automatically detects any matching filename such as `BNazanin.ttf`,
`B Nazanin.ttf`, or `B-Nazanin.ttf` and loads it via `@font-face` when building
the HTML5 document and Playwright digital PDF.
