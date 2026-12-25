"""Headless Chromium (Playwright) PDF builder with KaTeX error verification."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    import pymupdf
except ImportError:  # pragma: no cover
    import fitz as pymupdf  # type: ignore[no-redef]
from playwright.sync_api import sync_playwright

from src.error_tracker import ErrorTracker

logger = logging.getLogger(__name__)


@dataclass
class PDFBuildReport:
    """Summary of the Playwright HTML-to-PDF rendering pass."""

    html_path: Path
    pdf_path: Path
    output_page_count: int
    katex_errors: list[dict[str, Any]] = field(default_factory=list)
    loaded_fonts: list[str] = field(default_factory=list)


def build_digital_pdf(
    html_path: Path,
    pdf_path: Path,
    error_tracker: ErrorTracker | None = None,
    timeout_ms: int = 120_000,
) -> PDFBuildReport:
    """Render a semantic HTML5 + KaTeX document into a searchable, flowing digital PDF via Playwright."""
    html_path = Path(html_path).resolve()
    pdf_path = Path(pdf_path).resolve()

    if not html_path.exists():
        raise FileNotFoundError(f"HTML file not found: {html_path}")

    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_pdf = pdf_path.with_suffix(".pdf.tmp")

    katex_errors: list[dict[str, Any]] = []
    loaded_fonts: list[str] = []

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        try:
            context = browser.new_context()
            page = context.new_page()
            page.goto(html_path.as_uri(), wait_until="load", timeout=timeout_ms)

            # Wait for our KaTeX rendering pass to finish.
            page.wait_for_function(
                "() => window.__PARSIOCR_RENDER_DONE__ === true",
                timeout=timeout_ms,
            )

            # Wait for all @font-face web fonts (B Nazanin, Vazirmatn, KaTeX fonts) to load.
            page.evaluate("async () => { await document.fonts.ready; }")

            # Wait for all figure images to finish decoding.
            page.evaluate(
                """async () => {
                    const imgs = Array.from(document.images);
                    await Promise.all(imgs.map(img => {
                        if (img.complete) return Promise.resolve();
                        return new Promise(resolve => {
                            img.onload = resolve;
                            img.onerror = resolve;
                        });
                    }));
                }"""
            )

            katex_errors = page.evaluate("() => window.__PARSIOCR_KATEX_ERRORS__ || []")
            loaded_fonts = page.evaluate(
                """() => {
                    const names = new Set();
                    for (const f of document.fonts) {
                        if (f.status === 'loaded') names.add(f.family);
                    }
                    return Array.from(names);
                }"""
            )

            page.pdf(
                path=str(tmp_pdf),
                print_background=True,
                prefer_css_page_size=True,
            )
        finally:
            browser.close()

    tmp_pdf.replace(pdf_path)

    if error_tracker is not None:
        error_tracker.clear_stage("katex_render")
        for err in katex_errors:
            page_num = int(err.get("page") or 0)
            latex_src = str(err.get("latex") or "")
            msg = str(err.get("message") or "KaTeX render error")
            error_tracker.record_error(
                page_number=page_num,
                stage="katex_render",
                message=f"KaTeX error: {msg}",
                details=f"LaTeX: {latex_src}",
            )

    with pymupdf.open(pdf_path) as out_doc:
        output_pages = out_doc.page_count

    logger.info(
        "Built digital PDF %s (%d pages, %d KaTeX error(s), fonts=%s)",
        pdf_path.name,
        output_pages,
        len(katex_errors),
        loaded_fonts,
    )

    return PDFBuildReport(
        html_path=html_path,
        pdf_path=pdf_path,
        output_page_count=output_pages,
        katex_errors=katex_errors,
        loaded_fonts=loaded_fonts,
    )
