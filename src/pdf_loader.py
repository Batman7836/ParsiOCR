"""PDF page rasterization and page-range parsing using PyMuPDF (fitz)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable

try:
    import pymupdf
except ImportError:  # pragma: no cover - fallback for older PyMuPDF versions
    import fitz as pymupdf  # type: ignore[no-redef]

logger = logging.getLogger(__name__)


def page_image_filename(page_number: int) -> str:
    """Canonical filename for a rasterized page PNG."""
    return f"page_{page_number:03d}.png"


def page_checkpoint_filename(page_number: int) -> str:
    """Canonical filename for a per-page JSON checkpoint."""
    return f"page_{page_number:03d}.json"


def get_pdf_page_count(pdf_path: Path) -> int:
    """Return the total number of pages in a PDF document."""
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")
    with pymupdf.open(pdf_path) as doc:
        return doc.page_count


def parse_page_range(spec: str | None, total_pages: int) -> list[int]:
    """Parse a page range specification into sorted unique 1-based page numbers.

    Examples:
        "all" or "" -> [1, 2, ..., total_pages]
        "10-20"     -> [10, 11, ..., 20]
        "1,3,5-8"   -> [1, 3, 5, 6, 7, 8]
        "15-"       -> [15, ..., total_pages]
        "-5"        -> [1, 2, 3, 4, 5]
    """
    if total_pages <= 0:
        raise ValueError("PDF has no pages.")

    normalized = (spec or "all").strip().lower()
    if not normalized or normalized == "all":
        return list(range(1, total_pages + 1))

    pages: set[int] = set()
    for part in normalized.split(","):
        token = part.strip()
        if not token:
            continue
        if "-" in token:
            pieces = token.split("-", 1)
            start_str, end_str = pieces[0].strip(), pieces[1].strip()
            start = int(start_str) if start_str else 1
            end = int(end_str) if end_str else total_pages
            if start < 1 or end < 1:
                raise ValueError(f"Page numbers must be >= 1: '{token}'")
            if start > end:
                raise ValueError(f"Invalid descending page range: '{token}'")
            if start > total_pages:
                raise ValueError(
                    f"Start page {start} exceeds PDF page count ({total_pages})."
                )
            clamped_end = min(end, total_pages)
            pages.update(range(start, clamped_end + 1))
        else:
            page_num = int(token)
            if page_num < 1 or page_num > total_pages:
                raise ValueError(
                    f"Page {page_num} is out of bounds for PDF with {total_pages} pages."
                )
            pages.add(page_num)

    if not pages:
        raise ValueError(f"No valid pages parsed from specification: '{spec}'")
    return sorted(pages)


def rasterize_pages(
    pdf_path: Path,
    output_dir: Path,
    page_numbers: list[int] | None = None,
    dpi: int = 300,
    overwrite: bool = False,
    progress_cb: Callable[[int, int, int], None] | None = None,
) -> dict[int, Path]:
    """Rasterize selected PDF pages to high-resolution PNG files.

    Args:
        pdf_path: Source scanned PDF path.
        output_dir: Directory where `page_XXX.png` images are written.
        page_numbers: 1-based page numbers to render. Defaults to all pages.
        dpi: Target resolution in dots per inch (default 300 DPI).
        overwrite: If False, reuse existing non-empty PNG files.
        progress_cb: Optional callback `(completed_count, total_count, current_page_num)`.

    Returns:
        Mapping of 1-based page number to rendered PNG file path.
    """
    pdf_path = Path(pdf_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    scale = dpi / 72.0
    matrix = pymupdf.Matrix(scale, scale)
    rendered: dict[int, Path] = {}

    with pymupdf.open(pdf_path) as doc:
        total_doc_pages = doc.page_count
        target_pages = (
            list(range(1, total_doc_pages + 1))
            if page_numbers is None
            else sorted(set(page_numbers))
        )

        total = len(target_pages)
        for idx, page_num in enumerate(target_pages, start=1):
            if page_num < 1 or page_num > total_doc_pages:
                raise ValueError(
                    f"Requested page {page_num} out of bounds (1..{total_doc_pages})."
                )

            out_path = output_dir / page_image_filename(page_num)
            if not overwrite and out_path.exists() and out_path.stat().st_size > 0:
                rendered[page_num] = out_path
                if progress_cb:
                    progress_cb(idx, total, page_num)
                continue

            page = doc.load_page(page_num - 1)
            pixmap = page.get_pixmap(matrix=matrix, alpha=False)
            tmp_path = out_path.with_name(f".{out_path.stem}.tmp.png")
            pixmap.save(str(tmp_path), output="png")
            tmp_path.replace(out_path)
            rendered[page_num] = out_path
            logger.debug("Rasterized PDF page %d -> %s (%dx%d)", page_num, out_path.name, pixmap.width, pixmap.height)

            if progress_cb:
                progress_cb(idx, total, page_num)

    return rendered
