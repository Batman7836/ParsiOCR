"""Semantic HTML5 + CSS + KaTeX renderer for Persian mathematics textbooks."""

from __future__ import annotations

import base64
import html
import logging
import re
from pathlib import Path
from typing import Iterable

from src.config import FONTS_DIR, KATEX_DIR
from src.schemas import (
    BlockType,
    ContentBlock,
    CroppedFigureRecord,
    PageCheckpoint,
    PageResult,
    TableDirection,
    TableKind,
)

logger = logging.getLogger(__name__)

# Matches inline ($...$) or display ($$...$$) LaTeX delimiters while ignoring escaped \$.
_MATH_TOKEN_RE = re.compile(
    r"(?<!\\)\$\$(.+?)(?<!\\)\$\$|(?<!\\)\$([^\$\n]+?)(?<!\\)\$",
    re.DOTALL,
)

# Matches standalone Latin/English/ASCII-identifier runs inside Persian prose so BiDi never flips them.
_LATIN_RUN_RE = re.compile(
    r"([A-Za-z][A-Za-z0-9_\-\.,:;/'\(\)\s]{1,}[A-Za-z0-9\)]|[A-Za-z]{2,})"
)

_KATEX_CDN_CSS = "https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css"
_KATEX_CDN_JS = "https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"


def normalize_persian_prose(text: str) -> str:
    """Normalize Arabic Yeh/Kaf to standard Persian characters while preserving ZWNJ."""
    return text.replace("\u064a", "\u06cc").replace("\u0643", "\u06a9")


def _wrap_latin_runs(escaped_text: str) -> str:
    """Isolate Latin/English runs inside Persian text with dir='ltr' and unicode-bidi: isolate."""
    # Avoid touching HTML entities like &amp; or &lt;
    parts = re.split(r"(&[a-zA-Z0-9#]+;)", escaped_text)
    out: list[str] = []
    for part in parts:
        if part.startswith("&") and part.endswith(";"):
            out.append(part)
        else:
            out.append(
                _LATIN_RUN_RE.sub(
                    lambda m: f'<span class="ltr-inline" dir="ltr">{m.group(0)}</span>',
                    part,
                )
            )
    return "".join(out)


def render_mixed_text(text: str | None, page_number: int) -> str:
    """Render mixed RTL Persian text with inline $...$ (or $$...$$) KaTeX placeholders.

    Math formulas are emitted as `<span class="math-inline" dir="ltr" data-latex="...">`
    so a dedicated KaTeX JS pass renders them cleanly with per-formula error reporting.
    """
    if not text:
        return ""

    # Normalize \( ... \) and \[ ... \] if model occasionally emits them.
    normalized = re.sub(r"\\\[(.+?)\\\]", r"$$\1$$", text, flags=re.DOTALL)
    normalized = re.sub(r"\\\((.+?)\\\)", r"$\1$", normalized, flags=re.DOTALL)

    chunks: list[str] = []
    pos = 0
    for match in _MATH_TOKEN_RE.finditer(normalized):
        start, end = match.span()
        if start > pos:
            prose = normalize_persian_prose(normalized[pos:start]).replace(r"\$", "$")
            escaped = html.escape(prose, quote=False)
            chunks.append(_wrap_latin_runs(escaped))

        display_latex = match.group(1)
        inline_latex = match.group(2)
        if display_latex is not None:
            raw_latex = display_latex.strip()
            chunks.append(
                f'<span class="math-display-inline" dir="ltr" data-display="true" '
                f'data-page="{page_number}" data-latex="{html.escape(raw_latex, quote=True)}">'
                f"{html.escape(raw_latex)}</span>"
            )
        elif inline_latex is not None:
            raw_latex = inline_latex.strip()
            chunks.append(
                f'<span class="math-inline" dir="ltr" data-display="false" '
                f'data-page="{page_number}" data-latex="{html.escape(raw_latex, quote=True)}">'
                f"{html.escape(raw_latex)}</span>"
            )
        pos = end

    if pos < len(normalized):
        prose = normalize_persian_prose(normalized[pos:]).replace(r"\$", "$")
        escaped = html.escape(prose, quote=False)
        chunks.append(_wrap_latin_runs(escaped))

    return "".join(chunks)


def _find_font_file(fonts_dir: Path, patterns: Iterable[str]) -> Path | None:
    if not fonts_dir.exists():
        return None
    for pattern in patterns:
        for candidate in sorted(fonts_dir.glob(pattern)):
            if candidate.is_file() and candidate.stat().st_size > 0:
                return candidate
    return None


def _build_font_face_css(fonts_dir: Path, inline_fonts: bool = False) -> str:
    """Generate @font-face declarations for B Nazanin (primary) and Vazirmatn (fallback)."""
    rules: list[str] = []

    font_specs = [
        (
            "B Nazanin",
            "400",
            ("BNazanin.ttf", "B Nazanin.ttf", "B-Nazanin.ttf", "b_nazanin.ttf", "*Nazanin*Regular*.ttf", "*nazanin*.ttf"),
        ),
        (
            "B Nazanin",
            "700",
            ("BNazaninBold.ttf", "B Nazanin Bold.ttf", "B-Nazanin-Bold.ttf", "BNaznnBd.ttf", "*Nazanin*Bold*.ttf"),
        ),
        (
            "Vazirmatn",
            "400",
            ("Vazirmatn-Regular.ttf", "Vazirmatn*.woff2", "Vazirmatn*.ttf"),
        ),
        (
            "Vazirmatn",
            "700",
            ("Vazirmatn-Bold.ttf", "Vazirmatn-SemiBold.ttf"),
        ),
    ]

    used_files: set[tuple[str, str]] = set()
    for family, weight, patterns in font_specs:
        font_path = _find_font_file(fonts_dir, patterns)
        if font_path is None:
            continue
        # Avoid binding regular font file twice as bold if the same wildcard matched.
        if weight == "700" and (family, str(font_path)) in used_files:
            continue
        used_files.add((family, str(font_path)))

        fmt = "woff2" if font_path.suffix.lower() == ".woff2" else "truetype"
        mime = "font/woff2" if fmt == "woff2" else "font/ttf"
        if inline_fonts:
            b64 = base64.b64encode(font_path.read_bytes()).decode("ascii")
            src_url = f"data:{mime};base64,{b64}"
        else:
            src_url = font_path.resolve().as_uri()

        rules.append(
            f"""@font-face {{
    font-family: '{family}';
    src: url('{src_url}') format('{fmt}');
    font-weight: {weight};
    font-style: normal;
    font-display: swap;
}}"""
        )

    return "\n".join(rules)


def _katex_asset_tags(katex_dir: Path, for_preview: bool = False) -> tuple[str, str]:
    """Return (<link/style>, <script>) tags using local bundled KaTeX if available."""
    css_file = katex_dir / "katex.min.css"
    js_file = katex_dir / "katex.min.js"

    if css_file.exists() and js_file.exists():
        if for_preview:
            # For sandboxed Streamlit iframe previews, file:/// links are blocked by browsers;
            # inline JS and use CDN CSS (for webfonts) or local CSS if needed.
            css_tag = f'<link rel="stylesheet" href="{_KATEX_CDN_CSS}">'
            js_code = js_file.read_text(encoding="utf-8")
            js_tag = f"<script>{js_code}</script>"
            return css_tag, js_tag
        return (
            f'<link rel="stylesheet" href="{css_file.resolve().as_uri()}">',
            f'<script src="{js_file.resolve().as_uri()}"></script>',
        )

    logger.warning(
        "Local KaTeX bundle not found in %s; falling back to jsDelivr CDN. "
        "Run `python scripts/download_assets.py` for fully offline rendering.",
        katex_dir,
    )
    return (
        f'<link rel="stylesheet" href="{_KATEX_CDN_CSS}">',
        f'<script src="{_KATEX_CDN_JS}"></script>',
    )


def _box_kind_css_class(box_kind: str | None) -> str:
    kind = normalize_persian_prose(box_kind or "").strip()
    if any(k in kind for k in ("تعریف", "اصل")):
        return "box-definition"
    if any(k in kind for k in ("قضیه", "لم", "نتیجه", "گزاره")):
        return "box-theorem"
    if any(k in kind for k in ("مثال", "حل")):
        return "box-example"
    if any(k in kind for k in ("برهان", "اثبات")):
        return "box-proof"
    return "box-note"


def _render_block(
    block: ContentBlock,
    page_number: int,
    block_index: int,
    figure_map: dict[int, CroppedFigureRecord],
    book_output_dir: Path,
    embed_images: bool = False,
) -> str:
    bt = block.block_type

    if bt == BlockType.HEADING:
        level = max(1, min(4, block.heading_level or 2))
        tag = f"h{level}"
        parts: list[str] = []
        if block.label:
            parts.append(
                f'<span class="heading-label">{render_mixed_text(block.label, page_number)}</span>'
            )
        heading_body = block.text or block.title or ""
        if heading_body:
            parts.append(
                f'<span class="heading-text">{render_mixed_text(heading_body, page_number)}</span>'
            )
        return f'<{tag} class="tb-heading level-{level}">{" ".join(parts)}</{tag}>'

    if bt == BlockType.PARAGRAPH:
        content = render_mixed_text(block.text, page_number)
        if not content.strip():
            return ""
        return f'<p class="tb-paragraph">{content}</p>'

    if bt == BlockType.THEOREM_BOX:
        css_cls = _box_kind_css_class(block.box_kind)
        header_pieces: list[str] = []
        label_str = block.label or block.box_kind or ""
        if label_str:
            header_pieces.append(
                f'<span class="box-label">{render_mixed_text(label_str, page_number)}</span>'
            )
        if block.title:
            header_pieces.append(
                f'<span class="box-title">({render_mixed_text(block.title, page_number)})</span>'
            )
        header_html = (
            f'<div class="box-header">{" ".join(header_pieces)}</div>'
            if header_pieces
            else ""
        )

        body_paras: list[str] = []
        if block.text:
            body_paras.append(f"<p>{render_mixed_text(block.text, page_number)}</p>")
        if block.paragraphs:
            for extra_p in block.paragraphs:
                if extra_p and extra_p.strip():
                    body_paras.append(f"<p>{render_mixed_text(extra_p, page_number)}</p>")

        qed_html = '<div class="qed-mark" aria-hidden="true">∎</div>' if css_cls == "box-proof" else ""
        return (
            f'<section class="theorem-box {css_cls}">'
            f"{header_html}"
            f'<div class="box-body">{"".join(body_paras)}</div>'
            f"{qed_html}"
            f"</section>"
        )

    if bt == BlockType.DISPLAY_MATH:
        raw_latex = (block.latex or block.text or "").strip()
        raw_latex = raw_latex.strip("$").strip()
        if not raw_latex:
            return ""
        eq_num_html = ""
        if block.equation_number:
            eq_num_html = (
                f'<span class="eq-number" dir="ltr">'
                f"{html.escape(normalize_persian_prose(block.equation_number))}</span>"
            )
        return (
            f'<div class="display-math-block">'
            f'<div class="math-display" dir="ltr" data-display="true" '
            f'data-page="{page_number}" data-latex="{html.escape(raw_latex, quote=True)}">'
            f"{html.escape(raw_latex)}</div>"
            f"{eq_num_html}"
            f"</div>"
        )

    if bt == BlockType.TABLE and block.table is not None:
        tbl = block.table
        table_dir = tbl.direction.value if isinstance(tbl.direction, TableDirection) else str(tbl.direction)
        kind_cls = f"table-{tbl.table_kind.value if isinstance(tbl.table_kind, TableKind) else tbl.table_kind}"
        caption_html = (
            f'<figcaption class="table-caption">{render_mixed_text(tbl.caption, page_number)}</figcaption>'
            if tbl.caption
            else ""
        )
        thead_html = ""
        if tbl.headers:
            ths = "".join(
                f"<th>{render_mixed_text(cell, page_number)}</th>" for cell in tbl.headers
            )
            thead_html = f"<thead><tr>{ths}</tr></thead>"

        tbody_rows: list[str] = []
        for row in tbl.rows:
            tds = "".join(
                f"<td>{render_mixed_text(cell, page_number)}</td>" for cell in row
            )
            tbody_rows.append(f"<tr>{tds}</tr>")
        tbody_html = f"<tbody>{''.join(tbody_rows)}</tbody>"

        tfoot_html = ""
        if tbl.footer_row:
            fts = "".join(
                f"<td>{render_mixed_text(cell, page_number)}</td>" for cell in tbl.footer_row
            )
            tfoot_html = f"<tfoot><tr>{fts}</tr></tfoot>"

        return (
            f'<figure class="table-wrapper {kind_cls}">'
            f"{caption_html}"
            f'<table class="math-table {kind_cls}" dir="{table_dir}">'
            f"{thead_html}{tbody_html}{tfoot_html}"
            f"</table>"
            f"</figure>"
        )

    if bt == BlockType.TWO_COLUMN_PROOF and block.proof_rows:
        has_steps = any(row.step_number for row in block.proof_rows)
        grid_cls = "proof-grid has-steps" if has_steps else "proof-grid"
        title_html = ""
        if block.title or block.label:
            lbl = " ".join(x for x in (block.label, block.title) if x)
            title_html = f'<div class="proof-title">{render_mixed_text(lbl, page_number)}</div>'

        rows_html: list[str] = []
        header_step = '<div class="proof-cell proof-head proof-step">گام</div>' if has_steps else ""
        rows_html.append(
            f'<div class="proof-row proof-header-row">'
            f"{header_step}"
            f'<div class="proof-cell proof-head proof-stmt-head">عبارت ریاضی</div>'
            f'<div class="proof-cell proof-head proof-just-head">دلیل / توجیه</div>'
            f"</div>"
        )
        for row in block.proof_rows:
            step_html = (
                f'<div class="proof-cell proof-step">{render_mixed_text(row.step_number or "", page_number)}</div>'
                if has_steps
                else ""
            )
            stmt_text = row.statement.strip()
            # If the statement looks like pure raw LaTeX without $ delimiters, wrap it safely.
            if stmt_text and "$" not in stmt_text and re.search(r"\\[a-zA-Z]+|[=<>⊆⊂∪∩∧∨→↔∀∃]", stmt_text):
                stmt_rendered = render_mixed_text(f"${stmt_text}$", page_number)
            else:
                stmt_rendered = render_mixed_text(stmt_text, page_number)

            just_rendered = render_mixed_text(row.justification, page_number)
            rows_html.append(
                f'<div class="proof-row">'
                f"{step_html}"
                f'<div class="proof-cell proof-statement" dir="ltr">{stmt_rendered}</div>'
                f'<div class="proof-cell proof-justification" dir="rtl">{just_rendered}</div>'
                f"</div>"
            )

        return (
            f'<section class="two-column-proof">'
            f"{title_html}"
            f'<div class="{grid_cls}">{"".join(rows_html)}</div>'
            f"</section>"
        )

    if bt == BlockType.EXERCISE_LIST and block.exercises:
        title_text = block.title or block.label or "تمرین‌ها"
        items_html: list[str] = []
        for ex in block.exercises:
            sub_html = ""
            if ex.sub_items:
                subs = "".join(
                    f"<li>{render_mixed_text(s, page_number)}</li>" for s in ex.sub_items
                )
                sub_html = f'<ul class="exercise-subitems">{subs}</ul>'
            items_html.append(
                f'<li class="exercise-item">'
                f'<span class="exercise-num">{render_mixed_text(ex.number, page_number)}.</span> '
                f'<span class="exercise-text">{render_mixed_text(ex.text, page_number)}</span>'
                f"{sub_html}"
                f"</li>"
            )
        return (
            f'<section class="exercise-section">'
            f'<h3 class="exercise-title">{render_mixed_text(title_text, page_number)}</h3>'
            f'<ol class="exercise-list">{"".join(items_html)}</ol>'
            f"</section>"
        )

    if bt == BlockType.FOOTNOTE:
        num = (
            f'<sup class="footnote-num">{html.escape(normalize_persian_prose(block.footnote_number))}</sup> '
            if block.footnote_number
            else ""
        )
        return f'<aside class="tb-footnote">{num}{render_mixed_text(block.text, page_number)}</aside>'

    if bt == BlockType.FIGURE:
        rec = figure_map.get(block_index)
        img_html = ""
        alt = html.escape(block.alt_text or block.caption or f"شکل صفحه {page_number}", quote=True)
        if rec is not None:
            img_path = book_output_dir / rec.image_relpath
            if img_path.exists():
                if embed_images:
                    b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
                    src = f"data:image/png;base64,{b64}"
                else:
                    src = rec.image_relpath
                img_html = f'<img class="figure-img" src="{src}" alt="{alt}" loading="eager" />'
            else:
                img_html = f'<div class="figure-missing">تصویر شکل یافت نشد ({html.escape(rec.image_relpath)})</div>'
        else:
            img_html = '<div class="figure-missing">تصویر شکل استخراج نشده است</div>'

        caption_text = block.caption or block.label or ""
        cap_html = (
            f'<figcaption class="figure-caption">{render_mixed_text(caption_text, page_number)}</figcaption>'
            if caption_text
            else ""
        )
        return f'<figure class="textbook-figure">{img_html}{cap_html}</figure>'

    return ""


def _build_document_css(
    book_title: str,
    font_face_css: str,
    show_source_page_markers: bool = False,
) -> str:
    safe_title = book_title.replace('"', '\\"')
    marker_display = "block" if show_source_page_markers else "none"
    return f"""
{font_face_css}

@page {{
    size: A4 portrait;
    margin: 22mm 18mm 22mm 18mm;
    @top-center {{
        content: "{safe_title}";
        font-family: 'B Nazanin', 'Vazirmatn', 'Tahoma', serif;
        font-size: 9.5pt;
        color: #555;
    }}
    @bottom-center {{
        content: counter(page);
        font-family: 'B Nazanin', 'Vazirmatn', 'Tahoma', serif;
        font-size: 10pt;
        color: #444;
    }}
}}

@page :first {{
    @top-center {{ content: none; }}
}}

:root {{
    --text-color: #16181d;
    --muted-color: #525866;
    --border-color: #cdd5e0;
    --accent-primary: #1d4ed8;
    --accent-definition: #0f766e;
    --accent-theorem: #1e3a8a;
    --accent-example: #b45309;
    --accent-proof: #475569;
    --surface-tint: #f8fafc;
}}

* {{
    box-sizing: border-box;
}}

html {{
    direction: rtl;
    font-size: 13pt;
    -webkit-print-color-adjust: exact;
    print-color-adjust: exact;
}}

body {{
    margin: 0 auto;
    padding: 0;
    max-width: 174mm;
    font-family: 'B Nazanin', 'BNazanin', 'Vazirmatn', 'Tahoma', 'Arial', serif;
    font-size: 13pt;
    line-height: 1.85;
    color: var(--text-color);
    background: #ffffff;
    text-align: justify;
    text-justify: inter-word;
}}

@media screen {{
    body {{
        padding: 24px 32px 48px 32px;
        max-width: 860px;
        box-shadow: 0 2px 18px rgba(0, 0, 0, 0.06);
        margin-top: 16px;
        margin-bottom: 32px;
    }}
}}

/* BiDi isolation for all inline/display math and Latin terms */
.math-inline,
.math-display,
.math-display-inline,
.ltr-inline,
.katex,
.eq-number {{
    direction: ltr;
    unicode-bidi: isolate;
}}

.math-inline {{
    display: inline-block;
    padding: 0 0.14em;
    vertical-align: baseline;
}}

.katex {{
    font-size: 1.02em;
}}

.katex-error-fallback {{
    display: inline-block;
    direction: ltr;
    unicode-bidi: isolate;
    font-family: Consolas, 'Courier New', monospace;
    font-size: 0.85em;
    color: #b91c1c;
    background: #fef2f2;
    border: 1px dashed #ef4444;
    border-radius: 3px;
    padding: 1px 5px;
}}

.source-page-section {{
    margin: 0;
    padding: 0;
}}

.source-page-marker {{
    display: {marker_display};
    font-size: 8.5pt;
    color: #94a3b8;
    border-bottom: 1px dotted #e2e8f0;
    margin: 12px 0 6px 0;
    text-align: left;
    direction: ltr;
}}

/* Headings */
.tb-heading {{
    color: #0f172a;
    line-height: 1.45;
    break-after: avoid;
    page-break-after: avoid;
    text-align: right;
}}

.tb-heading.level-1 {{
    font-size: 20pt;
    font-weight: 700;
    margin: 1.4em 0 0.7em 0;
    padding-bottom: 0.25em;
    border-bottom: 2px solid var(--accent-theorem);
}}

.tb-heading.level-2 {{
    font-size: 16pt;
    font-weight: 700;
    margin: 1.2em 0 0.5em 0;
    color: #1e293b;
}}

.tb-heading.level-3 {{
    font-size: 14pt;
    font-weight: 700;
    margin: 1em 0 0.4em 0;
}}

.tb-heading.level-4 {{
    font-size: 13pt;
    font-weight: 700;
    margin: 0.8em 0 0.3em 0;
}}

.heading-label {{
    color: var(--accent-theorem);
    margin-left: 0.35em;
}}

/* Paragraphs */
.tb-paragraph {{
    margin: 0.45em 0 0.65em 0;
}}

/* Theorem / Definition / Example / Proof boxes */
.theorem-box {{
    margin: 0.9em 0;
    padding: 0.65em 0.95em;
    border-radius: 4px;
    background: var(--surface-tint);
    border-right: 4px solid var(--accent-primary);
    border-top: 1px solid #e2e8f0;
    border-bottom: 1px solid #e2e8f0;
    border-left: 1px solid #e2e8f0;
    break-inside: avoid;
    page-break-inside: avoid;
}}

.theorem-box.box-definition {{
    border-right-color: var(--accent-definition);
    background: #f0fdfa;
}}

.theorem-box.box-theorem {{
    border-right-color: var(--accent-theorem);
    background: #eff6ff;
}}

.theorem-box.box-example {{
    border-right-color: var(--accent-example);
    background: #fffbeb;
}}

.theorem-box.box-proof {{
    border-right-color: var(--accent-proof);
    background: #ffffff;
    border-top: none;
    border-bottom: none;
    border-left: none;
    padding-top: 0.3em;
    padding-bottom: 0.3em;
    break-inside: auto;
    page-break-inside: auto;
}}

.box-header {{
    font-weight: 700;
    margin-bottom: 0.3em;
    color: #0f172a;
}}

.box-label {{
    color: var(--accent-theorem);
}}

.box-definition .box-label {{
    color: var(--accent-definition);
}}

.box-example .box-label {{
    color: var(--accent-example);
}}

.box-title {{
    margin-right: 0.3em;
    font-weight: 700;
}}

.box-body p {{
    margin: 0.25em 0 0.45em 0;
}}

.box-body p:last-child {{
    margin-bottom: 0;
}}

.qed-mark {{
    text-align: left;
    font-size: 11pt;
    color: #334155;
    margin-top: 0.15em;
}}

/* Display Math */
.display-math-block {{
    display: flex;
    align-items: center;
    justify-content: center;
    position: relative;
    margin: 0.85em 0;
    padding: 0.2em 2.5em;
    break-inside: avoid;
    page-break-inside: avoid;
}}

.math-display {{
    max-width: 100%;
    overflow-x: auto;
    text-align: center;
}}

.eq-number {{
    position: absolute;
    left: 0;
    font-size: 11.5pt;
    color: var(--muted-color);
}}

/* Tables (Truth tables & Boolean operation tables) */
.table-wrapper {{
    margin: 1em auto;
    text-align: center;
    break-inside: avoid;
    page-break-inside: avoid;
}}

.table-caption {{
    font-weight: 700;
    font-size: 11.5pt;
    margin-bottom: 0.4em;
    color: #1e293b;
    text-align: center;
}}

.math-table {{
    margin: 0 auto;
    border-collapse: collapse;
    font-size: 11.5pt;
    min-width: 45%;
    max-width: 100%;
    background: #ffffff;
}}

.math-table th,
.math-table td {{
    border: 1px solid #64748b;
    padding: 5px 12px;
    text-align: center;
    vertical-align: middle;
}}

.math-table thead th {{
    background: #e2e8f0;
    font-weight: 700;
    color: #0f172a;
}}

.math-table tbody tr:nth-child(even) {{
    background: #f8fafc;
}}

.math-table tfoot td {{
    background: #f1f5f9;
    font-size: 10pt;
    font-weight: 700;
    color: #334155;
    border-top: 2px solid #475569;
}}

/* Two-Column Proofs (CSS Grid) */
.two-column-proof {{
    margin: 0.9em 0;
}}

.proof-title {{
    font-weight: 700;
    margin-bottom: 0.4em;
    color: #1e293b;
    break-after: avoid;
}}

.proof-grid {{
    display: grid;
    grid-template-columns: minmax(0, 1.35fr) minmax(0, 1fr);
    border: 1px solid var(--border-color);
    border-radius: 4px;
    overflow: hidden;
}}

.proof-grid.has-steps {{
    grid-template-columns: 3.2em minmax(0, 1.35fr) minmax(0, 1fr);
}}

.proof-row {{
    display: contents;
}}

.proof-cell {{
    padding: 7px 11px;
    border-bottom: 1px solid #e2e8f0;
    vertical-align: middle;
    break-inside: avoid;
    page-break-inside: avoid;
}}

.proof-row:last-child .proof-cell {{
    border-bottom: none;
}}

.proof-head {{
    background: #eef2f7;
    font-weight: 700;
    font-size: 11.5pt;
    color: #0f172a;
    border-bottom: 2px solid #94a3b8;
}}

.proof-step {{
    text-align: center;
    font-weight: 700;
    color: var(--muted-color);
    border-left: 1px solid #e2e8f0;
}}

.proof-statement {{
    text-align: left;
    border-left: 1px solid #e2e8f0;
    overflow-x: auto;
}}

.proof-justification {{
    text-align: right;
    color: #1e293b;
}}

/* Exercises */
.exercise-section {{
    margin: 1.2em 0;
    padding-top: 0.5em;
    border-top: 1.5px solid #cbd5e1;
}}

.exercise-title {{
    font-size: 14pt;
    font-weight: 700;
    color: var(--accent-theorem);
    margin: 0 0 0.5em 0;
    break-after: avoid;
}}

.exercise-list {{
    list-style: none;
    padding: 0;
    margin: 0;
}}

.exercise-item {{
    margin: 0.45em 0 0.6em 0;
    break-inside: avoid;
    page-break-inside: avoid;
}}

.exercise-num {{
    font-weight: 700;
    color: #0f172a;
    margin-left: 0.25em;
}}

.exercise-subitems {{
    list-style: none;
    margin: 0.3em 1.5em 0 0;
    padding: 0;
}}

.exercise-subitems li {{
    margin: 0.2em 0;
}}

/* Figures */
.textbook-figure {{
    margin: 1.1em auto;
    text-align: center;
    break-inside: avoid;
    page-break-inside: avoid;
}}

.figure-img {{
    display: block;
    margin: 0 auto;
    max-width: 88%;
    max-height: 115mm;
    width: auto;
    height: auto;
    object-fit: contain;
    background: #ffffff;
}}

.figure-caption {{
    margin-top: 0.45em;
    font-size: 11.5pt;
    font-weight: 700;
    color: #334155;
    text-align: center;
}}

.figure-missing {{
    padding: 16px;
    border: 1px dashed #94a3b8;
    color: #64748b;
    font-size: 10.5pt;
    background: #f8fafc;
}}

/* Footnotes */
.tb-footnote {{
    margin-top: 0.9em;
    padding-top: 0.4em;
    border-top: 1px solid #cbd5e1;
    font-size: 10.5pt;
    line-height: 1.6;
    color: #334155;
    width: 75%;
}}

.footnote-num {{
    font-weight: 700;
    color: var(--accent-theorem);
}}
"""


_KATEX_RUNNER_JS = r"""
<script>
(function() {
  window.__PARSIOCR_KATEX_ERRORS__ = [];
  window.__PARSIOCR_RENDER_DONE__ = false;

  function renderAllMath() {
    var nodes = document.querySelectorAll('[data-latex]');
    if (typeof window.katex === 'undefined') {
      window.__PARSIOCR_KATEX_ERRORS__.push({
        page: 0,
        latex: '',
        message: 'KaTeX library failed to load.'
      });
      window.__PARSIOCR_RENDER_DONE__ = true;
      return;
    }

    for (var i = 0; i < nodes.length; i++) {
      var el = nodes[i];
      var latex = el.getAttribute('data-latex') || '';
      var displayMode = el.getAttribute('data-display') === 'true';
      var pageNum = parseInt(el.getAttribute('data-page') || '0', 10);
      try {
        window.katex.render(latex, el, {
          displayMode: displayMode,
          throwOnError: true,
          strict: 'ignore',
          trust: false
        });
      } catch (err) {
        var msg = (err && err.message) ? err.message : String(err);
        window.__PARSIOCR_KATEX_ERRORS__.push({
          page: pageNum,
          latex: latex,
          message: msg
        });
        el.classList.add('katex-error-fallback');
        el.textContent = displayMode ? ('$$' + latex + '$$') : ('$' + latex + '$');
        el.setAttribute('title', msg);
      }
    }
    window.__PARSIOCR_RENDER_DONE__ = true;
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', renderAllMath);
  } else {
    renderAllMath();
  }
})();
</script>
"""


def render_book_html(
    checkpoints: list[PageCheckpoint],
    book_output_dir: Path,
    book_title: str = "کتاب ریاضیات",
    katex_dir: Path = KATEX_DIR,
    fonts_dir: Path = FONTS_DIR,
    for_preview: bool = False,
    show_source_page_markers: bool = False,
) -> str:
    """Render ordered PageCheckpoints into a complete RTL Persian + KaTeX HTML5 document."""
    ordered = sorted(checkpoints, key=lambda cp: cp.page_result.page_number)
    font_face_css = _build_font_face_css(fonts_dir, inline_fonts=for_preview)
    katex_css_tag, katex_js_tag = _katex_asset_tags(katex_dir, for_preview=for_preview)
    doc_css = _build_document_css(
        book_title=book_title,
        font_face_css=font_face_css,
        show_source_page_markers=show_source_page_markers,
    )

    sections: list[str] = []
    for cp in ordered:
        page: PageResult = cp.page_result
        if page.is_blank or not page.blocks:
            continue
        fig_map = {rec.block_index: rec for rec in cp.cropped_figures}
        block_htmls: list[str] = []
        for idx, block in enumerate(page.blocks):
            rendered = _render_block(
                block=block,
                page_number=page.page_number,
                block_index=idx,
                figure_map=fig_map,
                book_output_dir=book_output_dir,
                embed_images=for_preview,
            )
            if rendered:
                block_htmls.append(rendered)

        if not block_htmls:
            continue

        marker_label = f"PDF Page {page.page_number}"
        if page.printed_page_number:
            marker_label += f" (Printed: {page.printed_page_number})"

        sections.append(
            f'<div class="source-page-section" id="source-page-{page.page_number}" '
            f'data-source-page="{page.page_number}">\n'
            f'  <div class="source-page-marker">{html.escape(marker_label)}</div>\n'
            f'  {"".join(block_htmls)}\n'
            f"</div>"
        )

    safe_doc_title = html.escape(normalize_persian_prose(book_title))
    return f"""<!DOCTYPE html>
<html lang="fa" dir="rtl">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{safe_doc_title}</title>
  {katex_css_tag}
  <style>{doc_css}</style>
</head>
<body>
  <main class="book-content">
    {"".join(sections)}
  </main>
  {katex_js_tag}
  {_KATEX_RUNNER_JS}
</body>
</html>
"""


def write_book_html(
    checkpoints: list[PageCheckpoint],
    output_html_path: Path,
    book_output_dir: Path,
    book_title: str = "کتاب ریاضیات",
    katex_dir: Path = KATEX_DIR,
    fonts_dir: Path = FONTS_DIR,
    show_source_page_markers: bool = False,
) -> Path:
    """Render and write the full digital textbook HTML file to disk."""
    html_str = render_book_html(
        checkpoints=checkpoints,
        book_output_dir=book_output_dir,
        book_title=book_title,
        katex_dir=katex_dir,
        fonts_dir=fonts_dir,
        for_preview=False,
        show_source_page_markers=show_source_page_markers,
    )
    output_html_path = Path(output_html_path)
    output_html_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_html_path.with_suffix(".html.tmp")
    tmp_path.write_text(html_str, encoding="utf-8")
    tmp_path.replace(output_html_path)
    return output_html_path
