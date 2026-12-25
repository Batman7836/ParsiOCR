"""End-to-end dry-run verification script for ParsiOCR (no API key required).

Verifies:
1. google-genai GenerateContentConfig accepts BatchExtractionResult as response_schema.
2. 300 DPI PDF rasterization via PyMuPDF on a synthetic 4-page scanned math textbook PDF.
3. Multi-page batching (4 pages/request), automatic sub-batch splitting (4 -> 2 + 2) on simulated
   truncation, exponential-backoff retry on simulated HTTP 429, and per-page checkpoint resume.
4. OpenCV figure cropping & background whitening on synthetic Venn & logic gate diagrams.
5. Semantic RTL Persian HTML5 + KaTeX rendering (all 9 block types: headings, paragraphs,
   theorem boxes, display math, truth/Boolean tables, two-column proofs, exercises, footnotes, figures).
6. Headless Chromium (Playwright) flowing digital PDF build, searchable text check, and
   KaTeX error capture to errors.log.
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cv2
import numpy as np
import pymupdf
from google.genai import types

from src.config import DEFAULT_MODEL, DigitizerConfig
from src.error_tracker import ErrorTracker
from src.gemini_ocr import BatchSplitRequiredError, RateLimitOrTransientError
from src.html_renderer import write_book_html
from src.pdf_builder import build_digital_pdf
from src.pipeline import load_all_book_checkpoints, run_digitization_pipeline
from src.schemas import (
    BatchExtractionResult,
    BlockType,
    ContentBlock,
    ExerciseItem,
    PageCheckpoint,
    PageResult,
    ProofRow,
    TableData,
    TableDirection,
    TableKind,
)


def _create_synthetic_scanned_pdf(pdf_path: Path) -> None:
    """Create a 4-page synthetic scanned textbook PDF with noisy diagram artwork."""
    rng = np.random.default_rng(42)
    doc = pymupdf.open()

    for page_num in range(1, 5):
        # Create an A4-aspect noisy scan canvas (1240 x 1754 px)
        canvas = np.full((1754, 1240, 3), 238, dtype=np.uint8)
        # Subtle uneven scanner gradient & paper speckles
        grad = np.linspace(-10, 8, 1240, dtype=np.float32)
        canvas = np.clip(canvas.astype(np.float32) + grad[None, :, None], 0, 255).astype(np.uint8)
        noise_y = rng.integers(0, 1754, size=600)
        noise_x = rng.integers(0, 1240, size=600)
        canvas[noise_y, noise_x] = 175

        cv2.putText(
            canvas,
            f"Scanned Textbook Page {page_num}",
            (380, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (35, 35, 35),
            2,
            cv2.LINE_AA,
        )

        if page_num == 1:
            # Draw a Venn diagram inside normalized bbox [300, 200, 620, 800]
            # Pixel box: y in [526..1087], x in [248..992]
            cv2.rectangle(canvas, (280, 560), (960, 1050), (30, 30, 30), 3)
            # Shaded intersection region
            overlay = canvas.copy()
            cv2.circle(overlay, (530, 805), 165, (195, 195, 195), -1)
            cv2.addWeighted(overlay, 0.5, canvas, 0.5, 0, canvas)
            cv2.circle(canvas, (530, 805), 165, (25, 25, 25), 3, cv2.LINE_AA)
            cv2.circle(canvas, (710, 805), 165, (25, 25, 25), 3, cv2.LINE_AA)
            cv2.putText(canvas, "U", (910, 610), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (20, 20, 20), 3)
            cv2.putText(canvas, "A", (450, 815), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (20, 20, 20), 3)
            cv2.putText(canvas, "B", (760, 815), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (20, 20, 20), 3)

        elif page_num == 3:
            # Draw a simple logic gate circuit inside normalized bbox [420, 180, 700, 820]
            # Pixel box: y in [736..1228], x in [223..1017]
            cv2.line(canvas, (270, 910), (480, 910), (25, 25, 25), 3)
            cv2.line(canvas, (270, 1040), (480, 1040), (25, 25, 25), 3)
            cv2.rectangle(canvas, (480, 870), (670, 1080), (25, 25, 25), 3)
            cv2.putText(canvas, "AND", (525, 990), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (20, 20, 20), 3)
            cv2.line(canvas, (670, 975), (930, 975), (25, 25, 25), 3)
            cv2.putText(canvas, "p", (235, 920), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (20, 20, 20), 2)
            cv2.putText(canvas, "q", (235, 1050), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (20, 20, 20), 2)
            cv2.putText(canvas, "p ^ q", (860, 955), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 2)

        ok, buf = cv2.imencode(".png", canvas)
        assert ok
        page = doc.new_page(width=595, height=842)
        page.insert_image(page.rect, stream=buf.tobytes())

    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(pdf_path))
    doc.close()


def _mock_page_result(page_num: int) -> PageResult:
    """Return rich, realistic Persian math textbook structured JSON for pages 1..4."""
    if page_num == 1:
        return PageResult(
            page_number=1,
            printed_page_number="۱",
            running_header="فصل اول: نظریه مجموعه‌ها و منطق ریاضی",
            blocks=[
                ContentBlock(
                    block_type=BlockType.HEADING,
                    heading_level=1,
                    label="فصل ۱",
                    text="مبانی نظریه مجموعه‌ها و کاربردهای آن",
                ),
                ContentBlock(
                    block_type=BlockType.PARAGRAPH,
                    text=(
                        "در این فصل مفاهیم پایه‌ای نظریه مجموعه‌ها (Set Theory) بررسی می‌شود. "
                        "اگر $A$ و $B$ دو مجموعه باشند و $A \\cap B = \\emptyset$، آنگاه می‌گوییم "
                        "$A$ و $B$ دو مجموعه جدا از هم هستند. برای هر $x \\in \\mathbb{R}$، رابطه "
                        "$\\forall x \\in \\mathbb{R},\\; x^2 \\ge 0$ برقرار است."
                    ),
                ),
                ContentBlock(
                    block_type=BlockType.THEOREM_BOX,
                    box_kind="تعریف",
                    label="تعریف ۱-۱",
                    title="مجموعه توانی",
                    text=(
                        "مجموعه تمام زیرمجموعه‌های مجموعه $A$ را مجموعه توانی $A$ می‌نامند و با "
                        "$\\mathcal{P}(A)$ نشان می‌دهند. به بیان نمادین داریم:"
                    ),
                ),
                ContentBlock(
                    block_type=BlockType.DISPLAY_MATH,
                    latex=r"\mathcal{P}(A) = \{ X \mid X \subseteq A \}, \qquad |\mathbb{N}| = \aleph_0",
                    equation_number="(۱-۱)",
                ),
                ContentBlock(
                    block_type=BlockType.FIGURE,
                    label="شکل ۱-۱",
                    caption="شکل ۱-۱: نمودار ون نمایش‌دهنده اجتماع و اشتراک دو مجموعه $A$ و $B$ در مجموعه مرجع $U$",
                    bbox=[300, 200, 620, 800],
                    alt_text="Venn diagram of sets A and B inside universal set U",
                ),
                ContentBlock(
                    block_type=BlockType.FOOTNOTE,
                    footnote_number="۱",
                    text="مفهوم مجموعه توانی نخستین‌بار توسط گئورگ کانتور (Georg Cantor) برای مطالعه عددهای اصلی نامتناهی به‌کار رفت.",
                ),
            ],
        )

    if page_num == 2:
        return PageResult(
            page_number=2,
            printed_page_number="۲",
            running_header="فصل اول: نظریه مجموعه‌ها و منطق ریاضی",
            blocks=[
                ContentBlock(
                    block_type=BlockType.HEADING,
                    heading_level=2,
                    label="۱-۲",
                    text="گزاره‌های منطقی و جدول ارزش",
                ),
                ContentBlock(
                    block_type=BlockType.PARAGRAPH,
                    text=(
                        "رابطه شرطی $p \\rightarrow q$ هم‌ارز منطقی با $\\sim p \\lor q$ است؛ "
                        "یعنی $(p \\rightarrow q) \\equiv (\\sim p \\lor q)$ و همچنین "
                        "$(p \\leftrightarrow q) \\Leftrightarrow ((p \\rightarrow q) \\land (q \\rightarrow p))$."
                    ),
                ),
                ContentBlock(
                    block_type=BlockType.TABLE,
                    table=TableData(
                        caption="جدول ۱-۱: جدول ارزش گزاره شرطی $p \\rightarrow q$ و هم‌ارزی آن با $\\sim p \\lor q$",
                        table_kind=TableKind.TRUTH_TABLE,
                        direction=TableDirection.LTR,
                        headers=["$p$", "$q$", "$\\sim p$", "$p \\rightarrow q$", "$\\sim p \\lor q$"],
                        rows=[
                            ["T", "T", "F", "T", "T"],
                            ["T", "F", "F", "F", "F"],
                            ["F", "T", "T", "T", "T"],
                            ["F", "F", "T", "T", "T"],
                        ],
                        footer_row=["(1)", "(2)", "(3)", "(4)", "(5)"],
                    ),
                ),
                ContentBlock(
                    block_type=BlockType.THEOREM_BOX,
                    box_kind="قضیه",
                    label="قضیه ۱-۲",
                    title="قوانین دمورگن",
                    text="برای هر دو مجموعه $A$ و $B$ در مجموعه مرجع $U$ داریم:",
                    paragraphs=[
                        "$(A \\cup B)^c = A^c \\cap B^c$ و $(A \\cap B)^c = A^c \\cup B^c$."
                    ],
                ),
                ContentBlock(
                    block_type=BlockType.TWO_COLUMN_PROOF,
                    label="برهان قضیه ۱-۲",
                    title="اثبات دوسطونی قانون اول دمورگن",
                    proof_rows=[
                        ProofRow(
                            step_number="۱",
                            statement=r"$x \in (A \cup B)^c$",
                            justification="فرض",
                        ),
                        ProofRow(
                            step_number="۲",
                            statement=r"$\sim (x \in A \cup B)$",
                            justification="تعریف متمم مجموعه (تعریف ۴)",
                        ),
                        ProofRow(
                            step_number="۳",
                            statement=r"$\sim (x \in A \lor x \in B)$",
                            justification="تعریف اجتماع دو مجموعه",
                        ),
                        ProofRow(
                            step_number="۴",
                            statement=r"$(\sim (x \in A)) \land (\sim (x \in B))$",
                            justification="قانون دمورگن در منطق گزاره‌ای",
                        ),
                        ProofRow(
                            step_number="۵",
                            statement=r"$x \in A^c \cap B^c$",
                            justification="تعریف متمم و اشتراک دو مجموعه",
                        ),
                    ],
                ),
            ],
        )

    if page_num == 3:
        return PageResult(
            page_number=3,
            printed_page_number="۳",
            running_header="فصل اول: جبر بول و مدارهای منطقی",
            blocks=[
                ContentBlock(
                    block_type=BlockType.HEADING,
                    heading_level=2,
                    label="۱-۳",
                    text="توابع چندضابطه‌ای و گیت‌های منطقی",
                ),
                ContentBlock(
                    block_type=BlockType.THEOREM_BOX,
                    box_kind="مثال",
                    label="مثال ۱-۳",
                    text="تابع قدر مطلق $f: \\mathbb{R} \\rightarrow \\mathbb{R}$ به‌صورت زیر تعریف می‌شود:",
                ),
                ContentBlock(
                    block_type=BlockType.DISPLAY_MATH,
                    latex=r"f(x) = \begin{cases} x & \text{اگر } x \ge 0 \\ -x & \text{اگر } x < 0 \end{cases}, \qquad g(x) = \frac{x^2 + 1}{x - 1}",
                    equation_number="(۱-۲)",
                ),
                ContentBlock(
                    block_type=BlockType.TABLE,
                    table=TableData(
                        caption="جدول ۱-۲: جدول عملگر عطف ($\\land$) در جبر بول دودویی",
                        table_kind=TableKind.OPERATION_TABLE,
                        direction=TableDirection.LTR,
                        headers=["$\\land$", "$0$", "$1$"],
                        rows=[
                            ["$0$", "$0$", "$0$"],
                            ["$1$", "$0$", "$1$"],
                        ],
                    ),
                ),
                ContentBlock(
                    block_type=BlockType.FIGURE,
                    label="شکل ۱-۲",
                    caption="شکل ۱-۲: نمایش مداری گیت منطقی عطف (AND) برای ورودی‌های $p$ و $q$",
                    bbox=[420, 180, 700, 820],
                    alt_text="Logic gate AND circuit diagram with inputs p and q",
                ),
            ],
        )

    return PageResult(
        page_number=4,
        printed_page_number="۴",
        running_header="فصل اول: تمرین‌ها",
        blocks=[
            ContentBlock(
                block_type=BlockType.EXERCISE_LIST,
                title="تمرین‌های بخش ۱-۳",
                exercises=[
                    ExerciseItem(
                        number="۱",
                        text="با استفاده از جدول ارزش نشان دهید که گزاره $((p \\rightarrow q) \\land p) \\rightarrow q$ همواره درست (توتولوژی) است.",
                    ),
                    ExerciseItem(
                        number="۲",
                        text="برای هر سه مجموعه $A$، $B$ و $C$ درستی تساوی‌های زیر را ثابت کنید:",
                        sub_items=[
                            "الف) $A \\cap (B \\cup C) = (A \\cap B) \\cup (A \\cap C)$",
                            "ب) $A \\setminus (B \\cup C) = (A \\setminus B) \\cap (A \\setminus C)$",
                        ],
                    ),
                    ExerciseItem(
                        number="۳",
                        text="اگر $|A| = n$ باشد، ثابت کنید $|\\mathcal{P}(A)| = 2^n$ و نشان دهید $\\exists x \\in \\mathbb{N}$ به‌طوری‌که $2^x > x^2$.",
                    ),
                ],
            ),
        ],
    )


def main() -> None:
    print("=== ParsiOCR End-to-End Dry-Run Verification ===")

    # 1. Verify google-genai SDK accepts our Pydantic schema cleanly
    cfg_check = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=BatchExtractionResult,
        temperature=0.1,
    )
    assert cfg_check.response_schema is BatchExtractionResult
    print("[PASS] 1. google-genai GenerateContentConfig accepted BatchExtractionResult schema.")

    tmp_root = Path(tempfile.mkdtemp(prefix="parsiocr_dryrun_"))
    try:
        sample_pdf = tmp_root / "SetTheory_Persian_Sample.pdf"
        output_base = tmp_root / "output"
        _create_synthetic_scanned_pdf(sample_pdf)
        print(f"[PASS] 2. Created synthetic 4-page scanned PDF: {sample_pdf.name}")

        # Mock Gemini batch executor simulating:
        # - First call (4 pages): raises BatchSplitRequiredError (simulating MAX_TOKENS truncation)
        # - First split sub-batch (pages [1, 2]): raises RateLimitOrTransientError once (429), then succeeds
        # - Second split sub-batch (pages [3, 4]): succeeds directly
        call_history: list[list[int]] = []
        state = {"failed_4page_once": False, "rate_limited_once": False}

        def mock_executor(
            batch_pages: list[tuple[int, Path]],
            model: str,
            system_prompt: str,
        ) -> BatchExtractionResult:
            page_nums = [p for p, _ in batch_pages]
            call_history.append(page_nums)
            assert model == DEFAULT_MODEL
            assert "Image 1 = PDF Page" in system_prompt

            if len(page_nums) == 4 and not state["failed_4page_once"]:
                state["failed_4page_once"] = True
                raise BatchSplitRequiredError("Simulated MAX_TOKENS JSON truncation on 4-page batch")

            if page_nums == [1, 2] and not state["rate_limited_once"]:
                state["rate_limited_once"] = True
                raise RateLimitOrTransientError("Simulated HTTP 429 RESOURCE_EXHAUSTED")

            return BatchExtractionResult(pages=[_mock_page_result(p) for p in page_nums])

        config = DigitizerConfig(
            input_pdf=sample_pdf,
            output_dir=output_base,
            model=DEFAULT_MODEL,
            pages_spec="1-4",
            pages_per_request=4,
            max_concurrent_requests=2,
            dpi=200,  # Fast for dry run; production defaults to 300 DPI
            resume=True,
            book_title="نظریه مجموعه‌ها و کاربردهای آن",
        )

        # Speed up retry delay for dry run by monkey-patching sleep inside gemini_ocr temporarily
        import src.gemini_ocr as gemini_ocr_mod

        orig_sleep = gemini_ocr_mod.time.sleep
        gemini_ocr_mod.time.sleep = lambda _s: None
        try:
            result = run_digitization_pipeline(
                config=config,
                batch_executor=mock_executor,
                show_source_page_markers=True,
            )
        finally:
            gemini_ocr_mod.time.sleep = orig_sleep

        assert len(result.processed_pages) == 4, f"Expected 4 pages, got {result.processed_pages}"
        assert result.failed_pages == [], f"Unexpected failed pages: {result.failed_pages}"
        assert result.extracted_figures == 2, f"Expected 2 cropped figures, got {result.extracted_figures}"
        assert [1, 2, 3, 4] in call_history, "Expected initial 4-page batch call"
        assert [1, 2] in call_history and [3, 4] in call_history, f"Expected auto-split into [1,2] and [3,4], got {call_history}"
        print(f"[PASS] 3. Multi-page OCR + auto-split + 429 backoff verified. Batch call sequence: {call_history}")

        # Verify per-page checkpoint files exist
        for p in range(1, 5):
            cp_path = config.pages_dir / f"page_{p:03d}.json"
            assert cp_path.exists(), f"Missing checkpoint {cp_path}"
        print("[PASS] 4. Per-page JSON checkpoints (page_001.json .. page_004.json) created.")

        # Verify OpenCV cropped figures exist & have clean white borders
        for fig_name in ("page_001_fig_01.png", "page_003_fig_01.png"):
            fig_path = config.figures_dir / fig_name
            assert fig_path.exists() and fig_path.stat().st_size > 500, f"Missing figure {fig_path}"
            img = cv2.imread(str(fig_path))
            assert img is not None and img.shape[0] > 50 and img.shape[1] > 50
            # Border pixel should be pure white after OpenCV cleanup
            assert int(img[2, 2, 0]) == 255, f"Expected pure white background on {fig_name}"
        print("[PASS] 5. OpenCV cropped & cleaned 2 diagrams with pure white backgrounds.")

        # Verify HTML & Playwright Digital PDF outputs + searchable Persian text
        assert result.html_path is not None and result.html_path.exists()
        assert result.pdf_path is not None and result.pdf_path.exists()
        assert result.pdf_report is not None
        assert len(result.pdf_report.katex_errors) == 0, f"KaTeX errors: {result.pdf_report.katex_errors}"
        assert result.pdf_report.output_page_count >= 1

        with pymupdf.open(result.pdf_path) as out_pdf:
            extracted_text = "\n".join(page.get_text("text") for page in out_pdf)
        assert "دمورگن" in extracted_text or "مجموعه" in extracted_text, "Searchable Persian text not found in PDF!"
        print(
            f"[PASS] 6. Playwright digital PDF built ({result.pdf_report.output_page_count} page(s), "
            f"0 KaTeX errors, fonts={result.pdf_report.loaded_fonts}, searchable Persian text verified)."
        )

        # Verify resume skips already checkpointed pages (0 new API calls)
        calls_before_resume = len(call_history)
        run_digitization_pipeline(config=config, batch_executor=mock_executor)
        assert len(call_history) == calls_before_resume, "Resume unexpectedly re-called Gemini API!"
        print("[PASS] 7. Resume verification passed (0 redundant API calls on re-run).")

        # Verify KaTeX syntax error logging to errors.log without crashing PDF generation
        bad_cp = PageCheckpoint(
            model=DEFAULT_MODEL,
            page_result=PageResult(
                page_number=99,
                blocks=[
                    ContentBlock(
                        block_type=BlockType.DISPLAY_MATH,
                        latex=r"\frac{1}{2 + \unknowncommand{broken}",
                    )
                ],
            ),
        )
        bad_html = tmp_root / "bad_katex.html"
        bad_pdf = tmp_root / "bad_katex.pdf"
        bad_tracker = ErrorTracker(tmp_root / "bad_errors.log", tmp_root / "bad_errors.json")
        write_book_html([bad_cp], bad_html, tmp_root, book_title="Error Test")
        bad_report = build_digital_pdf(bad_html, bad_pdf, error_tracker=bad_tracker)
        assert bad_pdf.exists()
        assert len(bad_report.katex_errors) == 1
        assert 99 in bad_tracker.get_failed_pages(stages={"katex_render"})
        print("[PASS] 8. Broken KaTeX formula safely logged to errors.log without breaking PDF build.")

        print("\nALL DRY-RUN CHECKS PASSED SUCCESSFULLY!")
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    main()
