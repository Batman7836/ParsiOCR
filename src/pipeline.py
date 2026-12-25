"""End-to-end orchestration pipeline connecting rasterization, Gemini OCR, cropping, HTML, and PDF build."""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from src.config import DigitizerConfig, FONTS_DIR, KATEX_DIR, load_api_key
from src.error_tracker import ErrorTracker
from src.figure_cropper import crop_figures_for_page
from src.gemini_ocr import (
    BatchExecutor,
    GeminiBatchOCR,
    OCRProgress,
    load_page_checkpoint,
    save_page_checkpoint,
)
from src.html_renderer import write_book_html
from src.pdf_builder import PDFBuildReport, build_digital_pdf
from src.pdf_loader import (
    get_pdf_page_count,
    page_image_filename,
    parse_page_range,
    rasterize_pages,
)
from src.schemas import PageCheckpoint

logger = logging.getLogger(__name__)


@dataclass
class PipelineStatus:
    """Unified progress event emitted across all pipeline stages."""

    stage: str  # rasterize | ocr | crop_figures | render_html | build_pdf | done
    message: str
    completed_pages: int = 0
    total_pages: int = 0
    active_batches: int = 0
    active_pages: list[int] = field(default_factory=list)
    extracted_figures: int = 0
    failed_pages: int = 0
    eta_seconds: float | None = None
    elapsed_seconds: float = 0.0


@dataclass
class PipelineResult:
    """Final artifacts and metrics from a digitization run."""

    book_output_dir: Path
    processed_pages: list[int]
    failed_pages: list[int]
    extracted_figures: int
    html_path: Path | None = None
    pdf_path: Path | None = None
    pdf_report: PDFBuildReport | None = None
    errors_log_path: Path | None = None


def load_all_book_checkpoints(pages_dir: Path) -> list[PageCheckpoint]:
    """Load all valid per-page JSON checkpoints in sorted page order."""
    if not pages_dir.exists():
        return []
    checkpoints: list[PageCheckpoint] = []
    for json_file in sorted(pages_dir.glob("page_*.json")):
        try:
            cp = PageCheckpoint.model_validate_json(json_file.read_text(encoding="utf-8"))
            checkpoints.append(cp)
        except Exception as exc:
            logger.warning("Skipping invalid checkpoint %s: %s", json_file.name, exc)
    checkpoints.sort(key=lambda c: c.page_result.page_number)
    return checkpoints


def rebuild_outputs_from_checkpoints(
    config: DigitizerConfig,
    error_tracker: ErrorTracker | None = None,
    show_source_page_markers: bool = False,
    status_cb: Callable[[PipelineStatus], None] | None = None,
) -> tuple[Path, PDFBuildReport | None]:
    """Rebuild HTML5 and Playwright PDF directly from saved per-page checkpoints."""
    config.ensure_directories()
    tracker = error_tracker or ErrorTracker(config.errors_log_path, config.errors_json_path)
    checkpoints = load_all_book_checkpoints(config.pages_dir)
    if not checkpoints:
        raise RuntimeError(f"No page checkpoints found in {config.pages_dir}")

    total_figs = sum(len(cp.cropped_figures) for cp in checkpoints)
    if status_cb:
        status_cb(
            PipelineStatus(
                stage="render_html",
                message=f"Rendering semantic HTML5 + KaTeX for {len(checkpoints)} page(s)...",
                completed_pages=len(checkpoints),
                total_pages=len(checkpoints),
                extracted_figures=total_figs,
                failed_pages=tracker.count_failed_pages(),
            )
        )

    html_path = write_book_html(
        checkpoints=checkpoints,
        output_html_path=config.html_path,
        book_output_dir=config.book_output_dir,
        book_title=config.book_title or str(config.book_name),
        katex_dir=KATEX_DIR,
        fonts_dir=FONTS_DIR,
        show_source_page_markers=show_source_page_markers,
    )

    pdf_report: PDFBuildReport | None = None
    if not config.skip_pdf_build:
        if status_cb:
            status_cb(
                PipelineStatus(
                    stage="build_pdf",
                    message="Printing searchable flowing PDF via Playwright Chromium...",
                    completed_pages=len(checkpoints),
                    total_pages=len(checkpoints),
                    extracted_figures=total_figs,
                    failed_pages=tracker.count_failed_pages(),
                )
            )
        pdf_report = build_digital_pdf(
            html_path=html_path,
            pdf_path=config.pdf_path,
            error_tracker=tracker,
        )

    return html_path, pdf_report


def run_digitization_pipeline(
    config: DigitizerConfig,
    status_cb: Callable[[PipelineStatus], None] | None = None,
    cancel_event: threading.Event | None = None,
    batch_executor: BatchExecutor | None = None,
    force_pages: set[int] | None = None,
    show_source_page_markers: bool = False,
) -> PipelineResult:
    """Execute the complete scanned Persian textbook digitization pipeline."""
    config.ensure_directories()
    tracker = ErrorTracker(config.errors_log_path, config.errors_json_path)

    total_doc_pages = get_pdf_page_count(config.input_pdf)
    if config.retry_failed:
        target_pages = tracker.get_failed_pages()
        if not target_pages:
            logger.info("No failed pages recorded in %s.", config.errors_log_path)
            checkpoints = load_all_book_checkpoints(config.pages_dir)
            if checkpoints:
                html_path, pdf_report = rebuild_outputs_from_checkpoints(
                    config,
                    error_tracker=tracker,
                    show_source_page_markers=show_source_page_markers,
                    status_cb=status_cb,
                )
                return PipelineResult(
                    book_output_dir=config.book_output_dir,
                    processed_pages=[c.page_result.page_number for c in checkpoints],
                    failed_pages=tracker.get_failed_pages(),
                    extracted_figures=sum(len(c.cropped_figures) for c in checkpoints),
                    html_path=html_path,
                    pdf_path=pdf_report.pdf_path if pdf_report else None,
                    pdf_report=pdf_report,
                    errors_log_path=config.errors_log_path,
                )
            return PipelineResult(
                book_output_dir=config.book_output_dir,
                processed_pages=[],
                failed_pages=[],
                extracted_figures=0,
                errors_log_path=config.errors_log_path,
            )
        effective_force = set(target_pages) | set(force_pages or set())
    else:
        target_pages = parse_page_range(config.pages_spec, total_doc_pages)
        effective_force = set(force_pages or set())

    total_target = len(target_pages)

    # 1. PDF Rasterization (300 DPI PNGs)
    def _raster_cb(done: int, total: int, page_num: int) -> None:
        if status_cb:
            status_cb(
                PipelineStatus(
                    stage="rasterize",
                    message=f"Rasterized page {page_num} ({done}/{total}) at {config.dpi} DPI",
                    completed_pages=done,
                    total_pages=total,
                )
            )

    page_images = rasterize_pages(
        pdf_path=config.input_pdf,
        output_dir=config.renders_dir,
        page_numbers=target_pages,
        dpi=config.dpi,
        overwrite=False,
        progress_cb=_raster_cb,
    )

    # 2. Multi-Page Gemini OCR with Automatic Fallback & Checkpointing
    api_key = config.api_key or load_api_key()
    ocr_engine = GeminiBatchOCR(
        api_key=api_key if batch_executor is None else None,
        model=config.model,
        prompt_path=config.prompt_path,
        batch_executor=batch_executor,
    )

    def _ocr_cb(prog: OCRProgress) -> None:
        if status_cb:
            status_cb(
                PipelineStatus(
                    stage="ocr",
                    message=prog.last_event,
                    completed_pages=prog.completed_pages,
                    total_pages=prog.total_pages,
                    active_batches=prog.active_batches,
                    active_pages=prog.active_pages,
                    failed_pages=prog.failed_pages,
                    eta_seconds=prog.eta_seconds,
                    elapsed_seconds=prog.elapsed_seconds,
                )
            )

    ocr_checkpoints = ocr_engine.process_pages(
        page_images=page_images,
        pages_dir=config.pages_dir,
        error_tracker=tracker,
        pages_per_request=config.pages_per_request,
        max_concurrent_requests=config.max_concurrent_requests,
        resume=config.resume,
        force_pages=effective_force,
        progress_cb=_ocr_cb,
        cancel_event=cancel_event,
    )

    # 3. OpenCV Figure Cropping & Cleanup
    extracted_figures_count = 0
    for idx, page_num in enumerate(sorted(ocr_checkpoints.keys()), start=1):
        cp = ocr_checkpoints[page_num]
        img_path = page_images.get(page_num) or (config.renders_dir / page_image_filename(page_num))
        try:
            records = crop_figures_for_page(
                page_result=cp.page_result,
                page_image_path=img_path,
                figures_dir=config.figures_dir,
                book_output_dir=config.book_output_dir,
                clean=config.clean_figures,
                padding_px=config.figure_padding_px,
            )
            cp.cropped_figures = records
            save_page_checkpoint(cp, config.pages_dir)
            extracted_figures_count += len(records)
            tracker.clear_page_errors(page_num, stages={"figure_crop"})
        except Exception as exc:
            logger.exception("Figure cropping failed on page %d", page_num)
            tracker.record_error(
                page_number=page_num,
                stage="figure_crop",
                message=f"Figure cropping error: {exc}",
            )

        if status_cb:
            status_cb(
                PipelineStatus(
                    stage="crop_figures",
                    message=f"Processed figures for page {page_num} ({extracted_figures_count} total)",
                    completed_pages=idx,
                    total_pages=len(ocr_checkpoints),
                    extracted_figures=extracted_figures_count,
                    failed_pages=tracker.count_failed_pages(),
                )
            )

    # 4 & 5. Render HTML5 + KaTeX & Build Flowing Digital PDF from all available checkpoints
    all_checkpoints = load_all_book_checkpoints(config.pages_dir)
    if not all_checkpoints:
        return PipelineResult(
            book_output_dir=config.book_output_dir,
            processed_pages=[],
            failed_pages=tracker.get_failed_pages(),
            extracted_figures=extracted_figures_count,
            errors_log_path=config.errors_log_path,
        )

    total_figs_all = sum(len(c.cropped_figures) for c in all_checkpoints)
    html_path, pdf_report = rebuild_outputs_from_checkpoints(
        config=config,
        error_tracker=tracker,
        show_source_page_markers=show_source_page_markers,
        status_cb=status_cb,
    )

    if status_cb:
        status_cb(
            PipelineStatus(
                stage="done",
                message="Digitization complete!",
                completed_pages=len(all_checkpoints),
                total_pages=total_target,
                extracted_figures=total_figs_all,
                failed_pages=tracker.count_failed_pages(),
                eta_seconds=0.0,
            )
        )

    return PipelineResult(
        book_output_dir=config.book_output_dir,
        processed_pages=[c.page_result.page_number for c in all_checkpoints],
        failed_pages=tracker.get_failed_pages(),
        extracted_figures=total_figs_all,
        html_path=html_path,
        pdf_path=pdf_report.pdf_path if pdf_report else None,
        pdf_report=pdf_report,
        errors_log_path=config.errors_log_path,
    )


def rerun_single_page(
    config: DigitizerConfig,
    page_number: int,
    status_cb: Callable[[PipelineStatus], None] | None = None,
    batch_executor: BatchExecutor | None = None,
    show_source_page_markers: bool = False,
) -> PipelineResult:
    """Re-run OCR and figure cropping for a single page, then rebuild HTML & PDF."""
    single_cfg = DigitizerConfig(
        input_pdf=config.input_pdf,
        output_dir=config.output_dir,
        book_name=config.book_name,
        model=config.model,
        api_key=config.api_key,
        pages_spec=str(page_number),
        pages_per_request=1,
        max_concurrent_requests=1,
        dpi=config.dpi,
        resume=False,
        retry_failed=False,
        prompt_path=config.prompt_path,
        clean_figures=config.clean_figures,
        figure_padding_px=config.figure_padding_px,
        book_title=config.book_title,
        skip_pdf_build=config.skip_pdf_build,
    )
    return run_digitization_pipeline(
        config=single_cfg,
        status_cb=status_cb,
        batch_executor=batch_executor,
        force_pages={page_number},
        show_source_page_markers=show_source_page_markers,
    )


def get_checkpoint_for_page(config: DigitizerConfig, page_number: int) -> PageCheckpoint | None:
    """Convenience loader for a single page checkpoint."""
    return load_page_checkpoint(page_number, config.pages_dir)
