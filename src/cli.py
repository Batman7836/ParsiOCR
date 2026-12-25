"""Typer CLI for ParsiOCR — Scanned Persian Mathematics Textbook Digitizer."""

from __future__ import annotations

import logging
import subprocess
import sys
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.logging import RichHandler
from rich.panel import Panel
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.table import Table

from src.config import (
    DEFAULT_CONCURRENCY,
    DEFAULT_DPI,
    DEFAULT_MODEL,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_PAGES_PER_REQUEST,
    MAX_CONCURRENCY,
    MAX_PAGES_PER_REQUEST,
    MIN_CONCURRENCY,
    MIN_PAGES_PER_REQUEST,
    SUPPORTED_MODELS,
    DigitizerConfig,
    load_api_key,
)
from src.pipeline import (
    PipelineStatus,
    rebuild_outputs_from_checkpoints,
    run_digitization_pipeline,
)

cli = typer.Typer(
    name="parsiocr",
    help="Convert scanned Persian mathematics textbooks into searchable, flowing digital PDFs via Gemini API + KaTeX + Playwright.",
    add_completion=False,
)
console = Console()


def _configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(console=console, rich_tracebacks=True, show_path=False)],
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("google_genai").setLevel(logging.WARNING)


def _format_eta(seconds: float | None) -> str:
    if seconds is None:
        return "--"
    secs = max(0, int(round(seconds)))
    mins, rem = divmod(secs, 60)
    hrs, mins = divmod(mins, 60)
    if hrs > 0:
        return f"{hrs}h {mins:02d}m {rem:02d}s"
    if mins > 0:
        return f"{mins}m {rem:02d}s"
    return f"{rem}s"


@cli.command("digitize")
def digitize_command(
    input_pdf: Path = typer.Argument(
        ...,
        exists=True,
        dir_okay=False,
        readable=True,
        help="Path to the scanned Persian mathematics textbook PDF.",
    ),
    output_dir: Path = typer.Option(
        DEFAULT_OUTPUT_DIR,
        "--output-dir",
        "-o",
        help="Base directory for output/<book_name>/ artifacts.",
    ),
    pages: str = typer.Option(
        "all",
        "--pages",
        "-p",
        help="Page range to process (e.g., 'all', '1-10', '10-20', '1,3,5-8').",
    ),
    pages_per_request: int = typer.Option(
        DEFAULT_PAGES_PER_REQUEST,
        "--pages-per-request",
        "-b",
        min=MIN_PAGES_PER_REQUEST,
        max=MAX_PAGES_PER_REQUEST,
        help="Number of scanned pages bundled into each Gemini API request (1–15).",
    ),
    concurrency: int = typer.Option(
        DEFAULT_CONCURRENCY,
        "--concurrency",
        "-c",
        min=MIN_CONCURRENCY,
        max=MAX_CONCURRENCY,
        help="Maximum number of parallel Gemini batch requests (1–5).",
    ),
    model: str = typer.Option(
        DEFAULT_MODEL,
        "--model",
        "-m",
        help=f"Gemini model ID. Presets: {', '.join(SUPPORTED_MODELS)}.",
    ),
    resume: bool = typer.Option(
        True,
        "--resume/--no-resume",
        help="Skip pages that already have valid per-page JSON checkpoints.",
    ),
    retry_failed: bool = typer.Option(
        False,
        "--retry-failed",
        help="Re-process only pages recorded in errors.log / errors.json.",
    ),
    dpi: int = typer.Option(
        DEFAULT_DPI,
        "--dpi",
        min=150,
        max=600,
        help="Rasterization DPI for page PNGs and figure cropping.",
    ),
    book_name: Optional[str] = typer.Option(
        None,
        "--book-name",
        help="Custom output folder name under output/ (defaults to PDF filename).",
    ),
    book_title: Optional[str] = typer.Option(
        None,
        "--book-title",
        help="Running header title used in the generated digital PDF.",
    ),
    api_key: Optional[str] = typer.Option(
        None,
        "--api-key",
        envvar="GEMINI_API_KEY",
        help="Gemini API key (defaults to GEMINI_API_KEY from .env/environment).",
    ),
    no_clean_figures: bool = typer.Option(
        False,
        "--no-clean-figures",
        help="Disable OpenCV background whitening / cleanup on cropped figures.",
    ),
    skip_pdf: bool = typer.Option(
        False,
        "--skip-pdf",
        help="Generate checkpoints, figures, and HTML only (skip Playwright PDF print).",
    ),
    show_page_markers: bool = typer.Option(
        False,
        "--show-page-markers",
        help="Display subtle source PDF page markers in the flowing HTML/PDF.",
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Enable debug logging."),
) -> None:
    """Digitize a scanned Persian math PDF into a searchable, flowing digital PDF."""
    _configure_logging(verbose)

    resolved_key = api_key or load_api_key()
    if not resolved_key:
        console.print(
            "[bold red]Error:[/bold red] GEMINI_API_KEY is not set. "
            "Pass --api-key, export GEMINI_API_KEY, or add it to your .env file."
        )
        raise typer.Exit(code=1)

    config = DigitizerConfig(
        input_pdf=input_pdf,
        output_dir=output_dir,
        book_name=book_name,
        book_title=book_title,
        model=model,
        api_key=resolved_key,
        pages_spec=pages,
        pages_per_request=pages_per_request,
        max_concurrent_requests=concurrency,
        dpi=dpi,
        resume=resume,
        retry_failed=retry_failed,
        clean_figures=not no_clean_figures,
        skip_pdf_build=skip_pdf,
    )

    console.print(
        Panel.fit(
            f"[bold cyan]ParsiOCR[/bold cyan] — Persian Math Textbook Digitizer\n"
            f"Input: [white]{config.input_pdf}[/white]\n"
            f"Output: [white]{config.book_output_dir}[/white]\n"
            f"Model: [green]{config.model}[/green] | "
            f"Pages/Req: [yellow]{config.pages_per_request}[/yellow] | "
            f"Concurrency: [yellow]{config.max_concurrent_requests}[/yellow] | "
            f"Mode: [magenta]{'retry-failed' if retry_failed else f'pages={pages}'}[/magenta]",
            border_style="cyan",
        )
    )

    with Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]{task.fields[stage]}[/bold blue]"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total}"),
        TextColumn("[dim]ETA: {task.fields[eta]}[/dim]"),
        TimeElapsedColumn(),
        TextColumn("{task.description}"),
        console=console,
    ) as progress:
        task_id = progress.add_task("Starting...", total=1, stage="init", eta="--")

        def on_status(status: PipelineStatus) -> None:
            total = max(1, status.total_pages)
            progress.update(
                task_id,
                total=total,
                completed=min(status.completed_pages, total),
                stage=status.stage,
                eta=_format_eta(status.eta_seconds),
                description=status.message[:80],
            )

        result = run_digitization_pipeline(
            config=config,
            status_cb=on_status,
            show_source_page_markers=show_page_markers,
        )

    summary = Table(title="Digitization Summary", show_header=False, border_style="green")
    summary.add_row("Book Output Directory", str(result.book_output_dir))
    summary.add_row("Checkpointed Pages", str(len(result.processed_pages)))
    summary.add_row("Extracted Figures", str(result.extracted_figures))
    summary.add_row("Failed Pages", str(result.failed_pages or "None"))
    if result.html_path:
        summary.add_row("HTML Output", str(result.html_path))
    if result.pdf_path:
        summary.add_row("Digital PDF Output", str(result.pdf_path))
    if result.pdf_report:
        summary.add_row("Digital PDF Pages", str(result.pdf_report.output_page_count))
        summary.add_row("KaTeX Render Errors", str(len(result.pdf_report.katex_errors)))
    if result.errors_log_path and result.errors_log_path.exists():
        summary.add_row("Error Log", str(result.errors_log_path))
    console.print(summary)


@cli.command("rebuild")
def rebuild_command(
    input_pdf: Path = typer.Argument(
        ...,
        exists=True,
        dir_okay=False,
        help="Original PDF path (used to identify book_name unless --book-name is set).",
    ),
    output_dir: Path = typer.Option(DEFAULT_OUTPUT_DIR, "--output-dir", "-o"),
    book_name: Optional[str] = typer.Option(None, "--book-name"),
    book_title: Optional[str] = typer.Option(None, "--book-title"),
    skip_pdf: bool = typer.Option(False, "--skip-pdf"),
    show_page_markers: bool = typer.Option(False, "--show-page-markers"),
) -> None:
    """Rebuild HTML5 and digital PDF directly from saved per-page JSON checkpoints (no API calls)."""
    config = DigitizerConfig(
        input_pdf=input_pdf,
        output_dir=output_dir,
        book_name=book_name,
        book_title=book_title,
        skip_pdf_build=skip_pdf,
    )
    html_path, pdf_report = rebuild_outputs_from_checkpoints(
        config=config,
        show_source_page_markers=show_page_markers,
    )
    console.print(f"[green]HTML rebuilt:[/green] {html_path}")
    if pdf_report:
        console.print(
            f"[green]Digital PDF rebuilt:[/green] {pdf_report.pdf_path} "
            f"({pdf_report.output_page_count} pages, {len(pdf_report.katex_errors)} KaTeX errors)"
        )


@cli.command("gui")
def gui_command(
    port: int = typer.Option(8501, "--port", help="Local port for the Streamlit GUI."),
) -> None:
    """Launch the local Streamlit web GUI."""
    app_path = Path(__file__).resolve().parent / "app.py"
    cmd = [sys.executable, "-m", "streamlit", "run", str(app_path), "--server.port", str(port)]
    console.print(f"[cyan]Launching ParsiOCR GUI on http://localhost:{port} ...[/cyan]")
    raise typer.Exit(code=subprocess.call(cmd))


def main() -> None:
    cli()


if __name__ == "__main__":
    main()
