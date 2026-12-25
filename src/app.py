"""Streamlit local web GUI for ParsiOCR — Scanned Persian Mathematics Textbook Digitizer."""

from __future__ import annotations

import base64
import queue
import sys
import threading
import time
from pathlib import Path

# Ensure repository root is importable when invoked via `streamlit run src/app.py`.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import streamlit as st
import streamlit.components.v1 as components

from src.config import (
    DEFAULT_CONCURRENCY,
    DEFAULT_DPI,
    DEFAULT_MODEL,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_PAGES_PER_REQUEST,
    FONTS_DIR,
    KATEX_DIR,
    MAX_CONCURRENCY,
    MAX_PAGES_PER_REQUEST,
    MIN_CONCURRENCY,
    MIN_PAGES_PER_REQUEST,
    SUPPORTED_MODELS,
    DigitizerConfig,
    load_api_key,
    sanitize_book_name,
    save_api_key,
)
from src.error_tracker import ErrorTracker
from src.html_renderer import render_book_html
from src.pdf_loader import get_pdf_page_count
from src.pipeline import (
    PipelineStatus,
    load_all_book_checkpoints,
    rebuild_outputs_from_checkpoints,
    rerun_single_page,
    run_digitization_pipeline,
)

st.set_page_config(
    page_title="ParsiOCR — Persian Math Textbook Digitizer",
    page_icon="📘",
    layout="wide",
)


def _format_eta(seconds: float | None) -> str:
    if seconds is None:
        return "—"
    secs = max(0, int(round(seconds)))
    mins, rem = divmod(secs, 60)
    hrs, mins = divmod(mins, 60)
    if hrs > 0:
        return f"{hrs}h {mins:02d}m {rem:02d}s"
    if mins > 0:
        return f"{mins}m {rem:02d}s"
    return f"{rem}s"


def _save_uploaded_pdf(uploaded_file) -> Path:
    uploads_dir = _REPO_ROOT / "input_pdfs"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    dest = uploads_dir / uploaded_file.name
    dest.write_bytes(uploaded_file.getvalue())
    return dest


def main() -> None:
    st.title("📘 ParsiOCR — Scanned Persian Math Textbook Digitizer")
    st.caption(
        "Gemini Multimodal Structured OCR → OpenCV Figure Cleanup → RTL Persian HTML5 + KaTeX → Flowing Searchable Digital PDF"
    )

    # ---- Sidebar: API Key, Model, Batching & Concurrency ----
    with st.sidebar:
        st.header("⚙️ Configuration")

        existing_key = load_api_key()
        api_key_input = st.text_input(
            "GEMINI_API_KEY",
            value=existing_key,
            type="password",
            help="Loaded from .env or environment. Click Save to persist to .env.",
        )
        if st.button("💾 Save API Key to .env", use_container_width=True):
            if api_key_input.strip():
                env_file = save_api_key(api_key_input)
                st.success(f"Saved GEMINI_API_KEY to {env_file.name}")
            else:
                st.warning("Enter a non-empty API key first.")

        st.divider()

        model = st.selectbox(
            "Gemini Model",
            options=list(SUPPORTED_MODELS),
            index=list(SUPPORTED_MODELS).index(DEFAULT_MODEL),
            help="Default is gemini-helium. Switch models anytime without losing checkpoints.",
        )

        pages_per_request = st.slider(
            "Pages per Request (Batch Size)",
            min_value=MIN_PAGES_PER_REQUEST,
            max_value=MAX_PAGES_PER_REQUEST,
            value=DEFAULT_PAGES_PER_REQUEST,
            step=1,
            help="Number of page images bundled into a single multimodal Gemini API call. Auto-splits on truncation.",
        )

        concurrency = st.slider(
            "Parallel Requests (Concurrency)",
            min_value=MIN_CONCURRENCY,
            max_value=MAX_CONCURRENCY,
            value=DEFAULT_CONCURRENCY,
            step=1,
            help="How many batch calls execute concurrently.",
        )

        dpi = st.select_slider(
            "Rasterization DPI",
            options=[200, 250, 300, 400],
            value=DEFAULT_DPI,
            help="300 DPI is recommended for crisp mathematical subscripts and diagram cropping.",
        )

        clean_figures = st.checkbox("OpenCV Diagram Cleanup (White Background)", value=True)
        resume_mode = st.checkbox("Resume from Existing Page Checkpoints", value=True)
        show_page_markers = st.checkbox("Show Source PDF Page Markers in Output", value=False)

        st.divider()
        katex_ready = (KATEX_DIR / "katex.min.js").exists()
        font_files = list(FONTS_DIR.glob("*.ttf")) if FONTS_DIR.exists() else []
        st.markdown("**Local Assets Status**")
        st.write(f"KaTeX Offline Bundle: {'✅ Ready' if katex_ready else '⚠️ CDN Fallback'}")
        st.write(
            f"Local Persian Fonts: {'✅ ' + ', '.join(f.name for f in font_files[:3]) if font_files else '⚠️ Place BNazanin.ttf in assets/fonts/'}"
        )

    # ---- Main Area: Input PDF & Output Directory ----
    col_in, col_out = st.columns([3, 2])
    with col_in:
        st.subheader("1. Input Scanned PDF")
        input_mode = st.radio(
            "Select PDF Source",
            options=["Local File Path", "Upload PDF"],
            horizontal=True,
            label_visibility="collapsed",
        )
        pdf_path: Path | None = None
        if input_mode == "Local File Path":
            path_str = st.text_input(
                "PDF File Path",
                value=st.session_state.get("last_pdf_path", ""),
                placeholder=r"C:\path\to\set_theory_persian.pdf",
            )
            if path_str.strip():
                candidate = Path(path_str.strip().strip('"'))
                if candidate.exists() and candidate.is_file():
                    pdf_path = candidate
                    st.session_state["last_pdf_path"] = str(candidate)
                else:
                    st.error(f"File not found: {candidate}")
        else:
            uploaded = st.file_uploader("Upload scanned textbook PDF", type=["pdf"])
            if uploaded is not None:
                pdf_path = _save_uploaded_pdf(uploaded)
                st.session_state["last_pdf_path"] = str(pdf_path)
                st.success(f"Loaded: {pdf_path.name}")

    with col_out:
        st.subheader("2. Output & Page Range")
        output_dir_str = st.text_input(
            "Output Base Directory",
            value=str(DEFAULT_OUTPUT_DIR),
        )
        pages_spec = st.text_input(
            "Page Range",
            value="all",
            placeholder="e.g. 1-10, 15, 20-25, or all",
        )
        default_title = pdf_path.stem if pdf_path else "کتاب ریاضیات"
        book_title = st.text_input("Book Title (Running Header)", value=default_title)

    if pdf_path is None:
        st.info("Select or upload a scanned Persian mathematics textbook PDF to begin.")
        return

    try:
        total_pdf_pages = get_pdf_page_count(pdf_path)
        st.caption(f"Detected **{total_pdf_pages}** page(s) in `{pdf_path.name}`.")
    except Exception as exc:
        st.error(f"Could not read PDF: {exc}")
        return

    config = DigitizerConfig(
        input_pdf=pdf_path,
        output_dir=Path(output_dir_str),
        book_name=sanitize_book_name(pdf_path.stem),
        book_title=book_title,
        model=model,
        api_key=api_key_input.strip() or load_api_key(),
        pages_spec=pages_spec,
        pages_per_request=pages_per_request,
        max_concurrent_requests=concurrency,
        dpi=dpi,
        resume=resume_mode,
        clean_figures=clean_figures,
    )

    tab_run, tab_preview, tab_pages = st.tabs(
        ["🚀 Run & Monitor", "📄 Preview & Export", "🔍 Page Inspector & Re-run"]
    )

    # ==================================================================
    # TAB 1: RUN & MONITOR
    # ==================================================================
    with tab_run:
        btn_col1, btn_col2, btn_col3 = st.columns(3)
        start_clicked = btn_col1.button("▶️ Start Digitization", type="primary", use_container_width=True)
        retry_clicked = btn_col2.button("🔁 Retry Failed Pages Only", use_container_width=True)
        rebuild_clicked = btn_col3.button("🛠️ Rebuild HTML & PDF (No API)", use_container_width=True)

        progress_bar = st.progress(0.0)
        m1, m2, m3, m4, m5 = st.columns(5)
        metric_pages = m1.empty()
        metric_batches = m2.empty()
        metric_eta = m3.empty()
        metric_figs = m4.empty()
        metric_errors = m5.empty()
        status_box = st.empty()
        log_box = st.empty()

        # Show current checkpoint state even before clicking start
        existing_cps = load_all_book_checkpoints(config.pages_dir)
        tracker = ErrorTracker(config.errors_log_path, config.errors_json_path)
        metric_pages.metric("Checkpointed Pages", f"{len(existing_cps)} / {total_pdf_pages}")
        metric_batches.metric("Active Batches", "0")
        metric_eta.metric("ETA", "—")
        metric_figs.metric("Extracted Figures", str(sum(len(c.cropped_figures) for c in existing_cps)))
        metric_errors.metric("Pages with Errors", str(tracker.count_failed_pages()))

        def run_with_live_ui(run_config: DigitizerConfig) -> None:
            logs: list[str] = []
            status_queue: queue.Queue[tuple[str, PipelineStatus]] = queue.Queue()
            outcome: dict[str, object] = {}

            def on_status(s: PipelineStatus) -> None:
                # Thread-safe: worker threads only enqueue status snapshots; never call st.* here.
                status_queue.put((time.strftime("%H:%M:%S"), s))

            def worker() -> None:
                try:
                    outcome["result"] = run_digitization_pipeline(
                        config=run_config,
                        status_cb=on_status,
                        show_source_page_markers=show_page_markers,
                    )
                except Exception as exc:
                    outcome["error"] = exc

            thread = threading.Thread(target=worker, daemon=True)
            thread.start()

            while thread.is_alive() or not status_queue.empty():
                latest_item: tuple[str, PipelineStatus] | None = None
                while True:
                    try:
                        ts, s = status_queue.get_nowait()
                        logs.append(f"[{ts}] [{s.stage}] {s.message}")
                        latest_item = (ts, s)
                    except queue.Empty:
                        break
                if latest_item is not None:
                    ts, s = latest_item
                    # Render metrics once per poll cycle using the latest snapshot
                    frac = (s.completed_pages / max(1, s.total_pages)) if s.total_pages else 0.0
                    progress_bar.progress(min(1.0, max(0.0, frac)))
                    metric_pages.metric("Completed Pages", f"{s.completed_pages} / {s.total_pages}")
                    metric_batches.metric("Active Batches", str(s.active_batches))
                    metric_eta.metric("ETA", _format_eta(s.eta_seconds))
                    metric_figs.metric("Extracted Figures", str(s.extracted_figures))
                    metric_errors.metric("Errors", str(s.failed_pages))
                    status_box.info(f"**[{s.stage.upper()}]** {s.message}")
                    log_box.code("\n".join(logs[-15:]), language="text")
                time.sleep(0.15)

            thread.join()

            if "error" in outcome:
                err = outcome["error"]
                assert isinstance(err, Exception)
                raise err

            result = outcome["result"]
            progress_bar.progress(1.0)
            st.success(
                f"Done! Processed {len(result.processed_pages)} page(s), "
                f"extracted {result.extracted_figures} figure(s), "
                f"failed pages: {len(result.failed_pages)}."
            )
            if result.pdf_path and result.pdf_path.exists():
                st.write(f"Digital PDF saved to: `{result.pdf_path}`")

        if start_clicked:
            if not config.api_key:
                st.error("Please enter your GEMINI_API_KEY in the sidebar first.")
            else:
                try:
                    run_with_live_ui(config)
                except Exception as exc:
                    st.error(f"Pipeline failed ({type(exc).__name__}): {exc}")
                    with st.expander("Traceback Details"):
                        st.exception(exc)

        if retry_clicked:
            if not config.api_key:
                st.error("Please enter your GEMINI_API_KEY in the sidebar first.")
            else:
                retry_cfg = DigitizerConfig(
                    input_pdf=config.input_pdf,
                    output_dir=config.output_dir,
                    book_name=config.book_name,
                    book_title=config.book_title,
                    model=config.model,
                    api_key=config.api_key,
                    pages_per_request=config.pages_per_request,
                    max_concurrent_requests=config.max_concurrent_requests,
                    dpi=config.dpi,
                    resume=True,
                    retry_failed=True,
                    clean_figures=config.clean_figures,
                )
                try:
                    run_with_live_ui(retry_cfg)
                except Exception as exc:
                    st.error(f"Retry failed ({type(exc).__name__}): {exc}")
                    with st.expander("Traceback Details"):
                        st.exception(exc)

        if rebuild_clicked:
            try:
                html_path, pdf_report = rebuild_outputs_from_checkpoints(
                    config=config,
                    show_source_page_markers=show_page_markers,
                )
                st.success(f"Rebuilt HTML ({html_path.name}) and PDF ({pdf_report.pdf_path.name if pdf_report else 'skipped'}).")
            except Exception as exc:
                st.error(f"Rebuild failed: {exc}")

    # ==================================================================
    # TAB 2: PREVIEW & EXPORT
    # ==================================================================
    with tab_preview:
        cps = load_all_book_checkpoints(config.pages_dir)
        if not cps:
            st.info("No digitized pages found yet. Run the pipeline first.")
        else:
            dl1, dl2 = st.columns(2)
            if config.html_path.exists():
                dl1.download_button(
                    "⬇️ Download HTML5 Document",
                    data=config.html_path.read_bytes(),
                    file_name=config.html_path.name,
                    mime="text/html",
                    use_container_width=True,
                )
            if config.pdf_path.exists():
                dl2.download_button(
                    "⬇️ Download Digital PDF",
                    data=config.pdf_path.read_bytes(),
                    file_name=config.pdf_path.name,
                    mime="application/pdf",
                    use_container_width=True,
                )

            preview_mode = st.radio(
                "Preview Format",
                options=["Rendered HTML + KaTeX", "Digital PDF"],
                horizontal=True,
            )

            if preview_mode == "Rendered HTML + KaTeX":
                page_nums = [c.page_result.page_number for c in cps]
                selected_range = st.multiselect(
                    "Pages to Preview (empty = first 10 pages)",
                    options=page_nums,
                    default=page_nums[: min(10, len(page_nums))],
                )
                chosen = [c for c in cps if c.page_result.page_number in set(selected_range)] or cps[:10]
                preview_html = render_book_html(
                    checkpoints=chosen,
                    book_output_dir=config.book_output_dir,
                    book_title=config.book_title or str(config.book_name),
                    katex_dir=KATEX_DIR,
                    fonts_dir=FONTS_DIR,
                    for_preview=True,
                    show_source_page_markers=True,
                )
                components.html(preview_html, height=780, scrolling=True)
            else:
                if config.pdf_path.exists():
                    pdf_b64 = base64.b64encode(config.pdf_path.read_bytes()).decode("ascii")
                    components.html(
                        f'<iframe src="data:application/pdf;base64,{pdf_b64}" width="100%" height="780" style="border:1px solid #cbd5e1;"></iframe>',
                        height=800,
                    )
                else:
                    st.warning("Digital PDF has not been built yet. Click 'Rebuild HTML & PDF' in Run & Monitor.")

    # ==================================================================
    # TAB 3: PAGE INSPECTOR & SINGLE-PAGE RE-RUN
    # ==================================================================
    with tab_pages:
        left, right = st.columns([2, 3])
        with left:
            selected_page = st.number_input(
                "Inspect / Re-run PDF Page #",
                min_value=1,
                max_value=total_pdf_pages,
                value=1,
                step=1,
            )
            if st.button(f"🔄 Re-run Page {int(selected_page)} & Rebuild", type="primary", use_container_width=True):
                if not config.api_key:
                    st.error("Please enter GEMINI_API_KEY in the sidebar.")
                else:
                    with st.spinner(f"Re-running Gemini OCR for page {int(selected_page)}..."):
                        try:
                            rerun_single_page(
                                config=config,
                                page_number=int(selected_page),
                                show_source_page_markers=show_page_markers,
                            )
                            st.success(f"Page {int(selected_page)} re-extracted and PDF updated!")
                        except Exception as exc:
                            st.error(f"Single-page re-run failed: {exc}")

            render_img = config.renders_dir / f"page_{int(selected_page):03d}.png"
            if render_img.exists():
                st.image(str(render_img), caption=f"Scanned Source Page {int(selected_page)}", use_container_width=True)
            else:
                st.caption("Source PNG not rasterized yet.")

        with right:
            cp_file = config.pages_dir / f"page_{int(selected_page):03d}.json"
            if cp_file.exists():
                from src.schemas import PageCheckpoint

                cp = PageCheckpoint.model_validate_json(cp_file.read_text(encoding="utf-8"))
                st.subheader(f"Extracted Page {int(selected_page)} Preview")
                single_html = render_book_html(
                    checkpoints=[cp],
                    book_output_dir=config.book_output_dir,
                    book_title=config.book_title or str(config.book_name),
                    katex_dir=KATEX_DIR,
                    fonts_dir=FONTS_DIR,
                    for_preview=True,
                    show_source_page_markers=False,
                )
                components.html(single_html, height=450, scrolling=True)

                if cp.cropped_figures:
                    st.markdown("**Cropped Figures**")
                    fig_cols = st.columns(min(3, len(cp.cropped_figures)))
                    for idx, fig in enumerate(cp.cropped_figures):
                        fig_path = config.book_output_dir / fig.image_relpath
                        if fig_path.exists():
                            fig_cols[idx % len(fig_cols)].image(
                                str(fig_path),
                                caption=fig.caption or f"Figure {fig.figure_index}",
                                use_container_width=True,
                            )

                with st.expander("Raw Page Checkpoint JSON"):
                    st.json(cp.model_dump())
            else:
                st.info(f"No checkpoint exists yet for page {int(selected_page)}.")

        st.divider()
        st.subheader("Error Log (`errors.log`)")
        if config.errors_log_path.exists():
            st.code(config.errors_log_path.read_text(encoding="utf-8"), language="text")
        else:
            st.caption("No errors.log file generated yet.")


if __name__ == "__main__":
    main()
