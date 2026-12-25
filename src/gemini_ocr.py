"""Configurable multi-page Gemini API OCR with structured outputs, batch fallback, and checkpointing."""

from __future__ import annotations

import concurrent.futures
import json
import logging
import random
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Protocol

from google import genai
from google.genai import types
from pydantic import ValidationError

from src.config import DEFAULT_MODEL, DEFAULT_PROMPT_PATH, SUPPORTED_MODELS
from src.error_tracker import ErrorTracker
from src.pdf_loader import page_checkpoint_filename
from src.schemas import BatchExtractionResult, PageCheckpoint, PageResult

logger = logging.getLogger(__name__)


class BatchSplitRequiredError(Exception):
    """Raised when a multi-page Gemini batch fails due to truncation, invalid JSON, or missing pages."""

    def __init__(self, message: str, stage: str = "ocr", details: str | None = None) -> None:
        super().__init__(message)
        self.stage = stage
        self.details = details


class RateLimitOrTransientError(Exception):
    """Raised for HTTP 429 / 503 / transient network errors that should be retried with backoff."""


@dataclass
class OCRProgress:
    """Real-time progress snapshot reported to CLI or GUI."""

    total_pages: int
    completed_pages: int
    skipped_cached_pages: int
    failed_pages: int
    active_batches: int
    active_pages: list[int] = field(default_factory=list)
    elapsed_seconds: float = 0.0
    eta_seconds: float | None = None
    last_event: str = ""


class BatchExecutor(Protocol):
    """Callable protocol for executing a single multi-page Gemini extraction request."""

    def __call__(
        self,
        batch_pages: list[tuple[int, Path]],
        model: str,
        system_prompt: str,
    ) -> BatchExtractionResult: ...


def load_system_prompt(prompt_path: Path = DEFAULT_PROMPT_PATH) -> str:
    """Load the engineered Gemini extraction prompt."""
    path = Path(prompt_path)
    if not path.exists():
        raise FileNotFoundError(f"System prompt not found: {path}")
    return path.read_text(encoding="utf-8")


def save_page_checkpoint(checkpoint: PageCheckpoint, pages_dir: Path) -> Path:
    """Atomically save a single page checkpoint JSON."""
    pages_dir.mkdir(parents=True, exist_ok=True)
    target = pages_dir / page_checkpoint_filename(checkpoint.page_result.page_number)
    tmp_path = target.with_suffix(".json.tmp")
    tmp_path.write_text(
        checkpoint.model_dump_json(indent=2, exclude_none=False),
        encoding="utf-8",
    )
    tmp_path.replace(target)
    return target


def load_page_checkpoint(page_number: int, pages_dir: Path) -> PageCheckpoint | None:
    """Load and validate an existing per-page checkpoint if present."""
    path = pages_dir / page_checkpoint_filename(page_number)
    if not path.exists():
        return None
    try:
        return PageCheckpoint.model_validate_json(path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("Corrupted checkpoint ignored for page %d (%s): %s", page_number, path.name, exc)
        return None


def _is_retryable_api_error(exc: Exception) -> bool:
    """Determine if an exception represents a transient Gemini rate limit / server error."""
    status_code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if status_code in (408, 429, 500, 502, 503, 504):
        return True
    msg = str(exc).lower()
    transient_markers = (
        "429",
        "resource_exhausted",
        "rate limit",
        "quota",
        "503",
        "unavailable",
        "500",
        "internal error",
        "504",
        "deadline_exceeded",
        "timed out",
        "timeout",
        "connection reset",
        "temporarily unavailable",
        "overloaded",
    )
    return any(marker in msg for marker in transient_markers)


def _check_finish_reason_truncated(response: object) -> bool:
    """Inspect a google-genai GenerateContentResponse for MAX_TOKENS truncation."""
    candidates = getattr(response, "candidates", None) or []
    for cand in candidates:
        reason = getattr(cand, "finish_reason", None)
        if reason is not None and "MAX_TOKENS" in str(reason).upper():
            return True
    return False


class GeminiBatchOCR:
    """Multi-page Gemini OCR engine with structured outputs, retries, sub-batch fallback, and checkpointing."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str = DEFAULT_MODEL,
        prompt_path: Path = DEFAULT_PROMPT_PATH,
        max_retries: int = 5,
        base_backoff_seconds: float = 2.0,
        max_backoff_seconds: float = 60.0,
        batch_executor: BatchExecutor | None = None,
    ) -> None:
        self.model = model
        if model not in SUPPORTED_MODELS:
            logger.warning(
                "Model '%s' is not in default preset list %s; proceeding anyway.",
                model,
                SUPPORTED_MODELS,
            )
        self.system_prompt = load_system_prompt(prompt_path)
        self.max_retries = max_retries
        self.base_backoff_seconds = base_backoff_seconds
        self.max_backoff_seconds = max_backoff_seconds
        self._custom_executor = batch_executor
        self._api_key = api_key
        self._client: genai.Client | None = None
        if batch_executor is None:
            if not api_key:
                raise ValueError(
                    "GEMINI_API_KEY is required. Set it in .env, environment variables, or the GUI."
                )
            self._client = genai.Client(api_key=api_key)

    def _build_multipage_contents(
        self,
        batch_pages: list[tuple[int, Path]],
    ) -> list[object]:
        """Build clearly labeled multimodal input contents for a multi-page batch."""
        page_list_str = ", ".join(str(p) for p, _ in batch_pages)
        contents: list[object] = [
            (
                f"Transcribe the following {len(batch_pages)} scanned Persian mathematics "
                f"textbook page(s) (PDF pages: {page_list_str}). "
                f"Return one PageResult per image with exact matching `page_number` values."
            )
        ]
        for idx, (page_num, img_path) in enumerate(batch_pages, start=1):
            contents.append(f"Image {idx} = PDF Page {page_num}")
            contents.append(
                types.Part.from_bytes(
                    data=Path(img_path).read_bytes(),
                    mime_type="image/png",
                )
            )
        return contents

    def _call_gemini_once(self, batch_pages: list[tuple[int, Path]]) -> BatchExtractionResult:
        """Execute a single multimodal Gemini structured-output call and validate its response."""
        if self._custom_executor is not None:
            result = self._custom_executor(batch_pages, self.model, self.system_prompt)
        else:
            assert self._client is not None
            contents = self._build_multipage_contents(batch_pages)
            config = types.GenerateContentConfig(
                system_instruction=self.system_prompt,
                response_mime_type="application/json",
                response_schema=BatchExtractionResult,
                temperature=0.1,
            )
            try:
                response = self._client.models.generate_content(
                    model=self.model,
                    contents=contents,
                    config=config,
                )
            except Exception as exc:
                if _is_retryable_api_error(exc):
                    raise RateLimitOrTransientError(str(exc)) from exc
                raise BatchSplitRequiredError(
                    f"Gemini API error: {exc}",
                    stage="ocr",
                    details=repr(exc),
                ) from exc

            if _check_finish_reason_truncated(response):
                raise BatchSplitRequiredError(
                    "Response truncated due to output token limit (MAX_TOKENS).",
                    stage="ocr",
                )

            raw_text = getattr(response, "text", None) or ""
            parsed = getattr(response, "parsed", None)

            if isinstance(parsed, BatchExtractionResult):
                result = parsed
            elif parsed is not None:
                try:
                    result = BatchExtractionResult.model_validate(parsed)
                except ValidationError as exc:
                    raise BatchSplitRequiredError(
                        f"Pydantic schema validation failed: {exc}",
                        stage="json_validation",
                        details=raw_text[:1000],
                    ) from exc
            else:
                if not raw_text.strip():
                    raise BatchSplitRequiredError(
                        "Gemini returned an empty response body.",
                        stage="ocr",
                    )
                try:
                    result = BatchExtractionResult.model_validate_json(raw_text)
                except (ValidationError, json.JSONDecodeError, ValueError) as exc:
                    raise BatchSplitRequiredError(
                        f"JSON parsing/validation failed (possibly truncated): {exc}",
                        stage="json_validation",
                        details=raw_text[:1000],
                    ) from exc

        # Validate that every requested page is present in the returned batch.
        requested_numbers = [p for p, _ in batch_pages]
        by_page: dict[int, PageResult] = {}
        for page_res in result.pages:
            if page_res.page_number not in by_page:
                by_page[page_res.page_number] = page_res

        missing = [p for p in requested_numbers if p not in by_page]
        if missing:
            raise BatchSplitRequiredError(
                f"Batch response missing page(s): {missing} (expected {requested_numbers})",
                stage="ocr",
            )

        ordered_pages = [by_page[p] for p in requested_numbers]
        return BatchExtractionResult(pages=ordered_pages)

    def _call_with_backoff(
        self,
        batch_pages: list[tuple[int, Path]],
        cancel_event: threading.Event | None = None,
    ) -> BatchExtractionResult:
        """Retry transient/rate-limit errors with exponential backoff and jitter."""
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            if cancel_event and cancel_event.is_set():
                raise InterruptedError("OCR run cancelled by user.")
            try:
                return self._call_gemini_once(batch_pages)
            except RateLimitOrTransientError as exc:
                last_exc = exc
                if attempt >= self.max_retries:
                    break
                delay = min(
                    self.max_backoff_seconds,
                    self.base_backoff_seconds * (2**attempt),
                )
                jitter = random.uniform(0.0, delay * 0.25)
                sleep_time = delay + jitter
                page_nums = [p for p, _ in batch_pages]
                logger.warning(
                    "Rate limit / transient error on pages %s (attempt %d/%d). Retrying in %.1fs: %s",
                    page_nums,
                    attempt + 1,
                    self.max_retries,
                    sleep_time,
                    exc,
                )
                # Sleep in short slices so cancellation responds promptly.
                deadline = time.monotonic() + sleep_time
                while time.monotonic() < deadline:
                    if cancel_event and cancel_event.is_set():
                        raise InterruptedError("OCR run cancelled by user.")
                    time.sleep(min(0.25, max(0.0, deadline - time.monotonic())))

        raise BatchSplitRequiredError(
            f"Exhausted retries after transient API error: {last_exc}",
            stage="ocr",
            details=str(last_exc),
        )

    def _process_batch_recursive(
        self,
        batch_pages: list[tuple[int, Path]],
        pages_dir: Path,
        error_tracker: ErrorTracker,
        on_page_saved: Callable[[PageCheckpoint], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> tuple[list[PageCheckpoint], list[int]]:
        """Process a batch of pages, splitting recursively in half on truncation/validation failure."""
        if cancel_event and cancel_event.is_set():
            return [], []

        page_nums = [p for p, _ in batch_pages]
        try:
            batch_result = self._call_with_backoff(batch_pages, cancel_event=cancel_event)
            saved_checkpoints: list[PageCheckpoint] = []
            img_map = dict(batch_pages)
            for page_res in batch_result.pages:
                checkpoint = PageCheckpoint(
                    model=self.model,
                    page_result=page_res,
                    source_image=img_map[page_res.page_number].name,
                )
                save_page_checkpoint(checkpoint, pages_dir)
                error_tracker.clear_page_errors(
                    page_res.page_number,
                    stages={"ocr", "json_validation"},
                )
                saved_checkpoints.append(checkpoint)
                if on_page_saved:
                    on_page_saved(checkpoint)
            return saved_checkpoints, []

        except InterruptedError:
            return [], []

        except BatchSplitRequiredError as exc:
            if len(batch_pages) > 1:
                mid = len(batch_pages) // 2
                left_batch = batch_pages[:mid]
                right_batch = batch_pages[mid:]
                logger.warning(
                    "Batch %s failed (%s). Automatically splitting into %s and %s.",
                    page_nums,
                    exc,
                    [p for p, _ in left_batch],
                    [p for p, _ in right_batch],
                )
                left_ok, left_fail = self._process_batch_recursive(
                    left_batch,
                    pages_dir=pages_dir,
                    error_tracker=error_tracker,
                    on_page_saved=on_page_saved,
                    cancel_event=cancel_event,
                )
                right_ok, right_fail = self._process_batch_recursive(
                    right_batch,
                    pages_dir=pages_dir,
                    error_tracker=error_tracker,
                    on_page_saved=on_page_saved,
                    cancel_event=cancel_event,
                )
                return left_ok + right_ok, left_fail + right_fail

            # Single page still failed -> log and continue.
            failed_page = batch_pages[0][0]
            logger.error("Single-page OCR failed for page %d: %s", failed_page, exc)
            error_tracker.record_error(
                page_number=failed_page,
                stage=exc.stage,
                message=str(exc),
                details=exc.details,
            )
            return [], [failed_page]

        except Exception as exc:
            if len(batch_pages) > 1:
                mid = len(batch_pages) // 2
                logger.warning(
                    "Unexpected batch error on %s (%s); splitting batch.",
                    page_nums,
                    exc,
                )
                left_ok, left_fail = self._process_batch_recursive(
                    batch_pages[:mid],
                    pages_dir=pages_dir,
                    error_tracker=error_tracker,
                    on_page_saved=on_page_saved,
                    cancel_event=cancel_event,
                )
                right_ok, right_fail = self._process_batch_recursive(
                    batch_pages[mid:],
                    pages_dir=pages_dir,
                    error_tracker=error_tracker,
                    on_page_saved=on_page_saved,
                    cancel_event=cancel_event,
                )
                return left_ok + right_ok, left_fail + right_fail

            failed_page = batch_pages[0][0]
            logger.exception("Unexpected error on page %d", failed_page)
            error_tracker.record_error(
                page_number=failed_page,
                stage="ocr",
                message=f"Unexpected error: {exc}",
            )
            return [], [failed_page]

    def process_pages(
        self,
        page_images: dict[int, Path],
        pages_dir: Path,
        error_tracker: ErrorTracker,
        pages_per_request: int = 5,
        max_concurrent_requests: int = 2,
        resume: bool = True,
        force_pages: set[int] | None = None,
        progress_cb: Callable[[OCRProgress], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> dict[int, PageCheckpoint]:
        """Run batched, concurrent OCR over all requested pages with checkpointing and resume."""
        pages_dir = Path(pages_dir)
        pages_dir.mkdir(parents=True, exist_ok=True)
        force_set = set(force_pages or set())

        ordered_page_nums = sorted(page_images.keys())
        total_pages = len(ordered_page_nums)
        checkpoints: dict[int, PageCheckpoint] = {}
        pending: list[tuple[int, Path]] = []

        for page_num in ordered_page_nums:
            if resume and page_num not in force_set:
                existing = load_page_checkpoint(page_num, pages_dir)
                if existing is not None:
                    checkpoints[page_num] = existing
                    continue
            pending.append((page_num, page_images[page_num]))

        skipped_cached = len(checkpoints)
        start_time = time.monotonic()
        state_lock = threading.Lock()
        completed_new = 0
        failed_pages_set: set[int] = set()
        active_batches_map: dict[int, list[int]] = {}

        def emit_progress(event_msg: str) -> None:
            if not progress_cb:
                return
            with state_lock:
                done_total = skipped_cached + completed_new
                elapsed = time.monotonic() - start_time
                remaining_new = max(0, len(pending) - completed_new - len(failed_pages_set))
                eta: float | None = None
                processed_new = completed_new + len(failed_pages_set)
                if processed_new > 0 and remaining_new > 0:
                    rate = elapsed / processed_new
                    eta = rate * remaining_new
                elif remaining_new == 0:
                    eta = 0.0
                active_p = sorted(p for plist in active_batches_map.values() for p in plist)
                snap = OCRProgress(
                    total_pages=total_pages,
                    completed_pages=done_total,
                    skipped_cached_pages=skipped_cached,
                    failed_pages=len(failed_pages_set),
                    active_batches=len(active_batches_map),
                    active_pages=active_p,
                    elapsed_seconds=elapsed,
                    eta_seconds=eta,
                    last_event=event_msg,
                )
            try:
                progress_cb(snap)
            except Exception as cb_exc:
                logger.warning("Progress callback error ignored: %s", cb_exc)

        emit_progress(
            f"Loaded {skipped_cached} cached page(s); {len(pending)} page(s) queued for OCR."
        )

        if not pending:
            return checkpoints

        batches: list[list[tuple[int, Path]]] = [
            pending[i : i + pages_per_request]
            for i in range(0, len(pending), pages_per_request)
        ]

        def run_one_batch(batch_idx: int, batch: list[tuple[int, Path]]) -> tuple[list[PageCheckpoint], list[int]]:
            b_pages = [p for p, _ in batch]
            with state_lock:
                active_batches_map[batch_idx] = b_pages
            emit_progress(f"Sending batch {batch_idx + 1}/{len(batches)} (pages {b_pages[0]}–{b_pages[-1]})")

            def _on_saved(cp: PageCheckpoint) -> None:
                nonlocal completed_new
                with state_lock:
                    checkpoints[cp.page_result.page_number] = cp
                    completed_new += 1
                emit_progress(f"Saved checkpoint for page {cp.page_result.page_number}")

            try:
                ok_cps, failed = self._process_batch_recursive(
                    batch,
                    pages_dir=pages_dir,
                    error_tracker=error_tracker,
                    on_page_saved=_on_saved,
                    cancel_event=cancel_event,
                )
                if failed:
                    with state_lock:
                        failed_pages_set.update(failed)
                    emit_progress(f"Failed page(s): {failed}")
                return ok_cps, failed
            finally:
                with state_lock:
                    active_batches_map.pop(batch_idx, None)
                emit_progress(f"Finished batch {batch_idx + 1}/{len(batches)}")

        workers = max(1, min(max_concurrent_requests, len(batches)))
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [
                executor.submit(run_one_batch, idx, batch)
                for idx, batch in enumerate(batches)
            ]
            for fut in concurrent.futures.as_completed(futures):
                fut.result()

        emit_progress("OCR stage complete.")
        return checkpoints
