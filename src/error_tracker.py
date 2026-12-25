"""Thread-safe error tracking and errors.log persistence for ParsiOCR."""

from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class ErrorTracker:
    """Tracks page-level extraction, validation, cropping, and KaTeX rendering errors."""

    def __init__(self, log_path: Path, json_path: Path) -> None:
        self.log_path = Path(log_path)
        self.json_path = Path(json_path)
        self._lock = threading.Lock()
        self._errors: dict[int, list[dict[str, Any]]] = {}
        self._load_existing()

    def _load_existing(self) -> None:
        if not self.json_path.exists():
            return
        try:
            raw = json.loads(self.json_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                for key, entries in raw.items():
                    try:
                        page_num = int(key)
                    except (TypeError, ValueError):
                        continue
                    if isinstance(entries, list):
                        self._errors[page_num] = entries
        except Exception:
            # Start fresh if corrupted; existing errors.log remains untouched until flush.
            self._errors = {}

    def record_error(
        self,
        page_number: int,
        stage: str,
        message: str,
        details: str | None = None,
    ) -> None:
        """Record an error for a specific page and persist immediately."""
        entry: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "page_number": int(page_number),
            "stage": stage,
            "message": message.strip(),
        }
        if details:
            entry["details"] = details.strip()

        with self._lock:
            self._errors.setdefault(int(page_number), []).append(entry)
            self._persist_locked()

    def clear_page_errors(
        self,
        page_number: int,
        stages: set[str] | None = None,
    ) -> None:
        """Clear recorded errors for a page (all stages or selected stages)."""
        with self._lock:
            page_key = int(page_number)
            if page_key not in self._errors:
                return
            if stages is None:
                del self._errors[page_key]
            else:
                remaining = [e for e in self._errors[page_key] if e.get("stage") not in stages]
                if remaining:
                    self._errors[page_key] = remaining
                else:
                    del self._errors[page_key]
            self._persist_locked()

    def clear_stage(self, stage: str) -> None:
        """Remove all errors belonging to a specific stage (e.g., before re-rendering KaTeX)."""
        with self._lock:
            for page_key in list(self._errors.keys()):
                remaining = [e for e in self._errors[page_key] if e.get("stage") != stage]
                if remaining:
                    self._errors[page_key] = remaining
                else:
                    del self._errors[page_key]
            self._persist_locked()

    def get_failed_pages(self, stages: set[str] | None = None) -> list[int]:
        """Return sorted list of pages with active errors (optionally filtered by stage)."""
        with self._lock:
            pages: list[int] = []
            for page_num, entries in self._errors.items():
                if not entries:
                    continue
                if stages is None or any(e.get("stage") in stages for e in entries):
                    pages.append(page_num)
            return sorted(pages)

    def get_all_errors(self) -> dict[int, list[dict[str, Any]]]:
        """Return a shallow copy of all page errors."""
        with self._lock:
            return {k: list(v) for k, v in sorted(self._errors.items())}

    def count_failed_pages(self) -> int:
        with self._lock:
            return sum(1 for entries in self._errors.values() if entries)

    def _persist_locked(self) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        serialized = {str(k): v for k, v in sorted(self._errors.items()) if v}
        tmp_json = self.json_path.with_suffix(".json.tmp")
        tmp_json.write_text(json.dumps(serialized, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp_json.replace(self.json_path)

        lines: list[str] = [
            "# ParsiOCR Error Log",
            f"# Updated: {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
            f"# Total pages with errors: {len(serialized)}",
            "",
        ]
        if not serialized:
            lines.append("No errors recorded.")
        else:
            for page_str, entries in serialized.items():
                for item in entries:
                    ts = item.get("timestamp", "")
                    stage = item.get("stage", "unknown")
                    msg = item.get("message", "")
                    lines.append(f"[{ts}] Page {int(page_str):03d} | stage={stage} | {msg}")
                    if item.get("details"):
                        for detail_line in str(item["details"]).splitlines()[:8]:
                            lines.append(f"    {detail_line}")

        tmp_log = self.log_path.with_suffix(".log.tmp")
        tmp_log.write_text("\n".join(lines) + "\n", encoding="utf-8")
        tmp_log.replace(self.log_path)
