"""Configuration, model registry, and environment management for ParsiOCR."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import dotenv_values, load_dotenv, set_key

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROMPTS_DIR = PROJECT_ROOT / "prompts"
DEFAULT_PROMPT_PATH = PROMPTS_DIR / "page_extraction.txt"
ASSETS_DIR = PROJECT_ROOT / "assets"
KATEX_DIR = ASSETS_DIR / "katex"
FONTS_DIR = ASSETS_DIR / "fonts"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "output"
DEFAULT_ENV_PATH = PROJECT_ROOT / ".env"

DEFAULT_MODEL = "gemini-helium"
SUPPORTED_MODELS: tuple[str, ...] = (
    "gemini-helium",
    "gemini-4-hydrogen",
    "gemini-3.5-flash-lite",
    "gemini-4-neon",
    "gemini-4-carbon",
)

DEFAULT_PAGES_PER_REQUEST = 5
MIN_PAGES_PER_REQUEST = 1
MAX_PAGES_PER_REQUEST = 15

DEFAULT_CONCURRENCY = 2
MIN_CONCURRENCY = 1
MAX_CONCURRENCY = 5

DEFAULT_DPI = 300


@dataclass
class DigitizerConfig:
    """Runtime settings for a textbook digitization run."""

    input_pdf: Path
    output_dir: Path = field(default_factory=lambda: DEFAULT_OUTPUT_DIR)
    book_name: str | None = None
    model: str = DEFAULT_MODEL
    api_key: str | None = None
    pages_spec: str = "all"
    pages_per_request: int = DEFAULT_PAGES_PER_REQUEST
    max_concurrent_requests: int = DEFAULT_CONCURRENCY
    dpi: int = DEFAULT_DPI
    resume: bool = True
    retry_failed: bool = False
    prompt_path: Path = field(default_factory=lambda: DEFAULT_PROMPT_PATH)
    clean_figures: bool = True
    figure_padding_px: int = 12
    book_title: str | None = None
    skip_pdf_build: bool = False

    def __post_init__(self) -> None:
        self.input_pdf = Path(self.input_pdf).expanduser().resolve()
        self.output_dir = Path(self.output_dir).expanduser().resolve()
        self.prompt_path = Path(self.prompt_path).expanduser().resolve()
        if not self.book_name:
            self.book_name = sanitize_book_name(self.input_pdf.stem)
        if not self.book_title:
            self.book_title = self.input_pdf.stem
        self.pages_per_request = max(
            MIN_PAGES_PER_REQUEST, min(MAX_PAGES_PER_REQUEST, int(self.pages_per_request))
        )
        self.max_concurrent_requests = max(
            MIN_CONCURRENCY, min(MAX_CONCURRENCY, int(self.max_concurrent_requests))
        )

    @property
    def book_output_dir(self) -> Path:
        return self.output_dir / str(self.book_name)

    @property
    def renders_dir(self) -> Path:
        return self.book_output_dir / "renders"

    @property
    def pages_dir(self) -> Path:
        return self.book_output_dir / "pages"

    @property
    def figures_dir(self) -> Path:
        return self.book_output_dir / "figures"

    @property
    def html_path(self) -> Path:
        return self.book_output_dir / f"{self.book_name}.html"

    @property
    def pdf_path(self) -> Path:
        return self.book_output_dir / f"{self.book_name}_digital.pdf"

    @property
    def errors_log_path(self) -> Path:
        return self.book_output_dir / "errors.log"

    @property
    def errors_json_path(self) -> Path:
        return self.book_output_dir / "errors.json"

    def ensure_directories(self) -> None:
        self.book_output_dir.mkdir(parents=True, exist_ok=True)
        self.renders_dir.mkdir(parents=True, exist_ok=True)
        self.pages_dir.mkdir(parents=True, exist_ok=True)
        self.figures_dir.mkdir(parents=True, exist_ok=True)


def sanitize_book_name(name: str) -> str:
    """Create a filesystem-safe directory slug while preserving readable Unicode letters."""
    invalid = '<>:"/\\|?*'
    cleaned = "".join("_" if ch in invalid else ch for ch in name).strip().strip(".")
    return cleaned or "book"


def load_api_key(env_path: Path = DEFAULT_ENV_PATH) -> str:
    """Load GEMINI_API_KEY from environment or project .env file."""
    if env_path.exists():
        load_dotenv(env_path, override=False)
        env_vals = dotenv_values(env_path)
        file_key = (env_vals.get("GEMINI_API_KEY") or "").strip()
        if os.environ.get("GEMINI_API_KEY", "").strip():
            return os.environ["GEMINI_API_KEY"].strip()
        return file_key
    return os.environ.get("GEMINI_API_KEY", "").strip()


def save_api_key(api_key: str, env_path: Path = DEFAULT_ENV_PATH) -> Path:
    """Persist GEMINI_API_KEY into .env and update the current process environment."""
    cleaned = api_key.strip()
    env_path.parent.mkdir(parents=True, exist_ok=True)
    if not env_path.exists():
        env_path.write_text("", encoding="utf-8")
    set_key(str(env_path), "GEMINI_API_KEY", cleaned)
    os.environ["GEMINI_API_KEY"] = cleaned
    return env_path
