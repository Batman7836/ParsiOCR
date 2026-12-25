"""Strict Pydantic schemas for Gemini Structured Outputs and per-page checkpoints."""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field, field_validator


class BlockType(str, Enum):
    """Supported semantic content block types in a Persian math textbook page."""

    HEADING = "heading"
    PARAGRAPH = "paragraph"
    THEOREM_BOX = "theorem_box"
    DISPLAY_MATH = "display_math"
    TABLE = "table"
    TWO_COLUMN_PROOF = "two_column_proof"
    EXERCISE_LIST = "exercise_list"
    FOOTNOTE = "footnote"
    FIGURE = "figure"


class TableDirection(str, Enum):
    """Column ordering direction for tables."""

    LTR = "ltr"
    RTL = "rtl"


class TableKind(str, Enum):
    """Semantic classification of mathematical tables."""

    TRUTH_TABLE = "truth_table"
    OPERATION_TABLE = "operation_table"
    GENERAL = "general"


class TableData(BaseModel):
    """Structured representation of a truth table, Boolean operation table, or general table."""

    caption: Optional[str] = Field(
        default=None,
        description="Optional Persian table title or caption (e.g., 'جدول ۱-۲: جدول ارزش').",
    )
    table_kind: TableKind = Field(
        default=TableKind.GENERAL,
        description="Type of table: truth_table, operation_table, or general.",
    )
    direction: TableDirection = Field(
        default=TableDirection.LTR,
        description="Column reading order: 'ltr' for truth/Boolean tables read left-to-right, 'rtl' for Persian tables.",
    )
    headers: list[str] = Field(
        default_factory=list,
        description="Header cells ordered according to `direction`. Wrap math symbols in $...$.",
    )
    rows: list[list[str]] = Field(
        default_factory=list,
        description="Body rows; each row has cells matching header columns. Wrap math expressions in $...$.",
    )
    footer_row: Optional[list[str]] = Field(
        default=None,
        description="Optional step-number footer row beneath a truth table (e.g., ['(1)', '(2)', '(3)']).",
    )


class ProofRow(BaseModel):
    """Single row of a formal two-column mathematical proof."""

    step_number: Optional[str] = Field(
        default=None,
        description="Optional step number or label (e.g., '۱', '(1)', 'الف').",
    )
    statement: str = Field(
        ...,
        description="Mathematical or logical statement for this step. Wrap math formulas in $...$ or supply clean inline LaTeX.",
    )
    justification: str = Field(
        default="",
        description="Persian justification for the step (e.g., 'قانون دمورگن', 'تعریف ۴', 'فرض').",
    )


class ExerciseItem(BaseModel):
    """Single numbered exercise item, optionally containing lettered/numbered sub-parts."""

    number: str = Field(
        ...,
        description="Exercise label or number as printed (e.g., '۱', '۲', '۱-۳').",
    )
    text: str = Field(
        ...,
        description="Exercise prompt in Persian with inline $...$ LaTeX math.",
    )
    sub_items: Optional[list[str]] = Field(
        default=None,
        description="Optional list of sub-items (e.g., 'الف) ...', 'ب) ...') with inline $...$ LaTeX.",
    )


class FigureBBox(BaseModel):
    """Normalized 0-1000 bounding box for a diagram/figure on a page."""

    ymin: int = Field(..., ge=0, le=1000, description="Top edge coordinate (0-1000).")
    xmin: int = Field(..., ge=0, le=1000, description="Left edge coordinate (0-1000).")
    ymax: int = Field(..., ge=0, le=1000, description="Bottom edge coordinate (0-1000).")
    xmax: int = Field(..., ge=0, le=1000, description="Right edge coordinate (0-1000).")

    def as_list(self) -> list[int]:
        return [self.ymin, self.xmin, self.ymax, self.xmax]


class ContentBlock(BaseModel):
    """A single ordered block on a textbook page."""

    block_type: BlockType = Field(
        ...,
        description="Semantic type of this block.",
    )
    # Heading / Box metadata
    heading_level: Optional[int] = Field(
        default=None,
        ge=1,
        le=4,
        description="For heading blocks: 1=chapter, 2=section, 3=subsection, 4=minor heading.",
    )
    box_kind: Optional[str] = Field(
        default=None,
        description="For theorem_box blocks: Persian label kind such as 'تعریف', 'قضیه', 'لم', 'نتیجه', 'مثال', 'برهان', 'نکته', 'تذکر'.",
    )
    label: Optional[str] = Field(
        default=None,
        description="Optional structural label/number (e.g., 'فصل ۱', '۱-۲', 'قضیه ۲-۳', 'تعریف ۴', 'شکل ۱').",
    )
    title: Optional[str] = Field(
        default=None,
        description="Optional title for heading, theorem_box, two_column_proof, or exercise_list.",
    )
    # Text / Math payload
    text: Optional[str] = Field(
        default=None,
        description="Primary Persian text (with inline $...$ LaTeX) for heading, paragraph, theorem_box, or footnote.",
    )
    paragraphs: Optional[list[str]] = Field(
        default=None,
        description="Optional additional paragraphs inside a multi-paragraph theorem_box.",
    )
    latex: Optional[str] = Field(
        default=None,
        description="For display_math blocks: raw KaTeX-compatible LaTeX without outer $$ delimiters.",
    )
    equation_number: Optional[str] = Field(
        default=None,
        description="For display_math blocks: optional printed equation tag/number such as '(۱)' or '(2-1)'.",
    )
    # Structured blocks
    table: Optional[TableData] = Field(
        default=None,
        description="For table blocks: structured table headers, rows, and optional footer.",
    )
    proof_rows: Optional[list[ProofRow]] = Field(
        default=None,
        description="For two_column_proof blocks: ordered list of (statement, justification) rows.",
    )
    exercises: Optional[list[ExerciseItem]] = Field(
        default=None,
        description="For exercise_list blocks: ordered list of numbered exercises.",
    )
    # Footnote metadata
    footnote_number: Optional[str] = Field(
        default=None,
        description="For footnote blocks: footnote marker/number (e.g., '۱', '*').",
    )
    # Figure metadata
    bbox: Optional[list[int]] = Field(
        default=None,
        description=(
            "For figure blocks ONLY: normalized bounding box [ymin, xmin, ymax, xmax] "
            "with four integers in 0..1000 scale tightly enclosing the diagram artwork."
        ),
    )
    caption: Optional[str] = Field(
        default=None,
        description="For figure blocks: Persian caption text (e.g., 'شکل ۱-۲: نمودار ون اشتراک دو مجموعه').",
    )
    alt_text: Optional[str] = Field(
        default=None,
        description="For figure blocks: concise description of the diagram for accessibility.",
    )

    @field_validator("bbox")
    @classmethod
    def validate_bbox(cls, value: Optional[list[int]]) -> Optional[list[int]]:
        if value is None:
            return None
        if len(value) != 4:
            raise ValueError("bbox must contain exactly 4 integers: [ymin, xmin, ymax, xmax]")
        clamped = [max(0, min(1000, int(v))) for v in value]
        ymin, xmin, ymax, xmax = clamped
        if ymax <= ymin or xmax <= xmin:
            raise ValueError(f"Invalid bbox ordering [ymin, xmin, ymax, xmax]: {clamped}")
        return clamped


class PageResult(BaseModel):
    """Structured OCR output for a single textbook page."""

    page_number: int = Field(
        ...,
        ge=1,
        description="1-based PDF page number matching the image label provided in the prompt.",
    )
    printed_page_number: Optional[str] = Field(
        default=None,
        description="Printed page number visible on the page, if any (e.g., '۱۴', 'پانزده').",
    )
    running_header: Optional[str] = Field(
        default=None,
        description="Running header text at the top of the page, if present (e.g., 'فصل اول: منطق ریاضی').",
    )
    is_blank: bool = Field(
        default=False,
        description="True if the scanned page is blank or decorative with no body content.",
    )
    blocks: list[ContentBlock] = Field(
        default_factory=list,
        description="Ordered list of content blocks in natural top-to-bottom reading order.",
    )


class BatchExtractionResult(BaseModel):
    """Top-level Gemini structured output for a multi-page OCR batch."""

    pages: list[PageResult] = Field(
        ...,
        description="One PageResult per input image, preserving exact page_number from the prompt labels.",
    )


class CroppedFigureRecord(BaseModel):
    """Local metadata mapping a figure block index on a page to its cropped PNG asset."""

    page_number: int
    block_index: int
    figure_index: int
    bbox: list[int]
    image_relpath: str
    caption: Optional[str] = None
    width_px: int = 0
    height_px: int = 0


class PageCheckpoint(BaseModel):
    """Persisted checkpoint file for a single processed page (output/<book>/pages/page_XXX.json)."""

    schema_version: int = 1
    model: str
    page_result: PageResult
    cropped_figures: list[CroppedFigureRecord] = Field(default_factory=list)
    source_image: Optional[str] = None
