"""OpenCV-based figure cropping and scan cleanup for textbook diagrams."""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np

from src.schemas import BlockType, CroppedFigureRecord, PageResult

logger = logging.getLogger(__name__)


def _imread_unicode(path: Path) -> np.ndarray | None:
    """Read an image safely from a Unicode/Persian file path on Windows."""
    raw = np.fromfile(str(path), dtype=np.uint8)
    if raw.size == 0:
        return None
    return cv2.imdecode(raw, cv2.IMREAD_COLOR)


def _imwrite_unicode(path: Path, image: np.ndarray) -> None:
    """Write a PNG image safely to a Unicode/Persian file path on Windows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError(f"Failed to encode PNG image for {path}")
    tmp_path = path.with_suffix(".png.tmp")
    encoded.tofile(str(tmp_path))
    tmp_path.replace(path)


def _has_meaningful_color(bgr: np.ndarray) -> bool:
    """Detect whether a cropped diagram contains intentional color (vs. grayscale scan)."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]
    colored_pixels = np.count_nonzero((saturation > 45) & (value > 40) & (value < 245))
    return (colored_pixels / max(1, bgr.shape[0] * bgr.shape[1])) > 0.015


def clean_scanned_diagram(crop_bgr: np.ndarray) -> np.ndarray:
    """Clean a scanned math diagram to look crisp on a pure white background.

    Handles both monochrome ink/shaded textbook diagrams (Venn diagrams, logic gates,
    coordinate plots, arrow mappings) and colored figures without destroying thin lines
    or gray shading.
    """
    if crop_bgr is None or crop_bgr.size == 0:
        return crop_bgr

    if _has_meaningful_color(crop_bgr):
        # Preserve color diagrams while normalizing background luminance to pure white.
        lab = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        bg = cv2.GaussianBlur(l_ch, (0, 0), sigmaX=25)
        l_norm = cv2.divide(l_ch, np.maximum(bg, 1), scale=255)
        l_norm = np.where(l_norm > 235, 255, l_norm).astype(np.uint8)
        merged = cv2.merge([l_norm, a_ch, b_ch])
        cleaned = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
        return _trim_white_border(cleaned, margin=12)

    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)

    # 1. Remove uneven page illumination / scanner shadow gradient.
    sigma = max(15, min(45, min(gray.shape[:2]) // 10))
    background = cv2.GaussianBlur(gray, (0, 0), sigmaX=sigma)
    normalized = cv2.divide(gray, np.maximum(background, 1), scale=255)

    # 2. Gentle denoising to suppress scanner speckles while keeping fine strokes intact.
    denoised = cv2.fastNlMeansDenoising(normalized, None, h=7, templateWindowSize=7, searchWindowSize=21)

    # 3. Adaptive soft-level stretch: make near-white paper pure white (255), deepen ink,
    #    and preserve mid-tone Venn shading cleanly.
    p_low = float(np.percentile(denoised, 2))
    p_high = float(np.percentile(denoised, 92))
    white_point = min(242.0, max(205.0, p_high - 4.0))
    black_point = max(0.0, min(85.0, p_low + 8.0))
    span = max(20.0, white_point - black_point)

    stretched = np.clip((denoised.astype(np.float32) - black_point) * (255.0 / span), 0, 255).astype(np.uint8)

    # 4. Suppress faint remaining background haze with local adaptive mask while preserving shaded fills.
    local_mean = cv2.GaussianBlur(stretched, (31, 31), 0)
    is_paper = (stretched > 232) | ((stretched > 218) & (local_mean > 235))
    stretched[is_paper] = 255

    # Remove tiny isolated 1-2px scanner dust specks on white background.
    inv = 255 - stretched
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats((inv > 30).astype(np.uint8), connectivity=8)
    for lbl in range(1, num_labels):
        area = stats[lbl, cv2.CC_STAT_AREA]
        if area <= 2:
            stretched[labels == lbl] = 255

    cleaned_bgr = cv2.cvtColor(stretched, cv2.COLOR_GRAY2BGR)
    return _trim_white_border(cleaned_bgr, margin=12)


def _trim_white_border(image: np.ndarray, margin: int = 12) -> np.ndarray:
    """Trim excess white outer padding and add a neat uniform white margin."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    non_white = np.where(gray < 245)
    if non_white[0].size == 0 or non_white[1].size == 0:
        return image

    y1, y2 = int(non_white[0].min()), int(non_white[0].max()) + 1
    x1, x2 = int(non_white[1].min()), int(non_white[1].max()) + 1
    cropped = image[y1:y2, x1:x2]
    return cv2.copyMakeBorder(
        cropped,
        top=margin,
        bottom=margin,
        left=margin,
        right=margin,
        borderType=cv2.BORDER_CONSTANT,
        value=(255, 255, 255),
    )


def bbox_1000_to_pixels(
    bbox: list[int],
    img_width: int,
    img_height: int,
    padding_px: int = 12,
) -> tuple[int, int, int, int]:
    """Convert normalized [ymin, xmin, ymax, xmax] (0-1000) to clamped pixel coordinates."""
    ymin, xmin, ymax, xmax = bbox
    y1 = max(0, int(round((ymin / 1000.0) * img_height)) - padding_px)
    x1 = max(0, int(round((xmin / 1000.0) * img_width)) - padding_px)
    y2 = min(img_height, int(round((ymax / 1000.0) * img_height)) + padding_px)
    x2 = min(img_width, int(round((xmax / 1000.0) * img_width)) + padding_px)
    return y1, x1, y2, x2


def crop_figures_for_page(
    page_result: PageResult,
    page_image_path: Path,
    figures_dir: Path,
    book_output_dir: Path,
    clean: bool = True,
    padding_px: int = 12,
) -> list[CroppedFigureRecord]:
    """Crop and clean all figure blocks on a page from its 300 DPI PNG."""
    figure_blocks = [
        (idx, block)
        for idx, block in enumerate(page_result.blocks)
        if block.block_type == BlockType.FIGURE and block.bbox is not None
    ]
    if not figure_blocks:
        return []

    page_image_path = Path(page_image_path)
    if not page_image_path.exists():
        logger.warning(
            "Page %d image missing for figure cropping: %s",
            page_result.page_number,
            page_image_path,
        )
        return []

    page_img = _imread_unicode(page_image_path)
    if page_img is None:
        logger.error("Failed to decode page image %s", page_image_path)
        return []

    img_h, img_w = page_img.shape[:2]
    figures_dir.mkdir(parents=True, exist_ok=True)
    records: list[CroppedFigureRecord] = []

    for fig_num, (block_idx, block) in enumerate(figure_blocks, start=1):
        assert block.bbox is not None
        y1, x1, y2, x2 = bbox_1000_to_pixels(block.bbox, img_w, img_h, padding_px=padding_px)
        if y2 - y1 < 8 or x2 - x1 < 8:
            logger.warning(
                "Skipping tiny figure crop on page %d block %d: bbox=%s -> (%d,%d,%d,%d)",
                page_result.page_number,
                block_idx,
                block.bbox,
                y1,
                x1,
                y2,
                x2,
            )
            continue

        crop = page_img[y1:y2, x1:x2]
        processed = clean_scanned_diagram(crop) if clean else crop
        out_name = f"page_{page_result.page_number:03d}_fig_{fig_num:02d}.png"
        out_path = figures_dir / out_name
        _imwrite_unicode(out_path, processed)

        try:
            rel_path = out_path.relative_to(book_output_dir).as_posix()
        except ValueError:
            rel_path = out_path.as_posix()

        records.append(
            CroppedFigureRecord(
                page_number=page_result.page_number,
                block_index=block_idx,
                figure_index=fig_num,
                bbox=list(block.bbox),
                image_relpath=rel_path,
                caption=block.caption,
                width_px=int(processed.shape[1]),
                height_px=int(processed.shape[0]),
            )
        )
        logger.debug(
            "Cropped page %d figure %d -> %s (%dx%d)",
            page_result.page_number,
            fig_num,
            rel_path,
            processed.shape[1],
            processed.shape[0],
        )

    return records
