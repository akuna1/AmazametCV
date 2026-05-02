from pathlib import Path

import cv2
import numpy as np


def process_frame(frame: np.ndarray) -> np.ndarray:
    """
    Placeholder for future image processing.

    This currently returns the frame unchanged so the pipeline stays simple
    and ready for future expansion.
    """
    return frame


def prepare_frame(
    frame: np.ndarray,
    resize_to: tuple[int, int] | None = None,
    grayscale: bool = False,
) -> np.ndarray:
    """Apply optional resize and grayscale conversion."""
    result = frame.copy()

    if resize_to is not None:
        result = cv2.resize(result, resize_to)

    if grayscale:
        result = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY)

    return result


def extract_roi(frame: np.ndarray, roi: tuple[int, int, int, int]) -> np.ndarray:
    """Extract a region of interest using (x, y, width, height)."""
    x, y, width, height = roi

    frame_height, frame_width = frame.shape[:2]
    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(frame_width, x + width)
    y2 = min(frame_height, y + height)

    if x1 >= x2 or y1 >= y2:
        # Return a small blank image if the ROI is invalid.
        if len(frame.shape) == 2:
            return np.zeros((1, 1), dtype=frame.dtype)
        return np.zeros((1, 1, frame.shape[2]), dtype=frame.dtype)

    return frame[y1:y2, x1:x2]


def ensure_output_dir(output_dir: Path) -> None:
    """Create the output directory if it does not exist."""
    output_dir.mkdir(parents=True, exist_ok=True)


def save_frame(output_dir: Path, frame_index: int, frame: np.ndarray) -> Path:
    """Save a frame image to disk."""
    output_path = output_dir / f"frame_{frame_index:06d}.png"
    cv2.imwrite(str(output_path), frame)
    return output_path
