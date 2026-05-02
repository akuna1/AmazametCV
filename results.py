from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class SceneInfo:
    """Coarse classification of what the camera is currently looking at."""

    type: str
    chroma: float = 0.0
    median_gray: int = 0
    p99_gray: int = 0
    is_process: bool = False


@dataclass
class DiscInfo:
    """Sonotrode disc detected on the full frame; anchors every other detector."""

    found: bool = False
    center_x: int | None = None
    center_y: int | None = None
    radius: int | None = None
    bbox: tuple[int, int, int, int] | None = None


@dataclass
class RegionResult:
    """Shared output format for each detector module."""

    name: str
    mask: np.ndarray
    contour: np.ndarray | None = None
    centroid_x: int | None = None
    centroid_y: int | None = None
    centroid_x_smoothed: float | None = None
    centroid_y_smoothed: float | None = None
    area: float = 0.0
    bbox: tuple[int, int, int, int] | None = None
    angle_deg: float | None = None
    debug_contours: list[np.ndarray] = field(default_factory=list)
    rejected_contours: list[np.ndarray] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class FrameAnalysisResult:
    """Combined per-frame output from the full detection pipeline."""

    frame_index: int
    timestamp_ms: float
    original_frame: np.ndarray
    annotated_frame: np.ndarray
    regions: dict[str, RegionResult]
    scene: SceneInfo
    disc: DiscInfo
