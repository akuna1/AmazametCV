"""Temporal helpers: EMA centroid smoothing and a rolling-frame history."""
from __future__ import annotations

from collections import deque

import numpy as np


class EmaTracker:
    """Exponential moving average for a 2D point with miss tolerance.

    Servo loops need stable position estimates; raw centroids jitter several
    pixels frame-to-frame even when the underlying object is steady. We smooth
    with EMA and drop the cached value after `max_miss` consecutive missing
    detections so that a scene cut does not bleed forward.
    """

    def __init__(self, alpha: float = 0.4, max_miss: int = 5) -> None:
        self.alpha = alpha
        self.max_miss = max_miss
        self.x: float | None = None
        self.y: float | None = None
        self._miss_count = 0

    def update(self, x: int | None, y: int | None) -> tuple[float | None, float | None]:
        if x is None or y is None:
            self._miss_count += 1
            if self._miss_count > self.max_miss:
                self.x = None
                self.y = None
            return self.x, self.y

        self._miss_count = 0
        if self.x is None or self.y is None:
            self.x = float(x)
            self.y = float(y)
        else:
            self.x = self.alpha * x + (1.0 - self.alpha) * self.x
            self.y = self.alpha * y + (1.0 - self.alpha) * self.y
        return self.x, self.y

    def reset(self) -> None:
        self.x = None
        self.y = None
        self._miss_count = 0


class FrameHistory:
    """Rolling buffer of grayscale frames for motion-based detection."""

    def __init__(self, window: int = 5) -> None:
        self.window = window
        self.gray_frames: deque[np.ndarray] = deque(maxlen=window)

    def push(self, gray: np.ndarray) -> None:
        # If ROI shape changed (e.g., disc moved → new bbox), the buffer is no
        # longer pixel-aligned and must be rebuilt. Better to lose a few frames
        # of warm-up than to compute a meaningless median.
        if self.gray_frames and self.gray_frames[-1].shape != gray.shape:
            self.gray_frames.clear()
        self.gray_frames.append(gray.copy())

    def median_for_shape(self, shape: tuple[int, ...]) -> np.ndarray | None:
        if len(self.gray_frames) < 3:
            return None
        if self.gray_frames[-1].shape != shape:
            return None
        return np.median(np.stack(list(self.gray_frames)), axis=0).astype(np.uint8)

    def reset(self) -> None:
        self.gray_frames.clear()
