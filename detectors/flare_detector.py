"""Saturated flare/plume highlight in the unified intensity channel."""
from __future__ import annotations

import cv2
import numpy as np

from config import FLARE_PERCENTILE, GAUSSIAN_KERNEL_SIZE, MORPH_KERNEL_SIZE
from results import RegionResult
from scene_classifier import SCENE_PLASMA_COLOR


class FlareDetector:
    name = "flare"

    def detect(self, frame: np.ndarray, context: dict) -> RegionResult:
        intensity = cv2.GaussianBlur(context["intensity"], GAUSSIAN_KERNEL_SIZE, 0)

        # The melt pool saturates near 255 every process frame. A high
        # percentile of the frame becomes the saturation floor; clamped so
        # we never go below 220 even on under-exposed frames.
        sat_threshold = max(220, int(np.percentile(intensity, FLARE_PERCENTILE)) - 5)
        mask = (intensity >= sat_threshold).astype(np.uint8) * 255

        if context["scene"].type == SCENE_PLASMA_COLOR:
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            plume = cv2.inRange(hsv, (35, 60, 100), (110, 255, 255))
            mask = cv2.bitwise_or(mask, plume)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, MORPH_KERNEL_SIZE)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        return RegionResult(
            name=self.name,
            mask=mask,
            area=float(cv2.countNonZero(mask)),
            metadata={"sat_threshold": sat_threshold},
        )
