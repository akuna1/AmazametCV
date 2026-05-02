"""Detect bright airborne particles via motion against a rolling temporal median.

Powder leaves the melt pool fast — typically a few hundred pixels per frame
at 25 fps. Each particle therefore appears at a given pixel for ~1 frame,
so a 5-frame rolling median is mostly *background* there and the residual
``intensity − median`` peaks at the particle. Brightness alone (used by the
old detector) cannot distinguish flying powder from static disc reflections,
which is why this branch is motion-only.
"""
from __future__ import annotations

import cv2
import numpy as np

from config import (
    PARTICLE_MAX_AREA,
    PARTICLE_MIN_AREA,
    PARTICLE_MOTION_THRESHOLD,
)
from results import RegionResult
from tracker import FrameHistory


class ParticleDetector:
    name = "particles"

    def __init__(self, history: FrameHistory) -> None:
        self.history = history

    def detect(self, frame: np.ndarray, context: dict) -> RegionResult:
        intensity = context["intensity"]

        baseline = self.history.median_for_shape(intensity.shape)
        if baseline is None:
            return RegionResult(
                name=self.name,
                mask=np.zeros_like(intensity),
                metadata={"count": 0, "warmup": True},
            )

        diff = cv2.subtract(intensity, baseline)
        diff = cv2.GaussianBlur(diff, (3, 3), 0)
        _, mask = cv2.threshold(diff, PARTICLE_MOTION_THRESHOLD, 255, cv2.THRESH_BINARY)

        flare = context["regions"].get("flare")
        if flare is not None:
            flare_dilated = cv2.dilate(flare.mask, np.ones((5, 5), np.uint8))
            mask = cv2.bitwise_and(mask, cv2.bitwise_not(flare_dilated))

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        accepted: list[np.ndarray] = []
        total_motion_pixels = int(cv2.countNonZero(mask))
        for contour in contours:
            area = cv2.contourArea(contour)
            if PARTICLE_MIN_AREA <= area <= PARTICLE_MAX_AREA:
                accepted.append(contour)

        out = np.zeros_like(mask)
        if accepted:
            cv2.drawContours(out, accepted, -1, 255, thickness=-1)

        return RegionResult(
            name=self.name,
            mask=out,
            area=float(cv2.countNonZero(out)),
            debug_contours=accepted,
            metadata={
                "count": len(accepted),
                "motion_pixels": total_motion_pixels,
            },
        )
