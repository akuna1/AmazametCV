"""Detect solidified metal: warm-gray static residue on the sonotrode table.

Solid droplets only appear when the flare loses contact with the rod and the
metal cools without atomizing. They sit on the table surface, do not move
frame-to-frame (so the motion residual is small), and are dimmer than the
active melt pool.
"""
from __future__ import annotations

import cv2
import numpy as np

from config import (
    DROPLET_MAX_AREA,
    DROPLET_MIN_AREA,
    DROPLET_STATIC_THRESHOLD,
)
from results import RegionResult
from tracker import FrameHistory


class SolidifiedDropletDetector:
    name = "solidified_droplets"

    def __init__(self, history: FrameHistory) -> None:
        self.history = history

    def detect(self, frame: np.ndarray, context: dict) -> RegionResult:
        intensity = context["intensity"]

        # Warm-gray band: brighter than disc surface, dimmer than active melt.
        band = cv2.inRange(intensity, 130, 220)

        # Constrain to the sonotrode region when known.
        sonotrode = context["regions"].get("sonotrode")
        if sonotrode is not None and sonotrode.bbox is not None:
            sx, sy, sw, sh = sonotrode.bbox
            confine = np.zeros_like(band)
            confine[sy:sy + sh, sx:sx + sw] = 255
            band = cv2.bitwise_and(band, confine)

        flare = context["regions"].get("flare")
        if flare is not None:
            band = cv2.bitwise_and(band, cv2.bitwise_not(flare.mask))

        molten = context["regions"].get("molten_metal")
        if molten is not None and molten.contour is not None:
            pool_mask = np.zeros_like(band)
            cv2.drawContours(pool_mask, [molten.contour], -1, 255, thickness=-1)
            pool_mask = cv2.dilate(pool_mask, np.ones((11, 11), np.uint8))
            band = cv2.bitwise_and(band, cv2.bitwise_not(pool_mask))

        # Static-only: drop pixels that just changed (those are particles).
        baseline = self.history.median_for_shape(intensity.shape)
        if baseline is not None:
            diff = cv2.absdiff(intensity, baseline)
            still = cv2.compare(diff, DROPLET_STATIC_THRESHOLD, cv2.CMP_LE)
            band = cv2.bitwise_and(band, still)

        contours, _ = cv2.findContours(band, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        accepted: list[np.ndarray] = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if DROPLET_MIN_AREA <= area <= DROPLET_MAX_AREA:
                accepted.append(contour)

        out = np.zeros_like(band)
        if accepted:
            cv2.drawContours(out, accepted, -1, 255, thickness=-1)

        return RegionResult(
            name=self.name,
            mask=out,
            area=float(cv2.countNonZero(out)),
            debug_contours=accepted,
            metadata={"count": len(accepted)},
        )
