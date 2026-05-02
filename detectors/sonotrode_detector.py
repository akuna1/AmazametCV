"""Sonotrode = the vibrating metal table that holds the molten pool.

The table is the physically large surface beneath the bright pool. It does
not visually translate frame-to-frame (the 20 kHz vibration is far below
the optical Nyquist), so we anchor the sonotrode region to the melt pool
once, then smooth across frames. When a circular feature was detected by
the disc anchor (typical for the bowl viewport in outputRP), we use that;
otherwise we fall back to a horizontal band around the pool.
"""
from __future__ import annotations

import cv2
import numpy as np

from results import RegionResult


class SonotrodeDetector:
    name = "sonotrode"

    def __init__(self, smoothing_alpha: float = 0.1) -> None:
        self.alpha = smoothing_alpha
        self._smoothed_bbox: tuple[float, float, float, float] | None = None

    def detect(self, frame: np.ndarray, context: dict) -> RegionResult:
        disc = context["disc"]
        roi_origin = context["roi_origin"]
        molten = context["regions"].get("molten_metal")
        h, w = frame.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)

        bbox = self._bbox_from_disc(disc, roi_origin, w, h)
        if bbox is None:
            bbox = self._bbox_from_melt(molten, w, h)
        if bbox is None:
            return RegionResult(name=self.name, mask=mask, metadata={"found": False})

        smoothed = self._smooth(bbox)
        bx, by, bw, bh = smoothed
        cv2.rectangle(mask, (bx, by), (bx + bw, by + bh), 255, thickness=-1)

        center_x = bx + bw // 2
        center_y = by + bh // 2

        return RegionResult(
            name=self.name,
            mask=mask,
            centroid_x=center_x,
            centroid_y=center_y,
            area=float(bw * bh),
            bbox=(bx, by, bw, bh),
            metadata={
                "found": True,
                "anchor": "disc" if disc.found else "melt",
                "vibrating": True,
            },
        )

    @staticmethod
    def _bbox_from_disc(disc, roi_origin, w, h) -> tuple[int, int, int, int] | None:
        if not disc.found or disc.center_x is None or disc.radius is None:
            return None
        local_x = disc.center_x - roi_origin[0]
        local_y = disc.center_y - roi_origin[1]
        r = disc.radius
        x = max(0, local_x - r)
        y = max(0, local_y - r)
        width = min(2 * r, w - x)
        height = min(2 * r, h - y)
        if width <= 0 or height <= 0:
            return None
        return (x, y, width, height)

    @staticmethod
    def _bbox_from_melt(molten, w, h) -> tuple[int, int, int, int] | None:
        if molten is None or molten.bbox is None:
            return None
        mx, my, mw, mh = molten.bbox
        # Wrap a horizontal band around the pool: full content width, vertical
        # extent ~1.5× the pool height centered on the pool.
        height = max(60, int(mh * 1.6))
        center_y = my + mh // 2
        y = max(0, center_y - height // 2)
        height = min(height, h - y)
        return (0, y, w, height)

    def _smooth(self, bbox: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
        bx, by, bw, bh = bbox
        if self._smoothed_bbox is None:
            self._smoothed_bbox = (float(bx), float(by), float(bw), float(bh))
        else:
            sx, sy, sw, sh = self._smoothed_bbox
            a = self.alpha
            self._smoothed_bbox = (
                a * bx + (1 - a) * sx,
                a * by + (1 - a) * sy,
                a * bw + (1 - a) * sw,
                a * bh + (1 - a) * sh,
            )
        sx, sy, sw, sh = self._smoothed_bbox
        return (int(sx), int(sy), int(sw), int(sh))

    def reset(self) -> None:
        self._smoothed_bbox = None
