"""Detect the rod under either presentation:

1. SonotrodCropped: angled medium-gray rod from upper-left with a bright tip.
2. outputRP:      vertical, often saturated rod hanging from the top edge.

The rod is *not* always present. We require an elongated shape whose body
sits in the upper portion of the frame, one endpoint near a frame edge
(top/left/right — never bottom), and length above a minimum. The endpoint
nearest the melt pool is reported as the tip; that is the natural servo
target.
"""
from __future__ import annotations

import cv2
import numpy as np

from config import (
    GAUSSIAN_KERNEL_SIZE,
    ROD_BAND_HIGH_PERCENTILE,
    ROD_BAND_LOW_PERCENTILE,
    ROD_EDGE_MARGIN_PX,
    ROD_MAX_AREA,
    ROD_MIN_AREA,
    ROD_MIN_ELONGATION,
    ROD_MIN_LENGTH_PX,
)
from results import RegionResult
from tracker import EmaTracker


class RodDetector:
    name = "rod"

    def __init__(self, tracker: EmaTracker) -> None:
        self.tracker = tracker

    def detect(self, frame: np.ndarray, context: dict) -> RegionResult:
        intensity = cv2.GaussianBlur(context["intensity"], GAUSSIAN_KERNEL_SIZE, 0)
        h, w = intensity.shape[:2]
        roi_origin = context["roi_origin"]

        # Search space = bright pixels that are NOT the saturated pool. We use
        # an intensity threshold *above* the local background but below
        # saturation: bright enough to isolate the rod (whose bright tip and
        # specularly-lit body stand out) without picking up the table itself
        # or background reflections. The melt pool is excluded separately
        # below.
        band_low = max(60, int(np.percentile(intensity, ROD_BAND_LOW_PERCENTILE)))
        band_high = min(254, int(np.percentile(intensity, ROD_BAND_HIGH_PERCENTILE)))
        if band_high <= band_low:
            band_high = band_low + 30
        candidate = cv2.inRange(intensity, band_low, 255)

        # Suppress the molten pool itself, but keep the dilation tight (9×9):
        # if we dilate too aggressively the rod's bright tip is consumed
        # together with the pool, leaving only a featureless gray body that
        # is indistinguishable from the disc surface.
        molten = context["regions"].get("molten_metal")
        if molten is not None and molten.contour is not None:
            pool = np.zeros_like(candidate)
            cv2.drawContours(pool, [molten.contour], -1, 255, thickness=-1)
            pool = cv2.dilate(pool, np.ones((9, 9), np.uint8))
            candidate = cv2.bitwise_and(candidate, cv2.bitwise_not(pool))

        # Restrict to upper portion: rod always feeds in from above the pool,
        # never from below. Use top 75% so we have margin if the pool is high.
        upper_mask = np.zeros_like(candidate)
        upper_mask[: int(h * 0.75), :] = 255
        candidate = cv2.bitwise_and(candidate, upper_mask)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        candidate = cv2.morphologyEx(candidate, cv2.MORPH_OPEN, kernel)
        candidate = cv2.morphologyEx(candidate, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(candidate, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if molten is not None and molten.centroid_x is not None:
            target = (molten.centroid_x, molten.centroid_y)
        else:
            target = (w // 2, int(h * 0.55))

        # Tip must reach the melt pool (within 1.2× disc radius when known,
        # otherwise within ~half the longer frame dimension). Without this
        # constraint, the dark vignette along a frame edge wins by being
        # long and edge-anchored at both ends.
        disc = context["disc"]
        if disc.found and disc.radius:
            max_tip_dist = float(disc.radius) * 1.4
        else:
            max_tip_dist = float(max(w, h)) * 0.45

        best = None
        best_score = float("-inf")

        for contour in contours:
            area = cv2.contourArea(contour)
            if area < ROD_MIN_AREA or area > ROD_MAX_AREA:
                continue

            x, y, ww, hh = cv2.boundingRect(contour)
            elongation = max(ww, hh) / max(1, min(ww, hh))
            if elongation < ROD_MIN_ELONGATION:
                continue

            tip, tail, length, angle = self._principal_axis(contour, target)
            if length < ROD_MIN_LENGTH_PX:
                continue

            tip_dist = float(np.hypot(tip[0] - target[0], tip[1] - target[1]))
            if tip_dist > max_tip_dist:
                continue

            # The rod feeds in from above, so the tip (closer to melt) cannot
            # be much *below* the melt itself, and the tail must sit higher
            # in the frame than the tip.
            if tip[1] > target[1] + 50:
                continue
            if tail[1] >= tip[1] + 5:
                continue

            # Edge anchoring is a *boost*, not a requirement: in
            # SonotrodCropped the rod enters from the inner bowl rim, several
            # hundred pixels inside the frame edge.
            tail_anchor = self._edge_anchor_score(tail, w, h)

            score = length + 40.0 * tail_anchor - 0.3 * tip_dist

            if score > best_score:
                best_score = score
                best = (contour, tip, tail, length, angle, area)

        mask = np.zeros_like(candidate)
        contour = None
        tip_x: int | None = None
        tip_y: int | None = None
        tail_x: int | None = None
        tail_y: int | None = None
        bbox = None
        length = 0.0
        angle: float | None = None

        if best is not None:
            contour, tip, tail, length, angle, _ = best
            cv2.drawContours(mask, [contour], -1, 255, thickness=-1)
            tip_x, tip_y = int(tip[0]), int(tip[1])
            tail_x, tail_y = int(tail[0]), int(tail[1])
            bbox = cv2.boundingRect(contour)

        if tip_x is not None and tip_y is not None:
            sx, sy = self.tracker.update(tip_x + roi_origin[0], tip_y + roi_origin[1])
        else:
            sx, sy = self.tracker.update(None, None)

        return RegionResult(
            name=self.name,
            mask=mask,
            contour=contour,
            centroid_x=tip_x,
            centroid_y=tip_y,
            centroid_x_smoothed=sx,
            centroid_y_smoothed=sy,
            area=float(cv2.countNonZero(mask)),
            bbox=bbox,
            angle_deg=angle,
            metadata={
                "length_px": float(length),
                "band_low": band_low,
                "band_high": band_high,
                "tail_x": tail_x,
                "tail_y": tail_y,
            },
        )

    @staticmethod
    def _principal_axis(
        contour: np.ndarray,
        target: tuple[int, int],
    ) -> tuple[np.ndarray, np.ndarray, float, float]:
        pts = contour.reshape(-1, 2).astype(np.float32)
        mean, eigenvectors = cv2.PCACompute(pts, mean=None, maxComponents=1)
        axis = eigenvectors[0]
        proj = (pts - mean) @ axis
        i_min = int(np.argmin(proj))
        i_max = int(np.argmax(proj))
        p0 = pts[i_min]
        p1 = pts[i_max]

        d0 = float(np.hypot(p0[0] - target[0], p0[1] - target[1]))
        d1 = float(np.hypot(p1[0] - target[0], p1[1] - target[1]))
        if d0 < d1:
            tip, tail = p0, p1
        else:
            tip, tail = p1, p0

        length = float(np.linalg.norm(p1 - p0))
        angle = float(np.degrees(np.arctan2(axis[1], axis[0])))
        return tip, tail, length, angle

    @staticmethod
    def _edge_anchor_score(point: np.ndarray, w: int, h: int) -> float:
        """1.0 if the point is within ROD_EDGE_MARGIN_PX of top/left/right
        edges, fading to 0 further inward. Bottom edge always returns 0
        because rods do not feed in from below."""
        x, y = float(point[0]), float(point[1])
        margin = ROD_EDGE_MARGIN_PX

        top_score = max(0.0, 1.0 - y / margin)
        left_score = max(0.0, 1.0 - x / margin)
        right_score = max(0.0, 1.0 - (w - 1 - x) / margin)

        return max(top_score, left_score, right_score)
