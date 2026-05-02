"""Bright melt pool sitting on the sonotrode table; smoothed for servo control."""
from __future__ import annotations

import cv2
import numpy as np

from config import (
    APPLY_MORPH_CLOSE,
    APPLY_MORPH_OPEN,
    GAUSSIAN_KERNEL_SIZE,
    MELT_DISTANCE_PENALTY,
    MELT_MAX_JUMP_PX,
    MELT_MIN_AREA,
    MELT_PERCENTILE,
    MORPH_KERNEL_SIZE,
    USE_CONVEX_HULL,
)
from results import RegionResult
from tracker import EmaTracker


class MoltenMetalDetector:
    name = "molten_metal"

    def __init__(self, tracker: EmaTracker) -> None:
        self.tracker = tracker

    def detect(self, frame: np.ndarray, context: dict) -> RegionResult:
        intensity = cv2.GaussianBlur(context["intensity"], GAUSSIAN_KERNEL_SIZE, 0)
        roi_origin = context["roi_origin"]
        h, w = intensity.shape[:2]

        bright_threshold = max(180, int(np.percentile(intensity, MELT_PERCENTILE)))
        mask = (intensity >= bright_threshold).astype(np.uint8) * 255

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, MORPH_KERNEL_SIZE)
        if APPLY_MORPH_OPEN:
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        if APPLY_MORPH_CLOSE:
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        target_x, target_y = self._target_point(context, w, h)
        prev_target = self._previous_local_target(context)

        accepted: list[np.ndarray] = []
        rejected: list[np.ndarray] = []
        best_contour = None
        best_score = float("-inf")
        best_centroid = (None, None)

        for contour in contours:
            area = cv2.contourArea(contour)
            if area < MELT_MIN_AREA:
                rejected.append(contour)
                continue
            cx, cy = self._centroid(contour)
            if cx is None:
                rejected.append(contour)
                continue
            distance = float(np.hypot(cx - target_x, cy - target_y))
            score = area - MELT_DISTANCE_PENALTY * distance
            if prev_target is not None:
                prev_dist = float(np.hypot(cx - prev_target[0], cy - prev_target[1]))
                score -= 8.0 * prev_dist
            accepted.append(contour)
            if score > best_score:
                best_score = score
                best_contour = contour
                best_centroid = (cx, cy)

        contour = best_contour
        cx, cy = best_centroid
        area = 0.0
        bbox = None
        angle: float | None = None

        if contour is not None:
            if USE_CONVEX_HULL:
                contour = cv2.convexHull(contour)
                cx, cy = self._centroid(contour)
            area = float(cv2.contourArea(contour))
            bbox = cv2.boundingRect(contour)
            if len(contour) >= 5:
                ellipse = cv2.fitEllipse(contour)
                angle = float(ellipse[2])

        outlier = False
        if cx is not None and cy is not None:
            global_x = cx + roi_origin[0]
            global_y = cy + roi_origin[1]
            if (
                self.tracker.x is not None
                and np.hypot(global_x - self.tracker.x, global_y - self.tracker.y) > MELT_MAX_JUMP_PX
            ):
                outlier = True
                sx, sy = self.tracker.update(None, None)
            else:
                sx, sy = self.tracker.update(global_x, global_y)
        else:
            sx, sy = self.tracker.update(None, None)

        return RegionResult(
            name=self.name,
            mask=mask,
            contour=contour,
            centroid_x=cx,
            centroid_y=cy,
            centroid_x_smoothed=sx,
            centroid_y_smoothed=sy,
            area=area,
            bbox=bbox,
            angle_deg=angle,
            debug_contours=accepted,
            rejected_contours=rejected,
            metadata={
                "bright_threshold": bright_threshold,
                "number_of_contours_before_filter": len(contours),
                "number_after_filter": len(accepted),
                "outlier": outlier,
            },
        )

    @staticmethod
    def _target_point(context: dict, w: int, h: int) -> tuple[int, int]:
        disc = context["disc"]
        roi_origin = context["roi_origin"]
        if disc.found and disc.center_x is not None:
            return (disc.center_x - roi_origin[0], disc.center_y - roi_origin[1])
        return (w // 2, h // 2)

    def _previous_local_target(self, context: dict) -> tuple[float, float] | None:
        if self.tracker.x is None or self.tracker.y is None:
            return None
        roi_origin = context["roi_origin"]
        return (self.tracker.x - roi_origin[0], self.tracker.y - roi_origin[1])

    @staticmethod
    def _centroid(contour: np.ndarray) -> tuple[int | None, int | None]:
        moments = cv2.moments(contour)
        if moments["m00"] == 0:
            return None, None
        return int(moments["m10"] / moments["m00"]), int(moments["m01"] / moments["m00"])
