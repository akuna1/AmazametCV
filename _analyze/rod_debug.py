"""Save the rod candidate mask + per-contour scores for one frame."""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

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
from intensity import heat_intensity
from pipeline import DetectionPipeline


def edge_anchor_score(point, w, h, margin):
    x, y = float(point[0]), float(point[1])
    return max(
        max(0.0, 1.0 - y / margin),
        max(0.0, 1.0 - x / margin),
        max(0.0, 1.0 - (w - 1 - x) / margin),
    )


def main() -> None:
    cap = cv2.VideoCapture(str(ROOT / "SonotrodCropped.mp4"))
    pipeline = DetectionPipeline()

    target_idx = 100
    for idx in range(target_idx + 1):
        ok, frame = cap.read()
        if not ok:
            break
        result = pipeline.analyze(frame, frame_index=idx, timestamp_ms=0.0)

    print(f"frame={target_idx}  scene={result.scene.type}")
    print(f"melt centroid (full-frame): ({result.regions['molten_metal'].centroid_x},{result.regions['molten_metal'].centroid_y})")
    print(f"disc found={result.disc.found} ({result.disc.center_x},{result.disc.center_y},r={result.disc.radius})")

    # Recreate the rod candidate mask manually
    content, crop = pipeline._content_crop(frame)
    intensity = cv2.GaussianBlur(heat_intensity(content), GAUSSIAN_KERNEL_SIZE, 0)
    h, w = intensity.shape[:2]
    band_low = max(40, int(np.percentile(intensity, ROD_BAND_LOW_PERCENTILE)))
    band_high = min(220, int(np.percentile(intensity, ROD_BAND_HIGH_PERCENTILE)))
    medium = cv2.inRange(intensity, band_low, band_high)
    bright = cv2.inRange(intensity, max(180, band_high), 255)
    candidate = cv2.bitwise_or(medium, bright)

    molten = result.regions["molten_metal"]
    if molten.contour is not None:
        # NOTE: molten contour is in content_frame local coords
        molten_local = molten.contour - np.array([[[crop[0], crop[1]]]], dtype=np.int32)
        pool = np.zeros_like(candidate)
        cv2.drawContours(pool, [molten_local], -1, 255, -1)
        pool = cv2.dilate(pool, np.ones((25, 25), np.uint8))
        candidate = cv2.bitwise_and(candidate, cv2.bitwise_not(pool))

    upper = np.zeros_like(candidate)
    upper[: int(h * 0.75), :] = 255
    candidate = cv2.bitwise_and(candidate, upper)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    candidate = cv2.morphologyEx(candidate, cv2.MORPH_OPEN, kernel)
    candidate = cv2.morphologyEx(candidate, cv2.MORPH_CLOSE, kernel)

    cv2.imwrite(str(ROOT / "_analyze" / "rod_candidate.png"), candidate)

    contours, _ = cv2.findContours(candidate, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    target = (molten.centroid_x - crop[0], molten.centroid_y - crop[1])
    print(f"target (local) = {target}")
    print(f"band_low={band_low} band_high={band_high}  candidate non-zero pixels: {cv2.countNonZero(candidate)}")
    print(f"contours: {len(contours)}")
    for i, c in enumerate(contours):
        area = cv2.contourArea(c)
        x, y, ww, hh = cv2.boundingRect(c)
        if area < 200:
            continue
        elongation = max(ww, hh) / max(1, min(ww, hh))
        pts = c.reshape(-1, 2).astype(np.float32)
        mean, eig = cv2.PCACompute(pts, mean=None, maxComponents=1)
        proj = (pts - mean) @ eig[0]
        i_min = int(np.argmin(proj)); i_max = int(np.argmax(proj))
        p0 = pts[i_min]; p1 = pts[i_max]
        d0 = np.hypot(p0[0]-target[0], p0[1]-target[1])
        d1 = np.hypot(p1[0]-target[0], p1[1]-target[1])
        tip = p0 if d0 < d1 else p1
        tail = p1 if d0 < d1 else p0
        length = float(np.linalg.norm(p1 - p0))
        tail_anchor = edge_anchor_score(tail, w, h, ROD_EDGE_MARGIN_PX)
        tip_dist = min(d0, d1)
        passes_area = ROD_MIN_AREA <= area <= ROD_MAX_AREA
        passes_elong = elongation >= ROD_MIN_ELONGATION
        passes_len = length >= ROD_MIN_LENGTH_PX
        passes_anchor = tail_anchor > 0
        print(f"  c{i}: area={area:.0f} bbox=({x},{y},{ww},{hh}) elong={elongation:.1f} length={length:.0f}  tip=({tip[0]:.0f},{tip[1]:.0f}) dist={tip_dist:.0f}  tail=({tail[0]:.0f},{tail[1]:.0f}) anchor={tail_anchor:.2f}  passes: area={passes_area} elong={passes_elong} len={passes_len} anchor={passes_anchor}")


if __name__ == "__main__":
    main()
