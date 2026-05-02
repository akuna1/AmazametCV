"""Locate a circular sonotrode-table feature once per process scene and lock.

The sonotrode vibrates at ~20 kHz, far above the optical Nyquist of a 24/25
fps camera, so its visible bulk position is essentially static within a
single uninterrupted process scene. Hough is too noisy to run every frame —
in earlier runs the same physical disc was found at radii ranging 189–326
within 30 frames. Instead we accumulate Hough hits over the first frames
and lock the median, keeping that lock until a scene cut clears it.
"""
from __future__ import annotations

from collections import deque

import cv2
import numpy as np

from results import DiscInfo


class DiscDetector:
    def __init__(
        self,
        downsample: int = 2,
        warmup_frames: int = 8,
    ) -> None:
        self.downsample = downsample
        self.warmup_frames = warmup_frames
        self._warmup_hits: deque[tuple[int, int, int]] = deque()
        self.last: DiscInfo | None = None

    def detect(
        self,
        content_frame: np.ndarray,
        crop_offset: tuple[int, int],
        full_shape: tuple[int, int],
    ) -> DiscInfo:
        if self.last is not None and self.last.found:
            return self.last

        hit = self._hough_once(content_frame)
        crop_x, crop_y = crop_offset
        full_h, full_w = full_shape

        if hit is None:
            return self._fallback(content_frame, crop_offset, full_shape)

        hx, hy, hr = hit
        center_x = int(hx) + crop_x
        center_y = int(hy) + crop_y
        radius = int(hr)
        self._warmup_hits.append((center_x, center_y, radius))

        if len(self._warmup_hits) < self.warmup_frames:
            # Provisional answer while we collect more hits, but do not lock.
            return DiscInfo(
                found=True,
                center_x=center_x,
                center_y=center_y,
                radius=radius,
                bbox=self._bbox(center_x, center_y, radius, full_w, full_h),
            )

        cx = int(np.median([h[0] for h in self._warmup_hits]))
        cy = int(np.median([h[1] for h in self._warmup_hits]))
        cr = int(np.median([h[2] for h in self._warmup_hits]))
        info = DiscInfo(
            found=True,
            center_x=cx,
            center_y=cy,
            radius=cr,
            bbox=self._bbox(cx, cy, cr, full_w, full_h),
        )
        self.last = info  # locked
        return info

    def _hough_once(self, content_frame: np.ndarray) -> tuple[float, float, float] | None:
        h, w = content_frame.shape[:2]
        small = cv2.resize(
            content_frame,
            (max(1, w // self.downsample), max(1, h // self.downsample)),
            interpolation=cv2.INTER_AREA,
        )
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (9, 9), 2)
        small_h, small_w = gray.shape[:2]
        min_r = int(min(small_h, small_w) * 0.18)
        max_r = int(min(small_h, small_w) * 0.55)

        for params in (
            {"param1": 70, "param2": 35},
            {"param1": 50, "param2": 25},
        ):
            circles = cv2.HoughCircles(
                gray,
                cv2.HOUGH_GRADIENT,
                dp=1.2,
                minDist=max_r,
                minRadius=min_r,
                maxRadius=max_r,
                **params,
            )
            if circles is not None and len(circles) > 0:
                x, y, r = circles[0][0]
                return (
                    float(x) * self.downsample,
                    float(y) * self.downsample,
                    float(r) * self.downsample,
                )
        return None

    def _fallback(
        self,
        content_frame: np.ndarray,
        crop_offset: tuple[int, int],
        full_shape: tuple[int, int],
    ) -> DiscInfo:
        if self.last is not None and self.last.found:
            return self.last
        crop_x, crop_y = crop_offset
        full_h, full_w = full_shape
        ch, cw = content_frame.shape[:2]
        return DiscInfo(
            found=False,
            center_x=crop_x + cw // 2,
            center_y=crop_y + ch // 2,
            radius=int(min(ch, cw) * 0.45),
            bbox=None,
        )

    @staticmethod
    def _bbox(cx: int, cy: int, r: int, frame_w: int, frame_h: int) -> tuple[int, int, int, int]:
        margin = int(r * 1.4)
        x = max(0, cx - margin)
        y = max(0, cy - margin)
        right = min(frame_w, cx + margin)
        bottom = min(frame_h, cy + margin)
        return (x, y, right - x, bottom - y)

    def reset(self) -> None:
        self.last = None
        self._warmup_hits.clear()
