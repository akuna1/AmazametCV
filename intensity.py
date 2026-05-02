"""Unified scalar 'heat intensity' image used by every detector.

Both videos contain three visually different scene types: a monochrome
grayscale block, an orange/yellow thermal-IR colormap, and a plasma-melt
block with greenish plume. We map all of them to a single uint8 channel so
that downstream rule-based detectors do not need separate code paths.

`max(R, G, B)` is the right choice for this:
- monochrome (R≈G≈B): returns ≈ gray
- thermal (red→yellow→white = increasing R then G): returns the dominant
  warm channel, which mirrors temperature
- plasma (green/blue plume on warm core): returns the brightest channel,
  treating both the plume and the hot core as 'high intensity'
"""
from __future__ import annotations

import cv2
import numpy as np


def heat_intensity(frame: np.ndarray) -> np.ndarray:
    if frame.ndim == 2:
        return frame
    return np.max(frame, axis=2).astype(np.uint8)


def smoothed_intensity(frame: np.ndarray, kernel: tuple[int, int] = (5, 5)) -> np.ndarray:
    return cv2.GaussianBlur(heat_intensity(frame), kernel, 0)
