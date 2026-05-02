"""Coarse per-frame scene classifier.

Both videos contain non-process material (talking heads, transitions, dark
intros, false-color thermal blocks). Running metallurgical detectors on those
frames produces meaningless centroids. This classifier gates the heavy
detectors using cheap whole-frame statistics computed on the *content* area
after on-screen overlays have been cropped out.
"""
from __future__ import annotations

import cv2
import numpy as np

from results import SceneInfo


SCENE_DARK = "dark"
SCENE_TALKING_HEAD = "talking_head"
SCENE_THERMAL_COLOR = "thermal_color"
SCENE_PLASMA_COLOR = "plasma_color"
SCENE_GRAYSCALE_PROCESS = "grayscale_process"
SCENE_UNKNOWN = "unknown"


class SceneClassifier:
    def __init__(self, chroma_sample_size: tuple[int, int] = (480, 270)) -> None:
        # Chroma is approximate so we can downsample for speed; the brightness
        # percentiles run on the full content frame so a small bright pool is
        # not smoothed away.
        self.chroma_sample_size = chroma_sample_size

    def classify(self, content_frame: np.ndarray) -> SceneInfo:
        gray = cv2.cvtColor(content_frame, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(content_frame, self.chroma_sample_size, interpolation=cv2.INTER_AREA)
        b, g, r = cv2.split(small)
        chroma = float(
            np.mean(
                np.abs(b.astype(np.int16) - g.astype(np.int16))
                + np.abs(g.astype(np.int16) - r.astype(np.int16))
            )
        )
        median = int(np.median(gray))
        p99 = int(np.percentile(gray, 99))

        if p99 < 30:
            stype = SCENE_DARK
        elif chroma > 30 and p99 >= 240:
            stype = SCENE_PLASMA_COLOR
        elif chroma > 30:
            stype = SCENE_THERMAL_COLOR
        elif chroma > 12:
            stype = SCENE_TALKING_HEAD
        elif p99 >= 200:
            stype = SCENE_GRAYSCALE_PROCESS
        else:
            stype = SCENE_UNKNOWN

        return SceneInfo(
            type=stype,
            chroma=chroma,
            median_gray=median,
            p99_gray=p99,
            # Thermal IR is a real process scene — same physical setup viewed
            # through a different camera. The detectors run on a unified heat
            # intensity channel so they work across all three modalities.
            is_process=stype in {SCENE_GRAYSCALE_PROCESS, SCENE_PLASMA_COLOR, SCENE_THERMAL_COLOR},
        )
