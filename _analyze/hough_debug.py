"""Debug Hough on SonotrodCropped + visualize chosen circles."""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import CONTENT_CROP_BOTTOM, CONTENT_CROP_TOP


def probe(video: str, indices: list[int], param_sets: list[dict]) -> None:
    cap = cv2.VideoCapture(str(ROOT / video))
    print(f"\n=== {video} ===")
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            continue
        h, w = frame.shape[:2]
        top = int(h * CONTENT_CROP_TOP)
        bottom = h - int(h * CONTENT_CROP_BOTTOM)
        content = frame[top:bottom]
        ch, cw = content.shape[:2]

        small = cv2.resize(content, (cw // 2, ch // 2), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (9, 9), 2)

        for params in param_sets:
            circles = cv2.HoughCircles(
                gray, cv2.HOUGH_GRADIENT, dp=params["dp"], minDist=params["minDist"],
                param1=params["param1"], param2=params["param2"],
                minRadius=params["minR"], maxRadius=params["maxR"],
            )
            n = 0 if circles is None else len(circles[0])
            sample = "-" if circles is None else (
                f"({int(circles[0][0][0]*2)},{int(circles[0][0][1]*2)+top}) r={int(circles[0][0][2]*2)}"
            )
            print(f"f{idx:>4}  {params}  n={n}  first={sample}")
    cap.release()


def main() -> None:
    base_min = lambda dim: int(dim * 0.18)
    base_max = lambda dim: int(dim * 0.55)
    param_sets = [
        {"dp": 1.2, "minDist": 200, "param1": 80, "param2": 40, "minR": base_min(540), "maxR": base_max(540)},
        {"dp": 1.2, "minDist": 200, "param1": 60, "param2": 30, "minR": base_min(540), "maxR": base_max(540)},
        {"dp": 1.2, "minDist": 200, "param1": 50, "param2": 25, "minR": base_min(540), "maxR": base_max(540)},
        {"dp": 1.5, "minDist": 200, "param1": 60, "param2": 30, "minR": int(540*0.10), "maxR": base_max(540)},
        {"dp": 1.0, "minDist": 200, "param1": 50, "param2": 22, "minR": int(540*0.12), "maxR": base_max(540)},
    ]

    probe("SonotrodCropped.mp4", [80, 150, 250, 350], param_sets)
    probe("outputRP.mp4", [200, 300, 700, 900], param_sets)


if __name__ == "__main__":
    main()
