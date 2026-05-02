"""Probe scene + disc detection on the actual problem frames."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent

import sys
sys.path.insert(0, str(ROOT))

from scene_classifier import SceneClassifier
from detectors.disc_detector import DiscDetector


def main() -> None:
    cap = cv2.VideoCapture(str(ROOT / "outputRP.mp4"))
    classifier = SceneClassifier()
    disc_det = DiscDetector()

    for idx in [50, 100, 200, 280, 285, 295, 300, 700, 800, 900, 1000, 1200, 1300]:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            continue
        scene = classifier.classify(frame)
        disc_det.last = None  # reset to see fresh detection per probe
        disc = disc_det.detect(frame)
        print(
            f"f{idx:>4}  scene={scene.type:18s} chroma={scene.chroma:5.2f} "
            f"p99={scene.p99_gray:>3} med={scene.median_gray:>3}  "
            f"disc found={disc.found} c=({disc.center_x},{disc.center_y}) r={disc.radius}"
        )
    cap.release()


if __name__ == "__main__":
    main()
