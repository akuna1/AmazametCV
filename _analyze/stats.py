"""Per-frame brightness distribution stats to inform adaptive thresholds."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def analyze(path: Path, n: int = 40) -> None:
    cap = cv2.VideoCapture(str(path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        return
    print(f"\n=== {path.name} ===  (frames={total})")
    print(f"{'idx':>5} | {'mean':>5} {'p50':>4} {'p90':>4} {'p99':>4} {'p99.5':>5} {'max':>4} | colorlike")

    indices = np.linspace(0, total - 1, n).astype(int)
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if not ok:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        b, g, r = cv2.split(frame)
        # 'colorlike' = how strongly non-grayscale the frame is
        chroma = float(np.mean(np.abs(b.astype(np.int16) - g.astype(np.int16)) +
                               np.abs(g.astype(np.int16) - r.astype(np.int16))))
        p50, p90, p99, p995, p_max = np.percentile(gray, [50, 90, 99, 99.5, 100])
        print(
            f"{int(idx):>5} | "
            f"{gray.mean():5.1f} {int(p50):>4} {int(p90):>4} {int(p99):>4} "
            f"{int(p995):>5} {int(p_max):>4} | {chroma:5.2f}"
        )
    cap.release()


if __name__ == "__main__":
    analyze(ROOT / "SonotrodCropped.mp4", n=20)
    analyze(ROOT / "outputRP.mp4", n=30)
