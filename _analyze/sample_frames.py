"""Quick utility to dump representative frames + simple stats from both videos.

Run from project root:
    python _analyze/sample_frames.py
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "_analyze" / "frames"
OUT.mkdir(parents=True, exist_ok=True)


def sample_video(path: Path, n: int = 6) -> None:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        print(f"Could not open: {path}")
        return

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"\n=== {path.name} ===")
    print(f"  size={w}x{h} fps={fps:.2f} frames={total} duration={total/max(fps,1e-6):.1f}s")

    if total <= 0:
        print("  no frames")
        cap.release()
        return

    indices = np.linspace(0, total - 1, n).astype(int)
    stem = path.stem
    for i, idx in enumerate(indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if not ok:
            continue
        out_path = OUT / f"{stem}_{i:02d}_f{int(idx):06d}.png"
        cv2.imwrite(str(out_path), frame)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        h_ch, s_ch, v_ch = cv2.split(hsv)
        b_ch, g_ch, r_ch = cv2.split(frame)
        print(
            f"  frame {int(idx):>5}: "
            f"V mean={v_ch.mean():5.1f} max={int(v_ch.max())} "
            f"S mean={s_ch.mean():5.1f} "
            f"B/G/R mean=({b_ch.mean():.0f},{g_ch.mean():.0f},{r_ch.mean():.0f}) "
            f"-> {out_path.name}"
        )
    cap.release()


def main() -> None:
    for name in ("SonotrodCropped.mp4", "outputRP.mp4"):
        sample_video(ROOT / name, n=6)


if __name__ == "__main__":
    main()
