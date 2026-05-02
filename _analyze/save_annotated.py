"""Save annotated frames from a few representative indices in each video."""
from __future__ import annotations

import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pipeline import DetectionPipeline


def dump(video: str, indices: list[int]) -> None:
    cap = cv2.VideoCapture(str(ROOT / video))
    pipeline = DetectionPipeline()
    out_dir = ROOT / "_analyze" / "annotated"
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(video).stem

    # Warm the rolling history + lock the disc by walking up to each target.
    target_set = set(indices)
    max_idx = max(indices)

    for idx in range(max_idx + 1):
        ok, frame = cap.read()
        if not ok:
            break
        result = pipeline.analyze(frame, frame_index=idx, timestamp_ms=0.0)
        if idx in target_set:
            path = out_dir / f"{stem}_{idx:06d}.png"
            cv2.imwrite(str(path), result.annotated_frame)
            print(f"saved {path.name}  scene={result.scene.type}  rod_detected={result.regions['rod'].centroid_x is not None}  particles={result.regions['particles'].metadata.get('count',0)}")
    cap.release()


def main() -> None:
    dump("SonotrodCropped.mp4", [60, 100, 200, 300, 360])
    dump("outputRP.mp4", [200, 300, 500, 600, 900, 1240])


if __name__ == "__main__":
    main()
