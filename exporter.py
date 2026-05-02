"""JSONL exporter: one record per frame, the actual servo-loop data feed."""
from __future__ import annotations

import json
from pathlib import Path
from typing import IO

from results import FrameAnalysisResult


class JsonlExporter:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh: IO[str] | None = self.path.open("w", encoding="utf-8")

    def write(self, result: FrameAnalysisResult) -> None:
        if self._fh is None:
            return
        self._fh.write(json.dumps(_record(result)) + "\n")

    def close(self) -> None:
        if self._fh is not None:
            self._fh.flush()
            self._fh.close()
            self._fh = None

    def __enter__(self) -> "JsonlExporter":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()


def _record(result: FrameAnalysisResult) -> dict:
    melt = result.regions.get("molten_metal")
    rod = result.regions.get("rod")
    particles = result.regions.get("particles")
    droplets = result.regions.get("solidified_droplets")

    return {
        "frame": result.frame_index,
        "t_ms": round(float(result.timestamp_ms), 3),
        "scene": {
            "type": result.scene.type,
            "chroma": round(result.scene.chroma, 2),
            "median_gray": result.scene.median_gray,
            "p99_gray": result.scene.p99_gray,
            "is_process": result.scene.is_process,
        },
        "disc": {
            "found": result.disc.found,
            "x": result.disc.center_x,
            "y": result.disc.center_y,
            "r": result.disc.radius,
        },
        "melt": _point_payload(melt, with_area=True, with_angle=True),
        "rod": _point_payload(rod, with_angle=True, extra=_rod_extras(rod)),
        "particles": {
            "count": _meta(particles, "count", 0),
            "warmup": _meta(particles, "warmup", False),
            "area": _area(particles),
        },
        "droplets": {
            "count": _meta(droplets, "count", 0),
            "area": _area(droplets),
        },
    }


def _point_payload(region, *, with_area: bool = False, with_angle: bool = False, extra: dict | None = None) -> dict:
    if region is None:
        return {"detected": False}
    detected = region.centroid_x is not None
    payload: dict = {
        "detected": detected,
        "x": region.centroid_x,
        "y": region.centroid_y,
        "x_ema": _round_or_none(region.centroid_x_smoothed),
        "y_ema": _round_or_none(region.centroid_y_smoothed),
    }
    if with_area:
        payload["area"] = round(float(region.area), 1)
    if with_angle:
        payload["angle_deg"] = _round_or_none(region.angle_deg)
    if extra:
        payload.update(extra)
    return payload


def _rod_extras(rod) -> dict:
    if rod is None:
        return {}
    return {
        "length_px": round(float(rod.metadata.get("length_px", 0.0)), 1),
        "tail_x": rod.metadata.get("tail_x"),
        "tail_y": rod.metadata.get("tail_y"),
    }


def _round_or_none(value):
    if value is None:
        return None
    return round(float(value), 2)


def _meta(region, key, default):
    if region is None:
        return default
    return region.metadata.get(key, default)


def _area(region) -> float:
    if region is None:
        return 0.0
    return round(float(region.area), 1)
