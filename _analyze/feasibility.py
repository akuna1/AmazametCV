"""Summarize a JSONL run: per-scene detection rates and centroid stability.

This is the actual "is servo control feasible?" deliverable. It tells you
how often each object is detected and how much the smoothed centroid jitters
inside each contiguous run of process frames.
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, stdev


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def scene_rates(records: list[dict]) -> None:
    counts = Counter(r["scene"]["type"] for r in records)
    total = len(records)
    print("Scene distribution:")
    for stype, c in counts.most_common():
        print(f"  {stype:>20s}  {c:>5d}  ({100.0*c/total:5.1f}%)")


def detection_rates(records: list[dict]) -> None:
    process = [r for r in records if r["scene"]["is_process"]]
    if not process:
        print("\nNo process frames in JSONL.")
        return

    melt_hits = sum(1 for r in process if r["melt"]["detected"])
    rod_hits = sum(1 for r in process if r["rod"]["detected"])
    disc_hits = sum(1 for r in process if r["disc"]["found"])

    n = len(process)
    print(f"\nProcess frames: {n}")
    print(f"  disc found        {disc_hits:>5d} / {n}  ({100.0*disc_hits/n:5.1f}%)")
    print(f"  melt detected     {melt_hits:>5d} / {n}  ({100.0*melt_hits/n:5.1f}%)")
    print(f"  rod tip detected  {rod_hits:>5d} / {n}  ({100.0*rod_hits/n:5.1f}%)")


def stability(records: list[dict]) -> None:
    """Std-dev of EMA-smoothed melt centroid inside each contiguous process run."""
    runs: list[list[dict]] = []
    current: list[dict] = []
    for r in records:
        if r["scene"]["is_process"]:
            current.append(r)
        elif current:
            runs.append(current)
            current = []
    if current:
        runs.append(current)

    if not runs:
        return

    print("\nPer-process-run melt centroid stability (EMA px):")
    print(f"  {'frames':>6}  {'len':>4}  {'x_std':>6}  {'y_std':>6}  {'x_mean':>7}  {'y_mean':>7}")
    for run in runs:
        xs = [r["melt"]["x_ema"] for r in run if r["melt"]["x_ema"] is not None]
        ys = [r["melt"]["y_ema"] for r in run if r["melt"]["y_ema"] is not None]
        if len(xs) < 5:
            continue
        first = run[0]["frame"]
        x_sd = stdev(xs)
        y_sd = stdev(ys)
        print(
            f"  {first:>6}  {len(run):>4}  {x_sd:>6.2f}  {y_sd:>6.2f}  "
            f"{mean(xs):>7.1f}  {mean(ys):>7.1f}"
        )


def particle_summary(records: list[dict]) -> None:
    process = [r for r in records if r["scene"]["is_process"]]
    if not process:
        return
    counts = [r["particles"]["count"] for r in process]
    droplets = [r["droplets"]["count"] for r in process]
    print("\nParticles / droplets across process frames:")
    print(f"  particles count: mean={mean(counts):.1f} max={max(counts)} med={sorted(counts)[len(counts)//2]}")
    print(f"  droplets  count: mean={mean(droplets):.1f} max={max(droplets)}")


def main() -> None:
    if len(sys.argv) < 2:
        print("usage: feasibility.py path/to/run.jsonl", file=sys.stderr)
        sys.exit(1)
    path = Path(sys.argv[1])
    records = load(path)
    print(f"Loaded {len(records)} records from {path}")
    scene_rates(records)
    detection_rates(records)
    stability(records)
    particle_summary(records)


if __name__ == "__main__":
    main()
