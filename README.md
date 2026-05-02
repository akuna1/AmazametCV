# Metal Process Detection — AMAZAMET rePowder feasibility study

OpenCV pipeline for analyzing AMAZAMET rePowder ultrasonic-atomization
footage. Per frame the pipeline classifies the scene, computes a unified
heat-intensity channel, and runs adaptive rule-based detectors for the rod,
melt pool, sonotrode (vibrating table), flare, particles (powder spray)
and solidified metal. Output is both an OpenCV dashboard and a JSONL
stream of per-frame measurements suitable for driving a downstream servo
control loop.

## Process model

```
              titanium rod (fed in / hung from above)
                            │
                            ▼
                          flare ────► melts the rod tip
                            │
                            ▼
                       molten metal
                            │
                            ▼  (sits on)
            ┌──────── sonotrode ────────┐    ◄── 20 kHz vibration
            │      (metal table)         │
            └────────────────────────────┘
                  │            │
        powder ───┘            └─── solidified metal
        (sprays out)               (only when the flare loses
                                    contact with the rod and
                                    metal cools without atomizing)
```

The rod is *not always present* — sometimes it has been fully consumed
between feeds.

## Pipeline at a glance

```
frame ──► content_crop (strips on-screen overlays only)
       │
       ├─► SceneClassifier
       │     grayscale_process | thermal_color | plasma_color
       │     | talking_head | dark | unknown
       │     (the first three are treated as is_process=True)
       │
       └─► (only if is_process)
              heat_intensity()  →  one uint8 channel that works for grayscale,
                                   thermal-IR colormap and plasma scenes alike
              DiscDetector       (Hough; warmup-then-lock per scene)
              FlareDetector      (intensity ≥ p99.5 + plasma HSV plume)
              MoltenMetalDetector(largest bright blob near the disc anchor;
                                  EMA-smoothed; outlier-gated)
              SonotrodeDetector  (rectangular table region anchored on the
                                  disc or melt; slowly EMA-smoothed)
              RodDetector        (bright tip + PCA axis; tip near melt and
                                  above it; tail must reach upper portion)
              ParticleDetector   (motion residual vs. rolling median —
                                  separates flying powder from static texture)
              SolidifiedDropletDetector  (warm-gray, *static*, on the table,
                                          outside the active pool)
```

All six detector keys (`rod`, `sonotrode`, `flare`, `particles`,
`molten_metal`, `solidified_droplets`) appear in the output for every frame;
on non-process frames their masks are empty and the JSONL `detected` flags
are `false`.

The pipeline runs on the **full frame** — there is no ROI/zoom crop. The
only crop applied removes ~4% from the top and ~12% from the bottom so
on-screen overlays (`outputRP.mp4` has timestamp + subtitle bars) do not
contaminate scene classification or disc Hough.

## Project structure

```text
.
├── config.py                  # all tunables (adaptive thresholds, EMA alphas)
├── pipeline.py                # scene gate + intensity + detector orchestration
├── scene_classifier.py        # whole-frame chroma + brightness gate
├── intensity.py               # max(R,G,B) heat channel for all scene types
├── tracker.py                 # EmaTracker + FrameHistory
├── exporter.py                # JSONL writer
├── results.py                 # SceneInfo, DiscInfo, RegionResult, FrameAnalysisResult
├── detectors/
│   ├── disc_detector.py
│   ├── flare_detector.py
│   ├── molten_detector.py
│   ├── particle_detector.py
│   ├── rod_detector.py
│   ├── solidified_droplet_detector.py
│   └── sonotrode_detector.py
├── main.py
├── download_video.py
├── extract_frame.py
├── video_reader.py
├── utils.py
├── _analyze/
│   ├── feasibility.py         # JSONL → detection rates + centroid stability
│   ├── sample_frames.py       # dump representative frames + per-frame stats
│   ├── stats.py               # per-frame intensity percentiles
│   ├── save_annotated.py      # render annotated PNGs at chosen indices
│   └── ...
├── requirements.txt
└── README.md
```

## Install

```bash
python -m venv .venv
# PowerShell:
.\.venv\Scripts\Activate.ps1
# bash:
source .venv/bin/activate

pip install -r requirements.txt
```

## Default input

`config.INPUT_PATH = "outputRP.mp4"`. Either bundled clip
(`outputRP.mp4`, `SonotrodCropped.mp4`) works without extra downloads.

## Run

```bash
# Live dashboard.
python main.py

# Headless run that produces a feasibility-ready data stream.
python main.py --input outputRP.mp4 --no-display \
               --export-jsonl runs/outputRP.jsonl

# Skip an intro / cap the run length.
python main.py --input SonotrodCropped.mp4 --no-display \
               --start-frame 80 --max-frames 200 \
               --export-jsonl runs/sonotrod_clip.jsonl

# Optional: keep all per-frame mask PNGs (slow, fills disk).
python main.py --input outputRP.mp4 --save-debug-masks
```

After a run, summarize the JSONL:

```bash
python _analyze/feasibility.py runs/outputRP.jsonl
```

## CLI flags

| Flag | Default | Purpose |
|---|---|---|
| `--input PATH` | `config.INPUT_PATH` | Image or video file |
| `--no-display` | off | Skip OpenCV windows (use for headless / batch) |
| `--export-jsonl PATH` | none | Stream per-frame measurements to JSONL |
| `--save-debug-masks` | off | Write detector masks as PNGs (legacy; expensive) |
| `--start-frame N` | 0 | Seek before processing |
| `--max-frames N` | unbounded | Stop after N processed frames |
| `--trackbars` | off | Legacy HSV trackbar window (no-op for the new pipeline) |

## OpenCV windows

When display is enabled:

- **Final Contour** — full original frame with: red contour on the molten
  pool, yellow dot for the EMA centroid, green bbox, orange line + dot for
  the rod axis and EMA tip, pink flare boundaries, green dots for moving
  powder particles, light-purple solidified residue, and a thin teal
  rectangle for the sonotrode (vibrating table) region. Scene label in
  cyan top-left.
- **Detector Dashboard** — labeled grid of `Original Frame`, `Final
  Contour`, `Rod`, `Sonotrode`, `Flare`, `Particles`, `Molten Metal`,
  `Solidified Droplets`.
- **Player** — playback status with a frame slider.

There is **no blue ROI rectangle** anymore — the pipeline runs on the full
frame.

### Controls

- `space` — play / pause
- `q` — quit

## JSONL schema

One record per processed frame:

```jsonc
{
  "frame": 587,
  "t_ms": 24458.333,
  "scene": {
    "type": "grayscale_process",  // grayscale_process | thermal_color
                                  // | plasma_color | talking_head | dark | unknown
    "chroma": 3.71,
    "median_gray": 50,
    "p99_gray": 240,
    "is_process": true            // grayscale_process / thermal_color / plasma_color
  },
  "disc": { "found": true, "x": 953, "y": 540, "r": 320 },

  "melt": {
    "detected": true,
    "x": 968, "y": 471,             // raw centroid (full-frame coords)
    "x_ema": 970.4, "y_ema": 472.1, // outlier-gated EMA, the servo-control input
    "area": 47120.0,
    "angle_deg": 41.3
  },

  "rod": {
    "detected": true,
    "x": 760, "y": 320,             // tip = endpoint nearest the melt
    "x_ema": 762.5, "y_ema": 318.8,
    "angle_deg": 12.4,
    "length_px": 412.0,
    "tail_x": 410, "tail_y": 248    // tail = endpoint away from melt
  },

  "particles": { "count": 17, "warmup": false, "area": 234.0 },
  "droplets":  { "count": 6, "area": 1840.0 }
}
```

`x_ema` / `y_ema` are stored in **global frame coordinates** by the
trackers so the smoothed traces survive scene cuts and intensity changes;
they are the values you want for closed-loop control.

## Detector notes

### `scene_classifier.py`
Cheap whole-frame test on the chroma + brightness percentiles of a
downsampled copy. The three real-process classes (`grayscale_process`,
`thermal_color`, `plasma_color`) all flip `is_process=True`; everything
else (talking head intros, transitions, near-black frames) is gated out.

### `intensity.py`
`max(R, G, B)` per pixel. For a monochrome input this collapses to the
gray channel; for the orange/yellow thermal-IR colormap it tracks the
warmest channel (which mirrors temperature); for the plasma scene with a
green/blue plume on a warm core it tracks whichever channel is dominant.
This unifies the three modalities into one detector code path.

### `disc_detector.py`
Two-pass HoughCircles on the cropped content area. Hits are accumulated
for the first ~8 frames of each process scene and **the median is locked**
for the rest of the scene — the sonotrode vibrates at 20 kHz which is far
above the optical Nyquist of a 24/25 fps camera, so the disc's visible
bulk position does not actually translate, and Hough alone returns radii
varying ±60 px on the same physical disc.

### `flare_detector.py`
Adaptive saturation threshold (`max(220, p99.5 − 5)`) on the unified
intensity. In `plasma_color` scenes we also OR in a HSV range that catches
the green/blue plasma plume.

### `molten_detector.py`
Adaptive bright threshold (`max(180, p95)`), distance-to-disc penalty,
**temporal-continuity penalty** that prefers blobs near the previous EMA
position, and an outlier gate (`MELT_MAX_JUMP_PX = 180 px`). Fits an
ellipse so `angle_deg` is reported for downstream pose tracking.

### `sonotrode_detector.py`
The sonotrode is the *vibrating metal table* on which the molten pool
sits. We anchor a rectangular region either on the disc (when found) or
on the melt-pool bbox, then EMA-smooth across frames so the visible
position is steady. The 20 kHz vibration shows up as small-grain motion
blur on the table surface, which the static-residual gate of the
solidified-droplet detector uses to reject "moving" pixels.

### `rod_detector.py`
Bright-pixel candidate from a percentile-anchored intensity floor (so
both saturated rods in `outputRP` and medium-gray rods in
`SonotrodCropped` survive), with the melt pool dilated and excluded but
only by 9×9 (so the rod's bright tip near the pool is kept). Each
candidate must have:

- length ≥ `ROD_MIN_LENGTH_PX` (60 px),
- elongation ≥ `ROD_MIN_ELONGATION` (2.0),
- tip within `1.4 × disc.radius` of the melt centroid,
- tip not far below the melt (rods feed in from above),
- tail above the tip in the frame (`tail.y < tip.y`).

A bonus is added for tails near a frame edge, but it is not required —
SonotrodCropped's rod enters from the inner bowl rim, several hundred
pixels inside the frame edge.

### `particle_detector.py`
Motion-only: `intensity − rolling_median > T`. Powder leaves the pool
fast, so each particle appears at a given pixel for ~1 frame and pops
against the temporal median. Brightness alone (the previous design)
cannot distinguish flying powder from static disc reflections, which is
why this branch has no absolute-brightness clause. With the ROI crop
removed, the median window finally has a stable shape across frames and
the residual no longer resets every frame.

### `solidified_droplet_detector.py`
Warm-gray band restricted to the sonotrode region, with the active melt
dilated and subtracted, plus a *static-only* gate against the rolling
median (moving pixels are particles, not droplets). Solid metal only
appears when the flare loses contact with the rod and the melt cools
without atomizing.

## Configuration cheat sheet

All knobs live in [config.py](config.py). The ones most likely to need
re-tuning per camera setup:

- `CONTENT_CROP_TOP / BOTTOM` — crop on-screen overlays before classifying.
- `FLARE_PERCENTILE`, `MELT_PERCENTILE` — adaptive brightness anchors.
- `ROD_BAND_LOW_PERCENTILE` — intensity floor for the rod search.
- `ROD_MIN_LENGTH_PX`, `ROD_MIN_ELONGATION`, `ROD_EDGE_MARGIN_PX` — rod
  shape constraints.
- `MELT_TRACKER_ALPHA`, `ROD_TRACKER_ALPHA` — EMA smoothness vs. lag.
- `MELT_MAX_JUMP_PX` — outlier gate for the melt EMA.
- `PARTICLE_MOTION_THRESHOLD`, `PARTICLE_MIN_AREA / MAX_AREA` —
  sensitivity of the motion-difference particle filter.
- `HISTORY_WINDOW` — how many frames the rolling median averages over.
- `SAVE_MASK_OUTPUT` — defaults to `False`; legacy mode dumped 8 PNGs per
  frame.

## Feasibility numbers from the bundled videos

| Metric | `outputRP.mp4` | `SonotrodCropped.mp4` |
|---|---:|---:|
| Total frames | 1470 | 392 |
| Process frames (gate, incl. thermal) | 1138 (77.4%) | 390 (99.5%) |
| Disc found in process | 99.9% | 99.5% |
| Melt detected in process | 100% | 100% |
| Rod tip detected in process | 42.5% | 19.7% |
| Particles avg / max per frame | 137 / 871 | 146 / 443 |
| Droplets avg / max per frame | 8.7 / 48 | 5.2 / 56 |
| Best-run melt EMA std | x ≈ 53 px / y ≈ 27 px | x ≈ 64 px / y ≈ 56 px |

Rod detection is *not expected* to hit 100% on either clip:

- In SonotrodCropped the rod is fully consumed for stretches and the
  feeder pauses between drops.
- In outputRP the rod is hung from above and only present in some scenes.

What this says about a closed-loop servo:

- **Scene + disc + melt detection are reliable enough** that the
  perception layer is not the bottleneck.
- **Particle detection went from zero to ~150/frame** once the ROI crop
  was removed (the rolling median needs a stable shape).
- **Rod tip is now usable** for control during the periods when the rod
  is actually present, but it remains the noisiest measurement.
- **Melt centroid jitters O(50 px) at 1080p**, part real motion of the
  pool and part rule-based detector noise. For control you'd want either
  a Kalman prediction step over the EMA or ML-based tracking.

## Suggested next steps

1. **Replace the rod-band rule with an ML detector.** A small YOLOv8-nano
   trained on a few hundred labeled frames will cover the "rod is partly
   consumed / fully obscured by flare" cases this pipeline misses.
2. **Add a Kalman filter** in `tracker.py` next to `EmaTracker`. The melt
   pool's motion is approximately constant-velocity over short windows
   and a 2-state filter (position + velocity) will both smooth and
   predict through occlusions.
3. **Decouple measurement from control rate.** Native 24/25 fps is too
   slow for a high-bandwidth servo loop; the detection pipeline can feed
   a higher-rate predictor that interpolates between detections.
4. **Pair the camera with an encoder on the rod feeder.** Optical melt
   tracking alone is unlikely to beat ~50 px (a few mm at typical zoom).
   Encoder feedback on rod feed + camera as coarse tracker / safety check
   is the standard layout.

## Frame extraction utility

```bash
python extract_frame.py 12.5 --video outputRP.mp4
python extract_frame.py 12.5 --video outputRP.mp4 --show
```

## Git notes

Generated folders are gitignored:

- `.venv/`
- `__pycache__/`
- `debug_masks/`
- `saved_frames/`
- `extracted_frames/`
- `downloads/`
- `_analyze/frames/`, `_analyze/annotated/`, `_analyze/*.jsonl`, `runs/`
