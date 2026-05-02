from pathlib import Path


# Default input can be either a video file or a single image.
INPUT_PATH = "outputRP.mp4"

# Fallback ROI used only if disc auto-detection fails before the first
# successful detection. Format: (x, y, width, height).
ROI = (420, 140, 900, 620)

# Resize target for display only. Set to None to keep original size.
DISPLAY_RESIZE_TO = (960, 540)

# Strip on-screen overlays before scene classification + disc detection.
# outputRP.mp4 has a header timestamp and a footer subtitle/logo bar;
# SonotrodCropped.mp4 has neither but loses nothing useful by cropping.
CONTENT_CROP_TOP = 0.04
CONTENT_CROP_BOTTOM = 0.12
CONTENT_CROP_LEFT = 0.0
CONTENT_CROP_RIGHT = 0.0

# Per-frame adaptive thresholds. The melt pool saturates near 255 every
# process frame, so we use percentiles of the ROI rather than absolute values.
FLARE_PERCENTILE = 99.5
MELT_PERCENTILE = 95
MELT_MIN_AREA = 200
MELT_DISTANCE_PENALTY = 5.0  # weight on px-distance from disc center when scoring melt candidates
MELT_MAX_JUMP_PX = 180       # outlier gate: reject raw centroids further than this from previous EMA

# Blur reduces small flicker and sensor noise before thresholding.
GAUSSIAN_KERNEL_SIZE = (5, 5)

# Morphology cleans up binary masks after thresholding.
MORPH_KERNEL_SIZE = (5, 5)
APPLY_MORPH_OPEN = True
APPLY_MORPH_CLOSE = True

# Smooth the winning melt contour to reduce jagged edges.
USE_CONVEX_HULL = True

# Particle filtering. Particles are bright transients found by motion against
# a rolling-median baseline. Lower threshold + wider area band catches the
# fast powder spray in SonotrodCropped which the old defaults missed entirely.
PARTICLE_MIN_AREA = 1
PARTICLE_MAX_AREA = 600
PARTICLE_MOTION_THRESHOLD = 12

# Detached solidified droplet filtering.
DROPLET_MIN_AREA = 30
DROPLET_MAX_AREA = 4000
DROPLET_STATIC_THRESHOLD = 18  # gray-level absdiff under which a pixel counts as "static"

# Rod detection. The rod sits between the dark background and the saturated
# melt pool, so we use percentile-anchored intensity bounds. The rod tail
# (the end opposite the melt-tip) must be within ROD_EDGE_MARGIN_PX of one
# of the top/left/right frame edges, since rods feed in from outside.
ROD_BAND_LOW_PERCENTILE = 75   # percentile floor for rod-like bright pixels
ROD_BAND_HIGH_PERCENTILE = 99  # used only as a sanity ceiling
ROD_MIN_AREA = 200
ROD_MAX_AREA = 60000
ROD_MIN_ELONGATION = 2.0
ROD_MIN_LENGTH_PX = 60
ROD_EDGE_MARGIN_PX = 120

# EMA smoothing alphas for centroid trackers. Lower = smoother but laggier.
MELT_TRACKER_ALPHA = 0.4
ROD_TRACKER_ALPHA = 0.35

# Frame history window for motion-based detection.
HISTORY_WINDOW = 5

# Visualization and debug options.
SHOW_BOUNDING_BOX = True
ENABLE_TRACKBARS = False
SAVE_MASK_OUTPUT = False
MASK_OUTPUT_DIR = Path("debug_masks")
ENABLE_DEBUG_VISUALIZATION = True
SHOW_REJECTED_CONTOURS = False

# Playback control for video mode.
PLAYBACK_DELAY_MS = 30
