from pathlib import Path

import cv2
import numpy as np

from config import (
    CONTENT_CROP_BOTTOM,
    CONTENT_CROP_LEFT,
    CONTENT_CROP_RIGHT,
    CONTENT_CROP_TOP,
    DISPLAY_RESIZE_TO,
    HISTORY_WINDOW,
    MASK_OUTPUT_DIR,
    MELT_TRACKER_ALPHA,
    ROD_TRACKER_ALPHA,
    SAVE_MASK_OUTPUT,
    SHOW_BOUNDING_BOX,
    SHOW_REJECTED_CONTOURS,
)
from detectors import (
    DiscDetector,
    FlareDetector,
    MoltenMetalDetector,
    ParticleDetector,
    RodDetector,
    SolidifiedDropletDetector,
    SonotrodeDetector,
)
from intensity import heat_intensity
from results import DiscInfo, FrameAnalysisResult, RegionResult, SceneInfo
from scene_classifier import SceneClassifier
from tracker import EmaTracker, FrameHistory
from utils import ensure_output_dir


REGION_KEYS = (
    "rod",
    "sonotrode",
    "flare",
    "particles",
    "molten_metal",
    "solidified_droplets",
)


class DetectionPipeline:
    """Run scene gate + detectors on each frame.

    No region-of-interest cropping is performed: the videos are already
    framed by the user, and the only crop applied is removing on-screen
    overlays (timestamp/subtitle bars) before the scene classifier and disc
    anchor see the frame. All detectors operate on the *full content frame*,
    using a unified heat-intensity channel so grayscale, thermal-IR, and
    plasma scenes share one code path.
    """

    def __init__(self, save_debug_masks: bool = SAVE_MASK_OUTPUT) -> None:
        self.save_debug_masks = save_debug_masks
        self.mask_output_dir = Path(MASK_OUTPUT_DIR)
        if self.save_debug_masks:
            ensure_output_dir(self.mask_output_dir)

        self.scene_classifier = SceneClassifier()
        self.disc_detector = DiscDetector()
        self.history = FrameHistory(window=HISTORY_WINDOW)
        self.melt_tracker = EmaTracker(alpha=MELT_TRACKER_ALPHA)
        self.rod_tracker = EmaTracker(alpha=ROD_TRACKER_ALPHA)

        # Order matters: flare runs first so molten/particles can subtract it;
        # molten before sonotrode/rod/droplets so they can use its position.
        self.detectors = [
            FlareDetector(),
            MoltenMetalDetector(self.melt_tracker),
            SonotrodeDetector(),
            RodDetector(self.rod_tracker),
            ParticleDetector(self.history),
            SolidifiedDropletDetector(self.history),
        ]

    # Kept as a no-op so the legacy --trackbars callback in main.py still works.
    def update_hsv_bounds(self, lower, upper) -> None:
        return

    # Kept for the legacy mouse handler in main.py; the pipeline ignores ROI.
    def set_roi(self, roi) -> None:
        return

    @property
    def roi(self):  # for the legacy mouse handler
        return None

    def analyze(
        self,
        frame: np.ndarray,
        frame_index: int = 0,
        timestamp_ms: float = 0.0,
    ) -> FrameAnalysisResult:
        original_frame = frame.copy()
        annotated_frame = frame.copy()
        full_shape = frame.shape[:2]

        content_frame, crop_offset = self._content_crop(frame)
        scene = self.scene_classifier.classify(content_frame)
        disc = DiscInfo(found=False)
        regions: dict[str, RegionResult] = {}

        if scene.is_process:
            disc = self.disc_detector.detect(content_frame, crop_offset, full_shape)
            intensity = heat_intensity(content_frame)

            context = {
                "frame_index": frame_index,
                "timestamp_ms": timestamp_ms,
                "scene": scene,
                "disc": disc,
                "content_frame": content_frame,
                "intensity": intensity,
                "roi_origin": crop_offset,
                "regions": regions,
            }

            for detector in self.detectors:
                regions[detector.name] = detector.detect(content_frame, context)

            self.history.push(intensity)
            self._draw_overlays(annotated_frame, regions, crop_offset, disc, scene)
        else:
            # Reset temporal state so the next process scene starts clean.
            self.history.reset()
            self.melt_tracker.reset()
            self.rod_tracker.reset()
            self.disc_detector.reset()
            regions = self._empty_regions(full_shape)
            self._draw_scene_label(annotated_frame, scene)

        if self.save_debug_masks:
            self._save_debug_masks(regions, frame_index)

        return FrameAnalysisResult(
            frame_index=frame_index,
            timestamp_ms=timestamp_ms,
            original_frame=self._resize_for_display(original_frame),
            annotated_frame=self._resize_for_display(annotated_frame),
            regions={
                name: self._prepare_output_region(region, full_shape, crop_offset)
                for name, region in regions.items()
            },
            scene=scene,
            disc=disc,
        )

    @staticmethod
    def _content_crop(frame: np.ndarray) -> tuple[np.ndarray, tuple[int, int]]:
        h, w = frame.shape[:2]
        top = int(h * CONTENT_CROP_TOP)
        bottom = h - int(h * CONTENT_CROP_BOTTOM)
        left = int(w * CONTENT_CROP_LEFT)
        right = w - int(w * CONTENT_CROP_RIGHT)
        if bottom <= top or right <= left:
            return frame, (0, 0)
        return frame[top:bottom, left:right], (left, top)

    def _empty_regions(self, frame_shape: tuple[int, int]) -> dict[str, RegionResult]:
        h, w = frame_shape
        empty = np.zeros((h, w), dtype=np.uint8)
        return {key: RegionResult(name=key, mask=empty.copy()) for key in REGION_KEYS}

    def _draw_overlays(
        self,
        annotated_frame: np.ndarray,
        regions: dict[str, RegionResult],
        roi_origin: tuple[int, int],
        disc: DiscInfo,
        scene: SceneInfo,
    ) -> None:
        x_offset, y_offset = roi_origin

        molten = regions.get("molten_metal")
        if molten is not None and molten.contour is not None:
            shifted = molten.contour + np.array([[[x_offset, y_offset]]], dtype=np.int32)
            cv2.drawContours(annotated_frame, [shifted], -1, (0, 0, 255), 2)
            if molten.centroid_x_smoothed is not None:
                cv2.circle(
                    annotated_frame,
                    (int(molten.centroid_x_smoothed), int(molten.centroid_y_smoothed)),
                    7,
                    (0, 255, 255),
                    -1,
                )
            if SHOW_BOUNDING_BOX and molten.bbox is not None:
                bx, by, bw, bh = molten.bbox
                cv2.rectangle(
                    annotated_frame,
                    (bx + x_offset, by + y_offset),
                    (bx + x_offset + bw, by + y_offset + bh),
                    (0, 255, 0),
                    2,
                )
            if SHOW_REJECTED_CONTOURS:
                for contour in molten.rejected_contours:
                    shifted = contour + np.array([[[x_offset, y_offset]]], dtype=np.int32)
                    cv2.drawContours(annotated_frame, [shifted], -1, (255, 255, 0), 1)

        sonotrode = regions.get("sonotrode")
        if sonotrode is not None and sonotrode.bbox is not None:
            sx, sy, sw, sh = sonotrode.bbox
            cv2.rectangle(
                annotated_frame,
                (sx + x_offset, sy + y_offset),
                (sx + x_offset + sw, sy + y_offset + sh),
                (200, 200, 0),
                1,
            )

        rod = regions.get("rod")
        if rod is not None and rod.contour is not None:
            shifted = rod.contour + np.array([[[x_offset, y_offset]]], dtype=np.int32)
            cv2.drawContours(annotated_frame, [shifted], -1, (0, 200, 255), 2)
            tail_x = rod.metadata.get("tail_x")
            tail_y = rod.metadata.get("tail_y")
            if rod.centroid_x is not None and tail_x is not None:
                cv2.line(
                    annotated_frame,
                    (rod.centroid_x + x_offset, rod.centroid_y + y_offset),
                    (tail_x + x_offset, tail_y + y_offset),
                    (0, 140, 255),
                    2,
                )
            if rod.centroid_x_smoothed is not None:
                cv2.circle(
                    annotated_frame,
                    (int(rod.centroid_x_smoothed), int(rod.centroid_y_smoothed)),
                    6,
                    (0, 140, 255),
                    -1,
                )

        flare = regions.get("flare")
        if flare is not None:
            flare_contours, _ = cv2.findContours(flare.mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for contour in flare_contours:
                shifted = contour + np.array([[[x_offset, y_offset]]], dtype=np.int32)
                cv2.drawContours(annotated_frame, [shifted], -1, (255, 0, 255), 1)

        particles = regions.get("particles")
        if particles is not None:
            for contour in particles.debug_contours:
                shifted = contour + np.array([[[x_offset, y_offset]]], dtype=np.int32)
                cv2.drawContours(annotated_frame, [shifted], -1, (0, 255, 0), 1)

        droplets = regions.get("solidified_droplets")
        if droplets is not None:
            for contour in droplets.debug_contours:
                shifted = contour + np.array([[[x_offset, y_offset]]], dtype=np.int32)
                cv2.drawContours(annotated_frame, [shifted], -1, (160, 160, 255), 1)

        self._draw_scene_label(annotated_frame, scene)

    @staticmethod
    def _draw_scene_label(annotated_frame: np.ndarray, scene: SceneInfo) -> None:
        label = f"scene: {scene.type}  chroma={scene.chroma:.1f}  p99={scene.p99_gray}"
        cv2.putText(
            annotated_frame,
            label,
            (20, 36),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 200, 255),
            2,
            cv2.LINE_AA,
        )

    def _save_debug_masks(self, regions: dict[str, RegionResult], frame_index: int) -> None:
        for name, region in regions.items():
            cv2.imwrite(
                str(self.mask_output_dir / f"{name}_mask_{frame_index:06d}.png"),
                region.mask,
            )

    def _prepare_output_region(
        self,
        region: RegionResult,
        frame_shape: tuple[int, int],
        roi_origin: tuple[int, int],
    ) -> RegionResult:
        frame_height, frame_width = frame_shape
        full_mask = np.zeros((frame_height, frame_width), dtype=np.uint8)
        x_offset, y_offset = roi_origin
        if region.mask.shape[:2] == (frame_height, frame_width):
            full_mask = region.mask
        elif region.mask.size > 0:
            mask_h, mask_w = region.mask.shape[:2]
            full_mask[y_offset:y_offset + mask_h, x_offset:x_offset + mask_w] = region.mask

        centroid_x = region.centroid_x
        centroid_y = region.centroid_y
        bbox = region.bbox
        if centroid_x is not None and centroid_y is not None:
            centroid_x += x_offset
            centroid_y += y_offset
        if bbox is not None:
            bbox = (bbox[0] + x_offset, bbox[1] + y_offset, bbox[2], bbox[3])

        # smoothed values are stored in global frame coordinates by the
        # trackers, so they are NOT re-offset here.

        display_mask = full_mask
        if DISPLAY_RESIZE_TO is not None:
            display_mask = cv2.resize(full_mask, DISPLAY_RESIZE_TO, interpolation=cv2.INTER_NEAREST)

        return RegionResult(
            name=region.name,
            mask=display_mask,
            contour=region.contour,
            centroid_x=centroid_x,
            centroid_y=centroid_y,
            centroid_x_smoothed=region.centroid_x_smoothed,
            centroid_y_smoothed=region.centroid_y_smoothed,
            area=region.area,
            bbox=bbox,
            angle_deg=region.angle_deg,
            debug_contours=region.debug_contours,
            rejected_contours=region.rejected_contours,
            metadata=region.metadata,
        )

    def _resize_for_display(self, frame: np.ndarray) -> np.ndarray:
        if DISPLAY_RESIZE_TO is None:
            return frame
        return cv2.resize(frame, DISPLAY_RESIZE_TO)
