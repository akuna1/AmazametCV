import argparse

import cv2
import numpy as np

from config import ENABLE_TRACKBARS, INPUT_PATH, PLAYBACK_DELAY_MS, ROI, SAVE_MASK_OUTPUT
from exporter import JsonlExporter
from pipeline import DetectionPipeline
from results import FrameAnalysisResult
from video_reader import VideoReader


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Detect metal-process objects in an image or video.")
    parser.add_argument("--input", default=INPUT_PATH, help="Path to a video file or single image")
    parser.add_argument("--no-display", action="store_true", help="Run without opening OpenCV windows")
    parser.add_argument("--trackbars", action="store_true", help="Show HSV trackbar window (legacy)")
    parser.add_argument("--save-debug-masks", action="store_true", help="Write detector masks to disk per frame")
    parser.add_argument(
        "--export-jsonl",
        default=None,
        help="Write per-frame measurements to a JSONL file for downstream/servo use",
    )
    parser.add_argument(
        "--start-frame",
        type=int,
        default=0,
        help="Skip this many leading frames before processing (useful for skipping intros)",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Stop after processing this many frames",
    )
    return parser.parse_args()


def is_image_file(path: str) -> bool:
    image_suffixes = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    return any(path.lower().endswith(suffix) for suffix in image_suffixes)


def create_trackbars() -> None:
    cv2.namedWindow("Controls")
    cv2.createTrackbar("Lower H", "Controls", 10, 179, lambda _value: None)
    cv2.createTrackbar("Lower S", "Controls", 20, 255, lambda _value: None)
    cv2.createTrackbar("Lower V", "Controls", 170, 255, lambda _value: None)
    cv2.createTrackbar("Upper H", "Controls", 95, 179, lambda _value: None)
    cv2.createTrackbar("Upper S", "Controls", 255, 255, lambda _value: None)
    cv2.createTrackbar("Upper V", "Controls", 255, 255, lambda _value: None)


def create_video_player_controls(reader: VideoReader, state: dict) -> None:
    cv2.namedWindow("Player")
    cv2.moveWindow("Player", 0, 570)

    def on_frame_change(position: int) -> None:
        if state["updating_slider"]:
            return
        state["requested_frame"] = position
        state["scrub_requested"] = True
        state["paused"] = True

    max_frame = max(reader.total_frames - 1, 0)
    cv2.createTrackbar("Frame", "Player", 0, max_frame, on_frame_change)


def read_trackbar_bounds() -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    lower = (
        cv2.getTrackbarPos("Lower H", "Controls"),
        cv2.getTrackbarPos("Lower S", "Controls"),
        cv2.getTrackbarPos("Lower V", "Controls"),
    )
    upper = (
        cv2.getTrackbarPos("Upper H", "Controls"),
        cv2.getTrackbarPos("Upper S", "Controls"),
        cv2.getTrackbarPos("Upper V", "Controls"),
    )
    return lower, upper


def log_detection(result: FrameAnalysisResult) -> None:
    melt = result.regions.get("molten_metal")
    rod = result.regions.get("rod")
    disc = result.disc
    melt_xy = "-,-"
    if melt is not None and melt.centroid_x_smoothed is not None:
        melt_xy = f"{melt.centroid_x_smoothed:.1f},{melt.centroid_y_smoothed:.1f}"
    rod_xy = "-,-"
    if rod is not None and rod.centroid_x_smoothed is not None:
        rod_xy = f"{rod.centroid_x_smoothed:.1f},{rod.centroid_y_smoothed:.1f}"
    disc_str = f"{disc.center_x},{disc.center_y},r={disc.radius}" if disc.found else "-"
    print(
        f"frame={result.frame_index} "
        f"t={result.timestamp_ms:.0f}ms "
        f"scene={result.scene.type} "
        f"melt={melt_xy} area={(melt.area if melt else 0):.0f} "
        f"rod_tip={rod_xy} "
        f"disc={disc_str}"
    )


def show_result(result: FrameAnalysisResult) -> None:
    cv2.imshow("Final Contour", result.annotated_frame)
    cv2.imshow("Detector Dashboard", build_detector_dashboard(result))
    cv2.moveWindow("Detector Dashboard", 960, 0)


def clamp_roi(
    roi: tuple[int, int, int, int],
    frame_shape: tuple[int, int],
    min_size: int = 40,
) -> tuple[int, int, int, int]:
    frame_height, frame_width = frame_shape
    x, y, width, height = roi
    width = max(min_size, width)
    height = max(min_size, height)
    x = max(0, min(x, frame_width - width))
    y = max(0, min(y, frame_height - height))
    width = min(width, frame_width - x)
    height = min(height, frame_height - y)
    return x, y, width, height


def create_roi_interaction(pipeline: DetectionPipeline, state: dict) -> None:
    cv2.namedWindow("Final Contour")
    cv2.moveWindow("Final Contour", 0, 0)

    def nearest_corner(point_x, point_y, roi, threshold=20):
        x, y, width, height = roi
        corners = {
            "top_left": (x, y),
            "top_right": (x + width, y),
            "bottom_left": (x, y + height),
            "bottom_right": (x + width, y + height),
        }
        for name, (corner_x, corner_y) in corners.items():
            if abs(point_x - corner_x) <= threshold and abs(point_y - corner_y) <= threshold:
                return name
        return None

    def on_mouse(event, x, y, _flags, _param):
        if state["frame_shape"] is None or pipeline.roi is None:
            return

        display_width = state["display_shape"][1]
        display_height = state["display_shape"][0]
        frame_width = state["frame_shape"][1]
        frame_height = state["frame_shape"][0]
        scale_x = frame_width / max(display_width, 1)
        scale_y = frame_height / max(display_height, 1)
        image_x = int(x * scale_x)
        image_y = int(y * scale_y)

        current_roi = pipeline.roi
        if event == cv2.EVENT_LBUTTONDOWN:
            corner = nearest_corner(image_x, image_y, current_roi)
            if corner is not None:
                state["drag_mode"] = corner
                state["drag_anchor"] = current_roi
            else:
                roi_x, roi_y, roi_width, roi_height = current_roi
                centered_roi = (
                    image_x - (roi_width // 2),
                    image_y - (roi_height // 2),
                    roi_width,
                    roi_height,
                )
                pipeline.set_roi(clamp_roi(centered_roi, state["frame_shape"]))
        elif event == cv2.EVENT_MOUSEMOVE and state["drag_mode"] is not None:
            anchor_x, anchor_y, anchor_width, anchor_height = state["drag_anchor"]
            left, top = anchor_x, anchor_y
            right, bottom = anchor_x + anchor_width, anchor_y + anchor_height

            if state["drag_mode"] == "top_left":
                left, top = image_x, image_y
            elif state["drag_mode"] == "top_right":
                right, top = image_x, image_y
            elif state["drag_mode"] == "bottom_left":
                left, bottom = image_x, image_y
            elif state["drag_mode"] == "bottom_right":
                right, bottom = image_x, image_y

            new_roi = (min(left, right), min(top, bottom), abs(right - left), abs(bottom - top))
            pipeline.set_roi(clamp_roi(new_roi, state["frame_shape"]))
        elif event == cv2.EVENT_LBUTTONUP:
            state["drag_mode"] = None

    cv2.setMouseCallback("Final Contour", on_mouse)


def build_detector_dashboard(result: FrameAnalysisResult) -> np.ndarray:
    panels = [
        ("Original Frame", result.original_frame),
        ("Final Contour", result.annotated_frame),
        ("Rod", result.regions["rod"].mask),
        ("Sonotrode", result.regions["sonotrode"].mask),
        ("Flare", result.regions["flare"].mask),
        ("Particles", result.regions["particles"].mask),
        ("Molten Metal", result.regions["molten_metal"].mask),
        ("Solidified Droplets", result.regions["solidified_droplets"].mask),
    ]

    cell_width = 480
    cell_height = 255
    labeled = [make_labeled_panel(title, image, cell_width, cell_height) for title, image in panels]

    rows = []
    for index in range(0, len(labeled), 2):
        rows.append(np.hstack(labeled[index:index + 2]))
    return np.vstack(rows)


def make_labeled_panel(title: str, image: np.ndarray, width: int, height: int) -> np.ndarray:
    if image.ndim == 2:
        display_image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    else:
        display_image = image.copy()

    fitted = fit_image_to_panel(display_image, width, height - 32)
    panel = np.full((height, width, 3), 24, dtype=np.uint8)
    panel[32:, :] = fitted
    cv2.putText(panel, title, (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (240, 240, 240), 2)
    return panel


def fit_image_to_panel(image: np.ndarray, width: int, height: int) -> np.ndarray:
    image_height, image_width = image.shape[:2]
    if image_height == 0 or image_width == 0:
        return np.zeros((height, width, 3), dtype=np.uint8)

    scale = min(width / image_width, height / image_height)
    resized_width = max(1, int(image_width * scale))
    resized_height = max(1, int(image_height * scale))
    resized = cv2.resize(image, (resized_width, resized_height))

    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    x_offset = (width - resized_width) // 2
    y_offset = (height - resized_height) // 2
    canvas[y_offset:y_offset + resized_height, x_offset:x_offset + resized_width] = resized
    return canvas


def update_player_window(reader: VideoReader, frame_index: int, timestamp_ms: float, state: dict) -> None:
    if reader.total_frames <= 0:
        return

    state["updating_slider"] = True
    cv2.setTrackbarPos("Frame", "Player", max(0, min(frame_index, reader.total_frames - 1)))
    state["updating_slider"] = False

    seconds = timestamp_ms / 1000.0
    duration = reader.get_duration_seconds()
    status = "Paused" if state["paused"] else "Playing"
    panel = np.full((70, 640, 3), 35, dtype=np.uint8)
    text = (
        f"{status} | frame {frame_index}/{max(reader.total_frames - 1, 0)} "
        f"| time {seconds:.2f}s / {duration:.2f}s | space: play/pause | q: quit"
    )
    cv2.putText(panel, text, (12, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (230, 230, 230), 2)
    cv2.imshow("Player", panel)


def run_on_image(
    input_path: str,
    pipeline: DetectionPipeline,
    show_windows: bool,
    use_trackbars: bool,
    exporter: JsonlExporter | None,
) -> None:
    frame = cv2.imread(input_path)
    if frame is None:
        raise ValueError(f"Could not read image file: {input_path}")

    if use_trackbars:
        create_trackbars()
    ui_state = {
        "frame_shape": frame.shape[:2],
        "display_shape": frame.shape[:2],
        "drag_mode": None,
        "drag_anchor": ROI,
    }
    if show_windows:
        create_roi_interaction(pipeline, ui_state)

    while True:
        if use_trackbars:
            lower, upper = read_trackbar_bounds()
            pipeline.update_hsv_bounds(lower, upper)

        result = pipeline.analyze(frame, frame_index=0, timestamp_ms=0.0)
        ui_state["frame_shape"] = frame.shape[:2]
        ui_state["display_shape"] = result.annotated_frame.shape[:2]
        log_detection(result)
        if exporter is not None:
            exporter.write(result)

        if not show_windows:
            break

        show_result(result)
        key = cv2.waitKey(30) & 0xFF
        if key == ord("q") or not use_trackbars:
            break


def run_on_video(
    input_path: str,
    pipeline: DetectionPipeline,
    show_windows: bool,
    use_trackbars: bool,
    exporter: JsonlExporter | None,
    start_frame: int,
    max_frames: int | None,
) -> None:
    reader = VideoReader(input_path)
    if start_frame > 0:
        reader.seek_to_frame(start_frame)

    state = {
        "paused": False,
        "scrub_requested": False,
        "requested_frame": 0,
        "updating_slider": False,
    }
    ui_state = {
        "frame_shape": None,
        "display_shape": None,
        "drag_mode": None,
        "drag_anchor": ROI,
    }

    if use_trackbars:
        create_trackbars()
    if show_windows:
        create_video_player_controls(reader, state)
        create_roi_interaction(pipeline, ui_state)

    processed = 0

    try:
        while True:
            if state["scrub_requested"]:
                reader.seek_to_frame(int(state["requested_frame"]))
                state["scrub_requested"] = False

            if state["paused"] and show_windows:
                frame_index = max(reader.get_current_frame_index() - 1, 0)
                reader.seek_to_frame(frame_index)

            frame_data = reader.read()
            if frame_data is None:
                print("End of video reached.")
                break

            frame_index, timestamp_ms, frame = frame_data

            if use_trackbars:
                lower, upper = read_trackbar_bounds()
                pipeline.update_hsv_bounds(lower, upper)

            result = pipeline.analyze(frame, frame_index=frame_index, timestamp_ms=timestamp_ms)
            ui_state["frame_shape"] = frame.shape[:2]
            ui_state["display_shape"] = result.annotated_frame.shape[:2]
            log_detection(result)
            if exporter is not None:
                exporter.write(result)
            processed += 1
            if max_frames is not None and processed >= max_frames:
                print(f"Reached max-frames={max_frames}.")
                break

            if not show_windows:
                continue

            show_result(result)
            update_player_window(reader, frame_index, timestamp_ms, state)
            key = cv2.waitKey(PLAYBACK_DELAY_MS) & 0xFF
            if key == ord("q"):
                print("Quit requested by user.")
                break
            if key == ord(" "):
                state["paused"] = not state["paused"]
    finally:
        reader.release()


def main() -> None:
    args = parse_args()
    show_windows = not args.no_display
    use_trackbars = args.trackbars or ENABLE_TRACKBARS
    save_debug_masks = args.save_debug_masks or SAVE_MASK_OUTPUT

    pipeline = DetectionPipeline(save_debug_masks=save_debug_masks)
    exporter = JsonlExporter(args.export_jsonl) if args.export_jsonl else None

    try:
        if is_image_file(args.input):
            run_on_image(args.input, pipeline, show_windows, use_trackbars, exporter)
        else:
            run_on_video(
                args.input,
                pipeline,
                show_windows,
                use_trackbars,
                exporter,
                start_frame=args.start_frame,
                max_frames=args.max_frames,
            )
    finally:
        if exporter is not None:
            exporter.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
