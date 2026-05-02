from pathlib import Path
import argparse

import cv2

from utils import ensure_output_dir


DEFAULT_VIDEO_PATH = "outputRP.mp4"
OUTPUT_DIR = Path("extracted_frames")


def extract_frame_at_second(
    video_path: str,
    second: float,
    output_dir: Path = OUTPUT_DIR,
) -> Path:
    """Extract the frame at the requested second and save it as an image."""
    if second < 0:
        raise ValueError("Second must be 0 or greater.")

    capture = cv2.VideoCapture(video_path)
    if not capture.isOpened():
        raise ValueError(f"Could not open video file: {video_path}")

    try:
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = capture.get(cv2.CAP_PROP_FPS)
        duration_seconds = total_frames / fps if fps > 0 else 0

        if duration_seconds and second > duration_seconds:
            raise ValueError(
                f"Requested second {second} is beyond video duration {duration_seconds:.2f} seconds."
            )

        capture.set(cv2.CAP_PROP_POS_MSEC, second * 1000)
        success, frame = capture.read()
        if not success or frame is None:
            raise ValueError(f"Could not read frame at {second} seconds.")

        current_frame_index = int(capture.get(cv2.CAP_PROP_POS_FRAMES)) - 1

        ensure_output_dir(output_dir)
        output_path = output_dir / f"frame_at_{second:.2f}s_{current_frame_index:06d}.png"
        cv2.imwrite(str(output_path), frame)
        return output_path
    finally:
        capture.release()


def main() -> None:
    """Parse arguments and extract a frame from the configured video."""
    parser = argparse.ArgumentParser(description="Extract a frame from a video at a given second.")
    parser.add_argument("second", type=float, help="Second to extract from the video")
    parser.add_argument(
        "--video",
        default=DEFAULT_VIDEO_PATH,
        help="Path to the input video file",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display the extracted frame in an OpenCV window",
    )
    args = parser.parse_args()

    output_path = extract_frame_at_second(args.video, args.second)
    print(f"Saved frame to: {output_path}")

    if args.show:
        frame = cv2.imread(str(output_path))
        cv2.imshow("Extracted Frame", frame)
        print("Press any key to close the frame window.")
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
