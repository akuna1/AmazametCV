import cv2


class VideoReader:
    """Simple wrapper around OpenCV video capture."""

    def __init__(self, video_path: str) -> None:
        self.video_path = video_path
        self.capture = cv2.VideoCapture(video_path)

        if not self.capture.isOpened():
            raise ValueError(f"Could not open video file: {video_path}")

        self.fps = self.capture.get(cv2.CAP_PROP_FPS) or 0.0
        self.total_frames = int(self.capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    def read(self):
        """
        Read the next frame.

        Returns:
            tuple[int, float, numpy.ndarray] | None:
            (frame_index, timestamp_ms, frame) or None when the video ends.
        """
        success, frame = self.capture.read()
        if not success:
            return None

        timestamp_ms = self.capture.get(cv2.CAP_PROP_POS_MSEC)
        current_index = int(self.capture.get(cv2.CAP_PROP_POS_FRAMES)) - 1

        return current_index, timestamp_ms, frame

    def seek_to_frame(self, frame_index: int) -> None:
        """Jump to a specific frame index."""
        if self.total_frames > 0:
            frame_index = max(0, min(frame_index, self.total_frames - 1))
        else:
            frame_index = max(0, frame_index)
        self.capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)

    def get_current_frame_index(self) -> int:
        """Return the current frame position."""
        return int(self.capture.get(cv2.CAP_PROP_POS_FRAMES))

    def get_duration_seconds(self) -> float:
        """Return the video duration in seconds when available."""
        if self.fps <= 0 or self.total_frames <= 0:
            return 0.0
        return self.total_frames / self.fps

    def release(self) -> None:
        """Release the video capture resource."""
        if self.capture is not None:
            self.capture.release()
