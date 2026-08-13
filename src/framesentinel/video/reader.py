from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np

from framesentinel.models import VideoMetadata


class VideoOpenError(RuntimeError):
    """Raised when OpenCV cannot open or decode a video."""


def inspect_video(path: str | Path) -> VideoMetadata:
    video_path = Path(path).expanduser().resolve()
    if not video_path.is_file():
        raise VideoOpenError(f"Video file does not exist: {video_path}")
    capture = cv2.VideoCapture(str(video_path))
    try:
        if not capture.isOpened():
            raise VideoOpenError(f"Unable to open video: {video_path}")
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if width <= 0 or height <= 0:
            raise VideoOpenError("Video has invalid or unavailable dimensions")
        duration_ms = int(round(frame_count * 1000 / fps)) if fps > 0 and frame_count > 0 else 0
        return VideoMetadata(
            path=str(video_path), width=width, height=height, fps=fps,
            frame_count=frame_count, duration_ms=duration_ms,
        )
    finally:
        capture.release()


class VideoReader:
    def __init__(self, path: str | Path):
        self.metadata = inspect_video(path)
        self._capture = cv2.VideoCapture(self.metadata.path)
        if not self._capture.isOpened():
            raise VideoOpenError(f"Unable to open video: {self.metadata.path}")

    def close(self) -> None:
        self._capture.release()

    def __enter__(self) -> "VideoReader":
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    def read_frame_at(self, timestamp_ms: int) -> tuple[np.ndarray, int]:
        target = max(0, min(int(timestamp_ms), self.metadata.duration_ms or int(timestamp_ms)))
        self._capture.set(cv2.CAP_PROP_POS_MSEC, target)
        ok, frame = self._capture.read()
        if not ok or frame is None:
            raise VideoOpenError(f"Unable to decode frame near {target} ms")
        actual = _capture_timestamp(self._capture, self.metadata.fps)
        return frame, actual

    def sampled_frames(self, analysis_fps: float) -> Iterator[tuple[np.ndarray, int, int]]:
        """Yield (original BGR frame, presentation timestamp ms, decoded frame index)."""
        if analysis_fps <= 0:
            raise ValueError("analysis_fps must be positive")
        self._capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
        interval_ms = 1000.0 / analysis_fps
        next_sample_ms = 0.0
        decoded = 0
        while True:
            ok, frame = self._capture.read()
            if not ok or frame is None:
                break
            decoded += 1
            timestamp_ms = _capture_timestamp(self._capture, self.metadata.fps)
            if timestamp_ms + 0.5 < next_sample_ms:
                continue
            yield frame, timestamp_ms, decoded
            while next_sample_ms <= timestamp_ms + 0.5:
                next_sample_ms += interval_ms


def _capture_timestamp(capture: cv2.VideoCapture, fps: float) -> int:
    timestamp = float(capture.get(cv2.CAP_PROP_POS_MSEC))
    if timestamp > 0:
        return int(round(timestamp))
    frame_position = max(0.0, float(capture.get(cv2.CAP_PROP_POS_FRAMES)) - 1.0)
    return int(round(frame_position * 1000 / fps)) if fps > 0 else 0

