from pathlib import Path

import cv2
import numpy as np
import pytest

from framesentinel.detection import CancellationToken, VideoAnalyzer
from framesentinel.models import DetectionSettings, ROI
from framesentinel.video import inspect_video


def make_video(path: Path) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (100, 100))
    if not writer.isOpened():
        pytest.skip("This OpenCV build has no MP4 encoder")
    for index in range(24):
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        if 5 <= index <= 12:
            frame[35:65, 35:65] = 255
        writer.write(frame)
    writer.release()


def test_video_backend_and_end_to_end_analysis(tmp_path):
    video = tmp_path / "synthetic.mp4"
    make_video(video)
    metadata = inspect_video(video)
    assert metadata.width == metadata.height == 100
    assert metadata.frame_count == 24

    roi = ROI("center", [(20, 20), (79, 20), (79, 79), (20, 79)])
    settings = DetectionSettings(
        analysis_fps=10, analysis_width=100, initialization_ms=0,
        pixel_difference_threshold=10, activity_ratio_threshold=.05,
        background_alpha=.01, minimum_activity_duration_ms=100,
        event_gap_ms=300, pre_event_padding_ms=0, post_event_padding_ms=0,
        blur_kernel_size=1, morphology_kernel_size=1,
    )
    output = tmp_path / "analysis"
    result = VideoAnalyzer().analyze(video, [roi], settings, output_directory=output)
    assert not result.cancelled
    assert len(result.events) == 1
    event = result.events[0]
    assert 400 <= event.start_ms <= 600
    assert 1100 <= event.end_ms <= 1300
    assert (output / event.screenshot).is_file()
    assert (output / "screenshots/event_0001_annotated.jpg").is_file()


def test_precancelled_analysis_stops_cleanly(tmp_path):
    video = tmp_path / "synthetic.mp4"
    make_video(video)
    token = CancellationToken()
    token.cancel()
    roi = ROI("all", [(0, 0), (99, 0), (99, 99), (0, 99)])
    result = VideoAnalyzer().analyze(video, [roi], DetectionSettings(), cancellation_token=token)
    assert result.cancelled
    assert result.frames_analyzed == 0
    assert result.events == []

