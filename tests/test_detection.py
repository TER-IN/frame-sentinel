import numpy as np

from framesentinel.detection.change_detector import RunningBackgroundDetector
from framesentinel.detection.roi import create_roi_mask
from framesentinel.models import DetectionSettings, ROI


def test_motion_outside_roi_ignored_and_inside_detected():
    settings = DetectionSettings(
        initialization_ms=0, pixel_difference_threshold=10,
        activity_ratio_threshold=.05, blur_kernel_size=1,
        morphology_kernel_size=1, background_alpha=.01,
    )
    detector = RunningBackgroundDetector(settings)
    roi = ROI("center", [(25, 25), (74, 25), (74, 74), (25, 74)])
    mask = create_roi_mask(roi, (100, 100), (100, 100))
    black = np.zeros((100, 100), dtype=np.uint8)
    assert not detector.process_frame(black, 0, mask).changed

    outside = black.copy()
    outside[0:20, 0:20] = 255
    assert not detector.process_frame(outside, 200, mask).changed

    inside = black.copy()
    inside[35:65, 35:65] = 255
    result = detector.process_frame(inside, 400, mask)
    assert result.changed
    assert result.change_ratio > .3
    assert set(detector.debug_images()) == {
        "grayscale", "background", "difference", "roi_mask", "motion_mask"
    }


def test_initialization_suppresses_events():
    settings = DetectionSettings(
        initialization_ms=1000, pixel_difference_threshold=10,
        activity_ratio_threshold=.01, blur_kernel_size=1, morphology_kernel_size=1,
    )
    detector = RunningBackgroundDetector(settings)
    mask = np.full((20, 20), 255, dtype=np.uint8)
    detector.process_frame(np.zeros((20, 20), dtype=np.uint8), 0, mask)
    result = detector.process_frame(np.full((20, 20), 255, dtype=np.uint8), 500, mask)
    assert result.change_ratio == 1
    assert not result.changed
