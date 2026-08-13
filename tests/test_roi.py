import cv2
import numpy as np

from framesentinel.detection.roi import create_roi_mask, display_to_source, scale_points
from framesentinel.models import ROI


def test_polygon_mask_and_scaling():
    roi = ROI("left", [(0, 0), (49, 0), (49, 99), (0, 99)])
    mask = create_roi_mask(roi, (100, 100), (50, 50))
    assert mask.shape == (50, 50)
    assert cv2.countNonZero(mask) == 25 * 50
    assert scale_points([(50, 50)], (100, 100), (200, 50)) == [(100, 25)]


def test_display_coordinate_mapping_accounts_for_letterbox():
    # A 1920x1080 image displayed at x=0, y=75, width=800, height=450.
    assert display_to_source((400, 300), (0, 75, 800, 450), (1920, 1080)) == (960, 540)


def test_overlapping_and_boundary_rois_are_valid():
    first = ROI("first", [(0, 0), (99, 0), (99, 99), (0, 99)])
    second = ROI("second", [(50, 50), (99, 50), (99, 99)])
    masks = [create_roi_mask(roi, (100, 100), (100, 100)) for roi in (first, second)]
    assert np.logical_and(masks[0], masks[1]).any()

