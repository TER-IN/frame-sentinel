from __future__ import annotations

import cv2
import numpy as np

from framesentinel.models import ROI


def scale_points(
    points: list[tuple[int, int]], source_size: tuple[int, int], target_size: tuple[int, int]
) -> list[tuple[int, int]]:
    source_width, source_height = source_size
    target_width, target_height = target_size
    if min(source_width, source_height, target_width, target_height) <= 0:
        raise ValueError("Frame dimensions must be positive")
    return [
        (
            min(target_width - 1, max(0, round(x * target_width / source_width))),
            min(target_height - 1, max(0, round(y * target_height / source_height))),
        )
        for x, y in points
    ]


def create_roi_mask(roi: ROI, source_size: tuple[int, int], target_size: tuple[int, int]) -> np.ndarray:
    roi.validate(*source_size)
    width, height = target_size
    points = np.asarray(scale_points(roi.points, source_size, target_size), dtype=np.int32)
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mask, [points], 255)
    return mask


def display_to_source(
    point: tuple[float, float], display_rect: tuple[float, float, float, float],
    source_size: tuple[int, int],
) -> tuple[int, int]:
    """Map a point from a letterboxed display image back to source pixels."""
    x, y = point
    left, top, width, height = display_rect
    if width <= 0 or height <= 0:
        raise ValueError("Display rectangle must have positive dimensions")
    source_width, source_height = source_size
    source_x = round((x - left) * source_width / width)
    source_y = round((y - top) * source_height / height)
    return (
        min(source_width - 1, max(0, source_x)),
        min(source_height - 1, max(0, source_y)),
    )

