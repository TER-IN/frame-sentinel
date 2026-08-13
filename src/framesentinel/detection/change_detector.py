from __future__ import annotations

import cv2
import numpy as np

from framesentinel.models import DetectionResult, DetectionSettings


class RunningBackgroundDetector:
    """Slowly adapting, explainable pixel-change detector for one ROI."""

    def __init__(self, settings: DetectionSettings):
        settings.validate()
        self.settings = settings
        self.background: np.ndarray | None = None
        self.first_timestamp_ms: int | None = None
        self.last_preprocessed: np.ndarray | None = None
        self.last_roi_mask: np.ndarray | None = None
        self.last_difference: np.ndarray | None = None
        self.last_motion_mask: np.ndarray | None = None

    def reset(self) -> None:
        self.background = None
        self.first_timestamp_ms = None
        self.last_preprocessed = None
        self.last_roi_mask = None
        self.last_difference = None
        self.last_motion_mask = None

    def process_frame(
        self, gray_frame: np.ndarray, timestamp_ms: int, roi_mask: np.ndarray
    ) -> DetectionResult:
        if gray_frame.shape != roi_mask.shape:
            raise ValueError("Frame and ROI mask dimensions differ")
        prepared = cv2.GaussianBlur(
            gray_frame, (self.settings.blur_kernel_size, self.settings.blur_kernel_size), 0
        )
        self.last_preprocessed = prepared.copy()
        self.last_roi_mask = roi_mask.copy()
        roi_pixels = int(cv2.countNonZero(roi_mask))
        if roi_pixels == 0:
            raise ValueError("ROI mask is empty")
        if self.background is None:
            self.background = prepared.astype(np.float32)
            self.first_timestamp_ms = timestamp_ms
            return DetectionResult(timestamp_ms, False, 0.0, 0, roi_pixels)

        background_u8 = cv2.convertScaleAbs(self.background)
        difference = cv2.absdiff(prepared, background_u8)
        _, motion = cv2.threshold(
            difference, self.settings.pixel_difference_threshold, 255, cv2.THRESH_BINARY
        )
        motion = cv2.bitwise_and(motion, roi_mask)
        size = self.settings.morphology_kernel_size
        if size > 1:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
            motion = cv2.morphologyEx(motion, cv2.MORPH_OPEN, kernel)
            motion = cv2.morphologyEx(motion, cv2.MORPH_CLOSE, kernel)
        changed_pixels = int(cv2.countNonZero(motion))
        ratio = changed_pixels / roi_pixels
        initializing = timestamp_ms - (self.first_timestamp_ms or 0) < self.settings.initialization_ms
        changed = not initializing and ratio >= self.settings.activity_ratio_threshold

        # Stable pixels learn normally. Foreground learns much more slowly, preventing
        # an object from leaving a long-lived inverse "ghost" when it departs.
        if initializing:
            cv2.accumulateWeighted(prepared, self.background, self.settings.background_alpha)
        else:
            stable = cv2.bitwise_not(motion)
            cv2.accumulateWeighted(
                prepared, self.background, self.settings.background_alpha, mask=stable
            )
            if self.settings.foreground_background_alpha > 0:
                cv2.accumulateWeighted(
                    prepared, self.background, self.settings.foreground_background_alpha,
                    mask=motion,
                )
        self.last_difference = difference
        self.last_motion_mask = motion
        return DetectionResult(timestamp_ms, changed, ratio, changed_pixels, roi_pixels)

    def debug_images(self) -> dict[str, np.ndarray]:
        """Return copies of the latest tuning views for developer inspection."""
        images = {
            "grayscale": self.last_preprocessed,
            "background": cv2.convertScaleAbs(self.background) if self.background is not None else None,
            "difference": self.last_difference,
            "roi_mask": self.last_roi_mask,
            "motion_mask": self.last_motion_mask,
        }
        return {name: image.copy() for name, image in images.items() if image is not None}
