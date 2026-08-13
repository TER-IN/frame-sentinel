from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from framesentinel.detection.change_detector import RunningBackgroundDetector
from framesentinel.detection.events import EventBuilder, FinalizedEvent
from framesentinel.detection.roi import create_roi_mask
from framesentinel.models import AnalysisResult, DetectionSettings, Event, ROI
from framesentinel.video import VideoReader

logger = logging.getLogger(__name__)
ProgressCallback = Callable[[dict[str, Any]], None]


class CancellationToken:
    def __init__(self) -> None:
        self._event = threading.Event()

    def cancel(self) -> None:
        self._event.set()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()


class VideoAnalyzer:
    def analyze(
        self,
        video_path: str | Path,
        rois: list[ROI],
        settings: DetectionSettings,
        progress_callback: ProgressCallback | None = None,
        cancellation_token: CancellationToken | None = None,
        output_directory: str | Path | None = None,
    ) -> AnalysisResult:
        settings.validate()
        active_rois = [roi for roi in rois if roi.enabled]
        if not active_rois:
            raise ValueError("Select at least one enabled region before starting analysis")
        token = cancellation_token or CancellationToken()
        started = time.monotonic()
        finalized: list[FinalizedEvent] = []
        frames_analyzed = frames_decoded = 0
        logger.info("Analysis started: %.2f FPS, ROI count=%d", settings.analysis_fps, len(active_rois))

        with VideoReader(video_path) as reader:
            metadata = reader.metadata
            target_width = min(settings.analysis_width, metadata.width)
            target_height = max(1, round(metadata.height * target_width / metadata.width))
            target_size = (target_width, target_height)
            masks = {
                roi.id: create_roi_mask(roi, (metadata.width, metadata.height), target_size)
                for roi in active_rois
            }
            detectors = {roi.id: RunningBackgroundDetector(settings) for roi in active_rois}
            builders = {
                roi.id: EventBuilder(roi.id, settings, metadata.duration_ms) for roi in active_rois
            }
            last_progress_time = 0.0
            for frame, timestamp_ms, decoded_index in reader.sampled_frames(settings.analysis_fps):
                frames_decoded = decoded_index
                if token.cancelled:
                    break
                resized = cv2.resize(frame, target_size, interpolation=cv2.INTER_AREA)
                gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
                frames_analyzed += 1
                for roi in active_rois:
                    result = detectors[roi.id].process_frame(gray, timestamp_ms, masks[roi.id])
                    payload = frame.copy() if result.changed else None
                    score = result.change_ratio if result.changed else 0.0
                    finalized.extend(builders[roi.id].update(timestamp_ms, score, payload))
                now = time.monotonic()
                if progress_callback and (now - last_progress_time >= 0.15):
                    progress_callback({
                        "timestamp_ms": timestamp_ms,
                        "duration_ms": metadata.duration_ms,
                        "percent": min(100, round(timestamp_ms * 100 / metadata.duration_ms))
                        if metadata.duration_ms else 0,
                        "events_found": len(finalized),
                        "frames_analyzed": frames_analyzed,
                    })
                    last_progress_time = now
            for builder in builders.values():
                finalized.extend(builder.flush())

        finalized.sort(key=lambda item: (item.event.start_ms, item.event.roi_id))
        events = self._materialize_events(finalized, rois, settings, output_directory)
        elapsed = time.monotonic() - started
        if progress_callback:
            progress_callback({
                "timestamp_ms": metadata.duration_ms if not token.cancelled else 0,
                "duration_ms": metadata.duration_ms,
                "percent": 100 if not token.cancelled else 0,
                "events_found": len(events),
                "frames_analyzed": frames_analyzed,
            })
        logger.info(
            "Analysis %s: events=%d analyzed_frames=%d elapsed=%.2fs",
            "cancelled" if token.cancelled else "complete", len(events), frames_analyzed, elapsed,
        )
        return AnalysisResult(
            metadata, events, elapsed, frames_decoded, frames_analyzed, token.cancelled
        )

    @staticmethod
    def _materialize_events(
        finalized: list[FinalizedEvent], rois: list[ROI], settings: DetectionSettings,
        output_directory: str | Path | None,
    ) -> list[Event]:
        roi_by_id = {roi.id: roi for roi in rois}
        screenshot_dir: Path | None = None
        if settings.save_screenshots and output_directory is not None:
            screenshot_dir = Path(output_directory) / "screenshots"
            screenshot_dir.mkdir(parents=True, exist_ok=True)
        events: list[Event] = []
        for event_id, item in enumerate(finalized, 1):
            event = item.event
            event.id = event_id
            if screenshot_dir is not None and item.peak_payload is not None:
                path = screenshot_dir / f"event_{event_id:04d}.jpg"
                if not cv2.imwrite(str(path), item.peak_payload):
                    raise OSError(f"Unable to write screenshot: {path}")
                event.screenshot = str(Path("screenshots") / path.name)
                # Normal screenshots stay untouched; annotated companions aid tuning.
                roi = roi_by_id[event.roi_id]
                annotated = item.peak_payload.copy()
                points = np.asarray(roi.points, dtype=np.int32) if len(roi.points) >= 3 else None
                if points is not None:
                    cv2.polylines(annotated, [points], True, (0, 255, 255), 3)
                cv2.putText(
                    annotated, f"Event {event_id}  {event.peak_timestamp_ms} ms", (16, 34),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA,
                )
                cv2.imwrite(str(screenshot_dir / f"event_{event_id:04d}_annotated.jpg"), annotated)
            events.append(event)
        return events
