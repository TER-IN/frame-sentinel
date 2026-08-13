from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
from uuid import uuid4


@dataclass(slots=True)
class VideoMetadata:
    path: str
    width: int
    height: int
    fps: float
    frame_count: int
    duration_ms: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ROI:
    name: str
    points: list[tuple[int, int]]
    id: str = field(default_factory=lambda: f"roi_{uuid4().hex[:8]}")
    enabled: bool = True
    type: str = "polygon"

    def validate(self, width: int | None = None, height: int | None = None) -> None:
        if len(self.points) < 3:
            raise ValueError("A polygon ROI requires at least three points")
        if width is not None and height is not None:
            for x, y in self.points:
                if not (0 <= x < width and 0 <= y < height):
                    raise ValueError(f"ROI point ({x}, {y}) is outside the video")

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["points"] = [list(point) for point in self.points]
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ROI":
        return cls(
            id=data["id"], name=data["name"], type=data.get("type", "polygon"),
            points=[tuple(map(int, point)) for point in data["points"]],
            enabled=bool(data.get("enabled", True)),
        )


@dataclass(slots=True)
class DetectionSettings:
    analysis_fps: float = 5.0
    analysis_width: int = 640
    pixel_difference_threshold: int = 25
    activity_ratio_threshold: float = 0.02
    background_alpha: float = 0.01
    foreground_background_alpha: float = 0.0005
    initialization_ms: int = 1500
    minimum_activity_duration_ms: int = 300
    event_gap_ms: int = 2000
    pre_event_padding_ms: int = 1000
    post_event_padding_ms: int = 1000
    blur_kernel_size: int = 5
    morphology_kernel_size: int = 3
    save_screenshots: bool = True

    def validate(self) -> None:
        if self.analysis_fps <= 0 or self.analysis_width <= 0:
            raise ValueError("Analysis FPS and width must be positive")
        if not 0 <= self.pixel_difference_threshold <= 255:
            raise ValueError("Pixel difference threshold must be between 0 and 255")
        if not 0 <= self.activity_ratio_threshold <= 1:
            raise ValueError("Activity ratio threshold must be between 0 and 1")
        if not 0 < self.background_alpha <= 1:
            raise ValueError("Background alpha must be between 0 and 1")
        if not 0 <= self.foreground_background_alpha <= self.background_alpha:
            raise ValueError("Foreground background alpha must be between 0 and background alpha")
        if self.blur_kernel_size < 1 or self.blur_kernel_size % 2 == 0:
            raise ValueError("Blur kernel size must be a positive odd number")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class DetectionResult:
    timestamp_ms: int
    changed: bool
    change_ratio: float
    changed_pixels: int
    roi_pixels: int


@dataclass(slots=True)
class Event:
    id: int
    roi_id: str
    start_ms: int
    end_ms: int
    peak_change_ratio: float
    peak_timestamp_ms: int
    screenshot: str | None = None

    @property
    def duration_ms(self) -> int:
        return max(0, self.end_ms - self.start_ms)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["duration_ms"] = self.duration_ms
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Event":
        values = {key: data[key] for key in (
            "id", "roi_id", "start_ms", "end_ms", "peak_change_ratio",
            "peak_timestamp_ms", "screenshot",
        ) if key in data}
        values.setdefault("screenshot", None)
        return cls(**values)


@dataclass(slots=True)
class AnalysisResult:
    video_metadata: VideoMetadata
    events: list[Event]
    processing_time_seconds: float
    frames_decoded: int = 0
    frames_analyzed: int = 0
    cancelled: bool = False


@dataclass(slots=True)
class Project:
    video_path: str = ""
    video_size: int | None = None
    rois: list[ROI] = field(default_factory=list)
    settings: DetectionSettings = field(default_factory=DetectionSettings)
    events: list[Event] = field(default_factory=list)
    screenshot_directory: str | None = None

    def refresh_video_fingerprint(self) -> None:
        path = Path(self.video_path)
        self.video_size = path.stat().st_size if path.is_file() else None
