from __future__ import annotations

import csv
import json
from pathlib import Path

from framesentinel.models import (
    DetectionSettings, Event, Project, ROI, VideoMetadata,
)
from framesentinel.utils import format_timestamp


def export_json(
    path: str | Path, metadata: VideoMetadata, settings: DetectionSettings,
    rois: list[ROI], events: list[Event],
) -> None:
    payload = {
        "video": metadata.to_dict(),
        "analysis_settings": settings.to_dict(),
        "regions": [roi.to_dict() for roi in rois],
        "events": [event.to_dict() for event in events],
    }
    _write_json(path, payload)


def export_csv(path: str | Path, rois: list[ROI], events: list[Event]) -> None:
    names = {roi.id: roi.name for roi in rois}
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "event_id", "roi", "start_timestamp", "end_timestamp",
            "duration_seconds", "peak_change_ratio", "screenshot",
        ])
        writer.writeheader()
        for event in events:
            writer.writerow({
                "event_id": event.id,
                "roi": names.get(event.roi_id, event.roi_id),
                "start_timestamp": format_timestamp(event.start_ms),
                "end_timestamp": format_timestamp(event.end_ms),
                "duration_seconds": f"{event.duration_ms / 1000:.3f}",
                "peak_change_ratio": f"{event.peak_change_ratio:.6f}",
                "screenshot": event.screenshot or "",
            })


def save_project(path: str | Path, project: Project) -> None:
    project.refresh_video_fingerprint()
    _write_json(path, {
        "schema_version": 1,
        "video_path": project.video_path,
        "video_size": project.video_size,
        "regions": [roi.to_dict() for roi in project.rois],
        "analysis_settings": project.settings.to_dict(),
        "events": [event.to_dict() for event in project.events],
        "screenshot_directory": project.screenshot_directory,
    })


def load_project(path: str | Path) -> Project:
    with Path(path).open(encoding="utf-8") as handle:
        payload = json.load(handle)
    if payload.get("schema_version") != 1:
        raise ValueError("Unsupported project file version")
    return Project(
        video_path=payload.get("video_path", ""),
        video_size=payload.get("video_size"),
        rois=[ROI.from_dict(item) for item in payload.get("regions", [])],
        settings=DetectionSettings(**payload.get("analysis_settings", {})),
        events=[Event.from_dict(item) for item in payload.get("events", [])],
        screenshot_directory=payload.get("screenshot_directory"),
    )


def _write_json(path: str | Path, payload: object) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
        handle.write("\n")

