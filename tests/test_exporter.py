import csv
import json

from framesentinel.exporting import export_csv, export_json, load_project, save_project
from framesentinel.models import DetectionSettings, Event, Project, ROI, VideoMetadata


def test_json_csv_and_project_round_trip(tmp_path):
    video = tmp_path / "video.mp4"
    video.write_bytes(b"fingerprint")
    roi = ROI("Entrance", [(0, 0), (9, 0), (9, 9)])
    event = Event(1, roi.id, 1000, 2500, .123, 1600, "screenshots/event_0001.jpg")
    metadata = VideoMetadata(str(video), 10, 10, 25, 100, 4000)
    settings = DetectionSettings()

    export_json(tmp_path / "results.json", metadata, settings, [roi], [event])
    payload = json.loads((tmp_path / "results.json").read_text())
    assert payload["events"][0]["duration_ms"] == 1500
    export_csv(tmp_path / "events.csv", [roi], [event])
    rows = list(csv.DictReader((tmp_path / "events.csv").open()))
    assert rows[0]["roi"] == "Entrance"
    assert rows[0]["start_timestamp"] == "00:00:01.000"

    project = Project(str(video), rois=[roi], settings=settings, events=[event])
    save_project(tmp_path / "saved.framesentinel.json", project)
    restored = load_project(tmp_path / "saved.framesentinel.json")
    assert restored.video_size == len(b"fingerprint")
    assert restored.rois[0].points == roi.points
    assert restored.events[0].peak_change_ratio == .123
