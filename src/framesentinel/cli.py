from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from framesentinel.detection import VideoAnalyzer
from framesentinel.exporting import export_csv, export_json
from framesentinel.models import DetectionSettings, ROI


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze a video without launching the desktop UI")
    parser.add_argument("video", type=Path)
    parser.add_argument("--roi", required=True, help="Polygon as x,y;x,y;x,y")
    parser.add_argument("--name", default="Region 1")
    parser.add_argument("--output", type=Path, default=Path("framesentinel_output"))
    parser.add_argument("--analysis-fps", type=float, default=5.0)
    parser.add_argument("--threshold", type=float, default=0.02)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        points = [tuple(map(int, point.split(","))) for point in args.roi.split(";")]
        roi = ROI(args.name, points)
        settings = DetectionSettings(
            analysis_fps=args.analysis_fps, activity_ratio_threshold=args.threshold
        )
        result = VideoAnalyzer().analyze(args.video, [roi], settings, output_directory=args.output)
        export_json(args.output / "results.json", result.video_metadata, settings, [roi], result.events)
        export_csv(args.output / "events.csv", [roi], result.events)
    except (ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))
    print(json.dumps({
        "events": len(result.events), "processing_seconds": result.processing_time_seconds,
        "frames_analyzed": result.frames_analyzed, "output": str(args.output),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
