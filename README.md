# FrameSentinel

An offline desktop application for finding meaningful visual changes inside user-drawn regions of prerecorded video. It uses a CPU-friendly running-background detector, groups activity into events, keeps a peak-change screenshot, and lets you jump directly to results.

## Features

- MP4 and other OpenCV-readable video playback, seeking, speed control, and frame stepping
- Multiple polygon ROIs stored in original video coordinates
- Fast/Balanced/Detailed sampling presets and configurable sensitivity
- Slowly adapting background, blur, thresholding, morphology, and ROI-only scoring
- Timestamp-based `IDLE → PENDING → ACTIVE → COOLDOWN` event grouping
- Non-blocking analysis, progress reporting, and cancellation
- Clean and annotated full-resolution screenshots
- Event table, timeline markers, thumbnails, and jump-to-event
- JSON/CSV exports and versioned `.framesentinel.json` save/load
- Command-line analysis API and Qt-independent detector modules

## Install and run

Python 3.10 or newer is required. FFmpeg-backed OpenCV codec availability varies by operating system.

On Debian/Ubuntu Linux with an X11 desktop, Qt also requires:

```bash
sudo apt install libxcb-cursor0
```

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e '.[test]'
framesentinel
```

From a source checkout, this works without installing the package:

```bash
PYTHONPATH=src python -m framesentinel.app
```

In the application: open a video, click **Add Region**, place at least three polygon vertices, then click **Finish Region**. Double-click or Enter also finishes, and **Cancel Drawing** discards the current draft. Name the region and click **Analyze**. Screenshots are written beside the source video in `<video-name>_framesentinel/screenshots`.

## Command-line analysis

The headless path uses exactly the same detector as the UI:

```bash
framesentinel-analyze entrance.mp4 \
  --roi '300,200;800,200;850,750;250,750' \
  --name Entrance --output framesentinel_output
```

This creates `results.json`, `events.csv`, and `screenshots/`.

## Detection model

Frames are sampled by their decoder presentation position, resized with aspect ratio preserved, converted to grayscale, blurred, compared with a slowly adapting floating-point background, thresholded, morphologically cleaned, and masked per ROI. Event confirmation and grouping are a separate timestamp-based module, so another detector (for example, a future person detector) can be introduced without changing event semantics.

Default settings are 5 analysis FPS, 640 px analysis width, 25-level pixel threshold, 2% changed ROI area, 1.5 s background initialization, 300 ms minimum activity, and a 2 s event gap. All algorithm thresholds live in `DetectionSettings`.

## Tests

```bash
.venv/bin/python -m pytest -q
```

The suite covers timestamp conversion, ROI scaling and masks, letterboxing, outside-ROI rejection, initialization, event confirmation/merging/separation/padding, exports, project round-tripping, cancellation, MP4 metadata, screenshots, and an end-to-end synthetic moving-object video.

## Project layout

```text
src/framesentinel/
  detection/   background detector, ROI masks, event state machine, analyzer
  exporting/   JSON, CSV, and project persistence
  models/      typed domain models and settings
  ui/          playback canvas, ROI editor, worker, settings, and results
  utils/       timestamp utilities
  video/       metadata, seeking, and sampled frame iteration
tests/
```

Application logs are stored at `~/.framesentinel/application.log`.
The detector's `debug_images()` method exposes the latest grayscale, background,
difference, ROI mask, and cleaned motion mask for false-positive tuning.
