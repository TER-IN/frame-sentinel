from __future__ import annotations

import logging
from pathlib import Path

import cv2
from PySide6.QtCore import QObject, QThread, QTimer, Qt, Signal, Slot
from PySide6.QtGui import QAction, QIcon, QPixmap
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QGroupBox,
    QHBoxLayout, QInputDialog, QLabel, QListWidget, QListWidgetItem, QMainWindow,
    QMessageBox, QProgressBar, QPushButton, QSpinBox, QSplitter, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QWidget,
)

from framesentinel.detection import CancellationToken, VideoAnalyzer
from framesentinel.exporting import export_csv, export_json, load_project, save_project
from framesentinel.models import DetectionSettings, Project, ROI
from framesentinel.ui.video_canvas import VideoCanvas
from framesentinel.ui.widgets import EventSlider
from framesentinel.utils import format_timestamp
from framesentinel.video import VideoOpenError, inspect_video

logger = logging.getLogger(__name__)


class AnalysisWorker(QObject):
    progress = Signal(object)
    completed = Signal(object)
    failed = Signal(str)

    def __init__(self, video_path: str, rois: list[ROI], settings: DetectionSettings, output: Path):
        super().__init__()
        self.video_path, self.rois, self.settings, self.output = video_path, rois, settings, output
        self.token = CancellationToken()

    @Slot()
    def run(self) -> None:
        try:
            result = VideoAnalyzer().analyze(
                self.video_path, self.rois, self.settings, self.progress.emit,
                self.token, self.output,
            )
            self.completed.emit(result)
        except Exception as exc:
            logger.exception("Analysis failed")
            self.failed.emit(str(exc))

    @Slot()
    def cancel(self) -> None:
        self.token.cancel()


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("FrameSentinel")
        self.resize(1280, 840)
        self.project = Project()
        self.metadata = None
        self.capture = None
        self.current_frame = None
        self.current_ms = 0
        self.playing = False
        self.output_directory: Path | None = None
        self.analysis_thread: QThread | None = None
        self.worker: AnalysisWorker | None = None
        self.play_timer = QTimer(self)
        self.play_timer.timeout.connect(self._play_next)
        self._build_ui()
        self._build_menu()
        self._set_video_controls(False)

    def _build_ui(self) -> None:
        root = QWidget()
        outer = QVBoxLayout(root)
        toolbar = QHBoxLayout()
        self.open_button = QPushButton("Open Video")
        self.open_button.clicked.connect(self.open_video_dialog)
        self.save_project_button = QPushButton("Save Project")
        self.save_project_button.clicked.connect(self.save_project_dialog)
        self.load_project_button = QPushButton("Load Project")
        self.load_project_button.clicked.connect(self.load_project_dialog)
        toolbar.addWidget(self.open_button)
        toolbar.addWidget(self.save_project_button)
        toolbar.addWidget(self.load_project_button)
        toolbar.addStretch()
        outer.addLayout(toolbar)

        splitter = QSplitter()
        player_panel = QWidget()
        player_layout = QVBoxLayout(player_panel)
        self.canvas = VideoCanvas()
        self.canvas.polygon_completed.connect(self._polygon_completed)
        self.canvas.drawing_changed.connect(self._roi_drawing_changed)
        self.canvas.polygon_incomplete.connect(self._roi_incomplete)
        player_layout.addWidget(self.canvas, 1)
        controls = QHBoxLayout()
        self.prev_button = QPushButton("◀ Frame")
        self.play_button = QPushButton("Play")
        self.next_button = QPushButton("Frame ▶")
        self.prev_button.clicked.connect(lambda: self._step_frame(-1))
        self.play_button.clicked.connect(self._toggle_play)
        self.next_button.clicked.connect(lambda: self._step_frame(1))
        self.speed_combo = QComboBox()
        self.speed_combo.addItems(["0.5×", "1×", "2×", "4×"])
        self.speed_combo.setCurrentText("1×")
        self.time_label = QLabel("00:00:00.000 / 00:00:00.000")
        controls.addWidget(self.prev_button)
        controls.addWidget(self.play_button)
        controls.addWidget(self.next_button)
        controls.addWidget(self.speed_combo)
        controls.addWidget(self.time_label)
        player_layout.addLayout(controls)
        self.timeline = EventSlider()
        self.timeline.sliderMoved.connect(self._seek)
        player_layout.addWidget(self.timeline)
        splitter.addWidget(player_panel)

        sidebar = QWidget()
        side = QVBoxLayout(sidebar)
        regions = QGroupBox("Regions of Interest")
        regions_layout = QVBoxLayout(regions)
        self.roi_list = QListWidget()
        self.roi_list.itemChanged.connect(self._roi_check_changed)
        regions_layout.addWidget(self.roi_list)
        self.roi_help = QLabel("Click Add Region, then place at least 3 points on the video.")
        self.roi_help.setWordWrap(True)
        regions_layout.addWidget(self.roi_help)
        roi_buttons = QHBoxLayout()
        self.add_roi_button = QPushButton("Add Region")
        self.cancel_roi_button = QPushButton("Cancel Drawing")
        self.cancel_roi_button.setVisible(False)
        self.delete_roi_button = QPushButton("Delete")
        self.add_roi_button.clicked.connect(self._toggle_roi_drawing)
        self.cancel_roi_button.clicked.connect(self.canvas.cancel_polygon)
        self.delete_roi_button.clicked.connect(self._delete_roi)
        roi_buttons.addWidget(self.add_roi_button)
        roi_buttons.addWidget(self.cancel_roi_button)
        roi_buttons.addWidget(self.delete_roi_button)
        regions_layout.addLayout(roi_buttons)
        side.addWidget(regions)
        side.addWidget(self._settings_box())
        self.analyze_button = QPushButton("Analyze")
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setEnabled(False)
        self.analyze_button.clicked.connect(self._start_analysis)
        self.cancel_button.clicked.connect(self._cancel_analysis)
        side.addWidget(self.analyze_button)
        side.addWidget(self.cancel_button)
        splitter.addWidget(sidebar)
        splitter.setSizes([900, 330])
        outer.addWidget(splitter, 1)

        progress_row = QHBoxLayout()
        self.progress = QProgressBar()
        self.progress_status = QLabel("Ready")
        progress_row.addWidget(self.progress, 1)
        progress_row.addWidget(self.progress_status)
        outer.addLayout(progress_row)

        self.events_table = QTableWidget(0, 7)
        self.events_table.setHorizontalHeaderLabels([
            "Event", "Start", "End", "Duration", "ROI", "Peak change", "Screenshot"
        ])
        self.events_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.events_table.cellClicked.connect(self._event_selected)
        self.events_table.cellDoubleClicked.connect(self._event_selected)
        self.events_table.horizontalHeader().setStretchLastSection(True)
        outer.addWidget(self.events_table, 1)
        self.setCentralWidget(root)

    def _settings_box(self) -> QGroupBox:
        box = QGroupBox("Detection Settings")
        form = QFormLayout(box)
        self.sensitivity = QComboBox()
        self.sensitivity.addItems(["High", "Normal", "Low", "Custom"])
        self.sensitivity.setCurrentText("Normal")
        self.ratio = QDoubleSpinBox()
        self.ratio.setRange(0.001, 1.0)
        self.ratio.setDecimals(3)
        self.ratio.setSingleStep(0.005)
        self.ratio.setValue(0.02)
        self.sensitivity.currentTextChanged.connect(self._sensitivity_changed)
        self.min_duration = QSpinBox()
        self.min_duration.setRange(0, 60_000)
        self.min_duration.setValue(300)
        self.min_duration.setSuffix(" ms")
        self.event_gap = QDoubleSpinBox()
        self.event_gap.setRange(0, 60)
        self.event_gap.setValue(2)
        self.event_gap.setSuffix(" s")
        self.detail = QComboBox()
        self.detail.addItems(["Fast (2 FPS / 480 px)", "Balanced (5 FPS / 640 px)", "Detailed (10 FPS / 960 px)"])
        self.detail.setCurrentIndex(1)
        self.screenshots = QCheckBox("Save representative screenshots")
        self.screenshots.setChecked(True)
        reset = QPushButton("Reset Defaults")
        reset.clicked.connect(self._reset_settings)
        form.addRow("Sensitivity", self.sensitivity)
        form.addRow("Change ratio", self.ratio)
        form.addRow("Minimum activity", self.min_duration)
        form.addRow("Event gap", self.event_gap)
        form.addRow("Analysis detail", self.detail)
        form.addRow(self.screenshots)
        form.addRow(reset)
        return box

    def _build_menu(self) -> None:
        file_menu = self.menuBar().addMenu("File")
        actions = [
            ("Open Video…", self.open_video_dialog), ("Load Project…", self.load_project_dialog),
            ("Save Project…", self.save_project_dialog), ("Export JSON…", self.export_json_dialog),
            ("Export CSV…", self.export_csv_dialog),
        ]
        for label, callback in actions:
            action = QAction(label, self)
            action.triggered.connect(callback)
            file_menu.addAction(action)

    @Slot()
    def open_video_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Open Video", "", "Videos (*.mp4 *.avi *.mov *.mkv);;All files (*)")
        if path:
            self.open_video(path)

    def open_video(self, path: str, reset_events: bool = True) -> bool:
        self.canvas.cancel_polygon()
        try:
            metadata = inspect_video(path)
            capture = cv2.VideoCapture(metadata.path)
            ok, frame = capture.read()
            if not ok or frame is None:
                capture.release()
                raise VideoOpenError("The video opened but its first frame could not be decoded")
        except Exception as exc:
            QMessageBox.critical(self, "Unable to open video", str(exc))
            return False
        if self.capture is not None:
            self.capture.release()
        self.capture, self.metadata, self.current_frame = capture, metadata, frame
        self.current_ms = 0
        if reset_events:
            self.project.rois = []
        self.project.video_path = metadata.path
        if reset_events:
            self.project.events = []
        self.canvas.set_frame(frame)
        self.canvas.set_rois(self.project.rois)
        self._refresh_roi_list()
        self.timeline.setRange(0, max(1, metadata.duration_ms))
        self.timeline.setValue(0)
        self.timeline.set_markers([])
        self._update_time()
        self._set_video_controls(True)
        self.events_table.setRowCount(0)
        logger.info("Loaded %s (%dx%d, %.3f FPS)", path, metadata.width, metadata.height, metadata.fps)
        return True

    def _toggle_play(self) -> None:
        if self.capture is None:
            return
        self.playing = not self.playing
        self.play_button.setText("Pause" if self.playing else "Play")
        if self.playing:
            fps = self.metadata.fps if self.metadata and self.metadata.fps > 0 else 25
            speed = float(self.speed_combo.currentText().replace("×", ""))
            self.play_timer.start(max(1, round(1000 / fps / speed)))
        else:
            self.play_timer.stop()

    def _play_next(self) -> None:
        if self.capture is None:
            return
        ok, frame = self.capture.read()
        if not ok:
            self.playing = False
            self.play_timer.stop()
            self.play_button.setText("Play")
            return
        self._show_capture_frame(frame)

    def _step_frame(self, direction: int) -> None:
        if self.capture is None or not self.metadata:
            return
        self.playing = False
        self.play_timer.stop()
        self.play_button.setText("Play")
        frame_ms = 1000 / self.metadata.fps if self.metadata.fps > 0 else 40
        self._seek(round(self.current_ms + direction * frame_ms))

    @Slot(int)
    def _seek(self, timestamp_ms: int) -> None:
        if self.capture is None:
            return
        target = max(0, min(timestamp_ms, self.metadata.duration_ms))
        self.capture.set(cv2.CAP_PROP_POS_MSEC, target)
        ok, frame = self.capture.read()
        if ok and frame is not None:
            self._show_capture_frame(frame)

    def _show_capture_frame(self, frame) -> None:
        self.current_frame = frame
        timestamp = self.capture.get(cv2.CAP_PROP_POS_MSEC)
        self.current_ms = int(round(timestamp)) if timestamp > 0 else self.current_ms
        self.canvas.set_frame(frame)
        self.timeline.blockSignals(True)
        self.timeline.setValue(self.current_ms)
        self.timeline.blockSignals(False)
        self._update_time()

    def _update_time(self) -> None:
        duration = self.metadata.duration_ms if self.metadata else 0
        self.time_label.setText(f"{format_timestamp(self.current_ms)} / {format_timestamp(duration)}")

    @Slot(list)
    def _polygon_completed(self, points: list) -> None:
        name, ok = QInputDialog.getText(self, "Region name", "Name:", text=f"Region {len(self.project.rois) + 1}")
        if ok:
            roi = ROI(name=name.strip() or f"Region {len(self.project.rois) + 1}", points=points)
            self.project.rois.append(roi)
            self._refresh_roi_list()
            self.canvas.set_rois(self.project.rois)

    def _toggle_roi_drawing(self) -> None:
        if self.canvas.is_drawing:
            self.canvas.finish_polygon()
        else:
            self.canvas.begin_polygon()

    @Slot(bool)
    def _roi_drawing_changed(self, drawing: bool) -> None:
        self.add_roi_button.setText("Finish Region" if drawing else "Add Region")
        self.cancel_roi_button.setVisible(drawing)
        self.delete_roi_button.setEnabled(not drawing)
        self.roi_help.setText(
            "Click at least 3 points, then click Finish Region. Double-click or Enter also finishes."
            if drawing else "Click Add Region, then place at least 3 points on the video."
        )

    @Slot(int)
    def _roi_incomplete(self, point_count: int) -> None:
        QMessageBox.information(
            self, "Region incomplete",
            f"A region needs at least 3 points. You currently have {point_count}.",
        )

    def _refresh_roi_list(self) -> None:
        self.roi_list.blockSignals(True)
        self.roi_list.clear()
        for roi in self.project.rois:
            item = QListWidgetItem(roi.name)
            item.setData(Qt.UserRole, roi.id)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked if roi.enabled else Qt.Unchecked)
            self.roi_list.addItem(item)
        self.roi_list.blockSignals(False)

    def _roi_check_changed(self, item: QListWidgetItem) -> None:
        roi_id = item.data(Qt.UserRole)
        for roi in self.project.rois:
            if roi.id == roi_id:
                roi.enabled = item.checkState() == Qt.Checked
        self.canvas.update()

    def _delete_roi(self) -> None:
        item = self.roi_list.currentItem()
        if item:
            roi_id = item.data(Qt.UserRole)
            self.project.rois = [roi for roi in self.project.rois if roi.id != roi_id]
            self._refresh_roi_list()
            self.canvas.set_rois(self.project.rois)

    def _sensitivity_changed(self, label: str) -> None:
        values = {"High": 0.01, "Normal": 0.02, "Low": 0.05}
        if label in values:
            self.ratio.setValue(values[label])
        self.ratio.setEnabled(label == "Custom")

    def _reset_settings(self) -> None:
        self.sensitivity.setCurrentText("Normal")
        self.ratio.setValue(0.02)
        self.min_duration.setValue(300)
        self.event_gap.setValue(2)
        self.detail.setCurrentIndex(1)
        self.screenshots.setChecked(True)

    def _settings(self) -> DetectionSettings:
        fps, width = [(2.0, 480), (5.0, 640), (10.0, 960)][self.detail.currentIndex()]
        return DetectionSettings(
            analysis_fps=fps, analysis_width=width,
            activity_ratio_threshold=self.ratio.value(),
            minimum_activity_duration_ms=self.min_duration.value(),
            event_gap_ms=round(self.event_gap.value() * 1000),
            save_screenshots=self.screenshots.isChecked(),
        )

    def _apply_settings(self, settings: DetectionSettings) -> None:
        self.sensitivity.setCurrentText("Custom")
        self.ratio.setValue(settings.activity_ratio_threshold)
        self.min_duration.setValue(settings.minimum_activity_duration_ms)
        self.event_gap.setValue(settings.event_gap_ms / 1000)
        choices = {(2.0, 480): 0, (5.0, 640): 1, (10.0, 960): 2}
        self.detail.setCurrentIndex(choices.get((settings.analysis_fps, settings.analysis_width), 1))
        self.screenshots.setChecked(settings.save_screenshots)

    def _start_analysis(self) -> None:
        if not self.metadata or not self.project.video_path:
            QMessageBox.warning(self, "No video", "Open a video before starting analysis.")
            return
        if not any(roi.enabled for roi in self.project.rois):
            QMessageBox.warning(self, "No region", "Select at least one enabled region before starting analysis.")
            return
        self.project.settings = self._settings()
        self.output_directory = Path(self.project.video_path).with_suffix("").with_name(
            Path(self.project.video_path).stem + "_framesentinel"
        )
        try:
            self.output_directory.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            QMessageBox.critical(self, "Output directory failed", str(exc))
            return
        self.project.screenshot_directory = str(self.output_directory / "screenshots")
        self.analysis_thread = QThread(self)
        self.worker = AnalysisWorker(
            self.project.video_path, list(self.project.rois), self.project.settings, self.output_directory
        )
        self.worker.moveToThread(self.analysis_thread)
        self.analysis_thread.started.connect(self.worker.run)
        self.worker.progress.connect(self._analysis_progress)
        self.worker.completed.connect(self._analysis_completed)
        self.worker.failed.connect(self._analysis_failed)
        self.worker.completed.connect(self.analysis_thread.quit)
        self.worker.failed.connect(self.analysis_thread.quit)
        self.analysis_thread.finished.connect(self.worker.deleteLater)
        self.analysis_thread.finished.connect(self.analysis_thread.deleteLater)
        self.analyze_button.setEnabled(False)
        self.cancel_button.setEnabled(True)
        self.progress.setValue(0)
        self.progress_status.setText("Analyzing…")
        self.analysis_thread.start()

    def _cancel_analysis(self) -> None:
        if self.worker:
            self.worker.cancel()
            self.progress_status.setText("Cancelling…")

    @Slot(object)
    def _analysis_progress(self, info: dict) -> None:
        self.progress.setValue(info["percent"])
        self.progress_status.setText(
            f"{format_timestamp(info['timestamp_ms'])} / {format_timestamp(info['duration_ms'])} · "
            f"{info['events_found']} events"
        )

    @Slot(object)
    def _analysis_completed(self, result) -> None:
        self.project.events = result.events
        self._populate_events()
        self.progress.setValue(0 if result.cancelled else 100)
        self.progress_status.setText(
            f"{'Cancelled' if result.cancelled else 'Complete'} · {len(result.events)} events · "
            f"{result.processing_time_seconds:.1f} s"
        )
        self.analyze_button.setEnabled(True)
        self.cancel_button.setEnabled(False)
        self.worker = None
        self.analysis_thread = None

    @Slot(str)
    def _analysis_failed(self, message: str) -> None:
        self.analyze_button.setEnabled(True)
        self.cancel_button.setEnabled(False)
        self.progress_status.setText("Analysis failed")
        QMessageBox.critical(self, "Analysis failed", message)
        self.worker = None
        self.analysis_thread = None

    def _populate_events(self) -> None:
        names = {roi.id: roi.name for roi in self.project.rois}
        self.events_table.setRowCount(len(self.project.events))
        for row, event in enumerate(self.project.events):
            values = [
                f"#{event.id}", format_timestamp(event.start_ms), format_timestamp(event.end_ms),
                f"{event.duration_ms / 1000:.2f} s", names.get(event.roi_id, event.roi_id),
                f"{event.peak_change_ratio:.1%}", event.screenshot or "",
            ]
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setData(Qt.UserRole, event.start_ms)
                if column == 6 and event.screenshot and self.output_directory:
                    image_path = self.output_directory / event.screenshot
                    if image_path.exists():
                        item.setIcon(QIcon(QPixmap(str(image_path)).scaled(120, 68, Qt.KeepAspectRatio)))
                self.events_table.setItem(row, column, item)
        self.events_table.resizeRowsToContents()
        self.timeline.set_markers([(event.start_ms, event.end_ms) for event in self.project.events])

    def _event_selected(self, row: int, _column: int) -> None:
        if 0 <= row < len(self.project.events):
            self._seek(max(0, self.project.events[row].start_ms - 1000))

    def export_json_dialog(self) -> None:
        if not self.metadata:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export JSON", "results.json", "JSON (*.json)")
        if path:
            try:
                export_json(path, self.metadata, self.project.settings, self.project.rois, self.project.events)
            except OSError as exc:
                QMessageBox.critical(self, "Export failed", str(exc))

    def export_csv_dialog(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Export CSV", "events.csv", "CSV (*.csv)")
        if path:
            try:
                export_csv(path, self.project.rois, self.project.events)
            except OSError as exc:
                QMessageBox.critical(self, "Export failed", str(exc))

    def save_project_dialog(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Save FrameSentinel Project", "analysis.framesentinel.json",
            "FrameSentinel Project (*.framesentinel.json)",
        )
        if path:
            try:
                self.project.settings = self._settings()
                save_project(path, self.project)
            except (OSError, ValueError) as exc:
                QMessageBox.critical(self, "Save failed", str(exc))

    def load_project_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Load FrameSentinel Project", "",
            "FrameSentinel Project (*.framesentinel.json);;JSON (*.json)",
        )
        if not path:
            return
        try:
            project = load_project(path)
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "Load failed", str(exc))
            return
        video_path = project.video_path
        if not Path(video_path).is_file():
            video_path, _ = QFileDialog.getOpenFileName(self, "Locate project video", "", "Videos (*.mp4 *.avi *.mov *.mkv)")
            if not video_path:
                return
            project.video_path = video_path
        self.project = project
        if self.open_video(video_path, reset_events=False):
            self.project = project
            self.output_directory = Path(project.screenshot_directory).parent if project.screenshot_directory else None
            self.canvas.set_rois(project.rois)
            self._refresh_roi_list()
            self._apply_settings(project.settings)
            self._populate_events()

    def _set_video_controls(self, enabled: bool) -> None:
        for widget in (self.play_button, self.prev_button, self.next_button, self.timeline, self.add_roi_button):
            widget.setEnabled(enabled)

    def closeEvent(self, event) -> None:
        if self.worker:
            self.worker.cancel()
        if self.capture is not None:
            self.capture.release()
        super().closeEvent(event)
