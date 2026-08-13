from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QMouseEvent, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QWidget

from framesentinel.detection.roi import display_to_source
from framesentinel.models import ROI


class VideoCanvas(QWidget):
    polygon_completed = Signal(list)
    drawing_changed = Signal(bool)
    polygon_incomplete = Signal(int)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setMinimumSize(640, 360)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self._image = QImage()
        self._source_size = (0, 0)
        self._rois: list[ROI] = []
        self._drawing = False
        self._draft: list[tuple[int, int]] = []

    def set_frame(self, frame_bgr) -> None:
        height, width, channels = frame_bgr.shape
        rgb = frame_bgr[:, :, ::-1].copy()
        self._image = QImage(rgb.data, width, height, channels * width, QImage.Format_RGB888).copy()
        self._source_size = (width, height)
        self.update()

    def set_rois(self, rois: list[ROI]) -> None:
        self._rois = rois
        self.update()

    def begin_polygon(self) -> None:
        if self._image.isNull():
            return
        if self._drawing:
            return
        self._drawing = True
        self._draft = []
        self.setCursor(Qt.CrossCursor)
        self.setFocus(Qt.MouseFocusReason)
        self.drawing_changed.emit(True)
        self.update()

    def cancel_polygon(self) -> None:
        was_drawing = self._drawing
        self._drawing = False
        self._draft = []
        self.unsetCursor()
        if was_drawing:
            self.drawing_changed.emit(False)
        self.update()

    @property
    def is_drawing(self) -> bool:
        return self._drawing

    def finish_polygon(self) -> bool:
        if not self._drawing:
            return False
        if len(self._draft) < 3:
            self.polygon_incomplete.emit(len(self._draft))
            return False
        points = self._draft[:]
        self.cancel_polygon()
        self.polygon_completed.emit(points)
        return True

    def image_rect(self) -> QRectF:
        if self._image.isNull():
            return QRectF()
        scale = min(self.width() / self._image.width(), self.height() / self._image.height())
        width, height = self._image.width() * scale, self._image.height() * scale
        return QRectF((self.width() - width) / 2, (self.height() - height) / 2, width, height)

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#11151a"))
        image_rect = self.image_rect()
        if self._image.isNull():
            painter.setPen(QColor("#9aa4ad"))
            painter.drawText(self.rect(), Qt.AlignCenter, "Open a video to begin")
            return
        painter.drawPixmap(image_rect.toRect(), QPixmap.fromImage(self._image))
        painter.setRenderHint(QPainter.Antialiasing)
        for roi in self._rois:
            color = QColor("#34d399") if roi.enabled else QColor("#64748b")
            self._draw_polygon(painter, roi.points, image_rect, color, roi.name)
        if self._draft:
            self._draw_polygon(painter, self._draft, image_rect, QColor("#fbbf24"), "New region", False)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if not self._drawing or event.button() != Qt.LeftButton:
            return
        rect = self.image_rect()
        if not rect.contains(event.position()):
            return
        point = display_to_source(
            (event.position().x(), event.position().y()),
            (rect.left(), rect.top(), rect.width(), rect.height()), self._source_size,
        )
        self._draft.append(point)
        self.update()

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        if self._drawing and event.button() == Qt.LeftButton:
            self._finish_polygon()

    def keyPressEvent(self, event) -> None:
        if self._drawing and event.key() in (Qt.Key_Return, Qt.Key_Enter):
            self._finish_polygon()
        elif self._drawing and event.key() == Qt.Key_Escape:
            self.cancel_polygon()
        else:
            super().keyPressEvent(event)

    def _finish_polygon(self) -> None:
        self.finish_polygon()

    def _draw_polygon(
        self, painter: QPainter, points: list[tuple[int, int]], rect: QRectF,
        color: QColor, label: str, closed: bool = True,
    ) -> None:
        source_width, source_height = self._source_size
        mapped = [QPointF(
            rect.left() + x * rect.width() / source_width,
            rect.top() + y * rect.height() / source_height,
        ) for x, y in points]
        painter.setPen(QPen(color, 2))
        for first, second in zip(mapped, mapped[1:]):
            painter.drawLine(first, second)
        if closed and len(mapped) >= 3:
            painter.drawLine(mapped[-1], mapped[0])
        painter.setBrush(color)
        for point in mapped:
            painter.drawEllipse(point, 4, 4)
        if mapped:
            painter.drawText(mapped[0] + QPointF(7, -7), label)
