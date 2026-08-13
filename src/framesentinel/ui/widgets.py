from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import QSlider


class EventSlider(QSlider):
    def __init__(self, parent=None):
        super().__init__(Qt.Horizontal, parent)
        self._markers: list[tuple[int, int]] = []

    def set_markers(self, intervals: list[tuple[int, int]]) -> None:
        self._markers = intervals
        self.update()

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        if self.maximum() <= 0:
            return
        painter = QPainter(self)
        painter.setPen(QColor("#ef4444"))
        usable = max(1, self.width() - 16)
        for start, _end in self._markers:
            x = 8 + round(start / self.maximum() * usable)
            painter.drawLine(x, 2, x, 8)

