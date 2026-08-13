import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from framesentinel.ui.video_canvas import VideoCanvas


def test_polygon_finish_keeps_incomplete_draft_and_completes_explicitly():
    app = QApplication.instance() or QApplication([])
    canvas = VideoCanvas()
    canvas.resize(400, 300)
    canvas.set_frame(np.zeros((100, 100, 3), dtype=np.uint8))
    canvas.show()
    app.processEvents()

    completed = []
    incomplete = []
    canvas.polygon_completed.connect(completed.append)
    canvas.polygon_incomplete.connect(incomplete.append)
    canvas.begin_polygon()
    rect = canvas.image_rect()
    first = QPoint(round(rect.left() + rect.width() * .2), round(rect.top() + rect.height() * .2))
    second = QPoint(round(rect.left() + rect.width() * .8), round(rect.top() + rect.height() * .2))
    third = QPoint(round(rect.left() + rect.width() * .8), round(rect.top() + rect.height() * .8))
    QTest.mouseClick(canvas, Qt.LeftButton, pos=first)
    QTest.mouseClick(canvas, Qt.LeftButton, pos=second)

    assert not canvas.finish_polygon()
    assert canvas.is_drawing
    assert incomplete == [2]

    QTest.mouseClick(canvas, Qt.LeftButton, pos=third)
    assert canvas.finish_polygon()
    assert not canvas.is_drawing
    assert len(completed) == 1
    assert len(completed[0]) == 3
    canvas.close()
