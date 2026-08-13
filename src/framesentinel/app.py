from __future__ import annotations

import logging
import os
import sys
import tempfile
from ctypes import CDLL
from pathlib import Path

from PySide6.QtWidgets import QApplication


def configure_logging() -> None:
    preferred = Path.home() / ".framesentinel"
    try:
        preferred.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(preferred / "application.log")
        log_dir = preferred
    except OSError:
        log_dir = Path(tempfile.gettempdir()) / "framesentinel"
        log_dir.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_dir / "application.log")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        handlers=[file_handler, logging.StreamHandler()],
    )
    if log_dir != preferred:
        logging.getLogger(__name__).warning("Preferred log directory is unavailable; using %s", log_dir)


def main() -> int:
    configure_logging()
    # GUI-enabled OpenCV wheels set this during import and can redirect PySide6
    # to an ABI-incompatible bundled Qt plugin. Keep startup robust for existing
    # environments while the declared dependency uses opencv-python-headless.
    from framesentinel.ui.main_window import MainWindow

    plugin_path = os.environ.get("QT_QPA_PLATFORM_PLUGIN_PATH", "")
    if "site-packages/cv2/qt" in plugin_path.replace("\\", "/"):
        os.environ.pop("QT_QPA_PLATFORM_PLUGIN_PATH", None)
        os.environ.pop("QT_QPA_FONTDIR", None)
    if not _xcb_runtime_available():
        message = (
            "The Qt X11 runtime is missing libxcb-cursor.so.0. "
            "Install it with: sudo apt install libxcb-cursor0"
        )
        logging.getLogger(__name__).critical(message)
        print(message, file=sys.stderr)
        return 1
    application = QApplication(sys.argv)
    application.setApplicationName("FrameSentinel")
    application.setApplicationDisplayName("FrameSentinel")
    application.setDesktopFileName("framesentinel")
    window = MainWindow()
    window.show()
    return application.exec()


def _xcb_runtime_available() -> bool:
    if not sys.platform.startswith("linux"):
        return True
    platform = os.environ.get("QT_QPA_PLATFORM", "")
    session = os.environ.get("XDG_SESSION_TYPE", "").lower()
    if platform and platform != "xcb":
        return True
    if not platform and session == "wayland":
        return True
    if not os.environ.get("DISPLAY") and platform != "xcb":
        return True
    try:
        CDLL("libxcb-cursor.so.0")
    except OSError:
        return False
    return True


if __name__ == "__main__":
    raise SystemExit(main())
