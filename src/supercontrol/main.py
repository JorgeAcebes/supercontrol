"""Punto de entrada de la aplicación SuperControl."""

from __future__ import annotations

import atexit
import sys

from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication

from supercontrol.app import ControlWindow
from supercontrol.config import (
    AppConfig,
    DEFAULT_ICON_PATH,
    DEFAULT_SETTINGS_PATH,
    load_user_settings,
)
from supercontrol.input_controller import MouseController
from supercontrol.theme import load_bundled_fonts


def main() -> int:
    atexit.register(MouseController().force_release_left)
    app = QApplication(sys.argv)
    app.setApplicationName("SuperControl")
    load_bundled_fonts()
    if DEFAULT_ICON_PATH.exists():
        app.setWindowIcon(QIcon(str(DEFAULT_ICON_PATH)))
    config = AppConfig()
    load_user_settings(config, DEFAULT_SETTINGS_PATH)
    window = ControlWindow(config, settings_path=DEFAULT_SETTINGS_PATH)
    if DEFAULT_ICON_PATH.exists():
        window.setWindowIcon(QIcon(str(DEFAULT_ICON_PATH)))
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
