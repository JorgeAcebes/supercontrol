"""Panel lateral compacto Always on Top para conmutar entre aplicaciones abiertas."""

from __future__ import annotations

import ctypes
import sys

from PySide6.QtCore import QPoint, Qt, Signal
from PySide6.QtGui import QGuiApplication, QShowEvent
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from supercontrol.theme import get_palette
from supercontrol.window_utils import ensure_hwnd_topmost


class AppSwitcherPanel(QWidget):
    """Panel lateral izquierdo con las apps abiertas, clicable con ratón o dedo."""

    app_selected = Signal(int)

    PANEL_WIDTH = 260

    def __init__(self, *, dark_mode: bool = False) -> None:
        super().__init__(None)
        self._dark_mode = dark_mode
        self._app_buttons: list[tuple[int, QPushButton]] = []

        self.setWindowTitle("SuperControl: Aplicaciones")
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setFixedWidth(self.PANEL_WIDTH)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        self._container = QFrame(self)
        self._container.setObjectName("switcherContainer")
        outer.addWidget(self._container)

        layout = QVBoxLayout(self._container)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        header = QHBoxLayout()
        header.setSpacing(6)
        self._kicker = QLabel("APLICACIONES")
        self._kicker.setObjectName("switcherKicker")
        header.addWidget(self._kicker)
        header.addStretch()

        self.close_button = QPushButton("×")
        self.close_button.setObjectName("switcherClose")
        self.close_button.setFixedSize(26, 26)
        self.close_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.close_button.clicked.connect(self.hide)
        header.addWidget(self.close_button)
        layout.addLayout(header)

        self._scroll = QScrollArea(self._container)
        self._scroll.setWidgetResizable(True)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._scroll.setFrameShape(QFrame.Shape.NoFrame)
        layout.addWidget(self._scroll)

        self._list_widget = QWidget()
        self._list_layout = QVBoxLayout(self._list_widget)
        self._list_layout.setContentsMargins(0, 0, 0, 0)
        self._list_layout.setSpacing(6)
        self._scroll.setWidget(self._list_widget)

        self._empty_label = QLabel("No hay otras aplicaciones abiertas")
        self._empty_label.setObjectName("switcherEmpty")
        self._empty_label.setWordWrap(True)
        self._empty_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.apply_theme(dark_mode)

    def apply_theme(self, dark_mode: bool) -> None:
        self._dark_mode = dark_mode
        p = get_palette(dark_mode)
        self.setStyleSheet(
            f"""
QFrame#switcherContainer {{
    background-color: {p.bg};
    border: 1px solid {p.border};
    border-radius: 14px;
}}
QLabel#switcherKicker {{
    color: {p.accent};
    font-family: 'Google Sans', 'Segoe UI', sans-serif;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.06em;
    background: transparent;
}}
QLabel#switcherEmpty {{
    color: {p.subtle};
    font-family: 'Google Sans', 'Segoe UI', sans-serif;
    font-size: 12px;
    padding: 12px 4px;
    background: transparent;
}}
QPushButton#switcherClose {{
    background: transparent;
    color: {p.muted};
    border: 1px solid {p.border};
    border-radius: 8px;
    font-size: 15px;
    font-weight: 500;
}}
QPushButton#switcherClose:hover {{
    color: {p.ink};
    border-color: {p.accent};
}}
QPushButton#switcherItem {{
    background-color: {p.surface};
    color: {p.ink};
    border: 1px solid {p.border};
    border-radius: 10px;
    padding: 9px 12px;
    font-family: 'Google Sans', 'Segoe UI', sans-serif;
    font-size: 12px;
    font-weight: 500;
    text-align: left;
}}
QPushButton#switcherItem:hover {{
    background-color: {p.accent_soft};
    border-color: {p.accent};
    color: {p.accent};
}}
QScrollArea {{
    background: transparent;
    border: none;
}}
"""
        )

    def _clear_buttons(self) -> None:
        self._app_buttons.clear()
        while self._list_layout.count():
            item = self._list_layout.takeAt(0)
            widget = item.widget()
            if widget is not None and widget is not self._empty_label:
                widget.deleteLater()

    def set_windows(self, windows: list[tuple[int, str]]) -> None:
        self._clear_buttons()
        if not windows:
            self._empty_label.setParent(self._list_widget)
            self._empty_label.show()
            self._list_layout.addWidget(self._empty_label)
        else:
            self._empty_label.hide()
            for hwnd, title in windows:
                btn = QPushButton(title, self._list_widget)
                btn.setObjectName("switcherItem")
                btn.setCursor(Qt.CursorShape.PointingHandCursor)
                btn.setToolTip(title)
                btn.clicked.connect(
                    lambda _checked=False, h=hwnd: self._on_item_clicked(h)
                )
                self._list_layout.addWidget(btn)
                self._app_buttons.append((hwnd, btn))
        self._list_layout.addStretch()
        self._reposition(len(windows))

    def _on_item_clicked(self, hwnd: int) -> None:
        self.app_selected.emit(hwnd)
        self.hide()

    def _reposition(self, count: int) -> None:
        screen = QGuiApplication.primaryScreen()
        if screen is None:
            self.resize(self.PANEL_WIDTH, 280)
            return
        avail = screen.availableGeometry()
        max_h = int(avail.height() * 0.72)
        desired_h = max(120, min(max_h, 74 + max(1, count) * 44))
        self.resize(self.PANEL_WIDTH, desired_h)
        x = avail.x() + 12
        y = avail.y() + max(12, (avail.height() - desired_h) // 2)
        self.move(x, y)

    def ensure_on_top(self, force: bool = False) -> None:
        if not self.isVisible():
            return
        if sys.platform != "win32" or QApplication.platformName() == "offscreen":
            if force:
                self.raise_()
            return
        reapplied = ensure_hwnd_topmost(int(self.winId()), force=force)
        if force or reapplied:
            self.raise_()

    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        self.ensure_on_top(force=True)

    def try_click_at_screen_pos(self, screen_nx: float, screen_ny: float) -> bool:
        """Permite pulsar con el dedo cualquier app o la X del panel lateral."""
        if not self.isVisible():
            return False
        screen = QGuiApplication.primaryScreen()
        if screen is None:
            return False
        geom = screen.geometry()
        gx = geom.x() + int(round(max(0.0, min(1.0, screen_nx)) * max(geom.width() - 1, 1)))
        gy = geom.y() + int(round(max(0.0, min(1.0, screen_ny)) * max(geom.height() - 1, 1)))
        global_pt = QPoint(gx, gy)
        if self.close_button.isVisible() and self.close_button.rect().contains(
            self.close_button.mapFromGlobal(global_pt)
        ):
            self.close_button.click()
            return True
        for _hwnd, btn in self._app_buttons:
            if btn.isVisible() and btn.isEnabled():
                if btn.rect().contains(btn.mapFromGlobal(global_pt)):
                    btn.click()
                    return True
        return False
