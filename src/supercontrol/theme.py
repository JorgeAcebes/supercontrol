"""Paletas y hojas de estilo minimalistas (claro / oscuro) siguiendo el sistema."""

from __future__ import annotations

from dataclasses import dataclass
import sys

from PySide6.QtCore import Qt
from PySide6.QtGui import QFontDatabase, QGuiApplication, QWheelEvent
from PySide6.QtWidgets import QSlider

from supercontrol.config import DEFAULT_FONT_PATHS


class NoWheelSlider(QSlider):
    """Slider que ignora la rueda del ratón para evitar cambios accidentales."""

    def wheelEvent(self, event: QWheelEvent) -> None:
        event.ignore()


@dataclass(frozen=True)
class ThemePalette:
    bg: str
    surface: str
    surface_alt: str
    border: str
    border_subtle: str
    ink: str
    muted: str
    subtle: str
    accent: str
    accent_hover: str
    accent_soft: str
    accent_hover_bg: str
    danger: str
    amber: str
    success: str
    grid: str
    slider_groove: str
    handle_bg: str
    checkbox_border: str
    toggle_idle_bg: str
    toggle_idle_fg: str


LIGHT_PALETTE = ThemePalette(
    bg="#ffffff",
    surface="#fafafa",
    surface_alt="#f7f7f8",
    border="#e3e3e3",
    border_subtle="#ececec",
    ink="#111111",
    muted="#555555",
    subtle="#767676",
    accent="#1f4bd8",
    accent_hover="#173bb0",
    accent_soft="#eef2ff",
    accent_hover_bg="#f7f9ff",
    danger="#b91c1c",
    amber="#b45309",
    success="#15803d",
    grid="#f0f0f0",
    slider_groove="#e8e8e8",
    handle_bg="#ffffff",
    checkbox_border="#cfcfcf",
    toggle_idle_bg="#111111",
    toggle_idle_fg="#ffffff",
)

DARK_PALETTE = ThemePalette(
    bg="#090909",
    surface="#111111",
    surface_alt="#171717",
    border="#262626",
    border_subtle="#1d1d1d",
    ink="#f2f2f2",
    muted="#a3a3a3",
    subtle="#787878",
    accent="#d4d4d4",
    accent_hover="#ffffff",
    accent_soft="#1f1f1f",
    accent_hover_bg="#1a1a1a",
    danger="#e57373",
    amber="#d6b06a",
    success="#9eb8a0",
    grid="#181818",
    slider_groove="#262626",
    handle_bg="#090909",
    checkbox_border="#3d3d3d",
    toggle_idle_bg="#f2f2f2",
    toggle_idle_fg="#090909",
)


def load_bundled_fonts() -> list[str]:
    """Registra las fuentes Google Sans empaquetadas en Qt y devuelve sus familias."""
    families: list[str] = []
    for font_path in DEFAULT_FONT_PATHS:
        if not font_path.exists():
            continue
        font_id = QFontDatabase.addApplicationFont(str(font_path))
        if font_id >= 0:
            for family in QFontDatabase.applicationFontFamilies(font_id):
                if family not in families:
                    families.append(family)
    return families


def get_palette(dark: bool) -> ThemePalette:
    return DARK_PALETTE if dark else LIGHT_PALETTE


def detect_system_dark_mode() -> bool:
    """Detecta si el sistema operativo está usando modo oscuro."""
    if sys.platform == "win32":
        try:
            import winreg

            key_path = r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize"
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, key_path) as key:
                value, _ = winreg.QueryValueEx(key, "AppsUseLightTheme")
                return int(value) == 0
        except OSError:
            pass

    app = QGuiApplication.instance()
    if app is not None:
        try:
            hints = QGuiApplication.styleHints()
            if hasattr(hints, "colorScheme") and hasattr(Qt, "ColorScheme"):
                return hints.colorScheme() == Qt.ColorScheme.Dark
        except Exception:
            pass

    return False


def build_main_stylesheet(dark: bool = False) -> str:
    p = get_palette(dark)
    accent_fg = p.bg if dark else "#ffffff"
    return f"""
QMainWindow, QWidget {{
    background-color: {p.bg};
    color: {p.ink};
    font-family: 'Google Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    font-size: 13px;
    font-weight: 400;
}}
QToolTip {{
    background-color: {p.surface_alt};
    color: {p.ink};
    border: 1px solid {p.border};
    border-radius: 6px;
    padding: 5px 8px;
    font-size: 11px;
}}
QMenu {{
    background-color: {p.bg};
    color: {p.ink};
    border: 1px solid {p.border};
    border-radius: 10px;
    padding: 4px;
}}
QMenu::item {{
    padding: 7px 14px;
    border-radius: 6px;
    font-size: 12px;
}}
QMenu::item:selected {{
    background-color: {p.accent_soft};
    color: {p.accent};
}}
QMenu::item:disabled {{
    color: {p.subtle};
}}
QScrollArea {{
    background-color: transparent;
    border: none;
}}
QScrollArea > QWidget > QWidget {{
    background-color: transparent;
}}
QScrollBar:vertical {{
    background: transparent;
    width: 6px;
    margin: 4px 0;
}}
QScrollBar::handle:vertical {{
    background: {p.border};
    min-height: 28px;
    border-radius: 3px;
}}
QScrollBar::handle:vertical:hover {{
    background: {p.subtle};
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0px;
}}
QLabel {{
    background-color: transparent;
    color: {p.ink};
}}
QLabel#heroTitle {{
    font-size: 28px;
    font-weight: 500;
    color: {p.ink};
    letter-spacing: -0.015em;
}}
QLabel#kickerLabel {{
    font-size: 11px;
    font-weight: 700;
    color: {p.accent};
    letter-spacing: 0.06em;
}}
QLabel#sectionLabel {{
    font-size: 11px;
    font-weight: 700;
    color: {p.subtle};
    letter-spacing: 0.05em;
    padding-top: 2px;
}}
QLabel#mutedValue {{
    color: {p.muted};
    font-size: 12px;
}}
QLabel#scaleLabel {{
    color: {p.subtle};
    font-size: 11px;
}}
QLabel#statusBadge {{
    background-color: {p.surface_alt};
    border: 1px solid {p.border};
    border-radius: 14px;
    padding: 6px 14px;
    font-size: 12px;
    font-weight: 500;
    color: {p.muted};
}}
QLabel#previewLabel {{
    background-color: {p.surface};
    border: 1px solid {p.border};
    border-radius: 14px;
    color: {p.subtle};
}}
QLabel#stepPill {{
    background-color: {p.surface_alt};
    border: 1px solid {p.border};
    border-radius: 10px;
    padding: 4px 10px;
    font-size: 11px;
    font-weight: 500;
    color: {p.subtle};
}}
QLabel#stepPill[state="active"] {{
    background-color: {p.accent_soft};
    border-color: {p.accent};
    color: {p.accent};
    font-weight: 600;
}}
QLabel#stepPill[state="done"] {{
    background-color: {p.surface};
    border-color: {p.success};
    color: {p.success};
}}
QPushButton#toggleButton {{
    background-color: {p.toggle_idle_bg};
    color: {p.toggle_idle_fg};
    border: 1px solid {p.toggle_idle_bg};
    border-radius: 10px;
    padding: 11px 20px;
    min-height: 18px;
    font-size: 13px;
    font-weight: 500;
}}
QPushButton#toggleButton:hover {{
    background-color: {p.accent};
    color: {accent_fg};
    border-color: {p.accent};
}}
QPushButton#toggleButton[active="true"] {{
    background-color: {p.accent};
    color: {accent_fg};
    border-color: {p.accent};
}}
QPushButton#toggleButton[active="true"]:hover {{
    background-color: {p.accent_hover};
    border-color: {p.accent_hover};
}}
QPushButton#secondaryButton {{
    background-color: {p.bg};
    color: {p.ink};
    border: 1px solid {p.border};
    border-radius: 9px;
    padding: 8px 13px;
    min-height: 16px;
    font-size: 12px;
    font-weight: 500;
}}
QPushButton#secondaryButton:hover {{
    border-color: {p.accent};
    color: {p.accent};
    background-color: {p.accent_hover_bg};
}}
QPushButton#secondaryButton:disabled {{
    color: {p.subtle};
    border-color: {p.border_subtle};
    background-color: {p.surface};
}}
QPushButton#pauseButton {{
    background-color: {p.bg};
    color: {p.ink};
    border: 1px solid {p.border};
    border-radius: 9px;
    padding: 6px 12px;
    font-size: 12px;
    font-weight: 500;
}}
QPushButton#pauseButton:hover {{
    border-color: {p.accent};
    color: {p.accent};
    background-color: {p.accent_hover_bg};
}}
QPushButton#pauseButton:disabled {{
    color: {p.subtle};
    border-color: {p.border_subtle};
    background-color: {p.surface};
}}
QPushButton#pauseButton[paused="true"] {{
    background-color: {p.surface_alt};
    color: {p.amber};
    border-color: {p.amber};
}}
QPushButton#profileMenuButton {{
    background-color: {p.bg};
    color: {p.ink};
    border: 1px solid {p.border};
    border-radius: 9px;
    padding: 4px 0;
    min-height: 22px;
    font-size: 15px;
    font-weight: 600;
}}
QPushButton#profileMenuButton::menu-indicator {{
    image: none;
    width: 0px;
}}
QPushButton#profileMenuButton:hover {{
    border-color: {p.accent};
    color: {p.accent};
    background-color: {p.accent_hover_bg};
}}
QPushButton#helpIconButton {{
    background-color: transparent;
    color: {p.subtle};
    border: 1px solid {p.border};
    border-radius: 11px;
    padding: 0;
    font-size: 11px;
    font-weight: 600;
}}
QPushButton#helpIconButton:hover {{
    border-color: {p.accent};
    color: {p.accent};
    background-color: {p.accent_hover_bg};
}}
QPushButton#dismissButton {{
    background-color: transparent;
    color: {p.subtle};
    border: none;
    padding: 0 4px;
    font-size: 14px;
    font-weight: 500;
}}
QPushButton#dismissButton:hover {{
    color: {p.ink};
}}
QPushButton#linkButton {{
    background-color: transparent;
    color: {p.accent};
    border: none;
    padding: 4px 2px;
    font-size: 12px;
    font-weight: 500;
    text-align: left;
}}
QPushButton#linkButton:hover {{
    text-decoration: underline;
}}
QPushButton:focus {{
    outline: none;
    border-color: {p.accent};
}}
QFrame#card {{
    background-color: {p.bg};
    border: 1px solid {p.border};
    border-radius: 14px;
}}
QFrame#onboardingCard {{
    background-color: {p.surface};
    border: 1px solid {p.border};
    border-radius: 14px;
}}
QFrame#headerDivider, QFrame#divider {{
    background-color: {p.border};
    border: none;
    max-height: 1px;
    min-height: 1px;
}}
QComboBox {{
    background-color: {p.bg};
    color: {p.ink};
    border: 1px solid {p.border};
    border-radius: 9px;
    padding: 7px 12px;
    font-size: 12px;
}}
QComboBox:hover, QComboBox:focus {{
    border-color: {p.accent};
}}
QComboBox:disabled {{
    color: {p.subtle};
    background-color: {p.surface};
}}
QComboBox::drop-down {{
    border: none;
    width: 22px;
}}
QComboBox QAbstractItemView {{
    background-color: {p.bg};
    color: {p.ink};
    border: 1px solid {p.border};
    selection-background-color: {p.accent_soft};
    selection-color: {p.accent};
    outline: 0;
}}
QCheckBox {{
    background-color: transparent;
    spacing: 9px;
    color: {p.ink};
    padding: 2px 0;
}}
QCheckBox::indicator {{
    width: 15px;
    height: 15px;
    border-radius: 4px;
    border: 1.5px solid {p.checkbox_border};
    background-color: {p.bg};
}}
QCheckBox::indicator:hover {{
    border-color: {p.accent};
}}
QCheckBox::indicator:checked {{
    background-color: {p.accent};
    border-color: {p.accent};
}}
QSlider {{
    background-color: transparent;
    min-height: 22px;
}}
QSlider::groove:horizontal {{
    height: 4px;
    background: {p.slider_groove};
    border-radius: 2px;
}}
QSlider::handle:horizontal {{
    background: {p.handle_bg};
    border: 2px solid {p.accent};
    width: 14px;
    height: 14px;
    margin: -5px 0;
    border-radius: 7px;
}}
QSlider::handle:horizontal:hover {{
    background: {p.accent};
}}
QSlider::sub-page:horizontal {{
    background: {p.accent};
    border-radius: 2px;
}}
"""


def build_tutorial_stylesheet(dark: bool = False) -> str:
    p = get_palette(dark)
    accent_fg = p.bg if dark else "#ffffff"
    return f"""
QDialog {{
    background-color: {p.bg};
    color: {p.ink};
    font-family: 'Google Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
}}
QLabel {{
    background-color: transparent;
    color: {p.ink};
}}
QLabel#kicker {{
    font-size: 11px;
    font-weight: 700;
    color: {p.accent};
    letter-spacing: 0.06em;
}}
QLabel#stepTitle {{
    font-size: 22px;
    font-weight: 500;
    color: {p.ink};
}}
QLabel#stepDesc {{
    font-size: 13px;
    color: {p.muted};
}}
QLabel#counter {{
    font-size: 12px;
    color: {p.subtle};
}}
QLabel#practiceBadge {{
    background-color: {p.surface_alt};
    border: 1px solid {p.border};
    border-radius: 10px;
    padding: 4px 10px;
    font-size: 11px;
    font-weight: 500;
    color: {p.muted};
}}
QLabel#practiceBadge[state="waiting"] {{
    background-color: {p.accent_soft};
    border-color: {p.accent};
    color: {p.accent};
}}
QLabel#practiceBadge[state="progress"] {{
    background-color: {p.surface_alt};
    border-color: {p.amber};
    color: {p.amber};
    font-weight: 600;
}}
QLabel#practiceBadge[state="matched"] {{
    background-color: {p.surface};
    border-color: {p.success};
    color: {p.success};
    font-weight: 600;
}}
QLabel#practiceBadge[state="inactive"] {{
    color: {p.subtle};
}}
QPlainTextEdit#scrollPracticeText {{
    background-color: {p.surface};
    color: {p.ink};
    border: 1px solid {p.border};
    border-radius: 12px;
    padding: 12px 16px;
    font-size: 13px;
    line-height: 1.5;
}}
QCheckBox {{
    background-color: transparent;
    spacing: 8px;
    color: {p.muted};
    font-size: 12px;
}}
QCheckBox::indicator {{
    width: 14px;
    height: 14px;
    border-radius: 4px;
    border: 1.5px solid {p.checkbox_border};
    background-color: {p.bg};
}}
QCheckBox::indicator:hover {{
    border-color: {p.accent};
}}
QCheckBox::indicator:checked {{
    background-color: {p.accent};
    border-color: {p.accent};
}}
QPushButton#navBtn {{
    background-color: {p.bg};
    color: {p.ink};
    border: 1px solid {p.border};
    border-radius: 9px;
    padding: 8px 16px;
    font-size: 13px;
    font-weight: 500;
}}
QPushButton#navBtn:hover {{
    border-color: {p.accent};
    color: {p.accent};
    background-color: {p.accent_hover_bg};
}}
QPushButton#navBtn:disabled {{
    color: {p.subtle};
    border-color: {p.border_subtle};
    background-color: {p.surface};
}}
QPushButton#primaryBtn {{
    background-color: {p.accent};
    color: {accent_fg};
    border: 1px solid {p.accent};
    border-radius: 9px;
    padding: 8px 18px;
    font-size: 13px;
    font-weight: 500;
}}
QPushButton#primaryBtn:hover {{
    background-color: {p.accent_hover};
}}
QPushButton#skipBtn {{
    background-color: transparent;
    color: {p.muted};
    border: none;
    padding: 4px 6px;
    font-size: 12px;
    font-weight: 500;
}}
QPushButton#skipBtn:hover {{
    color: {p.accent};
    text-decoration: underline;
}}
"""


def build_smoothness_stylesheet(dark: bool = False) -> str:
    p = get_palette(dark)
    accent_fg = p.bg if dark else "#ffffff"
    return f"""
QDialog {{
    background-color: {p.bg};
    color: {p.ink};
    font-family: 'Google Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
}}
QLabel {{
    background-color: transparent;
    color: {p.ink};
}}
QLabel#kicker {{
    font-size: 11px;
    font-weight: 700;
    color: {p.accent};
    letter-spacing: 0.06em;
}}
QLabel#stepTitle {{
    font-size: 22px;
    font-weight: 500;
    color: {p.ink};
}}
QLabel#stepDesc {{
    font-size: 13px;
    color: {p.muted};
}}
QLabel#valueBadge {{
    background-color: {p.surface_alt};
    border: 1px solid {p.border};
    border-radius: 12px;
    padding: 5px 12px;
    font-size: 12px;
    font-weight: 500;
    color: {p.ink};
}}
QPushButton#secondaryBtn {{
    background-color: {p.bg};
    color: {p.ink};
    border: 1px solid {p.border};
    border-radius: 9px;
    padding: 8px 13px;
    font-size: 12px;
    font-weight: 500;
}}
QPushButton#secondaryBtn:hover {{
    border-color: {p.accent};
    color: {p.accent};
    background-color: {p.accent_hover_bg};
}}
QPushButton#primaryBtn {{
    background-color: {p.accent};
    color: {accent_fg};
    border: 1px solid {p.accent};
    border-radius: 9px;
    padding: 8px 18px;
    font-size: 13px;
    font-weight: 500;
}}
QPushButton#primaryBtn:hover {{
    background-color: {p.accent_hover};
}}
QSlider {{
    background-color: transparent;
    min-height: 24px;
}}
QSlider::groove:horizontal {{
    height: 4px;
    background: {p.slider_groove};
    border-radius: 2px;
}}
QSlider::handle:horizontal {{
    background: {p.handle_bg};
    border: 2px solid {p.accent};
    width: 14px;
    height: 14px;
    margin: -5px 0;
    border-radius: 7px;
}}
QSlider::handle:horizontal:hover {{
    background: {p.accent};
}}
QSlider::sub-page:horizontal {{
    background: {p.accent};
    border-radius: 2px;
}}
"""


def build_float_camera_stylesheet(dark: bool = False) -> tuple[str, str]:
    p = get_palette(dark)
    window_css = f"background-color: {p.bg}; color: {p.muted};"
    label_css = (
        f"background-color: {p.surface}; color: {p.muted}; "
        "font-family: 'Google Sans', 'Segoe UI', sans-serif; font-size: 12px;"
    )
    return window_css, label_css


def build_float_gesture_label_stylesheet(
    dark: bool = False, tone: str = "muted"
) -> str:
    p = get_palette(dark)
    color_map = {
        "muted": p.muted,
        "subtle": p.subtle,
        "ink": p.ink,
        "accent": p.accent,
        "amber": p.amber,
        "danger": p.danger,
        "success": p.success,
    }
    fg = color_map.get(tone, p.muted)
    bg = p.accent_soft if tone == "accent" else p.surface_alt
    return (
        f"background-color: {bg}; color: {fg}; "
        f"border-bottom: 1px solid {p.border}; "
        "padding: 4px 8px; "
        "font-family: 'Google Sans', 'Segoe UI', sans-serif; "
        "font-size: 11px; font-weight: 600;"
    )
