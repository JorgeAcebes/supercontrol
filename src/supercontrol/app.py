"""Ventana principal de SuperControl con estética editorial suiza (claro / oscuro)."""

from __future__ import annotations

import ctypes
from pathlib import Path
import sys
import time

from PySide6.QtCore import QEvent, Qt, QTimer, Signal, Slot
from PySide6.QtGui import (
    QCloseEvent,
    QGuiApplication,
    QImage,
    QKeySequence,
    QPixmap,
    QResizeEvent,
    QShortcut,
    QShowEvent,
)
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from supercontrol.app_switcher import AppSwitcherPanel
from supercontrol.calibration import CalibrationUpdate, HandCalibrator
from supercontrol.config import (
    AppConfig,
    apply_calibration_profile,
    delete_calibration_profile,
    load_calibration_profiles,
    save_calibration_profile,
    save_user_settings,
)
from supercontrol.gestures import GestureOutput, PointerAction
from supercontrol.input_controller import MouseController
from supercontrol.overlay import CalibrationOverlay, PointerOverlay
from supercontrol.smoothness_dialog import SmoothnessCalibrationDialog
from supercontrol.theme import (
    NoWheelSlider,
    build_float_camera_stylesheet,
    build_float_gesture_label_stylesheet,
    build_main_stylesheet,
    detect_system_dark_mode,
    get_palette,
)
from supercontrol.tracker import HandTrackerThread
from supercontrol.tutorial import GestureTutorialDialog
from supercontrol.window_utils import (
    WS_EX_TOOLWINDOW,
    ensure_hwnd_topmost,
    send_hwnd_behind,
)

# Constantes Win32 para atajo global Ctrl+Alt+P
WM_HOTKEY = 0x0312
MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_NOREPEAT = 0x4000
VK_P = 0x50
HOTKEY_PAUSE_ID = 1

SWISS_LIGHT_STYLESHEET = build_main_stylesheet(dark=False)


class CameraFloatWindow(QWidget):
    """Ventana compacta flotante Always on Top para la vista previa de la cámara."""

    closed = Signal()

    def __init__(self) -> None:
        super().__init__(None)
        self._last_pixmap: QPixmap | None = None
        self._user_hidden = False
        self._dark_mode = False
        self._last_gesture_text = "Cámara desactivada"
        self._last_gesture_tone = "muted"
        self.setWindowTitle("SuperControl: Cámara")
        self.setWindowFlags(
            Qt.WindowType.Window
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setMinimumSize(180, 135)
        self.resize(280, 210)
        self.setStyleSheet("background-color: #ffffff; color: #555555;")

        screen = QGuiApplication.primaryScreen()
        if screen is not None:
            avail = screen.availableGeometry()
            x = avail.x() + avail.width() - self.width() - 16
            y = avail.y() + avail.height() - self.height() - 16
            self.move(max(avail.x(), x), max(avail.y(), y))

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self.gesture_label = QLabel(self._last_gesture_text)
        self.gesture_label.setObjectName("floatGestureLabel")
        self.gesture_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.gesture_label.setFixedHeight(26)
        layout.addWidget(self.gesture_label)

        self.video_label = QLabel("Esperando cámara...")
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.video_label, stretch=1)
        self.apply_theme(False)

    def set_user_hidden(self, hidden: bool) -> None:
        self._user_hidden = bool(hidden)

    def _apply_win32_topmost(self, force: bool = False) -> bool:
        if sys.platform != "win32" or QApplication.platformName() == "offscreen":
            return False
        return ensure_hwnd_topmost(
            int(self.winId()),
            extra_ex_style=WS_EX_TOOLWINDOW,
            force=force,
        )

    def ensure_on_top(self, restore_if_minimized: bool = True, force: bool = False) -> None:
        """Mantiene la ventana flotante siempre visible y encima (incluso tras Win+D)."""
        if self._user_hidden:
            return
        restored = False
        if restore_if_minimized:
            if self.isMinimized():
                self.showNormal()
                restored = True
            if not self.isVisible():
                self.show()
                restored = True
        if not self.isVisible():
            return
        reapplied = self._apply_win32_topmost(force=force or restored)
        if restored or force or reapplied:
            self.raise_()

    def set_gesture_text(self, text: str, tone: str = "muted") -> None:
        if text == self._last_gesture_text and tone == self._last_gesture_tone:
            return
        self._last_gesture_text = text
        self._last_gesture_tone = tone
        self.gesture_label.setText(text)
        self.gesture_label.setStyleSheet(
            build_float_gesture_label_stylesheet(self._dark_mode, tone)
        )

    def apply_theme(self, dark_mode: bool) -> None:
        self._dark_mode = dark_mode
        window_css, label_css = build_float_camera_stylesheet(dark_mode)
        self.setStyleSheet(window_css)
        self.video_label.setStyleSheet(label_css)
        self.gesture_label.setStyleSheet(
            build_float_gesture_label_stylesheet(dark_mode, self._last_gesture_tone)
        )

    def _render_pixmap(self) -> None:
        if self._last_pixmap is None:
            return
        scaled = self._last_pixmap.scaled(
            self.video_label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.video_label.setPixmap(scaled)

    def set_frame(self, image: QImage) -> None:
        self._last_pixmap = QPixmap.fromImage(image)
        self._render_pixmap()

    def clear_frame(self) -> None:
        self._last_pixmap = None
        self.video_label.clear()
        self.video_label.setText("Cámara desactivada")
        self.set_gesture_text("Cámara desactivada", "muted")

    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        self._apply_win32_topmost(force=True)

    def changeEvent(self, event: QEvent) -> None:
        super().changeEvent(event)
        if (
            event.type() == QEvent.Type.WindowStateChange
            and self.isMinimized()
            and not self._user_hidden
        ):
            QTimer.singleShot(0, self.ensure_on_top)

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self._render_pixmap()

    def closeEvent(self, event: QCloseEvent) -> None:
        self._user_hidden = True
        self.closed.emit()
        super().closeEvent(event)


class ControlWindow(QMainWindow):
    """Interfaz de control para activar la cámara y ajustar el seguimiento."""

    def __init__(
        self,
        config: AppConfig | None = None,
        settings_path: Path | None = None,
    ) -> None:
        super().__init__()
        self.config = config if config is not None else AppConfig()
        self._settings_path = settings_path
        self.mouse = MouseController()
        self.overlay = PointerOverlay(self.config)
        self.hand_calibrator = HandCalibrator()
        self.calibration_overlay = CalibrationOverlay()
        self.calibration_overlay.cancelled.connect(self._on_calibration_cancelled)
        self.calibration_overlay.capture_requested.connect(self._on_calibration_capture_requested)
        self.camera_float_window = CameraFloatWindow()
        self.camera_float_window.closed.connect(self._on_float_window_closed)
        self.app_switcher = AppSwitcherPanel(dark_mode=detect_system_dark_mode())
        self.app_switcher.app_selected.connect(self._on_app_switcher_selected)
        self.tracker: HandTrackerThread | None = None
        self._tracking_active = False
        self._manual_paused = False
        self._win32_hotkey_registered = False
        self._calibrating = False
        self._calibration_prompted = False
        self._tutorial_shown_on_start = False
        self._skip_next_start_tutorial = False
        self._practice_delay_next_tutorial = False
        self._onboarding_dismissed = bool(self.config.calibrated)
        self._onboarding_click_tested = bool(self.config.calibrated)
        self.smoothness_dialog: SmoothnessCalibrationDialog | None = None
        self._active_tutorial_dialog: GestureTutorialDialog | None = None
        self._click_feedback_until: float = 0.0
        self._active_profile_name: str | None = None
        self._last_status_text = ""
        self._last_status_color = "muted"
        self._dark_mode = detect_system_dark_mode()
        self._palette = get_palette(self._dark_mode)

        self.setWindowTitle("SuperControl")
        self.setMinimumSize(820, 440)

        if self.config.always_on_top:
            self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, True)

        self._build_ui()
        self._apply_theme(self._dark_mode)
        self._refresh_profiles_combo()
        self._refresh_onboarding_ui()

        self._pause_shortcut = QShortcut(QKeySequence("Ctrl+Alt+P"), self)
        self._pause_shortcut.activated.connect(self.toggle_pause)

        try:
            hints = QGuiApplication.styleHints()
            if hasattr(hints, "colorSchemeChanged"):
                hints.colorSchemeChanged.connect(self._on_color_scheme_changed)
        except Exception:
            pass

        screen = QGuiApplication.primaryScreen()
        if screen is not None:
            avail = screen.availableGeometry()
            self.resize(min(940, max(820, avail.width() - 60)), min(500, max(440, avail.height() - 60)))
        else:
            self.resize(920, 480)

        self.camera_float_window.set_user_hidden(False)
        self.camera_float_window.show()
        self.camera_float_window.ensure_on_top()

        self._topmost_timer = QTimer(self)
        self._topmost_timer.setInterval(350)
        self._topmost_timer.timeout.connect(self._keep_floating_windows_on_top)
        self._topmost_timer.start()

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        outer_layout = QVBoxLayout(central)
        outer_layout.setContentsMargins(0, 0, 0, 0)
        outer_layout.setSpacing(0)

        # Barra superior (apaisada)
        header_container = QWidget()
        header_layout = QHBoxLayout(header_container)
        header_layout.setContentsMargins(28, 20, 28, 14)
        header_layout.setSpacing(16)

        title = QLabel("SuperControl")
        title.setObjectName("heroTitle")
        header_layout.addWidget(title)

        header_layout.addStretch()

        self.status_label = QLabel("Cámara desactivada")
        self.status_label.setObjectName("statusBadge")
        self.status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        header_layout.addWidget(self.status_label, alignment=Qt.AlignmentFlag.AlignVCenter)

        self.tutorial_button = QPushButton("Tutorial")
        self.tutorial_button.setObjectName("linkButton")
        self.tutorial_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.tutorial_button.setToolTip("Abrir la guía interactiva de gestos")
        self.tutorial_button.clicked.connect(lambda: self._show_tutorial_dialog())
        header_layout.addWidget(self.tutorial_button, alignment=Qt.AlignmentFlag.AlignVCenter)

        outer_layout.addWidget(header_container)

        header_divider = QFrame()
        header_divider.setObjectName("headerDivider")
        header_divider.setFrameShape(QFrame.Shape.HLine)
        outer_layout.addWidget(header_divider)

        # Contenido principal en 2 columnas
        main_row = QHBoxLayout()
        main_row.setContentsMargins(28, 20, 28, 24)
        main_row.setSpacing(24)
        outer_layout.addLayout(main_row, stretch=1)

        # Columna izquierda: Cámara y controles principales
        left_col = QVBoxLayout()
        left_col.setSpacing(12)

        self.preview_label = QLabel("Vista previa")
        self.preview_label.setObjectName("previewLabel")
        self.preview_label.setFixedSize(420, 315)
        self.preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        left_col.addWidget(self.preview_label)

        cam_buttons_row = QHBoxLayout()
        cam_buttons_row.setSpacing(10)
        self.toggle_button = QPushButton("Activar cámara")
        self.toggle_button.setObjectName("toggleButton")
        self.toggle_button.setProperty("active", False)
        self.toggle_button.setFixedHeight(42)
        self.toggle_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.toggle_button.setToolTip("Iniciar o detener el seguimiento por cámara")
        self.toggle_button.clicked.connect(self._on_toggle_camera)
        cam_buttons_row.addWidget(self.toggle_button, stretch=1)

        self.float_camera_button = QPushButton("Ocultar cámara flotante")
        self.float_camera_button.setObjectName("secondaryButton")
        self.float_camera_button.setFixedHeight(42)
        self.float_camera_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.float_camera_button.setToolTip(
            "Mostrar u ocultar la ventana compacta de cámara siempre encima"
        )
        self.float_camera_button.clicked.connect(self._on_toggle_float_camera)
        cam_buttons_row.addWidget(self.float_camera_button, stretch=1)
        left_col.addLayout(cam_buttons_row)
        left_col.addStretch()

        left_widget = QWidget()
        left_widget.setFixedWidth(420)
        left_widget.setLayout(left_col)
        main_row.addWidget(left_widget)

        # Columna derecha: Calibración, perfiles y modo avanzado
        right_scroll = QScrollArea()
        right_scroll.setWidgetResizable(True)
        right_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        main_row.addWidget(right_scroll, stretch=1)

        right_content = QWidget()
        right_scroll.setWidget(right_content)
        right_layout = QVBoxLayout(right_content)
        right_layout.setContentsMargins(0, 0, 4, 0)
        right_layout.setSpacing(12)

        # Asistente minimalista de primer uso (3 pasos)
        self.onboarding_card = QFrame()
        self.onboarding_card.setObjectName("onboardingCard")
        onboarding_layout = QVBoxLayout(self.onboarding_card)
        onboarding_layout.setContentsMargins(16, 12, 16, 12)
        onboarding_layout.setSpacing(8)

        onboarding_top = QHBoxLayout()
        onboarding_kicker = QLabel("PRIMEROS PASOS")
        onboarding_kicker.setObjectName("kickerLabel")
        onboarding_top.addWidget(onboarding_kicker)
        onboarding_top.addStretch()

        self.dismiss_onboarding_button = QPushButton("×")
        self.dismiss_onboarding_button.setObjectName("dismissButton")
        self.dismiss_onboarding_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.dismiss_onboarding_button.setToolTip("Ocultar guía de inicio")
        self.dismiss_onboarding_button.clicked.connect(self._on_dismiss_onboarding)
        onboarding_top.addWidget(self.dismiss_onboarding_button)
        onboarding_layout.addLayout(onboarding_top)

        steps_row = QHBoxLayout()
        steps_row.setSpacing(6)
        self.step_camera_label = QLabel("1 Cámara")
        self.step_camera_label.setObjectName("stepPill")
        self.step_calib_label = QLabel("2 Calibración")
        self.step_calib_label.setObjectName("stepPill")
        self.step_click_label = QLabel("3 Prueba de clic")
        self.step_click_label.setObjectName("stepPill")
        steps_row.addWidget(self.step_camera_label)
        steps_row.addWidget(self.step_calib_label)
        steps_row.addWidget(self.step_click_label)
        steps_row.addStretch()
        onboarding_layout.addLayout(steps_row)

        onboarding_action_row = QHBoxLayout()
        onboarding_action_row.setSpacing(10)
        self.onboarding_hint_label = QLabel("")
        self.onboarding_hint_label.setObjectName("mutedValue")
        self.onboarding_hint_label.setWordWrap(True)
        onboarding_action_row.addWidget(self.onboarding_hint_label, stretch=1)

        self.onboarding_test_click_button = QPushButton("Probar clic aquí")
        self.onboarding_test_click_button.setObjectName("secondaryButton")
        self.onboarding_test_click_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.onboarding_test_click_button.setToolTip(
            "Haz clic aquí con el dedo para completar el paso 3"
        )
        self.onboarding_test_click_button.setVisible(False)
        self.onboarding_test_click_button.clicked.connect(
            self._on_onboarding_click_tested
        )
        onboarding_action_row.addWidget(self.onboarding_test_click_button)
        onboarding_layout.addLayout(onboarding_action_row)

        right_layout.addWidget(self.onboarding_card)

        options_card = QFrame()
        options_card.setObjectName("card")
        options_layout = QVBoxLayout(options_card)
        options_layout.setContentsMargins(20, 18, 20, 18)
        options_layout.setSpacing(12)

        # Calibración clásica de 4 esquinas
        calib_header_row = QHBoxLayout()
        calib_section_label = QLabel("CALIBRACIÓN")
        calib_section_label.setObjectName("sectionLabel")
        calib_header_row.addWidget(calib_section_label)
        calib_header_row.addStretch()
        self.help_calibration_button = self._make_help_button(
            0, "Ver cómo apuntar y calibrar el dedo"
        )
        calib_header_row.addWidget(self.help_calibration_button)
        options_layout.addLayout(calib_header_row)

        calib_row = QHBoxLayout()
        calib_row.setSpacing(10)
        self.calibrate_hand_button = QPushButton("Calibrar dedo")
        self.calibrate_hand_button.setObjectName("secondaryButton")
        self.calibrate_hand_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.calibrate_hand_button.setToolTip(
            "Ajusta el área de movimiento cómoda con 4 esquinas"
        )
        self.calibrate_hand_button.clicked.connect(self._on_calibrate_hand_clicked)

        self.reset_calibration_button = QPushButton("Restablecer")
        self.reset_calibration_button.setObjectName("secondaryButton")
        self.reset_calibration_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.reset_calibration_button.setToolTip(
            "Restaura márgenes, sensibilidad y suavidad por defecto"
        )
        self.reset_calibration_button.clicked.connect(self._on_reset_calibration_clicked)

        calib_row.addWidget(self.calibrate_hand_button)
        calib_row.addWidget(self.reset_calibration_button)
        options_layout.addLayout(calib_row)

        divider = QFrame()
        divider.setObjectName("divider")
        divider.setFrameShape(QFrame.Shape.HLine)
        options_layout.addWidget(divider)

        # Perfiles personales claros y directos
        calib_header = QLabel("PERFILES PERSONALES")
        calib_header.setObjectName("sectionLabel")
        options_layout.addWidget(calib_header)

        self.active_profile_label = QLabel("Perfil activo: Ninguno")
        self.active_profile_label.setObjectName("mutedValue")
        options_layout.addWidget(self.active_profile_label)

        self.save_profile_button = QPushButton("Guardar como perfil personal")
        self.save_profile_button.setObjectName("secondaryButton")
        self.save_profile_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.save_profile_button.setToolTip(
            "Guarda tu calibración y ajustes actuales como un perfil personal"
        )
        self.save_profile_button.clicked.connect(self._on_save_profile_clicked)
        options_layout.addWidget(self.save_profile_button)

        choose_profile_label = QLabel("Elegir un perfil guardado")
        choose_profile_label.setObjectName("scaleLabel")
        options_layout.addWidget(choose_profile_label)

        profile_row = QHBoxLayout()
        profile_row.setSpacing(8)
        self.profile_combo = QComboBox()
        self.profile_combo.setMinimumWidth(140)
        self.profile_combo.setToolTip(
            "Selecciona un perfil para cargarlo automáticamente"
        )
        self.profile_combo.activated.connect(self._on_profile_activated)
        profile_row.addWidget(self.profile_combo, stretch=1)

        self.delete_profile_button = QPushButton("Eliminar")
        self.delete_profile_button.setObjectName("secondaryButton")
        self.delete_profile_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.delete_profile_button.setToolTip("Eliminar el perfil seleccionado")
        self.delete_profile_button.clicked.connect(self._on_delete_profile_clicked)
        profile_row.addWidget(self.delete_profile_button)
        options_layout.addLayout(profile_row)

        right_layout.addWidget(options_card)
        right_layout.addStretch()

    def _add_slider_endpoints(
        self, layout: QVBoxLayout, left_text: str, right_text: str
    ) -> None:
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 2)
        left_label = QLabel(left_text)
        left_label.setObjectName("scaleLabel")
        right_label = QLabel(right_text)
        right_label.setObjectName("scaleLabel")
        right_label.setAlignment(Qt.AlignmentFlag.AlignRight)
        row.addWidget(left_label)
        row.addStretch()
        row.addWidget(right_label)
        layout.addLayout(row)

    def _make_help_button(self, step_index: int, tooltip: str) -> QPushButton:
        btn = QPushButton("?")
        btn.setObjectName("helpIconButton")
        btn.setFixedSize(22, 22)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.setToolTip(tooltip)
        btn.clicked.connect(
            lambda _checked=False, idx=step_index: self._show_tutorial_dialog(
                start_index=idx
            )
        )
        return btn

    @staticmethod
    def _cutoff_to_slider(min_cutoff: float) -> int:
        # Más a la derecha = más suavizado (menor min_cutoff)
        raw = int(round(40 - min_cutoff * 10))
        return max(5, min(35, raw))

    @classmethod
    def _format_smoothing_label(cls, min_cutoff: float) -> str:
        slider_value = cls._cutoff_to_slider(min_cutoff)
        if slider_value < 18:
            return "Bajo"
        if slider_value < 29:
            return "Medio"
        return "Alto"

    @staticmethod
    def _format_hand_sensitivity(value: float) -> str:
        if value >= 2.0:
            tag = "Mínimo"
        elif value >= 1.35:
            tag = "Corto"
        elif value <= 0.85:
            tag = "Amplio"
        else:
            tag = "Normal"
        return f"{value:.1f}x ({tag})"

    def _persist_settings(self) -> None:
        if self._settings_path is not None:
            save_user_settings(self.config, self._settings_path)

    def _apply_theme(self, dark_mode: bool) -> None:
        self._dark_mode = dark_mode
        self._palette = get_palette(dark_mode)
        self.setStyleSheet(build_main_stylesheet(dark_mode))
        self.camera_float_window.apply_theme(dark_mode)
        self.app_switcher.apply_theme(dark_mode)
        self.calibration_overlay.apply_theme(dark_mode)
        if self.smoothness_dialog is not None:
            self.smoothness_dialog.apply_theme(dark_mode)
        if self._active_tutorial_dialog is not None:
            self._active_tutorial_dialog.apply_theme(dark_mode)
        self._render_status_style()

    def _on_color_scheme_changed(self, _scheme: object) -> None:
        self._apply_theme(detect_system_dark_mode())

    def _resolve_status_color(self, color: str) -> str:
        p = self._palette
        mapping = {
            "neutral": p.ink,
            "muted": p.muted,
            "subtle": p.subtle,
            "accent": p.accent,
            "danger": p.danger,
            "amber": p.amber,
            "success": p.success,
            "#111111": p.ink,
            "#555555": p.muted,
            "#888888": p.subtle,
            "#1f4bd8": p.accent,
            "#b91c1c": p.danger,
            "#b45309": p.amber,
            "#15803d": p.success,
        }
        return mapping.get(color.lower(), color)

    def _render_status_style(self) -> None:
        p = self._palette
        resolved = self._resolve_status_color(self._last_status_color)
        self.status_label.setStyleSheet(
            f"background-color: {p.surface_alt}; border: 1px solid {p.border}; "
            f"border-radius: 14px; padding: 6px 14px; font-size: 12px; font-weight: 500; color: {resolved};"
        )

    def _set_status(self, text: str, color: str = "#555555") -> None:
        if text == self._last_status_text and color == self._last_status_color:
            return
        self._last_status_text = text
        self._last_status_color = color
        self.status_label.setText(text)
        self._render_status_style()

    def _set_button_active(self, active: bool) -> None:
        self.toggle_button.setText("Desactivar cámara" if active else "Activar cámara")
        self.toggle_button.setProperty("active", active)
        self.toggle_button.style().unpolish(self.toggle_button)
        self.toggle_button.style().polish(self.toggle_button)

    def _set_step_pill_state(self, label: QLabel, state: str) -> None:
        label.setProperty("state", state)
        label.style().unpolish(label)
        label.style().polish(label)

    def _refresh_onboarding_ui(self) -> None:
        self.calibrate_hand_button.setText(
            "Calibrar dedo" if self.config.calibrated else "Calibrar para empezar"
        )
        completed_all = self.config.calibrated and self._onboarding_click_tested
        if self._onboarding_dismissed or completed_all:
            self.onboarding_card.setVisible(False)
            return

        self.onboarding_card.setVisible(True)
        if not self._tracking_active:
            self._set_step_pill_state(self.step_camera_label, "active")
            self._set_step_pill_state(self.step_calib_label, "pending")
            self._set_step_pill_state(self.step_click_label, "pending")
            self.onboarding_hint_label.setText("Activa la cámara para empezar.")
            self.onboarding_test_click_button.setVisible(False)
        elif not self.config.calibrated:
            self._set_step_pill_state(self.step_camera_label, "done")
            self._set_step_pill_state(self.step_calib_label, "active")
            self._set_step_pill_state(self.step_click_label, "pending")
            self.onboarding_hint_label.setText("Pulsa «Calibrar para empezar».")
            self.onboarding_test_click_button.setVisible(False)
        else:
            self._set_step_pill_state(self.step_camera_label, "done")
            self._set_step_pill_state(self.step_calib_label, "done")
            self._set_step_pill_state(self.step_click_label, "active")
            self.onboarding_hint_label.setText(
                "Apunta y haz un clic para comprobar el control."
            )
            self.onboarding_test_click_button.setVisible(True)

    def _on_dismiss_onboarding(self) -> None:
        self._onboarding_dismissed = True
        self._refresh_onboarding_ui()

    def _on_onboarding_click_tested(self) -> None:
        if not self._onboarding_click_tested:
            self._onboarding_click_tested = True
            self._refresh_onboarding_ui()
            self._set_status("Configuración inicial lista", "success")

    def toggle_pause(self) -> None:
        if not self._tracking_active:
            return
        self.set_paused(not self._manual_paused)

    def set_paused(self, paused: bool) -> None:
        if not self._tracking_active:
            return
        self._manual_paused = bool(paused)
        if self._manual_paused:
            self.mouse.force_release_left()
            self._set_status("Pausado (Ctrl+Alt+P)", "amber")
            self.camera_float_window.set_gesture_text("Pausado", "amber")
            if self.overlay.isVisible():
                self.overlay.update_pointer(0.5, 0.5, False, True, is_paused=True)
        else:
            self._set_status("Control reanudado", "accent")
            self.camera_float_window.set_gesture_text("Apuntando", "ink")

    def _register_global_hotkey(self) -> None:
        if (
            sys.platform != "win32"
            or QApplication.platformName() == "offscreen"
            or self._win32_hotkey_registered
        ):
            return
        try:
            from ctypes import wintypes

            user32 = ctypes.windll.user32
            user32.RegisterHotKey.argtypes = [
                wintypes.HWND,
                ctypes.c_int,
                wintypes.UINT,
                wintypes.UINT,
            ]
            user32.RegisterHotKey.restype = wintypes.BOOL
            ok = bool(
                user32.RegisterHotKey(
                    wintypes.HWND(int(self.winId())),
                    HOTKEY_PAUSE_ID,
                    MOD_CONTROL | MOD_ALT | MOD_NOREPEAT,
                    VK_P,
                )
            )
            if ok:
                self._win32_hotkey_registered = True
                # Evita doble disparo cuando Win32 ya captura Ctrl+Alt+P.
                self._pause_shortcut.setEnabled(False)
        except Exception:
            pass

    def _unregister_global_hotkey(self) -> None:
        if sys.platform != "win32" or not self._win32_hotkey_registered:
            return
        try:
            from ctypes import wintypes

            user32 = ctypes.windll.user32
            user32.UnregisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int]
            user32.UnregisterHotKey.restype = wintypes.BOOL
            user32.UnregisterHotKey(wintypes.HWND(int(self.winId())), HOTKEY_PAUSE_ID)
        except Exception:
            pass
        finally:
            self._win32_hotkey_registered = False

    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        self._register_global_hotkey()

    def nativeEvent(self, eventType, message):
        if sys.platform == "win32" and self._win32_hotkey_registered:
            try:
                from ctypes import wintypes

                msg = wintypes.MSG.from_address(int(message))
                if msg.message == WM_HOTKEY and int(msg.wParam) == HOTKEY_PAUSE_ID:
                    self.toggle_pause()
                    return True, 0
            except Exception:
                pass
        return super().nativeEvent(eventType, message)

    def _on_advanced_toggled(self, checked: bool) -> None:
        self.hand_options_widget.setVisible(checked)
        arrow = "▴" if checked else "▾"
        self.advanced_toggle_button.setText(f"Modo avanzado (parámetros de mano) {arrow}")

    def _show_tutorial_dialog(
        self, _checked: bool = False, start_index: int = 0
    ) -> None:
        if isinstance(self.tracker, HandTrackerThread):
            self.tracker.reset_recognizer()
        delay_s = 3.0 if self._practice_delay_next_tutorial else 0.0
        self._practice_delay_next_tutorial = False
        dialog = GestureTutorialDialog(
            self,
            start_index=start_index,
            dont_show_again=not self.config.show_tutorial_on_start,
            dark_mode=self._dark_mode,
            camera_active=self._tracking_active,
            practice_start_delay_s=delay_s,
        )
        dialog.dont_show_again_changed.connect(self._on_tutorial_dont_show_changed)
        self._active_tutorial_dialog = dialog
        QTimer.singleShot(60, lambda: self.overlay.ensure_on_top(force=True))
        try:
            dialog.exec()
        finally:
            self._active_tutorial_dialog = None

    def _on_tutorial_dont_show_changed(self, checked: bool) -> None:
        self.config.show_tutorial_on_start = not checked
        self._persist_settings()

    def _schedule_tutorial_dialog(self) -> None:
        if (
            not self.config.show_tutorial_on_start
            or QApplication.platformName() == "offscreen"
            or not self.isVisible()
        ):
            return
        QTimer.singleShot(150, lambda: self._show_tutorial_dialog())

    def _refresh_profiles_combo(self, select_name: str | None = None) -> None:
        profiles = load_calibration_profiles()
        if select_name is not None:
            self._active_profile_name = select_name if select_name in profiles else None
        elif (
            self._active_profile_name is not None
            and self._active_profile_name not in profiles
        ):
            self._active_profile_name = None

        self.profile_combo.blockSignals(True)
        self.profile_combo.clear()
        if not profiles:
            self.profile_combo.addItem("Sin perfiles guardados")
            self.profile_combo.setEnabled(False)
            self.delete_profile_button.setEnabled(False)
            self.profile_combo.blockSignals(False)
        else:
            self.profile_combo.addItem("Elegir perfil…")
            for name in sorted(profiles.keys()):
                self.profile_combo.addItem(name)
            self.profile_combo.setEnabled(True)
            if self._active_profile_name is not None:
                idx = self.profile_combo.findText(self._active_profile_name)
                self.profile_combo.setCurrentIndex(idx if idx >= 0 else 0)
            else:
                self.profile_combo.setCurrentIndex(0)
            self.delete_profile_button.setEnabled(
                self._active_profile_name is not None
            )
            self.profile_combo.blockSignals(False)

        if self._active_profile_name is not None:
            self.active_profile_label.setText(
                f"Perfil activo: {self._active_profile_name}"
            )
            self.save_profile_button.setVisible(False)
        else:
            self.active_profile_label.setText("Perfil activo: Ninguno")
            self.save_profile_button.setVisible(True)

    def _sync_ui_from_config(self) -> None:
        """Sincroniza el rastreador con los valores actuales de self.config."""
        if self.tracker is not None:
            self.tracker.sync_config()

    def _on_save_profile_clicked(self) -> None:
        name, ok = QInputDialog.getText(
            self,
            "Guardar perfil personal",
            "Nombre del perfil:",
        )
        if not ok or not name.strip():
            return
        clean = name.strip()
        save_calibration_profile(clean, self.config)
        self._refresh_profiles_combo(select_name=clean)
        self._set_status(f"Perfil «{clean}» guardado", "#1f4bd8")

    def _load_profile_by_name(self, name: str) -> None:
        if not name or not self.profile_combo.isEnabled():
            return
        if name == "Elegir perfil…":
            self._active_profile_name = None
            self._refresh_profiles_combo()
            return
        if apply_calibration_profile(name, self.config):
            self._active_profile_name = name
            self._sync_ui_from_config()
            self._persist_settings()
            self._refresh_profiles_combo(select_name=name)
            self._refresh_onboarding_ui()
            self._set_status(f"Perfil «{name}» cargado", "#1f4bd8")

    def _on_profile_activated(self, index: int) -> None:
        if index < 0 or not self.profile_combo.isEnabled():
            return
        self._load_profile_by_name(self.profile_combo.itemText(index))

    def _on_load_profile_clicked(self) -> None:
        self._load_profile_by_name(self.profile_combo.currentText())

    def _on_delete_profile_clicked(self) -> None:
        name = self.profile_combo.currentText()
        if not name or not self.profile_combo.isEnabled():
            return
        reply = QMessageBox.question(
            self,
            "Eliminar perfil",
            f"¿Eliminar el perfil «{name}»?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        if delete_calibration_profile(name):
            self._refresh_profiles_combo()
            self._set_status(f"Perfil «{name}» eliminado", "#555555")

    def _on_reset_advanced_clicked(self) -> None:
        self.config.filter_min_cutoff = 1.2
        self.config.hand_sensitivity = 1.0
        self.config.dwell_click_enabled = True
        self.config.dwell_click_duration = 0.6
        self.config.scroll_rate_sensitivity = 9000.0
        self.config.matrix_gestures_enabled = True
        self.config.two_hand_gestures_enabled = True
        self._sync_ui_from_config()
        self._persist_settings()
        self._set_status("Parámetros avanzados restablecidos", "#555555")

    def _on_toggle_camera(self) -> None:
        if self.tracker is not None and self.tracker.isRunning():
            self._stop_tracking()
        else:
            self._start_tracking()

    def _sync_preview_stream(self) -> None:
        if self.tracker is not None:
            self.tracker.set_preview_enabled(True)

    def _begin_hand_calibration(self) -> None:
        self.hand_calibrator.reset()
        self._calibrating = True
        self.overlay.update_pointer(0.5, 0.5, False, False)
        initial = self.hand_calibrator.process(None, None, time.monotonic())
        self.calibration_overlay.update_state(initial)
        self.calibration_overlay.show()
        self.calibration_overlay.ensure_on_top(force=True)
        self.calibration_overlay.activateWindow()
        self._set_status("Calibrando rango del dedo...", "#1f4bd8")
        self.camera_float_window.set_gesture_text("Calibrando dedo...", "accent")

    def _cancel_hand_calibration(self, show_status: bool = True) -> None:
        if not self._calibrating and not self.calibration_overlay.isVisible():
            return
        self._calibrating = False
        self.hand_calibrator.reset()
        self.calibration_overlay.hide()
        if show_status and self._tracking_active:
            self._set_status("Calibración omitida", "#555555")

    def _handle_calibration_update(
        self,
        update: CalibrationUpdate,
        raw_x: float | None = None,
        raw_y: float | None = None,
    ) -> None:
        if update.finished and update.result is not None:
            res = update.result
            self.config.margin_left = res.margin_left
            self.config.margin_right = res.margin_right
            self.config.margin_top = res.margin_top
            self.config.margin_bottom = res.margin_bottom
            self.config.calibrated = True
            self._persist_settings()
            self._calibrating = False
            self.calibration_overlay.hide()
            if isinstance(self.tracker, HandTrackerThread):
                self.tracker.reset_recognizer()
            self._set_status("Calibración completada", "#1f4bd8")
            self._refresh_onboarding_ui()
            if QApplication.platformName() != "offscreen" and self.isVisible():
                self._open_smoothness_calibration_step()
            elif not self._tutorial_shown_on_start:
                self._tutorial_shown_on_start = True
                self._practice_delay_next_tutorial = True
                self._schedule_tutorial_dialog()
            return
        self.calibration_overlay.update_state(update, raw_x=raw_x, raw_y=raw_y)

    def _clamp_norm_to_window(self, nx: float, ny: float) -> tuple[float, float]:
        """Limita unas coordenadas normalizadas de pantalla al área de SuperControl."""
        screen = QGuiApplication.primaryScreen()
        if screen is None:
            return max(0.0, min(1.0, nx)), max(0.0, min(1.0, ny))
        sgeom = screen.geometry()
        sw = float(max(sgeom.width() - 1, 1))
        sh = float(max(sgeom.height() - 1, 1))
        wgeom = self.geometry()
        min_x = max(0.0, min(1.0, (wgeom.left() - sgeom.x()) / sw))
        max_x = max(min_x, min(1.0, (wgeom.right() - sgeom.x()) / sw))
        min_y = max(0.0, min(1.0, (wgeom.top() - sgeom.y()) / sh))
        max_y = max(min_y, min(1.0, (wgeom.bottom() - sgeom.y()) / sh))
        return max(min_x, min(max_x, nx)), max(min_y, min(max_y, ny))

    def _ask_want_calibration(self) -> bool:
        """Pregunta al usuario si desea calibrar al activar la cámara."""
        if QApplication.platformName() == "offscreen":
            return False
        reply = QMessageBox.question(
            self,
            "Calibración",
            "¿Quieres calibrar ahora?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.Yes,
        )
        return reply == QMessageBox.StandardButton.Yes

    def _open_smoothness_calibration_step(self) -> None:
        self._close_smoothness_dialog()
        dialog = SmoothnessCalibrationDialog(
            initial_slider_value=self._cutoff_to_slider(self.config.filter_min_cutoff),
            parent=self,
            dark_mode=self._dark_mode,
        )
        dialog.smoothing_changed.connect(self._on_smoothing_changed)
        dialog.confirmed.connect(self._on_smoothness_calibration_confirmed)
        self.smoothness_dialog = dialog
        self._set_status("Calibración paso 2: sigue la línea con el dedo", "#1f4bd8")
        dialog.show()
        wgeom = self.geometry()
        d_x = wgeom.x() + max(0, (wgeom.width() - dialog.width()) // 2)
        d_y = wgeom.y() + max(0, (wgeom.height() - dialog.height()) // 2)
        dialog.move(d_x, d_y)
        dialog.raise_()
        dialog.activateWindow()
        self.overlay.ensure_on_top(force=True)

    def _on_smoothness_calibration_confirmed(self) -> None:
        self.smoothness_dialog = None
        self._set_status("Calibración completada", "#1f4bd8")
        if not self._tutorial_shown_on_start:
            self._tutorial_shown_on_start = True
            self._practice_delay_next_tutorial = True
            self._schedule_tutorial_dialog()

    def _close_smoothness_dialog(self) -> None:
        if self.smoothness_dialog is not None:
            dialog = self.smoothness_dialog
            self.smoothness_dialog = None
            dialog.close()

    def _on_calibration_cancelled(self) -> None:
        self._cancel_hand_calibration(show_status=True)

    def _on_calibration_capture_requested(self) -> None:
        if not self._calibrating:
            return
        update = self.hand_calibrator.capture_now(time.monotonic())
        self._handle_calibration_update(update)

    def _on_calibrate_hand_clicked(self) -> None:
        if self.tracker is None or not self.tracker.isRunning():
            self._calibration_prompted = True
            self._skip_next_start_tutorial = True
            self._start_tracking()
        self._begin_hand_calibration()

    def _on_reset_calibration_clicked(self) -> None:
        self._cancel_hand_calibration(show_status=False)
        self.config.margin_left = 0.12
        self.config.margin_right = 0.12
        self.config.margin_top = 0.20
        self.config.margin_bottom = 0.20
        self.config.hand_sensitivity = 1.0
        self.config.filter_min_cutoff = 1.2
        self.config.calibrated = False
        self._onboarding_click_tested = False
        self._onboarding_dismissed = False
        self._active_profile_name = None
        self._refresh_profiles_combo()
        self._persist_settings()
        if self.tracker is not None:
            self.tracker.sync_config()
        if isinstance(self.tracker, HandTrackerThread):
            self.tracker.reset_recognizer()
        self._refresh_onboarding_ui()
        self._set_status("Calibración restablecida", "#555555")

    def _start_tracking(self) -> None:
        self._tracking_active = True
        self._manual_paused = False
        self.tracker = HandTrackerThread(self.config)
        self._sync_preview_stream()
        self.tracker.gesture_signal.connect(self._on_gesture)
        self.tracker.frame_signal.connect(self._on_frame)
        self.tracker.status_signal.connect(lambda msg: self._set_status(msg, "#1f4bd8"))
        self.tracker.error_signal.connect(self._on_tracker_error)
        self.tracker.finished.connect(self._on_tracker_finished)
        self.tracker.start()
        self._set_button_active(True)
        self._refresh_onboarding_ui()
        skip_tutorial = self._skip_next_start_tutorial
        self._skip_next_start_tutorial = False
        if not self._calibration_prompted:
            self._calibration_prompted = True
            if self._ask_want_calibration():
                self._begin_hand_calibration()
            elif not skip_tutorial and not self._tutorial_shown_on_start:
                self._tutorial_shown_on_start = True
                self._schedule_tutorial_dialog()
        elif not skip_tutorial and not self._tutorial_shown_on_start:
            self._tutorial_shown_on_start = True
            self._schedule_tutorial_dialog()

    def _stop_tracking(self) -> None:
        self._tracking_active = False
        self._manual_paused = False
        self._click_feedback_until = 0.0
        self._cancel_hand_calibration(show_status=False)
        self._close_smoothness_dialog()
        if self.tracker is not None:
            self.tracker.stop()
            self.tracker.wait(2000)
        self.mouse.force_release_left()
        self.overlay.update_pointer(0.5, 0.5, False, False)
        self.preview_label.clear()
        self.preview_label.setText("Vista previa")
        self.camera_float_window.clear_frame()
        self._set_button_active(False)
        self._refresh_onboarding_ui()
        self._set_status("Cámara desactivada", "#555555")

    @Slot(object)
    def _on_gesture(self, output: GestureOutput) -> None:
        # Ignora señales encoladas después de detener o cerrar la cámara.
        if not self._tracking_active:
            return

        if (
            self.smoothness_dialog is not None
            and self.smoothness_dialog.isVisible()
        ):
            cx, cy = self._clamp_norm_to_window(output.x, output.y)
            clicked_dialog_btn = False
            if output.action == PointerAction.LEFT_DOWN and output.hand_detected:
                clicked_dialog_btn = self.smoothness_dialog.try_click_button_at_screen_pos(
                    cx, cy
                )
                if clicked_dialog_btn:
                    self._click_feedback_until = time.monotonic() + 0.35
            show_click_feedback = clicked_dialog_btn or (
                time.monotonic() < self._click_feedback_until
            )
            self.overlay.update_pointer(
                cx,
                cy,
                show_click_feedback,
                output.hand_detected,
                dwell_progress=output.dwell_progress,
            )
            self.overlay.ensure_on_top()
            if self.smoothness_dialog is not None and self.smoothness_dialog.isVisible():
                self.smoothness_dialog.update_finger_screen_pos(
                    cx, cy, output.hand_detected
                )
            self.camera_float_window.set_gesture_text(
                "Clic izquierdo" if show_click_feedback else "Calibrando suavidad",
                "accent",
            )
            return

        if (
            self._active_tutorial_dialog is not None
            and self._active_tutorial_dialog.isVisible()
        ):
            clicked_tutorial_ctrl = False
            if output.action == PointerAction.LEFT_DOWN and output.hand_detected:
                clicked_tutorial_ctrl = (
                    self._active_tutorial_dialog.try_click_control_at_screen_pos(
                        output.x, output.y
                    )
                )
                if clicked_tutorial_ctrl:
                    self._click_feedback_until = time.monotonic() + 0.35
            if (
                not clicked_tutorial_ctrl
                and self._active_tutorial_dialog is not None
                and self._active_tutorial_dialog.isVisible()
                and self._active_tutorial_dialog.is_practice_enabled()
            ):
                self._active_tutorial_dialog.on_gesture_output(output)
            show_click_feedback = clicked_tutorial_ctrl or (
                output.is_pinching or time.monotonic() < self._click_feedback_until
            )
            self.overlay.update_pointer(
                output.x,
                output.y,
                show_click_feedback,
                output.hand_detected,
                is_scrolling=output.is_scrolling,
                dwell_progress=output.dwell_progress,
                is_paused=output.is_paused,
                is_shield=output.is_shield,
                is_dial=output.is_dial,
                is_zoom=output.is_zoom,
            )
            self.overlay.ensure_on_top()
            self.camera_float_window.set_gesture_text(
                "Clic izquierdo" if show_click_feedback else "Tutorial",
                "accent",
            )
            return

        if self._manual_paused:
            self.overlay.update_pointer(
                output.x, output.y, False, output.hand_detected, is_paused=True
            )
            self._set_status("Pausado (Ctrl+Alt+P)", "amber")
            self.camera_float_window.set_gesture_text("Pausado", "amber")
            return

        if self._calibrating:
            raw_x = output.raw_x if output.hand_detected else None
            raw_y = output.raw_y if output.hand_detected else None
            update = self.hand_calibrator.process(raw_x, raw_y, time.monotonic())
            self.camera_float_window.set_gesture_text("Calibrando dedo...", "accent")
            self._handle_calibration_update(update, raw_x=raw_x, raw_y=raw_y)
            return

        lost_text = "Mano no detectada"
        click_text = "Clic izquierdo enviado"
        active_text = "Apuntando con el dedo"

        if output.action == PointerAction.HAND_LOST:
            self.overlay.update_pointer(output.x, output.y, False, False)
            self._set_status(lost_text, "#888888")
            self.camera_float_window.set_gesture_text("Sin mano detectada", "muted")
            return

        click_blocked = False
        matrix_status_text = ""
        matrix_status_color = "#1f4bd8"
        float_gesture_text = ""
        float_gesture_tone = "ink"
        if output.action == PointerAction.SCROLL:
            if output.scroll_delta != 0:
                self.mouse.scroll(output.scroll_delta)
        elif output.action == PointerAction.LEFT_DOWN:
            clicked_switcher = (
                self.app_switcher.isVisible()
                and self.app_switcher.try_click_at_screen_pos(output.x, output.y)
            )
            if clicked_switcher:
                self._click_feedback_until = time.monotonic() + 0.35
            else:
                # Clic atómico (mover + pulsar + soltar) para que el botón nunca quede pillado.
                clicked = self.mouse.left_click(output.x, output.y)
                if clicked is False:
                    click_blocked = True
                else:
                    self._click_feedback_until = time.monotonic() + 0.35
                    if self.config.calibrated and not self._onboarding_click_tested:
                        self._on_onboarding_click_tested()
        elif output.action == PointerAction.RIGHT_CLICK:
            clicked = self.mouse.right_click(output.x, output.y)
            if clicked is False:
                click_blocked = True
            else:
                self._click_feedback_until = time.monotonic() + 0.35
                matrix_status_text = "Clic derecho enviado"
                matrix_status_color = "#1f4bd8"
                float_gesture_text = "Clic derecho"
                float_gesture_tone = "accent"
        elif output.action == PointerAction.SWITCH_WINDOW_NEXT:
            self._send_main_window_behind()
            self._switch_window_safe(reverse=False)
            matrix_status_text = "Empuje: ventana siguiente (Alt+Tab)"
            float_gesture_text = "Cambiando app →"
            float_gesture_tone = "accent"
            QTimer.singleShot(80, self._keep_floating_windows_on_top)
        elif output.action == PointerAction.SWITCH_WINDOW_PREV:
            self._send_main_window_behind()
            self._switch_window_safe(reverse=True)
            matrix_status_text = "Empuje: ventana anterior (Alt+Shift+Tab)"
            float_gesture_text = "← Cambiando app"
            float_gesture_tone = "accent"
            QTimer.singleShot(80, self._keep_floating_windows_on_top)
        elif output.action == PointerAction.TOGGLE_APP_SWITCHER:
            self._toggle_app_switcher()
            matrix_status_text = (
                "Selector de apps abierto"
                if self.app_switcher.isVisible()
                else "Selector de apps cerrado"
            )
            float_gesture_text = (
                "Selector de apps"
                if self.app_switcher.isVisible()
                else "Apuntando"
            )
            float_gesture_tone = "accent" if self.app_switcher.isVisible() else "ink"
        elif output.action == PointerAction.SHOW_DESKTOP:
            self.mouse.show_desktop()
            self._schedule_post_desktop_restore()
            matrix_status_text = output.status_hint or "Mostrar escritorio (Win+D)"
            matrix_status_color = "#1f4bd8"
            float_gesture_text = "Escritorio (Win+D)"
            float_gesture_tone = "accent"
        elif output.action == PointerAction.VOLUME_STEP:
            if output.action_delta != 0:
                self.mouse.volume_step(output.action_delta)
                matrix_status_text = output.status_hint or "Dial: volumen"
                float_gesture_text = output.status_hint or "Dial de volumen"
                float_gesture_tone = "success"
        elif output.action == PointerAction.ZOOM:
            if output.action_delta != 0:
                self.mouse.zoom(output.action_delta)
            matrix_status_text = "Zoom 2M (Ctrl + rueda)"
            matrix_status_color = "#1f4bd8"
            float_gesture_text = "Zoom (2 manos)"
            float_gesture_tone = "accent"
        elif output.action == PointerAction.SHIELD_HOLD:
            matrix_status_text = output.status_hint or "Escudo activo"
            float_gesture_text = output.status_hint or "Escudo activo"
            float_gesture_tone = "success"
        elif output.action == PointerAction.NEXT_TAB:
            self.mouse.switch_tab(reverse=False)
            matrix_status_text = "Escudo: pestaña siguiente"
            matrix_status_color = "#1f4bd8"
            float_gesture_text = "Pestaña siguiente →"
            float_gesture_tone = "accent"
        elif output.action == PointerAction.PREV_TAB:
            self.mouse.switch_tab(reverse=True)
            matrix_status_text = "Escudo: pestaña anterior"
            matrix_status_color = "#1f4bd8"
            float_gesture_text = "← Pestaña anterior"
            float_gesture_tone = "accent"
        elif output.action == PointerAction.NONE:
            if output.status_hint:
                matrix_status_text = output.status_hint
                float_gesture_text = output.status_hint
                float_gesture_tone = "success" if output.is_dial else "muted"
        elif (
            output.action == PointerAction.MOVE
            and self.config.move_os_cursor_on_hover
        ):
            self.mouse.move_to(output.x, output.y)

        show_click_feedback = (
            output.is_pinching
            or (output.action == PointerAction.LEFT_DOWN and not click_blocked)
            or (time.monotonic() < self._click_feedback_until)
        )
        self.overlay.update_pointer(
            output.x,
            output.y,
            show_click_feedback,
            output.hand_detected,
            is_scrolling=output.is_scrolling,
            dwell_progress=output.dwell_progress,
            is_paused=output.is_paused,
            is_shield=output.is_shield,
            is_dial=output.is_dial,
            is_zoom=output.is_zoom,
        )

        if click_blocked:
            self._set_status(
                "Clic bloqueado por Windows (ejecuta como administrador)",
                "#888888",
            )
            self.camera_float_window.set_gesture_text("Clic bloqueado", "danger")
            return

        if not output.hand_detected:
            self._set_status(lost_text, "#888888")
            self.camera_float_window.set_gesture_text("Sin mano detectada", "muted")
        elif matrix_status_text:
            self._set_status(matrix_status_text, matrix_status_color)
            self.camera_float_window.set_gesture_text(
                float_gesture_text or matrix_status_text,
                float_gesture_tone,
            )
        elif output.is_scrolling:
            self._set_status("Haciendo scroll", "#1f4bd8")
            self.camera_float_window.set_gesture_text("Scrolleando", "accent")
        elif show_click_feedback:
            self._set_status(click_text, "#1f4bd8")
            self.camera_float_window.set_gesture_text("Clic izquierdo", "accent")
        else:
            self._set_status(active_text, "#111111")
            self.camera_float_window.set_gesture_text("Apuntando", "ink")

    @Slot(QImage)
    def _on_frame(self, image: QImage) -> None:
        self.preview_label.setPixmap(QPixmap.fromImage(image))
        if self.camera_float_window.isVisible():
            self.camera_float_window.set_frame(image)

    @Slot(str)
    def _on_tracker_error(self, message: str) -> None:
        self._tracking_active = False
        self._click_feedback_until = 0.0
        self._cancel_hand_calibration(show_status=False)
        self.mouse.force_release_left()
        self.overlay.update_pointer(0.5, 0.5, False, False)
        self._set_status("Error de cámara o modelo", "#b91c1c")
        QMessageBox.warning(self, "SuperControl: Error", message)

    @Slot()
    def _on_tracker_finished(self) -> None:
        self._tracking_active = False
        self._manual_paused = False
        self._click_feedback_until = 0.0
        self._cancel_hand_calibration(show_status=False)
        self.mouse.force_release_left()
        self.overlay.update_pointer(0.5, 0.5, False, False)
        self._set_button_active(False)
        self._refresh_onboarding_ui()
        if not self._last_status_text.startswith("Error"):
            self._set_status("Cámara desactivada", "#555555")
        self.tracker = None

    def _raise_widget_topmost(self, widget: QWidget, force: bool = False) -> None:
        if not widget.isVisible():
            return
        if sys.platform != "win32" or QApplication.platformName() == "offscreen":
            if force:
                widget.raise_()
            return
        reapplied = ensure_hwnd_topmost(int(widget.winId()), force=force)
        if force or reapplied:
            widget.raise_()

    def _toggle_app_switcher(self) -> None:
        if self.app_switcher.isVisible():
            self.app_switcher.hide()
            return
        windows = self.mouse.list_open_windows(exclude_hwnds=self._own_window_hwnds())
        self.app_switcher.set_windows(windows)
        self.app_switcher.show()
        self.app_switcher.ensure_on_top(force=True)
        self.overlay.ensure_on_top(force=True)

    @Slot(int)
    def _on_app_switcher_selected(self, hwnd: int) -> None:
        self._send_main_window_behind()
        self.mouse.activate_window(hwnd)
        QTimer.singleShot(80, self._keep_floating_windows_on_top)

    def _keep_floating_windows_on_top(self) -> None:
        # 1) La cámara flotante siempre visible encima de otras apps
        self.camera_float_window.ensure_on_top(restore_if_minimized=True)
        # 2) El panel lateral de apps (gesto L) encima de otras apps
        if self.app_switcher.isVisible():
            self.app_switcher.ensure_on_top()
        # 3) La calibración (4 esquinas / suavidad) SIEMPRE queda por encima de la cámara
        if self.calibration_overlay.isVisible():
            self.calibration_overlay.ensure_on_top()
        if self.smoothness_dialog is not None and self.smoothness_dialog.isVisible():
            self._raise_widget_topmost(self.smoothness_dialog)
        # 4) El puntero (bolita) siempre queda en la capa superior absoluta
        self.overlay.ensure_on_top()

    def _schedule_post_desktop_restore(self) -> None:
        for delay_ms in (60, 180, 420):
            QTimer.singleShot(delay_ms, self._keep_floating_windows_on_top)

    def _own_window_hwnds(self) -> set[int]:
        if sys.platform != "win32" or QApplication.platformName() == "offscreen":
            return set()
        hwnds: set[int] = set()
        for widget in (
            self,
            self.camera_float_window,
            self.app_switcher,
            self.overlay,
            self.calibration_overlay,
        ):
            try:
                hwnd = int(widget.winId())
                if hwnd:
                    hwnds.add(hwnd)
            except Exception:
                pass
        return hwnds

    def _send_main_window_behind(self) -> None:
        """Deja que la app seleccionada al cambiar ventana aparezca por encima de ControlWindow."""
        if sys.platform != "win32" or QApplication.platformName() == "offscreen":
            return
        send_hwnd_behind(int(self.winId()))

    def _switch_window_safe(self, reverse: bool = False) -> None:
        excluded = self._own_window_hwnds()
        if excluded:
            try:
                self.mouse.switch_window(reverse=reverse, exclude_hwnds=excluded)
                return
            except TypeError:
                pass
        self.mouse.switch_window(reverse=reverse)

    def _on_toggle_float_camera(self) -> None:
        if self.camera_float_window.isVisible():
            self.camera_float_window.set_user_hidden(True)
            self.camera_float_window.hide()
            self.float_camera_button.setText("Cámara flotante")
        else:
            self.camera_float_window.set_user_hidden(False)
            self.camera_float_window.show()
            self.camera_float_window.ensure_on_top()
            self.float_camera_button.setText("Ocultar cámara flotante")
        self._sync_preview_stream()

    @Slot()
    def _on_float_window_closed(self) -> None:
        self.camera_float_window.set_user_hidden(True)
        self.float_camera_button.setText("Cámara flotante")
        self._sync_preview_stream()

    def _on_smoothing_changed(self, value: int) -> None:
        min_cutoff = max(0.5, (40 - value) / 10.0)
        self.config.filter_min_cutoff = min_cutoff
        self._persist_settings()
        if self.tracker is not None:
            self.tracker.sync_config()

    def _on_hand_sensitivity_changed(self, value: int) -> None:
        sensitivity = max(0.7, min(3.0, value / 10.0))
        self.config.hand_sensitivity = sensitivity
        self._persist_settings()

    def _on_dwell_click_toggled(self, checked: bool) -> None:
        self.config.dwell_click_enabled = checked
        self._persist_settings()

    def _on_dwell_duration_changed(self, value: int) -> None:
        duration = max(0.5, min(5.0, value / 10.0))
        self.config.dwell_click_duration = duration
        self._persist_settings()

    def _on_scroll_speed_changed(self, value: int) -> None:
        rate = value * 1000.0
        self.config.scroll_rate_sensitivity = rate
        self._persist_settings()

    def _on_matrix_gestures_toggled(self, checked: bool) -> None:
        self.config.matrix_gestures_enabled = checked
        self._persist_settings()

    def _on_two_hand_gestures_toggled(self, checked: bool) -> None:
        self.config.two_hand_gestures_enabled = checked
        self._persist_settings()

    def closeEvent(self, event: QCloseEvent) -> None:
        self._tracking_active = False
        self._manual_paused = False
        self._click_feedback_until = 0.0
        self._unregister_global_hotkey()
        self._cancel_hand_calibration(show_status=False)
        self._close_smoothness_dialog()
        self._stop_tracking()
        self._topmost_timer.stop()
        self.mouse.force_release_left()
        self.camera_float_window.set_user_hidden(True)
        self.camera_float_window.hide()
        self.camera_float_window.close()
        self.app_switcher.hide()
        self.app_switcher.close()
        self.calibration_overlay.hide()
        self.calibration_overlay.close()
        self.overlay.hide()
        self.overlay.close()
        super().closeEvent(event)
