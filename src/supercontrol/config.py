"""Configuración central de SuperControl."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
import json
from pathlib import Path
import sys
from typing import Any


def _resolve_resource_path(folder: str, filename: str) -> Path:
    """Devuelve la ruta a un recurso empaquetado o del proyecto."""
    if getattr(sys, "frozen", False):
        bundle_root = Path(getattr(sys, "_MEIPASS", Path(sys.executable).resolve().parent))
        bundled = bundle_root / folder / filename
        if bundled.exists():
            return bundled
        exe_dir = Path(sys.executable).resolve().parent / folder / filename
        if exe_dir.exists():
            return exe_dir
        if folder == "models":
            return Path.home() / ".supercontrol" / "models" / filename
    return PROJECT_ROOT / folder / filename


def _resolve_model_path(filename: str) -> Path:
    """Devuelve la ruta al modelo empaquetado, del proyecto o en ~/.supercontrol/models."""
    return _resolve_resource_path("models", filename)


def _resolve_asset_path(filename: str) -> Path:
    """Devuelve la ruta a un asset visual (icono, etc.) empaquetado o del proyecto."""
    return _resolve_resource_path("assets", filename)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SETTINGS_PATH = Path.home() / ".supercontrol" / "settings.json"
DEFAULT_PROFILES_PATH = Path.home() / ".supercontrol" / "profiles.json"
DEFAULT_ICON_PATH = _resolve_asset_path("supercontrol.ico")
DEFAULT_MODEL_PATH = _resolve_model_path("hand_landmarker.task")
DEFAULT_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
DEFAULT_FACE_MODEL_PATH = _resolve_model_path("face_landmarker.task")
DEFAULT_FACE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)


class ControlMode(Enum):
    """Modo de control del puntero."""

    HAND = "hand"
    EYE = "eye"


@dataclass
class AppConfig:
    """Parámetros configurables para cámara, seguimiento, gestos y overlay."""

    # Modo de control activo
    control_mode: ControlMode = ControlMode.HAND

    # Cámara
    camera_index: int = 0
    camera_width: int = 640
    camera_height: int = 480
    camera_fps: int = 30

    # Márgenes del área activa dentro del fotograma espejado (coordenadas [0, 1])
    margin_left: float = 0.12
    margin_right: float = 0.12
    margin_top: float = 0.20
    margin_bottom: float = 0.20

    # Sensibilidad de movimiento de mano (mayor = menos movimiento necesario)
    hand_sensitivity: float = 1.0
    calibrated: bool = False

    # Filtro One-Euro para suavizado adaptativo del puntero
    filter_min_cutoff: float = 1.2
    filter_beta: float = 0.025
    filter_d_cutoff: float = 1.0

    # Clic por permanencia (mantener el dedo quieto en un punto)
    dwell_click_enabled: bool = True
    dwell_click_duration: float = 0.6
    dwell_delay: float = 0.25
    dwell_radius: float = 0.032
    dwell_rearm_radius: float = 0.025
    dwell_out_grace_frames: int = 3
    hand_lost_grace_s: float = 0.15

    # Scroll continuo tipo joystick (índice + corazón juntos, anular + meñique doblados)
    scroll_enter_ratio: float = 0.38
    scroll_exit_ratio: float = 0.52
    scroll_debounce_frames: int = 3
    scroll_neutral_zone: float = 0.020
    scroll_rate_sensitivity: float = 9000.0
    scroll_deadzone: float = 0.002
    scroll_sensitivity: float = 2200.0
    scroll_click_cooldown: float = 0.30

    # Gestos estilo Matrix (1 mano y 2 manos)
    matrix_gestures_enabled: bool = True
    two_hand_gestures_enabled: bool = True
    matrix_stop_hold_s: float = 0.45
    matrix_stop_move_radius: float = 0.045
    matrix_stop_cooldown_s: float = 0.80
    matrix_swipe_threshold: float = 0.13
    matrix_swipe_window_s: float = 0.45
    matrix_swipe_cooldown_s: float = 0.70
    matrix_fist_debounce_frames: int = 3
    matrix_fist_cooldown_s: float = 1.0
    matrix_rclick_enter_ratio: float = 0.34
    matrix_rclick_exit_ratio: float = 0.46
    matrix_rclick_debounce_frames: int = 2
    matrix_rclick_cooldown_s: float = 0.45
    matrix_dial_enter_ratio: float = 0.48
    matrix_dial_exit_ratio: float = 0.36
    matrix_dial_debounce_frames: int = 3
    matrix_dial_deadzone_rad: float = 0.14
    matrix_dial_step_rad: float = 0.12
    matrix_zoom_pinch_ratio: float = 0.55
    matrix_zoom_deadzone: float = 0.018
    matrix_zoom_sensitivity: float = 1600.0
    matrix_clear_spread_threshold: float = 0.16
    matrix_clear_window_s: float = 0.45
    matrix_clear_cooldown_s: float = 1.0
    matrix_shield_flick_threshold: float = 0.11
    matrix_shield_window_s: float = 0.35
    matrix_shield_cooldown_s: float = 0.55

    # Seguimiento ocular y clic por parpadeo fuerte
    eye_gain_x: float = 2.4
    eye_gain_y: float = 3.2
    eye_head_weight_x: float = 0.55
    eye_head_weight_y: float = 0.75
    eye_calibration_frames: int = 12
    eye_pre_blink_threshold: float = 0.35
    eye_blink_down_threshold: float = 0.62
    eye_blink_up_threshold: float = 0.38
    eye_hard_blink_duration: float = 0.22
    eye_blink_cooldown: float = 0.35

    # Comportamiento del ratón del sistema
    move_os_cursor_on_hover: bool = True
    always_on_top: bool = True
    show_tutorial_on_start: bool = True

    # Apariencia de la bolita blanca semitransparente
    dot_radius: int = 12
    dot_pressed_radius: int = 9
    dot_opacity: float = 0.72
    dot_pressed_opacity: float = 0.92

    # Modelos MediaPipe Tasks
    model_path: Path = field(default_factory=lambda: DEFAULT_MODEL_PATH)
    model_url: str = DEFAULT_MODEL_URL
    face_model_path: Path = field(default_factory=lambda: DEFAULT_FACE_MODEL_PATH)
    face_model_url: str = DEFAULT_FACE_MODEL_URL

    def effective_active_rect(self) -> tuple[float, float, float, float]:
        """Devuelve (left, top, right, bottom) escalado por hand_sensitivity."""
        base_left = self.margin_left
        base_top = self.margin_top
        base_right = 1.0 - self.margin_right
        base_bottom = 1.0 - self.margin_bottom

        cx = (base_left + base_right) * 0.5
        cy = (base_top + base_bottom) * 0.5
        half_w = max(base_right - base_left, 1e-4) * 0.5
        half_h = max(base_bottom - base_top, 1e-4) * 0.5

        scale = 1.0 / max(0.5, min(4.0, float(self.hand_sensitivity)))
        eff_half_w = half_w * scale
        eff_half_h = half_h * scale

        left = max(0.0, min(1.0, cx - eff_half_w))
        right = max(0.0, min(1.0, cx + eff_half_w))
        top = max(0.0, min(1.0, cy - eff_half_h))
        bottom = max(0.0, min(1.0, cy + eff_half_h))

        if right - left < 1e-4:
            center_x = max(0.5e-4, min(1.0 - 0.5e-4, (left + right) * 0.5))
            left = center_x - 0.5e-4
            right = center_x + 0.5e-4
        if bottom - top < 1e-4:
            center_y = max(0.5e-4, min(1.0 - 0.5e-4, (top + bottom) * 0.5))
            top = center_y - 0.5e-4
            bottom = center_y + 0.5e-4

        return left, top, right, bottom


_PERSISTED_FLOAT_RANGES: dict[str, tuple[float, float]] = {
    "margin_left": (0.0, 0.9),
    "margin_right": (0.0, 0.9),
    "margin_top": (0.0, 0.9),
    "margin_bottom": (0.0, 0.9),
    "hand_sensitivity": (0.7, 3.0),
    "dwell_click_duration": (0.5, 5.0),
    "filter_min_cutoff": (0.5, 3.5),
    "scroll_rate_sensitivity": (3000.0, 20000.0),
}

_PERSISTED_BOOL_KEYS: tuple[str, ...] = (
    "calibrated",
    "dwell_click_enabled",
    "matrix_gestures_enabled",
    "two_hand_gestures_enabled",
    "show_tutorial_on_start",
)

_PROFILE_BOOL_KEYS: tuple[str, ...] = (
    "calibrated",
    "dwell_click_enabled",
    "matrix_gestures_enabled",
    "two_hand_gestures_enabled",
)


def load_user_settings(config: AppConfig, path: Path | None = None) -> bool:
    """Carga preferencias de usuario desde JSON validando rangos.

    Devuelve True si el archivo existía y se leyó correctamente, False en caso contrario.
    """
    settings_path = Path(path) if path is not None else DEFAULT_SETTINGS_PATH
    try:
        if not settings_path.exists():
            return False
        raw = json.loads(settings_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return False
    except (OSError, ValueError, TypeError):
        return False

    for key, (low, high) in _PERSISTED_FLOAT_RANGES.items():
        if key not in raw:
            continue
        value = raw[key]
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            val = float(value)
            if val == val:  # descarta NaN
                setattr(config, key, max(low, min(high, val)))

    for key in _PERSISTED_BOOL_KEYS:
        if key in raw and isinstance(raw[key], bool):
            setattr(config, key, raw[key])

    # Garantiza que el rectángulo base conserve un área mínima válida
    if config.margin_left + config.margin_right >= 0.98:
        config.margin_left = 0.12
        config.margin_right = 0.12
    if config.margin_top + config.margin_bottom >= 0.98:
        config.margin_top = 0.20
        config.margin_bottom = 0.20

    return True


def save_user_settings(config: AppConfig, path: Path | None = None) -> None:
    """Guarda preferencias de usuario en JSON de forma atómica."""
    settings_path = Path(path) if path is not None else DEFAULT_SETTINGS_PATH
    data: dict[str, float | bool] = {
        key: float(getattr(config, key)) for key in _PERSISTED_FLOAT_RANGES
    }
    for key in _PERSISTED_BOOL_KEYS:
        data[key] = bool(getattr(config, key))

    settings_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = settings_path.with_suffix(settings_path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_path.replace(settings_path)


def _extract_profile_payload(config: AppConfig) -> dict[str, Any]:
    """Extrae calibración y parámetros avanzados de mano emparejados."""
    payload: dict[str, Any] = {
        key: float(getattr(config, key)) for key in _PERSISTED_FLOAT_RANGES
    }
    for key in _PROFILE_BOOL_KEYS:
        payload[key] = bool(getattr(config, key))
    payload["updated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    return payload


def load_calibration_profiles(path: Path | None = None) -> dict[str, dict[str, Any]]:
    """Carga los perfiles de calibración personal guardados."""
    profiles_path = Path(path) if path is not None else DEFAULT_PROFILES_PATH
    try:
        if not profiles_path.exists():
            return {}
        raw = json.loads(profiles_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return {}
        return {
            str(name): data
            for name, data in raw.items()
            if isinstance(name, str) and name.strip() and isinstance(data, dict)
        }
    except (OSError, ValueError, TypeError):
        return {}


def _write_profiles(profiles: dict[str, dict[str, Any]], profiles_path: Path) -> None:
    profiles_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = profiles_path.with_suffix(profiles_path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(profiles, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_path.replace(profiles_path)


def save_calibration_profile(
    name: str, config: AppConfig, path: Path | None = None
) -> None:
    """Guarda un perfil personal con la calibración y parámetros avanzados de mano."""
    clean_name = name.strip()
    if not clean_name:
        raise ValueError("El nombre del perfil no puede estar vacío.")
    profiles_path = Path(path) if path is not None else DEFAULT_PROFILES_PATH
    profiles = load_calibration_profiles(profiles_path)
    profiles[clean_name] = _extract_profile_payload(config)
    _write_profiles(profiles, profiles_path)


def apply_calibration_profile(
    name: str, config: AppConfig, path: Path | None = None
) -> bool:
    """Aplica un perfil guardado (calibración + parámetros avanzados) a config."""
    profiles = load_calibration_profiles(path)
    data = profiles.get(name)
    if not isinstance(data, dict):
        return False

    for key, (low, high) in _PERSISTED_FLOAT_RANGES.items():
        if key not in data:
            continue
        value = data[key]
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            val = float(value)
            if val == val:
                setattr(config, key, max(low, min(high, val)))

    for key in _PROFILE_BOOL_KEYS:
        if key in data and isinstance(data[key], bool):
            setattr(config, key, data[key])

    if config.margin_left + config.margin_right >= 0.98:
        config.margin_left = 0.12
        config.margin_right = 0.12
    if config.margin_top + config.margin_bottom >= 0.98:
        config.margin_top = 0.20
        config.margin_bottom = 0.20

    return True


def delete_calibration_profile(name: str, path: Path | None = None) -> bool:
    """Elimina un perfil guardado por nombre."""
    profiles_path = Path(path) if path is not None else DEFAULT_PROFILES_PATH
    profiles = load_calibration_profiles(profiles_path)
    if name not in profiles:
        return False
    del profiles[name]
    _write_profiles(profiles, profiles_path)
    return True
