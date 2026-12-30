"""Seguimiento de mirada y clic por parpadeo fuerte con MediaPipe FaceLandmarker."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

from supercontrol.config import AppConfig
from supercontrol.gestures import GestureOutput, GestureType, PointerAction
from supercontrol.smoothing import Point2DSmoother

# Índices de landmarks de MediaPipe FaceLandmarker (478 puntos con iris)
NOSE_TIP = 1

# Ojo derecho (anatómico)
RIGHT_EYE_OUTER = 33
RIGHT_EYE_INNER = 133
RIGHT_EYE_UPPER = 159
RIGHT_EYE_LOWER = 145
RIGHT_IRIS_CENTER = 468

# Ojo izquierdo (anatómico)
LEFT_EYE_INNER = 362
LEFT_EYE_OUTER = 263
LEFT_EYE_UPPER = 386
LEFT_EYE_LOWER = 374
LEFT_IRIS_CENTER = 473


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    if value < low:
        return low
    if value > high:
        return high
    return value


def _landmark_xy(landmark: Any) -> tuple[float, float]:
    if hasattr(landmark, "x") and hasattr(landmark, "y"):
        return float(landmark.x), float(landmark.y)
    return float(landmark[0]), float(landmark[1])


def _extract_blendshapes(blendshapes: Any) -> dict[str, float]:
    """Normaliza blendshapes (dict o lista de Category) a dict[str, float]."""
    if not blendshapes:
        return {}
    if isinstance(blendshapes, Mapping):
        return {str(k): float(v) for k, v in blendshapes.items()}
    result: dict[str, float] = {}
    for item in blendshapes:
        name = getattr(item, "category_name", None)
        score = getattr(item, "score", None)
        if name is not None and score is not None:
            result[str(name)] = float(score)
    return result


class EyeGazeRecognizer:
    """Convierte landmarks faciales y blendshapes en acciones de puntero y clic."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.smoother = Point2DSmoother(
            min_cutoff=max(0.4, config.filter_min_cutoff * 0.7),
            beta=config.filter_beta * 0.6,
            d_cutoff=config.filter_d_cutoff,
        )
        self._center_x: float | None = None
        self._center_y: float | None = None
        self._calib_samples: list[tuple[float, float]] = []
        self._is_clicking: bool = False
        self._blink_start_time: float | None = None
        self._cooldown_until: float = 0.0
        self._last_pos: tuple[float, float] | None = None

    def sync_smoothing_params(self) -> None:
        """Sincroniza los parámetros del filtro con la configuración actual."""
        self.smoother.update_params(
            min_cutoff=max(0.4, self.config.filter_min_cutoff * 0.7),
            beta=self.config.filter_beta * 0.6,
            d_cutoff=self.config.filter_d_cutoff,
        )

    def recalibrate(self) -> None:
        """Borra el centro de mirada para recalibrar con los próximos fotogramas."""
        self._center_x = None
        self._center_y = None
        self._calib_samples.clear()

    def reset(self) -> None:
        """Reinicia por completo el estado del reconocedor ocular."""
        self._center_x = None
        self._center_y = None
        self._calib_samples.clear()
        self._is_clicking = False
        self._blink_start_time = None
        self._cooldown_until = 0.0
        self._last_pos = None
        self.smoother.reset()

    def _compute_blink_score(
        self,
        landmarks: Sequence[Any],
        blendshape_map: dict[str, float],
    ) -> float:
        if "eyeBlinkLeft" in blendshape_map and "eyeBlinkRight" in blendshape_map:
            blink_l = blendshape_map["eyeBlinkLeft"]
            blink_r = blendshape_map["eyeBlinkRight"]
            squint_avg = 0.5 * (
                blendshape_map.get("eyeSquintLeft", 0.0)
                + blendshape_map.get("eyeSquintRight", 0.0)
            )
            # Cierre bilateral ponderado para evitar ruido de un solo ojo
            base = min(blink_l, blink_r) * 0.4 + 0.5 * (blink_l + blink_r) * 0.6
            if base >= 0.35:
                return _clamp(base + 0.20 * squint_avg, 0.0, 1.0)
            return _clamp(base, 0.0, 1.0)

        # Fallback por Eye Aspect Ratio (EAR) cuando no hay blendshapes
        r_outer_x, _ = _landmark_xy(landmarks[RIGHT_EYE_OUTER])
        r_inner_x, _ = _landmark_xy(landmarks[RIGHT_EYE_INNER])
        _, r_upper_y = _landmark_xy(landmarks[RIGHT_EYE_UPPER])
        _, r_lower_y = _landmark_xy(landmarks[RIGHT_EYE_LOWER])

        l_inner_x, _ = _landmark_xy(landmarks[LEFT_EYE_INNER])
        l_outer_x, _ = _landmark_xy(landmarks[LEFT_EYE_OUTER])
        _, l_upper_y = _landmark_xy(landmarks[LEFT_EYE_UPPER])
        _, l_lower_y = _landmark_xy(landmarks[LEFT_EYE_LOWER])

        ear_r = abs(r_lower_y - r_upper_y) / max(abs(r_inner_x - r_outer_x), 1e-4)
        ear_l = abs(l_lower_y - l_upper_y) / max(abs(l_outer_x - l_inner_x), 1e-4)
        ear = 0.5 * (ear_r + ear_l)
        # ear >= 0.28 -> 0.0 (abierto), ear <= 0.12 -> 1.0 (cerrado)
        return _clamp((0.28 - ear) / (0.28 - 0.12), 0.0, 1.0)

    def _compute_raw_gaze(self, landmarks: Sequence[Any]) -> tuple[float, float]:
        cfg = self.config

        r_outer_x, r_outer_y = _landmark_xy(landmarks[RIGHT_EYE_OUTER])
        r_inner_x, r_inner_y = _landmark_xy(landmarks[RIGHT_EYE_INNER])
        r_iris_x, r_iris_y = _landmark_xy(landmarks[RIGHT_IRIS_CENTER])

        l_inner_x, l_inner_y = _landmark_xy(landmarks[LEFT_EYE_INNER])
        l_outer_x, l_outer_y = _landmark_xy(landmarks[LEFT_EYE_OUTER])
        l_iris_x, l_iris_y = _landmark_xy(landmarks[LEFT_IRIS_CENTER])

        # Ojo derecho: normalizar ambos ejes por el ancho ocular
        r_eye_w = max(max(r_outer_x, r_inner_x) - min(r_outer_x, r_inner_x), 1e-4)
        r_mid_x = 0.5 * (r_outer_x + r_inner_x)
        r_mid_y = 0.5 * (r_outer_y + r_inner_y)
        rel_x_r = (r_iris_x - r_mid_x) / r_eye_w
        rel_y_r = (r_iris_y - r_mid_y) / r_eye_w

        # Ojo izquierdo
        l_eye_w = max(max(l_outer_x, l_inner_x) - min(l_outer_x, l_inner_x), 1e-4)
        l_mid_x = 0.5 * (l_outer_x + l_inner_x)
        l_mid_y = 0.5 * (l_outer_y + l_inner_y)
        rel_x_l = (l_iris_x - l_mid_x) / l_eye_w
        rel_y_l = (l_iris_y - l_mid_y) / l_eye_w

        iris_x = 0.5 * (rel_x_r + rel_x_l)
        iris_y = 0.5 * (rel_y_r + rel_y_l)

        # Orientación de la cabeza invariante a traslación y escala
        nose_x, nose_y = _landmark_xy(landmarks[NOSE_TIP])
        eye_mid_x = 0.5 * (r_outer_x + l_outer_x)
        eye_mid_y = 0.5 * (r_outer_y + l_outer_y)
        iod = max(math.hypot(l_outer_x - r_outer_x, l_outer_y - r_outer_y), 1e-4)
        head_yaw = (nose_x - eye_mid_x) / iod
        head_pitch = (nose_y - eye_mid_y) / iod

        return (
            iris_x + cfg.eye_head_weight_x * head_yaw,
            iris_y + cfg.eye_head_weight_y * head_pitch,
        )

    def process(
        self,
        landmarks: Sequence[Any] | None,
        blendshapes: Any = None,
        timestamp: float = 0.0,
    ) -> GestureOutput:
        """Procesa los 478 landmarks faciales y blendshapes opcionales."""
        if not landmarks or len(landmarks) <= LEFT_IRIS_CENTER:
            was_clicking = self._is_clicking
            last_x, last_y = self._last_pos if self._last_pos is not None else (0.5, 0.5)
            self.reset()
            if was_clicking:
                return GestureOutput(
                    action=PointerAction.LEFT_UP,
                    gesture=GestureType.NONE,
                    x=last_x,
                    y=last_y,
                    pinch_ratio=0.0,
                    is_pinching=False,
                    hand_detected=False,
                )
            return GestureOutput(
                action=PointerAction.HAND_LOST,
                gesture=GestureType.NONE,
                x=last_x,
                y=last_y,
                pinch_ratio=0.0,
                is_pinching=False,
                hand_detected=False,
            )

        cfg = self.config
        blendshape_map = _extract_blendshapes(blendshapes)
        blink_score = self._compute_blink_score(landmarks, blendshape_map)

        # Máquina de estados para parpadeo fuerte sostenido (clic izquierdo)
        action = PointerAction.MOVE
        if not self._is_clicking:
            if timestamp >= self._cooldown_until and blink_score >= cfg.eye_blink_down_threshold:
                if self._blink_start_time is None:
                    self._blink_start_time = timestamp
                if (timestamp - self._blink_start_time) >= cfg.eye_hard_blink_duration:
                    self._is_clicking = True
                    action = PointerAction.LEFT_DOWN
            else:
                self._blink_start_time = None
        else:
            if blink_score < cfg.eye_blink_up_threshold:
                self._is_clicking = False
                self._blink_start_time = None
                self._cooldown_until = timestamp + cfg.eye_blink_cooldown
                action = PointerAction.LEFT_UP

        # Congelar el cursor durante el parpadeo para evitar saltos al hacer clic
        is_pre_blink = blink_score >= cfg.eye_pre_blink_threshold
        if not is_pre_blink and not self._is_clicking:
            raw_gx, raw_gy = self._compute_raw_gaze(landmarks)
            if self._center_x is None or self._center_y is None:
                self._calib_samples.append((raw_gx, raw_gy))
                n = len(self._calib_samples)
                cx = sum(s[0] for s in self._calib_samples) / n
                cy = sum(s[1] for s in self._calib_samples) / n
                if n >= cfg.eye_calibration_frames:
                    self._center_x = cx
                    self._center_y = cy
            else:
                cx = self._center_x
                cy = self._center_y

            mapped_x = _clamp(0.5 + (raw_gx - cx) * cfg.eye_gain_x, 0.0, 1.0)
            mapped_y = _clamp(0.5 + (raw_gy - cy) * cfg.eye_gain_y, 0.0, 1.0)
            smooth_x, smooth_y = self.smoother.filter(mapped_x, mapped_y, timestamp)
            smooth_x = _clamp(smooth_x, 0.0, 1.0)
            smooth_y = _clamp(smooth_y, 0.0, 1.0)
            self._last_pos = (smooth_x, smooth_y)
        else:
            smooth_x, smooth_y = self._last_pos if self._last_pos is not None else (0.5, 0.5)

        gesture = GestureType.LEFT_CLICK if self._is_clicking else GestureType.POINT
        return GestureOutput(
            action=action,
            gesture=gesture,
            x=smooth_x,
            y=smooth_y,
            pinch_ratio=blink_score,
            is_pinching=self._is_clicking,
            hand_detected=True,
        )
