"""Reconocimiento de gestos extensible para apuntado, clic, scroll y gestos Matrix."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum
import math
from typing import Any, Sequence

from supercontrol.config import AppConfig
from supercontrol.smoothing import Point2DSmoother

# Índices de landmarks de MediaPipe Hands
WRIST = 0
THUMB_IP = 3
THUMB_TIP = 4
INDEX_MCP = 5
INDEX_PIP = 6
INDEX_TIP = 8
MIDDLE_MCP = 9
MIDDLE_PIP = 10
MIDDLE_TIP = 12
RING_MCP = 13
RING_PIP = 14
RING_TIP = 16
PINKY_MCP = 17
PINKY_PIP = 18
PINKY_TIP = 20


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


def _landmark_xyz(landmark: Any) -> tuple[float, float, float]:
    if hasattr(landmark, "x") and hasattr(landmark, "y"):
        z = float(landmark.z) if hasattr(landmark, "z") else 0.0
        return float(landmark.x), float(landmark.y), z
    z = float(landmark[2]) if len(landmark) > 2 else 0.0
    return float(landmark[0]), float(landmark[1]), z


def _dist3d(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    dx = a[0] - b[0]
    dy = a[1] - b[1]
    dz = a[2] - b[2]
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def _angle_diff(current: float, anchor: float) -> float:
    """Diferencia angular normalizada en [-pi, pi]."""
    diff = current - anchor
    while diff > math.pi:
        diff -= 2.0 * math.pi
    while diff < -math.pi:
        diff += 2.0 * math.pi
    return diff


@dataclass(slots=True)
class _HandMetrics:
    landmarks: Sequence[Any]
    has_full_hand: bool
    wrist_xy: tuple[float, float]
    palm_xy: tuple[float, float]
    index_xy: tuple[float, float]
    middle_xy: tuple[float, float]
    thumb_xy: tuple[float, float]
    pinch_mid_xy: tuple[float, float]
    hand_scale: float
    hand_scale_3d: float
    wrist_angle: float
    scroll_ratio: float
    pinch_index_ratio: float
    pinch_middle_ratio: float
    middle_thumb_dist: float
    index_thumb_dist: float
    index_extended: bool
    middle_extended: bool
    middle_extended_strict: bool
    ring_extended: bool
    pinky_extended: bool
    index_curled: bool
    middle_curled: bool
    ring_curled: bool
    pinky_curled: bool
    others_curled_enter: bool
    others_opened_exit: bool
    is_open_palm: bool
    is_spread_open_palm: bool
    is_fist: bool
    is_l_shape: bool
    mid_y: float


def _analyze_hand(landmarks: Sequence[Any]) -> _HandMetrics | None:
    """Calcula métricas 3D robustas al escorzo para los 21 landmarks de una mano."""
    if not landmarks or len(landmarks) <= MIDDLE_MCP:
        return None

    wrist_x, wrist_y = _landmark_xy(landmarks[WRIST])
    middle_mcp_x, middle_mcp_y = _landmark_xy(landmarks[MIDDLE_MCP])
    index_x, index_y = _landmark_xy(landmarks[INDEX_TIP])
    thumb_x, thumb_y = _landmark_xy(landmarks[THUMB_TIP])

    hand_scale = math.hypot(middle_mcp_x - wrist_x, middle_mcp_y - wrist_y)
    wrist_angle = math.atan2(middle_mcp_x - wrist_x, -(middle_mcp_y - wrist_y))
    pinch_mid_xy = ((index_x + thumb_x) * 0.5, (index_y + thumb_y) * 0.5)

    has_full_hand = len(landmarks) > PINKY_TIP and hand_scale >= 1e-4
    if has_full_hand:
        wrist_3d = _landmark_xyz(landmarks[WRIST])
        middle_mcp_3d = _landmark_xyz(landmarks[MIDDLE_MCP])
        thumb_tip_3d = _landmark_xyz(landmarks[THUMB_TIP])
        index_pip_3d = _landmark_xyz(landmarks[INDEX_PIP])
        index_tip_3d = _landmark_xyz(landmarks[INDEX_TIP])
        middle_pip_3d = _landmark_xyz(landmarks[MIDDLE_PIP])
        middle_tip_3d = _landmark_xyz(landmarks[MIDDLE_TIP])
        ring_pip_3d = _landmark_xyz(landmarks[RING_PIP])
        ring_tip_3d = _landmark_xyz(landmarks[RING_TIP])
        pinky_pip_3d = _landmark_xyz(landmarks[PINKY_PIP])
        pinky_tip_3d = _landmark_xyz(landmarks[PINKY_TIP])

        hand_scale_3d = _dist3d(middle_mcp_3d, wrist_3d)
        if hand_scale_3d < 1e-4:
            hand_scale_3d = hand_scale

        index_tip_dist = _dist3d(index_tip_3d, wrist_3d)
        index_pip_dist = _dist3d(index_pip_3d, wrist_3d)
        middle_tip_dist = _dist3d(middle_tip_3d, wrist_3d)
        middle_pip_dist = _dist3d(middle_pip_3d, wrist_3d)
        ring_tip_dist = _dist3d(ring_tip_3d, wrist_3d)
        ring_pip_dist = _dist3d(ring_pip_3d, wrist_3d)
        pinky_tip_dist = _dist3d(pinky_tip_3d, wrist_3d)
        pinky_pip_dist = _dist3d(pinky_pip_3d, wrist_3d)

        index_extended = index_tip_dist > index_pip_dist * 1.08
        middle_extended = middle_tip_dist > middle_pip_dist * 1.02
        middle_extended_strict = middle_tip_dist > middle_pip_dist * 1.08
        ring_extended = ring_tip_dist > ring_pip_dist * 1.08
        pinky_extended = pinky_tip_dist > pinky_pip_dist * 1.08

        index_curled = index_tip_dist < index_pip_dist * 0.90
        middle_curled = middle_tip_dist < middle_pip_dist * 0.90
        ring_curled = ring_tip_dist < ring_pip_dist * 0.90
        pinky_curled = pinky_tip_dist < pinky_pip_dist * 0.90

        others_curled_enter = (
            ring_tip_dist < ring_pip_dist * 1.15
            and pinky_tip_dist < pinky_pip_dist * 1.15
        )
        others_opened_exit = (
            ring_tip_dist > ring_pip_dist * 1.28
            or pinky_tip_dist > pinky_pip_dist * 1.28
        )

        scroll_ratio = _dist3d(index_tip_3d, middle_tip_3d) / hand_scale_3d
        index_thumb_dist = _dist3d(index_tip_3d, thumb_tip_3d)
        middle_thumb_dist = _dist3d(middle_tip_3d, thumb_tip_3d)
        pinch_index_ratio = index_thumb_dist / hand_scale_3d
        pinch_middle_ratio = middle_thumb_dist / hand_scale_3d
        scroll_like = scroll_ratio < 0.35 and others_curled_enter
        is_open_palm = (
            index_extended
            and middle_extended_strict
            and ring_extended
            and pinky_extended
            and not scroll_like
        )
        d_im = _dist3d(index_tip_3d, middle_tip_3d) / hand_scale_3d
        d_mr = _dist3d(middle_tip_3d, ring_tip_3d) / hand_scale_3d
        d_rp = _dist3d(ring_tip_3d, pinky_tip_3d) / hand_scale_3d
        avg_finger_spread = (d_im + d_mr + d_rp) / 3.0
        is_spread_open_palm = is_open_palm and avg_finger_spread >= 0.25
        # En cámara real (MediaPipe 3D), al cerrar el puño la punta suele quedar por
        # debajo de la articulación PIP (< 0.98x); 0.90x en los 4 dedos era demasiado estricto.
        is_fist = (
            index_tip_dist < index_pip_dist * 0.98
            and middle_tip_dist < middle_pip_dist * 0.98
            and ring_tip_dist < ring_pip_dist * 0.98
            and pinky_tip_dist < pinky_pip_dist * 0.98
            and not is_open_palm
        )
        thumb_index_mcp_dist = _dist3d(thumb_tip_3d, _landmark_xyz(landmarks[INDEX_MCP]))
        thumb_spread_ratio = thumb_index_mcp_dist / hand_scale_3d
        thumb_tip_index_ratio = index_thumb_dist / hand_scale_3d
        is_l_shape = (
            index_extended
            and not middle_extended_strict
            and not ring_extended
            and not pinky_extended
            and thumb_spread_ratio >= 0.62
            and thumb_tip_index_ratio >= 0.85
            and not is_open_palm
            and not is_fist
        )
        middle_xy = (middle_tip_3d[0], middle_tip_3d[1])
        mid_y = (index_y + middle_tip_3d[1]) * 0.5
    else:
        hand_scale_3d = max(hand_scale, 1e-4)
        index_extended = False
        middle_extended = False
        middle_extended_strict = False
        ring_extended = False
        pinky_extended = False
        index_curled = False
        middle_curled = True
        ring_curled = False
        pinky_curled = False
        others_curled_enter = False
        others_opened_exit = True
        scroll_ratio = 1.0
        index_thumb_dist = math.hypot(index_x - thumb_x, index_y - thumb_y)
        middle_thumb_dist = 1.0
        pinch_index_ratio = index_thumb_dist / hand_scale_3d
        pinch_middle_ratio = 1.0
        is_open_palm = False
        is_spread_open_palm = False
        is_fist = False
        is_l_shape = False
        middle_xy = (middle_mcp_x, middle_mcp_y)
        mid_y = index_y

    return _HandMetrics(
        landmarks=landmarks,
        has_full_hand=has_full_hand,
        wrist_xy=(wrist_x, wrist_y),
        palm_xy=(middle_mcp_x, middle_mcp_y),
        index_xy=(index_x, index_y),
        middle_xy=middle_xy,
        thumb_xy=(thumb_x, thumb_y),
        pinch_mid_xy=pinch_mid_xy,
        hand_scale=hand_scale,
        hand_scale_3d=hand_scale_3d,
        wrist_angle=wrist_angle,
        scroll_ratio=scroll_ratio,
        pinch_index_ratio=pinch_index_ratio,
        pinch_middle_ratio=pinch_middle_ratio,
        middle_thumb_dist=middle_thumb_dist,
        index_thumb_dist=index_thumb_dist,
        index_extended=index_extended,
        middle_extended=middle_extended,
        middle_extended_strict=middle_extended_strict,
        ring_extended=ring_extended,
        pinky_extended=pinky_extended,
        index_curled=index_curled,
        middle_curled=middle_curled,
        ring_curled=ring_curled,
        pinky_curled=pinky_curled,
        others_curled_enter=others_curled_enter,
        others_opened_exit=others_opened_exit,
        is_open_palm=is_open_palm,
        is_spread_open_palm=is_spread_open_palm,
        is_fist=is_fist,
        is_l_shape=is_l_shape,
        mid_y=mid_y,
    )


class GestureType(Enum):
    """Tipos de gesto reconocidos."""

    NONE = "none"
    POINT = "point"
    LEFT_CLICK = "left_click"
    SCROLL = "scroll"
    RIGHT_CLICK = "right_click"
    PALM_STOP = "palm_stop"
    PALM_SWIPE = "palm_swipe"
    FIST = "fist"
    DIAL = "dial"
    TWO_HAND_ZOOM = "two_hand_zoom"
    TWO_HAND_CLEAR = "two_hand_clear"
    SHIELD = "shield"
    L_SWITCHER = "l_switcher"


class PointerAction(Enum):
    """Acciones emitidas hacia el controlador de entrada y el overlay."""

    NONE = "none"
    MOVE = "move"
    LEFT_DOWN = "left_down"
    LEFT_UP = "left_up"
    SCROLL = "scroll"
    HAND_LOST = "hand_lost"
    RIGHT_CLICK = "right_click"
    TOGGLE_PAUSE = "toggle_pause"
    PAUSED = "paused"
    SWITCH_WINDOW_NEXT = "switch_window_next"
    SWITCH_WINDOW_PREV = "switch_window_prev"
    SHOW_DESKTOP = "show_desktop"
    VOLUME_STEP = "volume_step"
    ZOOM = "zoom"
    SHIELD_HOLD = "shield_hold"
    NEXT_TAB = "next_tab"
    PREV_TAB = "prev_tab"
    TOGGLE_APP_SWITCHER = "toggle_app_switcher"


@dataclass(slots=True)
class GestureOutput:
    """Resultado del procesamiento de un fotograma de mano(s)."""

    action: PointerAction
    gesture: GestureType
    x: float
    y: float
    pinch_ratio: float
    is_pinching: bool
    hand_detected: bool
    is_scrolling: bool = False
    scroll_delta: int = 0
    dwell_progress: float = 0.0
    raw_x: float = 0.5
    raw_y: float = 0.5
    is_paused: bool = False
    is_shield: bool = False
    is_dial: bool = False
    is_zoom: bool = False
    action_delta: int = 0
    status_hint: str = ""


class GestureRecognizer:
    """Convierte landmarks de mano (ya espejados) en acciones de puntero y gestos Matrix."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.smoother = Point2DSmoother(
            min_cutoff=config.filter_min_cutoff,
            beta=config.filter_beta,
            d_cutoff=config.filter_d_cutoff,
        )
        # Scroll
        self._is_scrolling: bool = False
        self._scroll_enter_count: int = 0
        self._scroll_anchor_y: float | None = None
        self._scroll_last_time: float | None = None
        self._scroll_accum: float = 0.0
        self._scroll_exit_time: float = -1e9
        # Dwell click
        self._dwell_anchor: tuple[float, float] | None = None
        self._dwell_start_time: float | None = None
        self._dwell_fired: bool = False
        self._dwell_out_count: int = 0
        self._last_dwell_progress: float = 0.0
        # Presencia y suavizado
        self._hand_seen_time: float | None = None
        self._last_raw_pos: tuple[float, float] = (0.5, 0.5)
        self._last_pos: tuple[float, float] | None = None
        # Matrix 1 mano: Palma Stop / Empuje
        self._is_paused: bool = False
        self._stop_anchor: tuple[float, float] | None = None
        self._stop_start_time: float | None = None
        self._stop_triggered_this_hold: bool = False
        self._stop_last_toggle_time: float = -1e9
        self._palm_history: deque[tuple[float, float, float]] = deque()
        self._palm_drop_count: int = 0
        self._swipe_last_time: float = -1e9
        # Matrix 1 mano: Puño (transición mano abierta con dedos separados -> puño)
        self._fist_count: int = 0
        self._fist_fired: bool = False
        self._fist_last_time: float = -1e9
        self._open_palm_seen_time: float = -1e9
        self._desktop_hidden: bool = False
        self._open_from_fist_count: int = 0
        # Matrix 1 mano: Clic derecho
        self._rclick_count: int = 0
        self._rclick_fired: bool = False
        self._rclick_last_time: float = -1e9
        # Matrix 1 mano: Gesto "L" -> panel lateral de apps
        self._l_count: int = 0
        self._l_fired: bool = False
        self._l_last_time: float = -1e9
        # Matrix 2 manos: Zoom
        self._zoom_anchor_dist: float | None = None
        self._zoom_drop_count: int = 0

    def _reset_dwell(self) -> None:
        self._dwell_anchor = None
        self._dwell_start_time = None
        self._dwell_fired = False
        self._dwell_out_count = 0
        self._last_dwell_progress = 0.0

    def _reset_palm_tracking(self) -> None:
        self._stop_anchor = None
        self._stop_start_time = None
        self._stop_triggered_this_hold = False
        self._palm_history.clear()
        self._palm_drop_count = 0

    def _reset_one_hand_matrix_transient(self) -> None:
        self._reset_dwell()
        self._is_scrolling = False
        self._scroll_enter_count = 0
        self._scroll_anchor_y = None
        self._scroll_last_time = None
        self._scroll_accum = 0.0
        self._reset_palm_tracking()
        self._fist_count = 0
        self._fist_fired = False
        self._open_from_fist_count = 0
        self._rclick_count = 0
        self._rclick_fired = False
        self._l_count = 0
        self._l_fired = False

    def _reset_two_hand_transient(self) -> None:
        self._zoom_anchor_dist = None
        self._zoom_drop_count = 0

    def sync_smoothing_params(self) -> None:
        """Sincroniza los parámetros del filtro con la configuración actual."""
        self.smoother.update_params(
            min_cutoff=self.config.filter_min_cutoff,
            beta=self.config.filter_beta,
            d_cutoff=self.config.filter_d_cutoff,
        )

    def reset(self) -> None:
        """Reinicia por completo el estado del reconocedor."""
        self._is_paused = False
        self._scroll_exit_time = -1e9
        self._stop_last_toggle_time = -1e9
        self._swipe_last_time = -1e9
        self._fist_last_time = -1e9
        self._open_palm_seen_time = -1e9
        self._rclick_last_time = -1e9
        self._l_last_time = -1e9
        self._reset_one_hand_matrix_transient()
        self._reset_two_hand_transient()
        self._hand_seen_time = None
        self._last_raw_pos = (0.5, 0.5)
        self._last_pos = None
        self.smoother.reset()

    def map_to_screen(self, norm_x: float, norm_y: float) -> tuple[float, float]:
        """Mapea coordenadas normalizadas de la cámara al rectángulo activo efectivo."""
        left, top, right, bottom = self.config.effective_active_rect()
        span_x = max(right - left, 1e-4)
        span_y = max(bottom - top, 1e-4)
        sx = _clamp((norm_x - left) / span_x, 0.0, 1.0)
        sy = _clamp((norm_y - top) / span_y, 0.0, 1.0)
        return sx, sy

    def process(
        self,
        landmarks: Sequence[Any] | None,
        timestamp: float,
    ) -> GestureOutput:
        """Procesa los 21 landmarks de una mano (o None si no se detectó)."""
        return self.process_hands([landmarks] if landmarks else [], timestamp)

    def process_hands(
        self,
        hands: Sequence[Sequence[Any]] | None,
        timestamp: float,
    ) -> GestureOutput:
        """Procesa 0, 1 o 2 manos y devuelve la acción de puntero o gesto Matrix."""
        metrics_list: list[_HandMetrics] = []
        if hands:
            for lms in hands:
                m = _analyze_hand(lms)
                if m is not None:
                    metrics_list.append(m)

        if not metrics_list:
            last_x, last_y = self._last_pos if self._last_pos is not None else (0.5, 0.5)
            if (
                self._last_pos is not None
                and self._hand_seen_time is not None
                and (timestamp - self._hand_seen_time) < self.config.hand_lost_grace_s
            ):
                if self._is_paused:
                    hold_action = PointerAction.PAUSED
                    hold_gesture = GestureType.PALM_STOP
                elif self._is_scrolling:
                    hold_action = PointerAction.SCROLL
                    hold_gesture = GestureType.SCROLL
                else:
                    hold_action = PointerAction.MOVE
                    hold_gesture = GestureType.POINT
                return GestureOutput(
                    action=hold_action,
                    gesture=hold_gesture,
                    x=last_x,
                    y=last_y,
                    pinch_ratio=1.0,
                    is_pinching=False,
                    hand_detected=True,
                    is_scrolling=self._is_scrolling,
                    scroll_delta=0,
                    dwell_progress=self._last_dwell_progress,
                    raw_x=self._last_raw_pos[0],
                    raw_y=self._last_raw_pos[1],
                    is_paused=self._is_paused,
                )
            self.reset()
            return GestureOutput(
                action=PointerAction.HAND_LOST,
                gesture=GestureType.NONE,
                x=last_x,
                y=last_y,
                pinch_ratio=1.0,
                is_pinching=False,
                hand_detected=False,
            )

        self._hand_seen_time = timestamp

        # ── Gestos Matrix con 2 manos ───────────────────────────────────────
        if (
            len(metrics_list) >= 2
            and self.config.matrix_gestures_enabled
            and self.config.two_hand_gestures_enabled
        ):
            two_hand_out = self._process_two_hands(metrics_list[:2], timestamp)
            if two_hand_out is not None:
                return two_hand_out
            # Fallback: si ninguna pose de 2 manos aplica, usar la mano derecha
            primary = max(metrics_list[:2], key=lambda item: item.palm_xy[0])
            self._reset_two_hand_transient()
            return self._process_single_hand(primary, timestamp)

        self._reset_two_hand_transient()
        return self._process_single_hand(metrics_list[0], timestamp)

    def _process_two_hands(
        self,
        pair: list[_HandMetrics],
        timestamp: float,
    ) -> GestureOutput | None:
        left_h, right_h = sorted(pair, key=lambda item: item.palm_xy[0])
        anchor_x, anchor_y = (
            self._last_pos if self._last_pos is not None else (0.5, 0.5)
        )

        # A. Zoom 2M: ambas manos pellizcando índice + pulgar (con histéresis para cámara real)
        enter_ratio = self.config.matrix_zoom_pinch_ratio
        exit_ratio = enter_ratio * 1.28
        threshold = exit_ratio if self._zoom_anchor_dist is not None else enter_ratio
        both_pinching = (
            left_h.pinch_index_ratio < threshold
            and right_h.pinch_index_ratio < threshold
        )
        if both_pinching:
            self._zoom_drop_count = 0
            self._reset_one_hand_matrix_transient()
            dist = math.hypot(
                right_h.pinch_mid_xy[0] - left_h.pinch_mid_xy[0],
                right_h.pinch_mid_xy[1] - left_h.pinch_mid_xy[1],
            )
            delta = 0
            if self._zoom_anchor_dist is None:
                self._zoom_anchor_dist = dist
            else:
                diff = dist - self._zoom_anchor_dist
                if abs(diff) > self.config.matrix_zoom_deadzone:
                    delta = int(round(diff * self.config.matrix_zoom_sensitivity))
                    delta = max(-480, min(480, delta))
                    self._zoom_anchor_dist = dist
            return GestureOutput(
                action=PointerAction.ZOOM,
                gesture=GestureType.TWO_HAND_ZOOM,
                x=anchor_x,
                y=anchor_y,
                pinch_ratio=min(left_h.pinch_index_ratio, right_h.pinch_index_ratio),
                is_pinching=False,
                hand_detected=True,
                is_zoom=True,
                action_delta=delta,
                raw_x=right_h.index_xy[0],
                raw_y=right_h.index_xy[1],
                status_hint="Zoom 2M",
            )
        if self._zoom_anchor_dist is not None and self._zoom_drop_count < 2:
            self._zoom_drop_count += 1
            return GestureOutput(
                action=PointerAction.ZOOM,
                gesture=GestureType.TWO_HAND_ZOOM,
                x=anchor_x,
                y=anchor_y,
                pinch_ratio=min(left_h.pinch_index_ratio, right_h.pinch_index_ratio),
                is_pinching=False,
                hand_detected=True,
                is_zoom=True,
                action_delta=0,
                raw_x=right_h.index_xy[0],
                raw_y=right_h.index_xy[1],
                status_hint="Zoom 2M",
            )
        self._zoom_anchor_dist = None
        self._zoom_drop_count = 0
        return None

    def _process_single_hand(
        self,
        m: _HandMetrics,
        timestamp: float,
    ) -> GestureOutput:
        index_x, index_y = m.index_xy
        self._last_raw_pos = (index_x, index_y)
        anchor_x, anchor_y = (
            self._last_pos
            if self._last_pos is not None
            else self.map_to_screen(index_x, index_y)
        )

        # ── Gestos Matrix 1 mano ────────────────────────────────────────────
        if self.config.matrix_gestures_enabled:
            # 1) Palma abierta: si venimos de puño cerrado (todo oculto), abrir la mano muestra todo.
            #    En cualquier otro caso, prioridad total a cambiar de app (sin apuntar ni hacer dwell).
            if m.is_open_palm:
                if m.is_spread_open_palm:
                    self._open_palm_seen_time = timestamp
                self._palm_drop_count = 0
                self._reset_dwell()
                self._is_scrolling = False
                self._scroll_enter_count = 0
                self._last_pos = (anchor_x, anchor_y)
                if (
                    self._desktop_hidden
                    and (timestamp - self._fist_last_time) >= 0.35
                ):
                    self._open_from_fist_count += 1
                    if self._open_from_fist_count >= 2:
                        self._desktop_hidden = False
                        self._open_from_fist_count = 0
                        self._palm_history.clear()
                        self._swipe_last_time = timestamp
                        return GestureOutput(
                            action=PointerAction.SHOW_DESKTOP,
                            gesture=GestureType.PALM_STOP,
                            x=anchor_x,
                            y=anchor_y,
                            pinch_ratio=1.0,
                            is_pinching=False,
                            hand_detected=True,
                            raw_x=index_x,
                            raw_y=index_y,
                            status_hint="Mano abierta: mostrar todo (Win+D)",
                        )
                    return GestureOutput(
                        action=PointerAction.NONE,
                        gesture=GestureType.PALM_STOP,
                        x=anchor_x,
                        y=anchor_y,
                        pinch_ratio=1.0,
                        is_pinching=False,
                        hand_detected=True,
                        raw_x=index_x,
                        raw_y=index_y,
                        status_hint="Abriendo mano: mostrar todo",
                    )

                px, py = m.palm_xy
                self._palm_history.append((timestamp, px, py))
                window_start = timestamp - self.config.matrix_swipe_window_s
                while self._palm_history and self._palm_history[0][0] < window_start:
                    self._palm_history.popleft()

                if len(self._palm_history) >= 2:
                    _, ox, oy = self._palm_history[0]
                    dx = px - ox
                    dy = py - oy
                    if (
                        abs(dx) >= self.config.matrix_swipe_threshold
                        and abs(dx) > abs(dy) * 1.25
                        and (timestamp - self._swipe_last_time) >= self.config.matrix_swipe_cooldown_s
                    ):
                        self._swipe_last_time = timestamp
                        self._palm_history.clear()
                        if dx > 0:
                            return GestureOutput(
                                action=PointerAction.SWITCH_WINDOW_NEXT,
                                gesture=GestureType.PALM_SWIPE,
                                x=anchor_x,
                                y=anchor_y,
                                pinch_ratio=1.0,
                                is_pinching=False,
                                hand_detected=True,
                                raw_x=index_x,
                                raw_y=index_y,
                                status_hint="Empuje: ventana siguiente",
                            )
                        return GestureOutput(
                            action=PointerAction.SWITCH_WINDOW_PREV,
                            gesture=GestureType.PALM_SWIPE,
                            x=anchor_x,
                            y=anchor_y,
                            pinch_ratio=1.0,
                            is_pinching=False,
                            hand_detected=True,
                            raw_x=index_x,
                            raw_y=index_y,
                            status_hint="Empuje: ventana anterior",
                        )
                return GestureOutput(
                    action=PointerAction.NONE,
                    gesture=GestureType.PALM_STOP,
                    x=anchor_x,
                    y=anchor_y,
                    pinch_ratio=1.0,
                    is_pinching=False,
                    hand_detected=True,
                    raw_x=index_x,
                    raw_y=index_y,
                    status_hint="Palma abierta, desliza para cambiar app",
                )
            else:
                self._open_from_fist_count = 0
                self._palm_drop_count += 1
                if self._palm_drop_count > 3:
                    self._reset_palm_tracking()

            # 2) Puño cerrado -> Win+D (exige transición desde mano abierta con dedos separados)
            if m.is_fist and not self._is_scrolling:
                self._fist_count += 1
                self._reset_dwell()
                came_from_spread_palm = (
                    (timestamp - self._open_palm_seen_time) <= 0.90
                )
                if (
                    self._fist_count >= self.config.matrix_fist_debounce_frames
                    and not self._fist_fired
                    and came_from_spread_palm
                    and (timestamp - self._fist_last_time) >= self.config.matrix_fist_cooldown_s
                ):
                    self._fist_fired = True
                    self._fist_last_time = timestamp
                    self._open_palm_seen_time = -1e9
                    self._desktop_hidden = True
                    self._open_from_fist_count = 0
                    self._last_pos = (anchor_x, anchor_y)
                    return GestureOutput(
                        action=PointerAction.SHOW_DESKTOP,
                        gesture=GestureType.FIST,
                        x=anchor_x,
                        y=anchor_y,
                        pinch_ratio=1.0,
                        is_pinching=False,
                        hand_detected=True,
                        raw_x=index_x,
                        raw_y=index_y,
                        status_hint="Puño: ocultar todo (Win+D)",
                    )
                if self._fist_fired:
                    self._last_pos = (anchor_x, anchor_y)
                    return GestureOutput(
                        action=PointerAction.NONE,
                        gesture=GestureType.FIST,
                        x=anchor_x,
                        y=anchor_y,
                        pinch_ratio=1.0,
                        is_pinching=False,
                        hand_detected=True,
                        raw_x=index_x,
                        raw_y=index_y,
                        status_hint="Puño activo",
                    )
            else:
                self._fist_count = 0
                self._fist_fired = False

            # 3) Gesto "L" (pulgar + índice abiertos en ángulo, resto doblados) -> selector lateral de apps
            if m.is_l_shape and not self._is_scrolling:
                self._l_count += 1
                self._reset_dwell()
                if (
                    self._l_count >= 4
                    and not self._l_fired
                    and (timestamp - self._l_last_time) >= 1.0
                ):
                    self._l_fired = True
                    self._l_last_time = timestamp
                    self._last_pos = (anchor_x, anchor_y)
                    return GestureOutput(
                        action=PointerAction.TOGGLE_APP_SWITCHER,
                        gesture=GestureType.L_SWITCHER,
                        x=anchor_x,
                        y=anchor_y,
                        pinch_ratio=1.0,
                        is_pinching=False,
                        hand_detected=True,
                        raw_x=index_x,
                        raw_y=index_y,
                        status_hint="Gesto L: selector de apps",
                    )
            else:
                self._l_count = 0
                self._l_fired = False

        # ── Scroll continuo con dos dedos (existente) ───────────────────────
        if self._is_scrolling:
            if (
                m.scroll_ratio > self.config.scroll_exit_ratio
                or m.middle_curled
                or m.others_opened_exit
            ):
                self._is_scrolling = False
                self._scroll_anchor_y = None
                self._scroll_last_time = None
                self._scroll_accum = 0.0
                self._scroll_exit_time = timestamp
                self._reset_dwell()
            else:
                if self._scroll_anchor_y is None:
                    self._scroll_anchor_y = m.mid_y
                if self._scroll_last_time is None:
                    dt = 0.0
                else:
                    dt = min(max(timestamp - self._scroll_last_time, 1e-4), 0.1)
                self._scroll_last_time = timestamp

                offset_y = m.mid_y - self._scroll_anchor_y
                if abs(offset_y) > self.config.scroll_neutral_zone:
                    excess = abs(offset_y) - self.config.scroll_neutral_zone
                    direction = -1.0 if offset_y > 0 else 1.0
                    rate = (
                        direction
                        * (excess + 6.0 * excess * excess)
                        * self.config.scroll_rate_sensitivity
                    )
                    self._scroll_accum += rate * dt
                else:
                    self._scroll_accum = 0.0

                delta = 0
                if abs(self._scroll_accum) >= 15.0:
                    raw_delta = int(self._scroll_accum)
                    self._scroll_accum -= raw_delta
                    delta = max(-480, min(480, raw_delta))

                self._last_pos = (anchor_x, anchor_y)
                return GestureOutput(
                    action=PointerAction.SCROLL,
                    gesture=GestureType.SCROLL,
                    x=anchor_x,
                    y=anchor_y,
                    pinch_ratio=1.0,
                    is_pinching=False,
                    hand_detected=True,
                    is_scrolling=True,
                    scroll_delta=delta,
                    dwell_progress=0.0,
                    raw_x=index_x,
                    raw_y=index_y,
                )
        elif (
            m.middle_extended
            and m.others_curled_enter
            and m.scroll_ratio < self.config.scroll_enter_ratio
        ):
            self._scroll_enter_count += 1
            if self._scroll_enter_count >= self.config.scroll_debounce_frames:
                self._is_scrolling = True
                self._scroll_enter_count = 0
                self._scroll_anchor_y = m.mid_y
                self._scroll_last_time = timestamp
                self._scroll_accum = 0.0
                self._reset_dwell()
                self._last_pos = (anchor_x, anchor_y)
                return GestureOutput(
                    action=PointerAction.SCROLL,
                    gesture=GestureType.SCROLL,
                    x=anchor_x,
                    y=anchor_y,
                    pinch_ratio=1.0,
                    is_pinching=False,
                    hand_detected=True,
                    is_scrolling=True,
                    scroll_delta=0,
                    dwell_progress=0.0,
                    raw_x=index_x,
                    raw_y=index_y,
                )
        else:
            self._scroll_enter_count = 0

        # ── Mapeo y suavizado del punto al que apunta el dedo índice ────────
        mapped_x, mapped_y = self.map_to_screen(index_x, index_y)
        smooth_x, smooth_y = self.smoother.filter(mapped_x, mapped_y, timestamp)
        smooth_x = _clamp(smooth_x, 0.0, 1.0)
        smooth_y = _clamp(smooth_y, 0.0, 1.0)

        self._last_pos = (smooth_x, smooth_y)

        in_scroll_cooldown = (
            timestamp - self._scroll_exit_time
        ) < self.config.scroll_click_cooldown
        action = PointerAction.MOVE
        gesture = GestureType.POINT

        # ── Clic por permanencia (mantener el dedo quieto) ──────────────────
        dwell_progress = 0.0
        if self.config.dwell_click_enabled and not in_scroll_cooldown:
            if self._dwell_anchor is None or self._dwell_start_time is None:
                self._dwell_anchor = (smooth_x, smooth_y)
                self._dwell_start_time = timestamp
                self._dwell_fired = False
                self._dwell_out_count = 0
            elif self._dwell_fired:
                dist = math.hypot(
                    smooth_x - self._dwell_anchor[0],
                    smooth_y - self._dwell_anchor[1],
                )
                if dist > self.config.dwell_rearm_radius:
                    self._dwell_anchor = (smooth_x, smooth_y)
                    self._dwell_start_time = timestamp
                    self._dwell_fired = False
                    self._dwell_out_count = 0
            else:
                dist = math.hypot(
                    smooth_x - self._dwell_anchor[0],
                    smooth_y - self._dwell_anchor[1],
                )
                if dist > self.config.dwell_radius:
                    if dist > self.config.dwell_radius * 2.0:
                        self._dwell_anchor = (smooth_x, smooth_y)
                        self._dwell_start_time = timestamp
                        self._dwell_out_count = 0
                    else:
                        self._dwell_out_count += 1
                        if self._dwell_out_count >= self.config.dwell_out_grace_frames:
                            self._dwell_anchor = (smooth_x, smooth_y)
                            self._dwell_start_time = timestamp
                            self._dwell_out_count = 0
                        else:
                            dwell_progress = self._last_dwell_progress
                else:
                    self._dwell_out_count = 0
                    elapsed = max(0.0, timestamp - self._dwell_start_time)
                    if elapsed < self.config.dwell_delay:
                        alpha = 0.35
                        ax, ay = self._dwell_anchor
                        self._dwell_anchor = (
                            alpha * smooth_x + (1.0 - alpha) * ax,
                            alpha * smooth_y + (1.0 - alpha) * ay,
                        )
                    else:
                        active_duration = max(
                            self.config.dwell_click_duration - self.config.dwell_delay,
                            0.1,
                        )
                        dwell_progress = min(
                            1.0, (elapsed - self.config.dwell_delay) / active_duration
                        )
                        if dwell_progress >= 1.0:
                            self._dwell_fired = True
                            self._dwell_anchor = (smooth_x, smooth_y)
                            dwell_progress = 0.0
                            action = PointerAction.LEFT_DOWN
                            gesture = GestureType.LEFT_CLICK
        else:
            self._reset_dwell()

        self._last_dwell_progress = dwell_progress

        return GestureOutput(
            action=action,
            gesture=gesture,
            x=smooth_x,
            y=smooth_y,
            pinch_ratio=1.0,
            is_pinching=False,
            hand_detected=True,
            dwell_progress=dwell_progress,
            raw_x=index_x,
            raw_y=index_y,
        )
