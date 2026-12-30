"""Calibración inicial de 4 esquinas para adaptar el rango de movimiento del dedo."""

from __future__ import annotations

from dataclasses import dataclass
import math
import statistics

CALIBRATION_INSET = 0.08

CALIBRATION_TARGETS: tuple[tuple[str, tuple[float, float]], ...] = (
    ("Esquina superior izquierda", (CALIBRATION_INSET, CALIBRATION_INSET)),
    ("Esquina superior derecha", (1.0 - CALIBRATION_INSET, CALIBRATION_INSET)),
    ("Esquina inferior derecha", (1.0 - CALIBRATION_INSET, 1.0 - CALIBRATION_INSET)),
    ("Esquina inferior izquierda", (CALIBRATION_INSET, 1.0 - CALIBRATION_INSET)),
)


@dataclass(slots=True)
class CalibrationResult:
    """Márgenes calculados para el rectángulo activo de la cámara."""

    margin_left: float
    margin_right: float
    margin_top: float
    margin_bottom: float


@dataclass(slots=True)
class CalibrationUpdate:
    """Estado emitido en cada fotograma durante la calibración."""

    step_index: int
    total_steps: int
    label: str
    target_x: float
    target_y: float
    progress: float
    completed_targets: tuple[tuple[float, float], ...]
    hand_detected: bool
    finished: bool
    result: CalibrationResult | None = None
    error_message: str = ""


class HandCalibrator:
    """Captura 4 esquinas manteniendo el dedo quieto (o pulsando espacio)."""

    def __init__(
        self,
        hold_duration: float = 0.9,
        settle_delay: float = 0.25,
        stability_radius: float = 0.035,
        step_cooldown: float = 0.35,
        min_span: float = 0.04,
    ) -> None:
        self.hold_duration = hold_duration
        self.settle_delay = settle_delay
        self.stability_radius = stability_radius
        self.step_cooldown = step_cooldown
        self.min_span = min_span

        self._step_index: int = 0
        self._captured: list[tuple[float, float]] = []
        self._anchor: tuple[float, float] | None = None
        self._hold_start_time: float | None = None
        self._samples: list[tuple[float, float]] = []
        self._cooldown_until: float = -1e9
        self._last_raw: tuple[float, float] | None = None
        self._last_error: str = ""

    def reset(self) -> None:
        """Reinicia la calibración desde la primera esquina."""
        self._step_index = 0
        self._captured.clear()
        self._anchor = None
        self._hold_start_time = None
        self._samples.clear()
        self._cooldown_until = -1e9
        self._last_raw = None
        self._last_error = ""

    def _reset_hold(self) -> None:
        self._anchor = None
        self._hold_start_time = None
        self._samples.clear()

    def _completed_targets(self) -> tuple[tuple[float, float], ...]:
        return tuple(pos for _, pos in CALIBRATION_TARGETS[: len(self._captured)])

    def _current_target(self) -> tuple[str, tuple[float, float]]:
        idx = min(self._step_index, len(CALIBRATION_TARGETS) - 1)
        return CALIBRATION_TARGETS[idx]

    def _make_update(
        self,
        progress: float,
        hand_detected: bool,
        finished: bool = False,
        result: CalibrationResult | None = None,
        error_message: str = "",
    ) -> CalibrationUpdate:
        label, (tx, ty) = self._current_target()
        return CalibrationUpdate(
            step_index=min(self._step_index, len(CALIBRATION_TARGETS) - 1),
            total_steps=len(CALIBRATION_TARGETS),
            label=label,
            target_x=tx,
            target_y=ty,
            progress=max(0.0, min(1.0, progress)),
            completed_targets=self._completed_targets(),
            hand_detected=hand_detected,
            finished=finished,
            result=result,
            error_message=error_message,
        )

    def _compute_result(self) -> CalibrationResult | None:
        if len(self._captured) < len(CALIBRATION_TARGETS):
            return None
        (tl_x, tl_y), (tr_x, tr_y), (br_x, br_y), (bl_x, bl_y) = self._captured[:4]
        left = (tl_x + bl_x) * 0.5
        right = (tr_x + br_x) * 0.5
        top = (tl_y + tr_y) * 0.5
        bottom = (bl_y + br_y) * 0.5

        span_x = right - left
        span_y = bottom - top
        if span_x < self.min_span or span_y < self.min_span:
            return None

        extrap_factor = CALIBRATION_INSET / (1.0 - 2.0 * CALIBRATION_INSET)
        pad_x = span_x * extrap_factor
        pad_y = span_y * extrap_factor

        cal_left = max(0.0, min(1.0, left - pad_x))
        cal_right = max(0.0, min(1.0, right + pad_x))
        cal_top = max(0.0, min(1.0, top - pad_y))
        cal_bottom = max(0.0, min(1.0, bottom + pad_y))

        if cal_right - cal_left < self.min_span or cal_bottom - cal_top < self.min_span:
            return None

        return CalibrationResult(
            margin_left=cal_left,
            margin_right=1.0 - cal_right,
            margin_top=cal_top,
            margin_bottom=1.0 - cal_bottom,
        )

    def _finalize_current_point(self, timestamp: float, hand_detected: bool) -> CalibrationUpdate:
        if self._samples:
            point = (
                float(statistics.median(p[0] for p in self._samples)),
                float(statistics.median(p[1] for p in self._samples)),
            )
        elif self._last_raw is not None:
            point = self._last_raw
        else:
            return self._make_update(
                progress=0.0,
                hand_detected=hand_detected,
                error_message="No se detecta el dedo. Muéstralo a la cámara.",
            )

        self._captured.append(point)
        self._reset_hold()
        self._last_error = ""

        if len(self._captured) >= len(CALIBRATION_TARGETS):
            result = self._compute_result()
            if result is None:
                self.reset()
                self._last_error = (
                    "El movimiento detectado fue demasiado pequeño o invertido. "
                    "Repite las 4 esquinas."
                )
                return self._make_update(
                    progress=0.0,
                    hand_detected=hand_detected,
                    finished=False,
                    result=None,
                    error_message=self._last_error,
                )
            return CalibrationUpdate(
                step_index=len(CALIBRATION_TARGETS) - 1,
                total_steps=len(CALIBRATION_TARGETS),
                label="Calibración completada",
                target_x=CALIBRATION_TARGETS[-1][1][0],
                target_y=CALIBRATION_TARGETS[-1][1][1],
                progress=1.0,
                completed_targets=self._completed_targets(),
                hand_detected=hand_detected,
                finished=True,
                result=result,
            )

        self._step_index += 1
        self._cooldown_until = timestamp + self.step_cooldown
        return self._make_update(progress=0.0, hand_detected=hand_detected)

    def process(
        self,
        raw_x: float | None,
        raw_y: float | None,
        timestamp: float,
    ) -> CalibrationUpdate:
        """Procesa una posición cruda [0, 1] del índice durante la calibración."""
        if raw_x is None or raw_y is None:
            self._reset_hold()
            return self._make_update(
                progress=0.0,
                hand_detected=False,
                error_message=self._last_error,
            )

        rx = float(raw_x)
        ry = float(raw_y)
        self._last_raw = (rx, ry)

        if timestamp < self._cooldown_until:
            self._reset_hold()
            return self._make_update(
                progress=0.0,
                hand_detected=True,
                error_message=self._last_error,
            )

        if self._anchor is None or self._hold_start_time is None:
            self._anchor = (rx, ry)
            self._hold_start_time = timestamp
            self._samples = []
            return self._make_update(
                progress=0.0,
                hand_detected=True,
                error_message=self._last_error,
            )

        if math.hypot(rx - self._anchor[0], ry - self._anchor[1]) > self.stability_radius:
            self._anchor = (rx, ry)
            self._hold_start_time = timestamp
            self._samples = []
            return self._make_update(
                progress=0.0,
                hand_detected=True,
                error_message=self._last_error,
            )

        self._last_error = ""
        elapsed = max(0.0, timestamp - self._hold_start_time)
        if elapsed < self.settle_delay:
            return self._make_update(progress=0.0, hand_detected=True)

        self._samples.append((rx, ry))
        active_duration = max(self.hold_duration - self.settle_delay, 0.1)
        progress = min(1.0, (elapsed - self.settle_delay) / active_duration)
        if progress >= 1.0:
            return self._finalize_current_point(timestamp, hand_detected=True)
        return self._make_update(progress=progress, hand_detected=True)

    def capture_now(self, timestamp: float) -> CalibrationUpdate:
        """Captura inmediatamente la esquina actual con la última posición disponible."""
        return self._finalize_current_point(timestamp, hand_detected=self._last_raw is not None)
