"""Diálogo no modal para calibrar automáticamente la suavidad siguiendo una línea."""

from __future__ import annotations

import math

from PySide6.QtCore import QPoint, QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QGuiApplication, QPainter, QPaintEvent, QPen
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from supercontrol.theme import build_smoothness_stylesheet, get_palette


class LineTraceCalibrationCanvas(QWidget):
    """Área interactiva donde el usuario sigue una línea para medir su estabilidad."""

    trace_completed = Signal(int, str, str)
    trace_evaluated = Signal(bool, int, str, str, int)
    went_off_line = Signal(float)

    START_X = 0.14
    END_X = 0.86
    LINE_Y = 0.50
    LINE_TOLERANCE = 0.11
    PASS_RMS_THRESHOLD = 0.06
    START_RADIUS = 0.12
    FINISH_X = 0.82
    MIN_SAMPLES = 6

    def __init__(self, parent: QWidget | None = None, *, dark_mode: bool = False) -> None:
        super().__init__(parent)
        self._dark_mode = dark_mode
        self._state = "waiting"  # "waiting" | "tracing" | "done"
        self._samples: list[tuple[float, float]] = []
        self._cursor_norm: tuple[float, float] | None = None
        self._is_off_line = False
        self._off_line_count = 0
        self.setMinimumHeight(168)
        self.setMaximumHeight(184)

    def set_dark_mode(self, dark_mode: bool) -> None:
        self._dark_mode = dark_mode
        self.update()

    def reset(self) -> None:
        self._state = "waiting"
        self._samples.clear()
        self._is_off_line = False
        self._off_line_count = 0
        self.update()

    @staticmethod
    def compute_rms_deviation(samples: list[tuple[float, float]]) -> float:
        if not samples:
            return 0.0
        sq_sum = 0.0
        for _, ny in samples:
            diff = ny - LineTraceCalibrationCanvas.LINE_Y
            sq_sum += diff * diff
        return math.sqrt(sq_sum / len(samples))

    @staticmethod
    def compute_recommended_smoothing(
        samples: list[tuple[float, float]],
    ) -> tuple[int, str, str]:
        """Calcula (slider_value, nivel, explicación) según la estabilidad del trazo."""
        if not samples:
            return (
                28,
                "Equilibrado",
                "Trazo estable: hemos ajustado un suavizado equilibrado.",
            )

        rms_dev = LineTraceCalibrationCanvas.compute_rms_deviation(samples)

        jitter = 0.0
        if len(samples) >= 3:
            acc = 0.0
            count = 0
            for idx in range(2, len(samples)):
                d1 = samples[idx][1] - samples[idx - 1][1]
                d0 = samples[idx - 1][1] - samples[idx - 2][1]
                acc += abs(d1 - d0)
                count += 1
            jitter = acc / max(1, count)

        instability = rms_dev * 1.4 + jitter * 2.8
        if instability >= 0.085:
            min_cutoff = 0.7
            level = "Alto"
            explanation = "Detectamos temblor al trazar: hemos aplicado más suavizado."
        elif instability >= 0.040:
            min_cutoff = 1.2
            level = "Equilibrado"
            explanation = "Trazo estable: hemos ajustado un suavizado equilibrado."
        else:
            min_cutoff = 2.0
            level = "Directo"
            explanation = "Trazo muy preciso: hemos configurado un cursor más directo."

        slider_value = max(5, min(35, int(round(40 - min_cutoff * 10))))
        return slider_value, level, explanation

    def update_finger_norm(self, nx: float, ny: float, detected: bool) -> None:
        if not detected:
            self._cursor_norm = None
            self.update()
            return

        cx = max(0.0, min(1.0, float(nx)))
        cy = max(0.0, min(1.0, float(ny)))
        self._cursor_norm = (cx, cy)

        if self._state == "waiting":
            if math.hypot(cx - self.START_X, cy - self.LINE_Y) <= self.START_RADIUS:
                self._state = "tracing"
                self._samples = [(cx, cy)]
                self._is_off_line = False
                self._off_line_count = 0
        elif self._state == "tracing":
            last = self._samples[-1] if self._samples else None
            if last is None or math.hypot(cx - last[0], cy - last[1]) >= 0.01:
                self._samples.append((cx, cy))

            dev = abs(cy - self.LINE_Y)
            if dev > self.LINE_TOLERANCE:
                if not self._is_off_line:
                    self._is_off_line = True
                    self._off_line_count += 1
                    self.went_off_line.emit(dev)
            elif self._is_off_line and dev <= self.LINE_TOLERANCE * 0.75:
                self._is_off_line = False

            if cx >= self.FINISH_X and len(self._samples) >= self.MIN_SAMPLES:
                self._state = "done"
                rms_dev = self.compute_rms_deviation(self._samples)
                passed = (
                    self._off_line_count == 0 and rms_dev <= self.PASS_RMS_THRESHOLD
                )
                slider_val, level, explanation = self.compute_recommended_smoothing(
                    self._samples
                )
                self.trace_evaluated.emit(
                    passed, slider_val, level, explanation, self._off_line_count
                )
                if passed:
                    self.trace_completed.emit(slider_val, level, explanation)

        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        p = get_palette(self._dark_mode)
        w = float(self.width())
        h = float(self.height())
        rect = QRectF(0.5, 0.5, w - 1.0, h - 1.0)

        painter.setPen(QPen(QColor(p.border), 1.0))
        painter.setBrush(QColor(p.surface))
        painter.drawRoundedRect(rect, 12.0, 12.0)

        x_start = self.START_X * w
        x_end = self.END_X * w
        y_mid = self.LINE_Y * h

        # Banda suave de tolerancia alrededor de la línea
        band_color = QColor(p.accent_soft)
        band_color.setAlpha(155)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(band_color)
        painter.drawRoundedRect(
            QRectF(x_start - 10.0, y_mid - 18.0, (x_end - x_start) + 20.0, 36.0),
            18.0,
            18.0,
        )

        # Línea guía
        guide_pen = QPen(QColor(p.border), 2.0, Qt.PenStyle.DashLine)
        guide_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(guide_pen)
        painter.drawLine(QPointF(x_start, y_mid), QPointF(x_end, y_mid))

        # Trazo real del usuario
        if len(self._samples) >= 2:
            if self._is_off_line and self._state == "tracing":
                trace_color = QColor(p.amber)
            elif self._state == "done":
                trace_color = QColor(p.success if self._off_line_count == 0 else p.amber)
            else:
                trace_color = QColor(p.accent)
            trace_pen = QPen(trace_color, 3.0)
            trace_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            trace_pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            painter.setPen(trace_pen)
            for idx in range(1, len(self._samples)):
                ax, ay = self._samples[idx - 1]
                bx, by = self._samples[idx]
                painter.drawLine(
                    QPointF(ax * w, ay * h),
                    QPointF(bx * w, by * h),
                )

        # Círculo inicial
        start_active = self._state == "waiting"
        start_color = QColor(p.accent if start_active else p.success)
        painter.setPen(QPen(start_color, 2.2))
        start_fill = QColor(start_color)
        start_fill.setAlpha(45)
        painter.setBrush(start_fill)
        painter.drawEllipse(QPointF(x_start, y_mid), 15.0, 15.0)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(start_color)
        painter.drawEllipse(QPointF(x_start, y_mid), 5.0, 5.0)

        # Círculo final
        end_done = self._state == "done"
        end_color = QColor(
            p.success if end_done else (p.accent if self._state == "tracing" else p.subtle)
        )
        painter.setPen(QPen(end_color, 2.2))
        end_fill = QColor(end_color)
        end_fill.setAlpha(45 if self._state != "waiting" else 20)
        painter.setBrush(end_fill)
        painter.drawEllipse(QPointF(x_end, y_mid), 15.0, 15.0)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(end_color)
        painter.drawEllipse(QPointF(x_end, y_mid), 5.0, 5.0)

        # Etiquetas discretas Inicio / Fin
        painter.setPen(QColor(p.subtle))
        painter.drawText(
            QRectF(x_start - 36.0, y_mid + 24.0, 72.0, 20.0),
            Qt.AlignmentFlag.AlignCenter,
            "Inicio",
        )
        painter.drawText(
            QRectF(x_end - 36.0, y_mid + 24.0, 72.0, 20.0),
            Qt.AlignmentFlag.AlignCenter,
            "Fin",
        )

        # Indicador actual del dedo dentro del canvas
        if self._cursor_norm is not None:
            px = self._cursor_norm[0] * w
            py = self._cursor_norm[1] * h
            painter.setPen(QPen(QColor(p.bg), 1.8))
            painter.setBrush(QColor(p.accent))
            painter.drawEllipse(QPointF(px, py), 6.5, 6.5)

        painter.end()


class SmoothnessCalibrationDialog(QDialog):
    """Paso 2 de calibración: ajusta la suavidad automáticamente según el trazo."""

    smoothing_changed = Signal(int)
    confirmed = Signal()

    def __init__(
        self,
        initial_slider_value: int = 28,
        parent: QWidget | None = None,
        *,
        dark_mode: bool = False,
    ) -> None:
        super().__init__(parent)
        self._dark_mode = dark_mode
        self._current_slider_value = max(5, min(35, int(initial_slider_value)))
        self._step_size: float = 4.0
        self._attempt: int = 1
        self._converged: bool = False
        self._recommended_value: int | None = None
        self.auto_reset_delay_ms: int = 900
        self._auto_reset_timer = QTimer(self)
        self._auto_reset_timer.setSingleShot(True)
        self._auto_reset_timer.timeout.connect(self._on_auto_retry)
        self.setWindowTitle("SuperControl: Ajustar suavidad")
        self.setModal(False)
        self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, True)
        self.setMinimumWidth(520)
        self.setStyleSheet(build_smoothness_stylesheet(dark_mode))

        layout = QVBoxLayout(self)
        layout.setContentsMargins(28, 24, 28, 24)
        layout.setSpacing(14)

        kicker = QLabel("CALIBRACIÓN, PASO 2 DE 2")
        kicker.setObjectName("kicker")
        layout.addWidget(kicker)

        title = QLabel("Sigue la línea con el dedo")
        title.setObjectName("stepTitle")
        layout.addWidget(title)

        desc = QLabel(
            "Lleva el puntero del círculo inicial al final manteniendo la línea. "
            "Si te sales, reduciremos la suavidad poco a poco y repetiremos hasta que salga bien."
        )
        desc.setObjectName("stepDesc")
        desc.setWordWrap(True)
        layout.addWidget(desc)

        self.trace_canvas = LineTraceCalibrationCanvas(self, dark_mode=dark_mode)
        self.trace_canvas.went_off_line.connect(self._on_went_off_line)
        self.trace_canvas.trace_evaluated.connect(self._on_trace_evaluated)
        layout.addWidget(self.trace_canvas)

        readout_row = QHBoxLayout()
        readout_row.addStretch()
        self.result_label = QLabel("Coloca el dedo en el círculo de inicio")
        self.result_label.setObjectName("valueBadge")
        self.result_label.setWordWrap(True)
        readout_row.addWidget(self.result_label)
        readout_row.addStretch()
        layout.addLayout(readout_row)

        self._divider = QFrame()
        self._divider.setFrameShape(QFrame.Shape.HLine)
        border = get_palette(self._dark_mode).border
        self._divider.setStyleSheet(
            f"color: {border}; background-color: {border}; max-height: 1px;"
        )
        layout.addWidget(self._divider)

        footer = QHBoxLayout()
        self.retry_button = QPushButton("Repetir prueba")
        self.retry_button.setObjectName("secondaryBtn")
        self.retry_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.retry_button.clicked.connect(self._on_retry)
        footer.addWidget(self.retry_button)
        footer.addStretch()

        self.confirm_button = QPushButton("Confirmar")
        self.confirm_button.setObjectName("primaryBtn")
        self.confirm_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.confirm_button.clicked.connect(self._on_confirm)
        footer.addWidget(self.confirm_button)
        layout.addLayout(footer)

    def update_finger_screen_pos(
        self, screen_nx: float, screen_ny: float, detected: bool
    ) -> None:
        if not detected:
            self.trace_canvas.update_finger_norm(0.5, 0.5, False)
            return
        screen = QGuiApplication.primaryScreen()
        if screen is None or self.trace_canvas.width() <= 0 or self.trace_canvas.height() <= 0:
            return
        geom = screen.geometry()
        gx = geom.x() + int(round(max(0.0, min(1.0, screen_nx)) * max(geom.width() - 1, 1)))
        gy = geom.y() + int(round(max(0.0, min(1.0, screen_ny)) * max(geom.height() - 1, 1)))
        local = self.trace_canvas.mapFromGlobal(QPoint(gx, gy))
        nx = local.x() / max(1.0, float(self.trace_canvas.width()))
        ny = local.y() / max(1.0, float(self.trace_canvas.height()))
        self.trace_canvas.update_finger_norm(nx, ny, True)

    def try_click_button_at_screen_pos(
        self, screen_nx: float, screen_ny: float
    ) -> bool:
        """Permite pulsar 'Repetir prueba', 'Confirmar' o la 'X' con el dedo."""
        screen = QGuiApplication.primaryScreen()
        if screen is None:
            return False
        geom = screen.geometry()
        gx = geom.x() + int(round(max(0.0, min(1.0, screen_nx)) * max(geom.width() - 1, 1)))
        gy = geom.y() + int(round(max(0.0, min(1.0, screen_ny)) * max(geom.height() - 1, 1)))
        global_pt = QPoint(gx, gy)
        for btn in (self.retry_button, self.confirm_button):
            if btn.isVisible() and btn.isEnabled():
                local_pt = btn.mapFromGlobal(global_pt)
                if btn.rect().contains(local_pt):
                    btn.click()
                    return True
        if self._is_point_in_close_button(global_pt):
            self.reject()
            return True
        return False

    def _is_point_in_close_button(self, global_pt: QPoint) -> bool:
        fgeom = self.frameGeometry()
        title_bottom = max(fgeom.top() + 34, self.geometry().top())
        close_rect = QRectF(
            float(fgeom.right() - 48),
            float(fgeom.top()),
            52.0,
            float(max(34, title_bottom - fgeom.top() + 2)),
        )
        return close_rect.contains(QPointF(float(global_pt.x()), float(global_pt.y())))

    def _slider_to_level(self, slider_value: int) -> str:
        if slider_value < 18:
            return "Bajo"
        if slider_value < 29:
            return "Medio"
        return "Alto"

    def _apply_newton_step_down(self) -> tuple[int, int]:
        """Reduce suavidad con paso amortiguado (tipo método de Newton)."""
        step = max(1, int(round(self._step_size)))
        prev = self._current_slider_value
        new_val = max(5, prev - step)
        applied_step = prev - new_val
        self._current_slider_value = new_val
        self._step_size = max(1.0, self._step_size * 0.65)
        self.smoothing_changed.emit(new_val)
        return new_val, applied_step

    def _on_went_off_line(self, _deviation: float) -> None:
        new_val, applied_step = self._apply_newton_step_down()
        level = self._slider_to_level(new_val)
        if applied_step > 0:
            self.result_label.setText(
                f"Te saliste de la línea, bajando suavidad (−{applied_step} → {level})"
            )
        else:
            self.result_label.setText(
                f"Te saliste de la línea, suavidad ya en el mínimo ({level})"
            )

    def _on_trace_evaluated(
        self,
        passed: bool,
        slider_value: int,
        level: str,
        explanation: str,
        off_line_count: int,
    ) -> None:
        if passed:
            self._converged = True
            self._recommended_value = slider_value
            if self._attempt == 1:
                self._current_slider_value = slider_value
                self.result_label.setText(f"Suavidad: {level}. {explanation}")
                self.smoothing_changed.emit(slider_value)
            else:
                final_level = self._slider_to_level(self._current_slider_value)
                self.result_label.setText(
                    f"Suavidad: {final_level}. ¡Prueba superada en el intento {self._attempt}!"
                )
            return

        # No pasó dentro de la banda esperada: ajustar un paso más (si no salió ya) y autorrepetir
        if off_line_count == 0:
            self._apply_newton_step_down()
        new_level = self._slider_to_level(self._current_slider_value)
        prev_attempt = self._attempt
        self._attempt += 1
        self.result_label.setText(
            f"Intento {prev_attempt}: fuera de línea ({off_line_count}), "
            f"suavidad bajada a {new_level}. Repitiendo prueba..."
        )
        self._auto_reset_timer.start(self.auto_reset_delay_ms)

    def _on_trace_completed(
        self, slider_value: int, level: str, explanation: str
    ) -> None:
        self._recommended_value = slider_value
        self._current_slider_value = slider_value
        self.result_label.setText(f"Suavidad: {level}. {explanation}")
        self.smoothing_changed.emit(slider_value)

    def _on_auto_retry(self) -> None:
        self.trace_canvas.reset()
        self.result_label.setText(
            f"Intento {self._attempt}: coloca el dedo en el círculo de inicio"
        )

    def _on_retry(self) -> None:
        self._auto_reset_timer.stop()
        self._recommended_value = None
        self._converged = False
        self.trace_canvas.reset()
        self.result_label.setText("Coloca el dedo en el círculo de inicio")

    def apply_theme(self, dark_mode: bool) -> None:
        self._dark_mode = dark_mode
        self.setStyleSheet(build_smoothness_stylesheet(dark_mode))
        self.trace_canvas.set_dark_mode(dark_mode)
        border = get_palette(dark_mode).border
        self._divider.setStyleSheet(
            f"color: {border}; background-color: {border}; max-height: 1px;"
        )

    def _on_confirm(self) -> None:
        self._auto_reset_timer.stop()
        self.confirmed.emit()
        self.accept()

    def reject(self) -> None:
        self._auto_reset_timer.stop()
        super().reject()
