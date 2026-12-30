"""Overlay flotante transparente que dibuja la bolita blanca semitransparente."""

from __future__ import annotations

import ctypes
import sys

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QFont,
    QGuiApplication,
    QKeyEvent,
    QPainter,
    QPaintEvent,
    QPen,
    QShowEvent,
)
from PySide6.QtWidgets import QWidget

from supercontrol.calibration import CALIBRATION_TARGETS, CalibrationUpdate
from supercontrol.config import AppConfig
from supercontrol.theme import get_palette
from supercontrol.window_utils import (
    WS_EX_LAYERED,
    WS_EX_NOACTIVATE,
    WS_EX_TOOLWINDOW,
    WS_EX_TRANSPARENT,
    ensure_hwnd_topmost,
)

# Constantes Win32 para ventana transparente a clics
WM_NCHITTEST = 0x0084
HTTRANSPARENT = -1


class PointerOverlay(QWidget):
    """Pequeña bolita blanca semitransparente siempre encima y pasante a clics."""

    OVERLAY_SIZE = 64

    def __init__(self, config: AppConfig) -> None:
        super().__init__(None)
        self.config = config
        self._is_pinching = False
        self._is_scrolling = False
        self._is_paused = False
        self._is_shield = False
        self._is_dial = False
        self._is_zoom = False
        self._dwell_progress = 0.0

        self.setFixedSize(self.OVERLAY_SIZE, self.OVERLAY_SIZE)
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowTransparentForInput
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)

    def _apply_win32_styles(self, force: bool = False) -> bool:
        if sys.platform != "win32":
            return False
        return ensure_hwnd_topmost(
            int(self.winId()),
            extra_ex_style=(
                WS_EX_LAYERED
                | WS_EX_TRANSPARENT
                | WS_EX_NOACTIVATE
                | WS_EX_TOOLWINDOW
            ),
            force=force,
        )

    def nativeEvent(self, eventType, message):
        if sys.platform == "win32":
            try:
                from ctypes import wintypes

                msg = wintypes.MSG.from_address(int(message))
                if msg.message == WM_NCHITTEST:
                    return True, HTTRANSPARENT
            except Exception:
                pass
        return super().nativeEvent(eventType, message)

    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        self._apply_win32_styles(force=True)

    def ensure_on_top(self, force: bool = False) -> None:
        """Reafirma el orden Z superior solo si es necesario."""
        if not self.isVisible():
            return
        reapplied = self._apply_win32_styles(force=force)
        if force or reapplied:
            self.raise_()

    def update_pointer(
        self,
        nx: float,
        ny: float,
        is_pinching: bool,
        visible: bool,
        is_scrolling: bool = False,
        dwell_progress: float = 0.0,
        is_paused: bool = False,
        is_shield: bool = False,
        is_dial: bool = False,
        is_zoom: bool = False,
    ) -> None:
        """Mueve y actualiza la apariencia de la bolita en coordenadas normalizadas."""
        if not visible:
            if self.isVisible():
                self.hide()
            return

        screen = QGuiApplication.primaryScreen()
        if screen is not None:
            geom = screen.geometry()
            px = geom.x() + int(round(max(0.0, min(1.0, nx)) * max(geom.width() - 1, 1)))
            py = geom.y() + int(round(max(0.0, min(1.0, ny)) * max(geom.height() - 1, 1)))
            self.move(px - self.OVERLAY_SIZE // 2, py - self.OVERLAY_SIZE // 2)

        clamped_dwell = max(0.0, min(1.0, float(dwell_progress)))
        state_changed = (
            self._is_pinching != is_pinching
            or self._is_scrolling != is_scrolling
            or self._is_paused != is_paused
            or self._is_shield != is_shield
            or self._is_dial != is_dial
            or self._is_zoom != is_zoom
            or abs(self._dwell_progress - clamped_dwell) >= 0.005
            or (clamped_dwell == 0.0 and self._dwell_progress != 0.0)
        )
        self._is_pinching = is_pinching
        self._is_scrolling = is_scrolling
        self._is_paused = is_paused
        self._is_shield = is_shield
        self._is_dial = is_dial
        self._is_zoom = is_zoom
        self._dwell_progress = clamped_dwell
        if not self.isVisible():
            self.show()
            self.raise_()
        if state_changed:
            self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        center = QPointF(self.width() / 2.0, self.height() / 2.0)

        if self._is_paused:
            radius = float(self.config.dot_radius)
            fill_alpha = int(round(self.config.dot_opacity * 255))
            fill_color = QColor(251, 191, 36, fill_alpha)

            ring_pen = QPen(QColor(251, 191, 36, 200), 2.2)
            painter.setPen(ring_pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(center, radius + 7.5, radius + 7.5)
        elif self._is_shield:
            radius = float(self.config.dot_radius)
            fill_alpha = int(round(self.config.dot_opacity * 255))
            fill_color = QColor(52, 211, 153, fill_alpha)

            shield_pen = QPen(QColor(110, 231, 183, 215), 2.2, Qt.PenStyle.DashLine)
            painter.setPen(shield_pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(center, radius + 8.5, radius + 8.5)
        elif self._is_zoom:
            radius = float(self.config.dot_radius)
            fill_alpha = int(round(self.config.dot_opacity * 255))
            fill_color = QColor(56, 189, 248, fill_alpha)

            bracket_pen = QPen(QColor(125, 211, 252, 225), 2.2)
            bracket_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            painter.setPen(bracket_pen)
            d = radius + 8.0
            c = 5.0
            cx, cy = center.x(), center.y()
            painter.drawLine(QPointF(cx - d, cy - d + c), QPointF(cx - d, cy - d))
            painter.drawLine(QPointF(cx - d, cy - d), QPointF(cx - d + c, cy - d))
            painter.drawLine(QPointF(cx + d - c, cy - d), QPointF(cx + d, cy - d))
            painter.drawLine(QPointF(cx + d, cy - d), QPointF(cx + d, cy - d + c))
            painter.drawLine(QPointF(cx - d, cy + d - c), QPointF(cx - d, cy + d))
            painter.drawLine(QPointF(cx - d, cy + d), QPointF(cx - d + c, cy + d))
            painter.drawLine(QPointF(cx + d - c, cy + d), QPointF(cx + d, cy + d))
            painter.drawLine(QPointF(cx + d, cy + d), QPointF(cx + d, cy + d - c))
        elif self._is_dial:
            radius = float(self.config.dot_radius)
            fill_alpha = int(round(self.config.dot_opacity * 255))
            fill_color = QColor(110, 231, 183, fill_alpha)

            dial_radius = radius + 7.5
            dial_rect = QRectF(
                center.x() - dial_radius,
                center.y() - dial_radius,
                dial_radius * 2.0,
                dial_radius * 2.0,
            )
            dial_pen = QPen(QColor(52, 211, 153, 225), 2.8)
            dial_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            painter.setPen(dial_pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawArc(dial_rect, -45 * 16, 270 * 16)
        elif self._is_pinching:
            radius = float(self.config.dot_pressed_radius)
            fill_alpha = int(round(self.config.dot_pressed_opacity * 255))
            fill_color = QColor(255, 255, 255, fill_alpha)

            # Anillo suave exterior como feedback visual de clic
            ring_pen = QPen(QColor(255, 255, 255, 130), 2.5)
            painter.setPen(ring_pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(center, radius + 7.0, radius + 7.0)
        elif self._is_scrolling:
            radius = float(self.config.dot_radius)
            fill_alpha = int(round(self.config.dot_opacity * 255))
            fill_color = QColor(175, 230, 255, fill_alpha)

            # Flechas discretas arriba/abajo indicando modo scroll
            arrow_pen = QPen(QColor(175, 230, 255, 210), 2.0)
            arrow_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            painter.setPen(arrow_pen)
            cx, cy = center.x(), center.y()
            top_y = cy - radius - 8.0
            bot_y = cy + radius + 8.0
            painter.drawLine(QPointF(cx - 5.0, top_y + 4.0), QPointF(cx, top_y))
            painter.drawLine(QPointF(cx + 5.0, top_y + 4.0), QPointF(cx, top_y))
            painter.drawLine(QPointF(cx - 5.0, bot_y - 4.0), QPointF(cx, bot_y))
            painter.drawLine(QPointF(cx + 5.0, bot_y - 4.0), QPointF(cx, bot_y))
        else:
            radius = float(self.config.dot_radius)
            fill_alpha = int(round(self.config.dot_opacity * 255))
            fill_color = QColor(255, 255, 255, fill_alpha)

        # Sutil halo oscuro para visibilidad sobre fondos blancos
        halo_pen = QPen(QColor(0, 0, 0, 55), 1.5)
        painter.setPen(halo_pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawEllipse(center, radius + 0.75, radius + 0.75)

        # Bolita blanca semitransparente (o color del gesto Matrix activo)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(fill_color)
        painter.drawEllipse(center, radius, radius)

        if self._is_paused:
            bar_pen = QPen(QColor(15, 23, 42, 235), 2.4)
            bar_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            painter.setPen(bar_pen)
            cx, cy = center.x(), center.y()
            painter.drawLine(QPointF(cx - 3.0, cy - 4.0), QPointF(cx - 3.0, cy + 4.0))
            painter.drawLine(QPointF(cx + 3.0, cy - 4.0), QPointF(cx + 3.0, cy + 4.0))

        # Anillo de progreso en sentido horario para el clic por permanencia
        if (
            not self._is_pinching
            and not self._is_scrolling
            and not self._is_paused
            and not self._is_shield
            and not self._is_dial
            and not self._is_zoom
            and self._dwell_progress > 0.0
        ):
            arc_radius = radius + 4.5
            arc_rect = QRectF(
                center.x() - arc_radius,
                center.y() - arc_radius,
                arc_radius * 2.0,
                arc_radius * 2.0,
            )
            track_pen = QPen(QColor(255, 255, 255, 55), 3.0)
            painter.setPen(track_pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(arc_rect)

            progress_pen = QPen(QColor(255, 255, 255, 240), 3.0)
            progress_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            painter.setPen(progress_pen)
            start_angle = 90 * 16  # 12 en punto
            span_angle = -int(round(self._dwell_progress * 360.0 * 16))  # sentido horario
            painter.drawArc(arc_rect, start_angle, span_angle)

        painter.end()


class CalibrationOverlay(QWidget):
    """Overlay a pantalla completa para guiar la calibración de 4 esquinas."""

    cancelled = Signal()
    capture_requested = Signal()

    def __init__(self, *, dark_mode: bool = False) -> None:
        super().__init__(None)
        self._update: CalibrationUpdate | None = None
        self._raw_x: float | None = None
        self._raw_y: float | None = None
        self._dark_mode: bool = dark_mode

        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._fit_to_screen()

    def apply_theme(self, dark_mode: bool) -> None:
        self._dark_mode = dark_mode
        if self.isVisible():
            self.update()

    def _fit_to_screen(self) -> None:
        screen = QGuiApplication.primaryScreen()
        if screen is not None:
            self.setGeometry(screen.geometry())
        else:
            self.resize(1280, 720)

    def showEvent(self, event: QShowEvent) -> None:
        self._fit_to_screen()
        super().showEvent(event)
        self.ensure_on_top(force=True)
        self.activateWindow()
        self.setFocus(Qt.FocusReason.ActiveWindowFocusReason)

    def ensure_on_top(self, force: bool = False) -> None:
        """Mantiene la calibración por encima de la ventana flotante de cámara."""
        if not self.isVisible():
            return
        if sys.platform != "win32":
            if force:
                self.raise_()
            return
        reapplied = ensure_hwnd_topmost(int(self.winId()), force=force)
        if force or reapplied:
            self.raise_()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        key = event.key()
        if key == Qt.Key.Key_Escape:
            self.cancelled.emit()
            event.accept()
            return
        if key in (Qt.Key.Key_Space, Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.capture_requested.emit()
            event.accept()
            return
        super().keyPressEvent(event)

    def update_state(
        self,
        update: CalibrationUpdate,
        raw_x: float | None = None,
        raw_y: float | None = None,
    ) -> None:
        """Actualiza el progreso visual y la posición actual cruda del dedo."""
        self._update = update
        self._raw_x = raw_x
        self._raw_y = raw_y
        if self.isVisible():
            self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        p = get_palette(self._dark_mode)
        w = float(self.width())
        h = float(self.height())

        # Fondo traslúcido coherente con el tema activo
        bg_overlay = QColor(p.bg)
        bg_overlay.setAlpha(215)
        painter.fillRect(self.rect(), bg_overlay)

        upd = self._update
        completed = set(upd.completed_targets) if upd is not None else set()
        active_pos = (upd.target_x, upd.target_y) if upd is not None else None
        progress = upd.progress if upd is not None else 0.0

        accent = QColor(p.accent)
        success = QColor(p.success)
        border = QColor(p.border)
        surface = QColor(p.surface)
        ink = QColor(p.ink)
        muted = QColor(p.muted)
        subtle = QColor(p.subtle)
        danger = QColor(p.danger)
        amber = QColor(p.amber)
        card_bg = QColor(p.bg)

        # Dibujar los 4 marcadores de esquina
        for _, (tx, ty) in CALIBRATION_TARGETS:
            cx = tx * w
            cy = ty * h
            center = QPointF(cx, cy)
            is_completed = (tx, ty) in completed
            is_active = active_pos == (tx, ty) and not (upd is not None and upd.finished)

            if is_completed:
                fill = QColor(surface)
                fill.setAlpha(200)
                ring = QColor(muted)
                ring.setAlpha(180)
                painter.setPen(QPen(ring, 1.5))
                painter.setBrush(fill)
                painter.drawEllipse(center, 15.0, 15.0)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(success)
                painter.drawEllipse(center, 5.0, 5.0)
            elif is_active:
                # Anillo base minimalista sin halo luminoso
                arc_radius = 26.0
                arc_rect = QRectF(
                    cx - arc_radius,
                    cy - arc_radius,
                    arc_radius * 2.0,
                    arc_radius * 2.0,
                )
                painter.setPen(QPen(border, 2.0))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawEllipse(arc_rect)

                # Progreso en sentido horario en tono neutro nítido
                if progress > 0.0:
                    prog_pen = QPen(ink, 2.8)
                    prog_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
                    painter.setPen(prog_pen)
                    painter.drawArc(
                        arc_rect,
                        90 * 16,
                        -int(round(progress * 360.0 * 16)),
                    )

                # Punto central limpio
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(ink)
                painter.drawEllipse(center, 6.0, 6.0)
                painter.setBrush(card_bg)
                painter.drawEllipse(center, 2.2, 2.2)
            else:
                pending_fill = QColor(surface)
                pending_fill.setAlpha(140)
                painter.setPen(QPen(border, 1.2))
                painter.setBrush(pending_fill)
                painter.drawEllipse(center, 14.0, 14.0)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(subtle)
                painter.drawEllipse(center, 3.0, 3.0)

        # Indicador sutil de la posición cruda actual del dedo
        if (
            upd is not None
            and upd.hand_detected
            and self._raw_x is not None
            and self._raw_y is not None
        ):
            rx = max(0.0, min(1.0, self._raw_x)) * w
            ry = max(0.0, min(1.0, self._raw_y)) * h
            raw_pen_col = QColor(ink)
            raw_pen_col.setAlpha(165)
            raw_fill_col = QColor(ink)
            raw_fill_col.setAlpha(28)
            painter.setPen(QPen(raw_pen_col, 1.4))
            painter.setBrush(raw_fill_col)
            painter.drawEllipse(QPointF(rx, ry), 7.5, 7.5)

        # Tarjeta central minimalista con estética editorial suiza
        card_w = min(440.0, max(300.0, w * 0.48))
        card_h = 166.0
        card_rect = QRectF((w - card_w) * 0.5, (h - card_h) * 0.5, card_w, card_h)
        painter.setPen(QPen(border, 1.0))
        painter.setBrush(card_bg)
        painter.drawRoundedRect(card_rect, 14.0, 14.0)

        kicker_text = (
            f"CALIBRACIÓN, PASO {upd.step_index + 1} DE {upd.total_steps}"
            if upd is not None
            else "CALIBRACIÓN"
        )
        kicker_font = QFont("Google Sans", 10, QFont.Weight.Bold)
        kicker_font.setLetterSpacing(QFont.SpacingType.PercentageSpacing, 106.0)
        painter.setFont(kicker_font)
        painter.setPen(muted)
        painter.drawText(
            QRectF(card_rect.x() + 24, card_rect.y() + 20, card_w - 48, 20),
            Qt.AlignmentFlag.AlignCenter,
            kicker_text,
        )

        corner_text = (
            upd.label if upd is not None else "Apunta al círculo iluminado"
        )
        title_font = QFont("Google Sans", 16, QFont.Weight.Medium)
        painter.setFont(title_font)
        painter.setPen(ink)
        painter.drawText(
            QRectF(card_rect.x() + 24, card_rect.y() + 46, card_w - 48, 30),
            Qt.AlignmentFlag.AlignCenter,
            corner_text,
        )

        if upd is not None and upd.error_message:
            sub_text = upd.error_message
            sub_color = danger
        elif upd is not None and not upd.hand_detected:
            sub_text = "Muestra tu dedo índice a la cámara y mantenlo quieto."
            sub_color = amber
        else:
            sub_text = (
                "Apunta al círculo y mantén el dedo quieto "
                "con tu rango de movimiento cómodo."
            )
            sub_color = muted

        sub_font = QFont("Google Sans", 10)
        painter.setFont(sub_font)
        painter.setPen(sub_color)
        painter.drawText(
            QRectF(card_rect.x() + 28, card_rect.y() + 82, card_w - 56, 40),
            Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
            sub_text,
        )

        hint_font = QFont("Google Sans", 9)
        painter.setFont(hint_font)
        painter.setPen(subtle)
        painter.drawText(
            QRectF(card_rect.x() + 24, card_rect.y() + 128, card_w - 48, 22),
            Qt.AlignmentFlag.AlignCenter,
            "Espacio: capturar | Esc: omitir",
        )

        painter.end()
