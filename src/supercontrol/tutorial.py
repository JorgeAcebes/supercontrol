"""Tutorial interactivo animado con estética editorial suiza."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

from PySide6.QtCore import QPoint, QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import (
    QColor,
    QGuiApplication,
    QPainter,
    QPainterPath,
    QPaintEvent,
    QPen,
)
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from supercontrol.gestures import GestureOutput, GestureType, PointerAction
from supercontrol.theme import build_tutorial_stylesheet, get_palette


@dataclass(frozen=True)
class TutorialStep:
    kicker: str
    title: str
    description: str
    animation_kind: str


TUTORIAL_STEPS: tuple[TutorialStep, ...] = (
    TutorialStep(
        kicker="01 / BÁSICO / PUNTERO",
        title="Apunta con el dedo índice",
        description=(
            "Mueve el dedo índice dentro del área calibrada para desplazar el cursor "
            "por toda la pantalla con suavizado adaptativo."
        ),
        animation_kind="move",
    ),
    TutorialStep(
        kicker="02 / BÁSICO / CLIC IZQUIERDO",
        title="Mantén el dedo quieto para hacer clic",
        description=(
            "Deja el puntero inmóvil sobre un botón hasta completar el anillo de carga "
            "para enviar un clic izquierdo."
        ),
        animation_kind="dwell",
    ),
    TutorialStep(
        kicker="03 / BÁSICO / SCROLL",
        title="Índice y corazón juntos para desplazarte",
        description=(
            "Une índice y corazón con anular y meñique doblados; baja y sube la mano "
            "para desplazar el texto de abajo hacia arriba."
        ),
        animation_kind="scroll",
    ),
    TutorialStep(
        kicker="04 / 1 MANO / VENTANAS",
        title="Empuje lateral con palma abierta",
        description=(
            "Desliza la palma abierta con rapidez hacia la izquierda o la derecha "
            "para cambiar de ventana (Alt+Tab / Alt+Shift+Tab)."
        ),
        animation_kind="palm_swipe",
    ),
    TutorialStep(
        kicker="05 / 1 MANO / ESCRITORIO",
        title="Mano abierta a puño para ocultar todo",
        description=(
            "Empieza con la mano abierta y los dedos separados, ciérrala del tirón "
            "para ocultar todo (Win+D) y vuelve a abrirla para mostrarlo."
        ),
        animation_kind="fist",
    ),
    TutorialStep(
        kicker="06 / 2 MANOS / ZOOM",
        title="Pellizca con ambas manos para hacer zoom",
        description=(
            "Haz pinza (pulgar + índice) con las dos manos y sepáralas o acércalas "
            "para ampliar o reducir (Ctrl + rueda)."
        ),
        animation_kind="two_hand_zoom",
    ),
    TutorialStep(
        kicker="07 / 1 MANO / APPS",
        title="Forma una «L» para ver tus apps",
        description=(
            "Extiende el índice hacia arriba y el pulgar hacia el lado (resto doblados) "
            "para abrir el panel lateral izquierdo y elegir cualquier aplicación."
        ),
        animation_kind="l_switcher",
    ),
)

SCROLL_PRACTICE_SAMPLE_TEXT = "\n\n".join(
    [
        "1. Mantén índice y corazón juntos frente a la cámara, con anular y meñique doblados.",
        "2. Baja la mano ligeramente para desplazarte hacia abajo por este texto de prueba.",
        "3. Cuanto más te alejes de la posición inicial, más rápido avanzará el desplazamiento.",
        "4. Vuelve a subir la mano para regresar hacia arriba y ver el cambio de sentido.",
        "5. Este bloque imita una lectura real para que compruebes que el scroll responde bien.",
        "6. Consejo: haz movimientos suaves y cortos para detenerte con precisión en una línea.",
        "7. Cuando quieras salir del modo scroll, basta con abrir la mano o doblar el dedo corazón.",
        "8. Para continuar este ejercicio, desplázate primero hacia abajo y luego hacia arriba.",
        "9. Párrafo de prueba: el control gestual funciona mejor con buena luz frontal.",
        "10. Párrafo de prueba: coloca la cámara a la altura de los ojos o del monitor.",
        "11. Párrafo de prueba: evita movimientos bruscos del hombro; usa muñeca y dedos.",
        "12. Párrafo de prueba: el suavizado automático adapta la respuesta a tu estabilidad.",
        "13. Párrafo de prueba: puedes pausar el control en cualquier momento con Ctrl+Alt+P.",
        "14. Párrafo de prueba: los perfiles guardan tus ajustes y márgenes favoritos.",
        "15. Párrafo de prueba: usa los botones «?» de cada sección para repasar un gesto concreto.",
        "16. Párrafo de prueba: puedes activar o desactivar el modo oscuro según tu sistema.",
        "17. Párrafo de prueba: al practicar aquí, no se envían clics accidentales fuera.",
        "18. Final del texto: ahora sube la mano para volver hacia arriba y completar la práctica.",
    ]
)


class GestureAnimationCanvas(QWidget):
    """Lienzo vectorial minimalista que anima cada gesto en tiempo real."""

    def __init__(self, parent: QWidget | None = None, *, dark_mode: bool = False) -> None:
        super().__init__(parent)
        self._kind: str = "move"
        self._phase: float = 0.0
        self._dark_mode: bool = dark_mode
        self.setMinimumHeight(210)
        self.setMaximumHeight(230)

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._advance)
        self._timer.start(33)

    def set_dark_mode(self, dark_mode: bool) -> None:
        self._dark_mode = dark_mode
        self.update()

    def set_animation_kind(self, kind: str) -> None:
        self._kind = kind
        self._phase = 0.0
        self.update()

    def _advance(self) -> None:
        self._phase = (self._phase + 0.022) % 1.0
        self.update()

    @staticmethod
    def _draw_open_palm(
        painter: QPainter,
        cx: float,
        cy: float,
        scale: float,
        stroke: QColor,
        fill: QColor,
        curl: float = 0.0,
    ) -> None:
        """Dibuja una palma minimalista con 5 dedos que pueden cerrarse (curl 0..1)."""
        painter.setPen(QPen(stroke, 1.8))
        painter.setBrush(fill)

        palm_w = 28.0 * scale
        palm_h = 26.0 * scale
        palm_rect = QRectF(cx - palm_w * 0.5, cy - palm_h * 0.35, palm_w, palm_h)
        painter.drawRoundedRect(palm_rect, 7.0 * scale, 7.0 * scale)

        # 4 dedos superiores + pulgar lateral
        finger_xs = (-10.5, -3.5, 3.5, 10.5)
        finger_hs = (22.0, 27.0, 24.0, 18.0)
        for fx, fh in zip(finger_xs, finger_hs):
            cur_h = fh * scale * (1.0 - 0.72 * curl)
            fw = 5.0 * scale
            y_base = palm_rect.top() + 2.0 * scale
            painter.drawRoundedRect(
                QRectF(cx + fx * scale - fw * 0.5, y_base - cur_h, fw, max(cur_h, 4.0 * scale)),
                2.5 * scale,
                2.5 * scale,
            )

        # Pulgar
        thumb_len = 16.0 * scale * (1.0 - 0.55 * curl)
        tx = palm_rect.left() - thumb_len * 0.65
        ty = cy + 2.0 * scale - thumb_len * 0.4
        painter.drawRoundedRect(
            QRectF(tx, ty, max(thumb_len, 5.0 * scale), 5.2 * scale),
            2.5 * scale,
            2.5 * scale,
        )

    @staticmethod
    def _draw_arrow(
        painter: QPainter,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        color: QColor,
        head_size: float = 7.0,
    ) -> None:
        painter.setPen(QPen(color, 2.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        painter.drawLine(QPointF(x1, y1), QPointF(x2, y2))
        angle = math.atan2(y2 - y1, x2 - x1)
        left = QPointF(
            x2 - head_size * math.cos(angle - math.pi / 6),
            y2 - head_size * math.sin(angle - math.pi / 6),
        )
        right = QPointF(
            x2 - head_size * math.cos(angle + math.pi / 6),
            y2 - head_size * math.sin(angle + math.pi / 6),
        )
        painter.drawLine(QPointF(x2, y2), left)
        painter.drawLine(QPointF(x2, y2), right)

    def paintEvent(self, event: QPaintEvent) -> None:
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        w = float(self.width())
        h = float(self.height())

        # Fondo suave y borde estructural redondeado
        rect = QRectF(0.5, 0.5, w - 1.0, h - 1.0)
        clip_path = QPainterPath()
        clip_path.addRoundedRect(rect, 12.0, 12.0)

        palette = get_palette(self._dark_mode)

        painter.save()
        painter.setClipPath(clip_path)
        painter.fillRect(rect, QColor(palette.surface))

        # Retícula suiza sutil dentro del área redondeada
        grid_pen = QPen(QColor(palette.grid), 1.0)
        painter.setPen(grid_pen)
        step = 32
        for gx in range(step, int(w), step):
            painter.drawLine(gx, 0, gx, int(h))
        for gy in range(step, int(h), step):
            painter.drawLine(0, gy, int(w), gy)

        cx = w * 0.5
        cy = h * 0.5
        t = self._phase
        cobalt = QColor(palette.accent)
        cobalt_soft = QColor(palette.accent_soft)
        ink = QColor(palette.ink)
        muted = QColor(palette.subtle)
        white = QColor(palette.bg)
        line_gray = QColor(palette.border)

        if self._kind == "move":
            px = cx + math.sin(t * 2.0 * math.pi) * (w * 0.26)
            py = cy + math.sin(t * 4.0 * math.pi) * (h * 0.20)
            painter.setPen(QPen(line_gray, 1.5, Qt.PenStyle.DashLine))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(QRectF(cx - w * 0.26, cy - h * 0.20, w * 0.52, h * 0.40))

            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(cobalt)
            painter.drawEllipse(QPointF(px, py), 8.5, 8.5)
            painter.setBrush(white)
            painter.drawEllipse(QPointF(px, py), 3.0, 3.0)

        elif self._kind == "dwell":
            painter.setPen(QPen(muted, 1.5))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(QRectF(cx - 26, cy - 26, 52, 52))

            painter.setPen(QPen(cobalt, 3.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            span = int(-t * 360 * 16)
            painter.drawArc(QRectF(cx - 26, cy - 26, 52, 52), 90 * 16, span)

            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(ink)
            painter.drawEllipse(QPointF(cx, cy), 5.5, 5.5)

        elif self._kind == "scroll":
            dy = math.sin(t * 2.0 * math.pi) * 38.0
            painter.setPen(QPen(ink, 2.0))
            painter.setBrush(white)
            painter.drawEllipse(QPointF(cx - 10, cy + dy), 8.0, 8.0)
            painter.drawEllipse(QPointF(cx + 10, cy + dy), 8.0, 8.0)

            bar_x = w - 42.0
            painter.setPen(QPen(line_gray, 3.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            painter.drawLine(QPointF(bar_x, 34.0), QPointF(bar_x, h - 34.0))
            thumb_y = cy + dy * 0.78 - 16.0
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(cobalt)
            painter.drawRoundedRect(QRectF(bar_x - 3.5, thumb_y, 7.0, 32.0), 3.5, 3.5)

        elif self._kind == "right_click":
            pinch = 0.5 - 0.5 * math.cos(t * 2.0 * math.pi)
            offset = 30.0 * (1.0 - pinch)
            focus_x = cx - 28.0
            painter.setPen(QPen(ink, 2.0))
            painter.setBrush(white)
            painter.drawEllipse(QPointF(focus_x - offset, cy), 9.5, 9.5)
            painter.drawEllipse(QPointF(focus_x + offset, cy), 9.5, 9.5)

            if pinch > 0.72:
                ripple = (pinch - 0.72) / 0.28
                r = 12.0 + ripple * 22.0
                ring_color = QColor(cobalt)
                ring_color.setAlphaF(max(0.0, 1.0 - ripple))
                painter.setPen(QPen(ring_color, 2.0))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawEllipse(QPointF(focus_x, cy), r, r)

                # Pequeño menú contextual apareciendo a la derecha
                menu_alpha = min(1.0, (pinch - 0.72) / 0.16)
                menu_border = QColor(cobalt)
                menu_border.setAlphaF(menu_alpha)
                menu_bg = QColor(white)
                menu_bg.setAlphaF(menu_alpha)
                painter.setPen(QPen(menu_border, 1.5))
                painter.setBrush(menu_bg)
                menu_rect = QRectF(cx + 12, cy - 30, 74, 60)
                painter.drawRoundedRect(menu_rect, 7.0, 7.0)
                line_col = QColor(line_gray)
                line_col.setAlphaF(menu_alpha)
                painter.setPen(QPen(line_col, 2.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                for idx in range(3):
                    ly = menu_rect.top() + 16.0 + idx * 14.0
                    painter.drawLine(QPointF(menu_rect.left() + 10, ly), QPointF(menu_rect.right() - 12, ly))

        elif self._kind == "palm_stop":
            pulse = 0.5 - 0.5 * math.cos(t * 2.0 * math.pi)
            ring_r = 46.0 + pulse * 8.0
            ring_color = QColor(cobalt)
            ring_color.setAlphaF(0.35 + 0.55 * (1.0 - pulse))
            painter.setPen(QPen(ring_color, 2.0))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(QPointF(cx, cy + 4.0), ring_r, ring_r)

            self._draw_open_palm(painter, cx, cy + 12.0, 1.0, ink, white, curl=0.0)

            # Icono de pausa || en cobalto arriba a la derecha
            badge_x = cx + 42.0
            badge_y = cy - 34.0
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(cobalt)
            painter.drawEllipse(QPointF(badge_x, badge_y), 13.0, 13.0)
            painter.setBrush(white)
            painter.drawRoundedRect(QRectF(badge_x - 4.5, badge_y - 5.0, 3.0, 10.0), 1.0, 1.0)
            painter.drawRoundedRect(QRectF(badge_x + 1.5, badge_y - 5.0, 3.0, 10.0), 1.0, 1.0)

        elif self._kind == "palm_swipe":
            swap = 0.5 - 0.5 * math.cos(t * 2.0 * math.pi)
            shift = math.sin(t * 2.0 * math.pi) * 44.0

            # Dos tarjetas de ventana que se intercambian
            back_x = cx - 42.0 - (swap - 0.5) * 28.0
            front_x = cx - 22.0 + (swap - 0.5) * 28.0

            painter.setPen(QPen(line_gray, 1.5))
            painter.setBrush(white)
            painter.drawRoundedRect(QRectF(back_x, cy - 34.0, 74.0, 52.0), 8.0, 8.0)

            painter.setPen(QPen(cobalt, 1.8))
            painter.setBrush(cobalt_soft)
            painter.drawRoundedRect(QRectF(front_x, cy - 26.0, 74.0, 52.0), 8.0, 8.0)

            # Palma y flecha de empuje horizontal
            palm_x = cx + shift
            self._draw_open_palm(painter, palm_x, cy + 44.0, 0.62, ink, white, curl=0.0)
            if abs(math.cos(t * 2.0 * math.pi)) > 0.15:
                if math.cos(t * 2.0 * math.pi) > 0:
                    self._draw_arrow(painter, cx - 28.0, cy - 48.0, cx + 28.0, cy - 48.0, cobalt)
                else:
                    self._draw_arrow(painter, cx + 28.0, cy - 48.0, cx - 28.0, cy - 48.0, cobalt)

        elif self._kind == "fist":
            curl = 0.5 - 0.5 * math.cos(t * 2.0 * math.pi)
            # Ventana a la derecha que se colapsa hacia la barra de tareas
            win_scale = 1.0 - 0.85 * curl
            win_h = max(8.0, 58.0 * win_scale)
            win_y = cy + 32.0 - win_h
            painter.setPen(QPen(cobalt, 1.6))
            painter.setBrush(cobalt_soft)
            painter.drawRoundedRect(QRectF(cx + 18.0, win_y, 78.0, win_h), 6.0, 6.0)
            # Barra inferior del escritorio
            painter.setPen(QPen(ink, 2.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            painter.drawLine(QPointF(cx + 14.0, cy + 36.0), QPointF(cx + 100.0, cy + 36.0))

            # Palma cerrándose en puño a la izquierda
            self._draw_open_palm(painter, cx - 54.0, cy + 8.0, 1.0, ink, white, curl=curl)

        elif self._kind == "dial":
            angle = math.sin(t * 2.0 * math.pi) * 0.75
            pivot_x = cx - 26.0
            pivot_y = cy + 20.0
            r = 46.0

            # Arco guía
            painter.setPen(QPen(line_gray, 2.0))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawArc(QRectF(pivot_x - r, pivot_y - r, r * 2, r * 2), 35 * 16, 110 * 16)

            # Dos dedos en V rotando alrededor de la muñeca
            for offset_ang in (-0.28, 0.28):
                a = angle + offset_ang
                fx = pivot_x + math.sin(a) * r
                fy = pivot_y - math.cos(a) * r
                painter.setPen(QPen(ink, 2.0))
                painter.drawLine(QPointF(pivot_x, pivot_y), QPointF(fx, fy))
                painter.setBrush(white)
                painter.drawEllipse(QPointF(fx, fy), 7.5, 7.5)

            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(cobalt)
            painter.drawEllipse(QPointF(pivot_x, pivot_y), 5.0, 5.0)

            # 3 barras de volumen a la derecha
            level = (angle + 0.75) / 1.5
            for idx in range(3):
                bh = 18.0 + idx * 14.0
                bx = cx + 52.0 + idx * 14.0
                by = cy + 22.0 - bh
                active = level >= (idx + 0.35) / 3.0
                painter.setBrush(cobalt if active else line_gray)
                painter.drawRoundedRect(QRectF(bx, by, 8.0, bh), 3.0, 3.0)

        elif self._kind == "two_hand_zoom":
            spread = 0.5 - 0.5 * math.cos(t * 2.0 * math.pi)
            hand_dx = 44.0 + spread * 46.0
            box_size = 42.0 + spread * 44.0

            painter.setPen(QPen(cobalt, 1.8))
            painter.setBrush(cobalt_soft)
            painter.drawRoundedRect(
                QRectF(cx - box_size * 0.5, cy - box_size * 0.5, box_size, box_size),
                10.0,
                10.0,
            )

            # Dos pinzas simétricas
            for side in (-1.0, 1.0):
                hx = cx + side * hand_dx
                painter.setPen(QPen(ink, 2.0))
                painter.setBrush(white)
                painter.drawEllipse(QPointF(hx, cy - 6.0), 7.0, 7.0)
                painter.drawEllipse(QPointF(hx, cy + 6.0), 7.0, 7.0)

        elif self._kind == "two_hand_clear":
            sweep = 0.5 - 0.5 * math.cos(t * 2.0 * math.pi)
            hand_dx = 26.0 + sweep * 82.0
            card_alpha = max(0.15, 1.0 - sweep * 0.9)

            for side in (-1.0, 1.0):
                # Ventanas siendo despejadas
                c_border = QColor(cobalt)
                c_border.setAlphaF(card_alpha)
                c_fill = QColor(cobalt_soft)
                c_fill.setAlphaF(card_alpha)
                painter.setPen(QPen(c_border, 1.5))
                painter.setBrush(c_fill)
                wx = cx + side * (22.0 + sweep * 48.0) - 24.0
                painter.drawRoundedRect(QRectF(wx, cy - 28.0, 48.0, 52.0), 7.0, 7.0)

                # Palmas abriéndose hacia los lados
                hx = cx + side * hand_dx
                self._draw_open_palm(painter, hx, cy + 4.0, 0.72, ink, white, curl=0.0)
                self._draw_arrow(
                    painter,
                    cx + side * 24.0,
                    cy - 44.0,
                    cx + side * (56.0 + sweep * 26.0),
                    cy - 44.0,
                    cobalt,
                )

        elif self._kind == "l_switcher":
            reveal = 0.5 - 0.5 * math.cos(t * 2.0 * math.pi)
            # Panel lateral izquierdo deslizándose hacia dentro
            panel_w = 92.0
            panel_x = (cx - 128.0) - (1.0 - reveal) * 42.0
            painter.save()
            painter.setOpacity(max(0.18, reveal))
            painter.setPen(QPen(line_gray, 1.5))
            painter.setBrush(white)
            painter.drawRoundedRect(
                QRectF(panel_x, cy - 52.0, panel_w, 104.0), 10.0, 10.0
            )
            # 3 filas de apps dentro del panel lateral
            active_row = int(t * 3.0) % 3
            for idx in range(3):
                ry = cy - 38.0 + idx * 28.0
                is_act = idx == active_row
                painter.setPen(QPen(cobalt if is_act else line_gray, 1.4))
                painter.setBrush(cobalt_soft if is_act else white)
                painter.drawRoundedRect(
                    QRectF(panel_x + 10.0, ry, panel_w - 20.0, 20.0), 6.0, 6.0
                )
            painter.restore()

            # Mano en forma de «L» a la derecha (índice arriba + pulgar a un lado)
            px = cx + 52.0
            py = cy + 20.0
            painter.setPen(QPen(ink, 2.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            painter.setBrush(white)
            # Palma compacta
            painter.drawRoundedRect(QRectF(px - 16.0, py - 14.0, 32.0, 30.0), 8.0, 8.0)
            # Dedo índice hacia arriba
            painter.setPen(QPen(cobalt, 3.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            painter.drawLine(QPointF(px - 8.0, py - 12.0), QPointF(px - 8.0, py - 58.0))
            painter.setBrush(cobalt)
            painter.drawEllipse(QPointF(px - 8.0, py - 58.0), 5.0, 5.0)
            # Pulgar hacia la izquierda formando la L
            painter.drawLine(QPointF(px - 14.0, py + 2.0), QPointF(px - 52.0, py - 2.0))
            painter.drawEllipse(QPointF(px - 52.0, py - 2.0), 5.0, 5.0)
            # Resto de dedos recogidos (3 pequeños arcos/óvalos)
            painter.setPen(QPen(ink, 1.6))
            painter.setBrush(white)
            for idx in range(3):
                ox = px + 1.0 + idx * 7.5
                painter.drawEllipse(QPointF(ox - 2.0, py - 14.0), 4.0, 5.5)

        elif self._kind == "shield":
            # Barra de 3 pestañas arriba
            active_idx = int(t * 3.0) % 3
            tab_w = 68.0
            start_x = cx - (tab_w * 3 + 12.0) * 0.5
            for idx in range(3):
                tx = start_x + idx * (tab_w + 6.0)
                is_active = idx == active_idx
                painter.setPen(QPen(cobalt if is_active else line_gray, 1.6))
                painter.setBrush(cobalt if is_active else white)
                painter.drawRoundedRect(QRectF(tx, 26.0, tab_w, 22.0), 6.0, 6.0)

            # Mano izquierda fija formando escudo vertical
            shield_x = cx - 68.0
            painter.setPen(QPen(cobalt, 2.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawArc(QRectF(shield_x - 16.0, cy - 26.0, 42.0, 84.0), -60 * 16, 120 * 16)
            self._draw_open_palm(painter, shield_x - 6.0, cy + 20.0, 0.76, ink, white, curl=0.0)

            # Mano derecha dando golpe lateral
            flick = math.sin(t * 6.0 * math.pi) * 26.0
            rx = cx + 48.0 + flick
            painter.setPen(QPen(ink, 2.0))
            painter.setBrush(cobalt)
            painter.drawEllipse(QPointF(rx, cy + 16.0), 8.5, 8.5)
            self._draw_arrow(painter, cx + 22.0, cy + 44.0, cx + 76.0, cy + 44.0, cobalt)

        painter.restore()

        painter.setPen(QPen(line_gray, 1.0))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(rect, 12.0, 12.0)


class GestureTutorialDialog(QDialog):
    """Diálogo de tutorial interactivo con estilo editorial suizo."""

    dont_show_again_changed = Signal(bool)

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        start_index: int = 0,
        dont_show_again: bool = False,
        dark_mode: bool = False,
        camera_active: bool = False,
        practice_start_delay_s: float = 0.0,
    ) -> None:
        super().__init__(parent)
        self._index = max(0, min(len(TUTORIAL_STEPS) - 1, int(start_index)))
        self._dark_mode = dark_mode
        self._camera_active = camera_active
        self._practice_start_delay_s = max(0.0, float(practice_start_delay_s))
        self._practice_ready_at = time.monotonic() + self._practice_start_delay_s
        self._warmup_timer = QTimer(self)
        self._warmup_timer.setInterval(250)
        self._warmup_timer.timeout.connect(self._on_warmup_tick)
        self._advance_pending = False
        self._practice_advance_delay_ms = 1600
        self._required_reps = 2
        self._rep_count = 0
        self._last_rep_time = -1e9
        self._rep_cooldown_s = 0.7
        self._scroll_down_accum = 0
        self._scroll_up_accum = 0
        self._scroll_down_done = False
        self._scroll_up_done = False
        self._move_accum = 0.0
        self._last_move_xy: tuple[float, float] | None = None

        self.setWindowTitle("SuperControl: Guía de gestos")
        self.setModal(True)
        self.setMinimumWidth(560)
        self.setStyleSheet(build_tutorial_stylesheet(dark_mode))

        layout = QVBoxLayout(self)
        layout.setContentsMargins(28, 24, 28, 24)
        layout.setSpacing(14)

        top_row = QHBoxLayout()
        self.kicker_label = QLabel()
        self.kicker_label.setObjectName("kicker")
        top_row.addWidget(self.kicker_label)
        top_row.addStretch()
        layout.addLayout(top_row)

        self.title_label = QLabel()
        self.title_label.setObjectName("stepTitle")
        self.title_label.setWordWrap(True)
        layout.addWidget(self.title_label)

        self.media_stack = QStackedWidget(self)
        self.media_stack.setMinimumHeight(210)
        self.media_stack.setMaximumHeight(230)

        self.canvas = GestureAnimationCanvas(self, dark_mode=dark_mode)
        self.media_stack.addWidget(self.canvas)

        self.scroll_practice_text = QPlainTextEdit(self)
        self.scroll_practice_text.setObjectName("scrollPracticeText")
        self.scroll_practice_text.setReadOnly(True)
        self.scroll_practice_text.setPlainText(SCROLL_PRACTICE_SAMPLE_TEXT)
        self.scroll_practice_text.setToolTip(
            "Texto de prueba: haz scroll hacia abajo y hacia arriba con los dedos"
        )
        self.media_stack.addWidget(self.scroll_practice_text)
        layout.addWidget(self.media_stack)

        practice_row = QHBoxLayout()
        practice_row.setSpacing(10)
        self.practice_checkbox = QCheckBox("Modo práctica")
        self.practice_checkbox.setChecked(camera_active)
        self.practice_checkbox.setToolTip(
            "Avanza automáticamente al detectar cada gesto con la cámara"
        )
        self.practice_checkbox.toggled.connect(self._on_practice_toggled)
        practice_row.addWidget(self.practice_checkbox)
        practice_row.addStretch()

        self.practice_status_label = QLabel()
        self.practice_status_label.setObjectName("practiceBadge")
        practice_row.addWidget(self.practice_status_label)
        layout.addLayout(practice_row)

        self.desc_label = QLabel()
        self.desc_label.setObjectName("stepDesc")
        self.desc_label.setWordWrap(True)
        layout.addWidget(self.desc_label)

        self.dont_show_checkbox = QCheckBox("No volver a mostrar al iniciar")
        self.dont_show_checkbox.setChecked(bool(dont_show_again))
        self.dont_show_checkbox.setToolTip(
            "Oculta la apertura automática del tutorial al activar la cámara"
        )
        self.dont_show_checkbox.toggled.connect(self.dont_show_again_changed.emit)
        layout.addWidget(self.dont_show_checkbox)

        self._divider = QFrame()
        self._divider.setFrameShape(QFrame.Shape.HLine)
        border = get_palette(dark_mode).border
        self._divider.setStyleSheet(
            f"color: {border}; background-color: {border}; max-height: 1px;"
        )
        layout.addWidget(self._divider)

        footer = QHBoxLayout()
        self.counter_label = QLabel()
        self.counter_label.setObjectName("counter")
        footer.addWidget(self.counter_label)

        self.skip_button = QPushButton("Saltar tutorial")
        self.skip_button.setObjectName("skipBtn")
        self.skip_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.skip_button.clicked.connect(self.accept)
        footer.addWidget(self.skip_button)

        footer.addStretch()

        self.prev_button = QPushButton("Anterior")
        self.prev_button.setObjectName("navBtn")
        self.prev_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.prev_button.clicked.connect(self._prev_step)
        footer.addWidget(self.prev_button)

        self.next_button = QPushButton("Siguiente")
        self.next_button.setObjectName("primaryBtn")
        self.next_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.next_button.clicked.connect(self._next_step)
        footer.addWidget(self.next_button)

        layout.addLayout(footer)
        self._render_step()
        if self._practice_start_delay_s > 0.0 and self._camera_active:
            self._warmup_timer.start()

    def _practice_warmup_remaining_s(self) -> float:
        return max(0.0, self._practice_ready_at - time.monotonic())

    def _on_warmup_tick(self) -> None:
        if self._practice_warmup_remaining_s() <= 0.0:
            self._warmup_timer.stop()
        self._refresh_practice_badge()

    def apply_theme(self, dark_mode: bool) -> None:
        self._dark_mode = dark_mode
        self.setStyleSheet(build_tutorial_stylesheet(dark_mode))
        self.canvas.set_dark_mode(dark_mode)
        border = get_palette(dark_mode).border
        self._divider.setStyleSheet(
            f"color: {border}; background-color: {border}; max-height: 1px;"
        )

    def is_practice_enabled(self) -> bool:
        return self._camera_active and self.practice_checkbox.isChecked()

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

    def try_click_control_at_screen_pos(
        self, screen_nx: float, screen_ny: float
    ) -> bool:
        """Permite pulsar con el dedo: No volver a mostrar, Saltar, Anterior, Siguiente y la X."""
        screen = QGuiApplication.primaryScreen()
        if screen is None:
            return False
        geom = screen.geometry()
        gx = geom.x() + int(round(max(0.0, min(1.0, screen_nx)) * max(geom.width() - 1, 1)))
        gy = geom.y() + int(round(max(0.0, min(1.0, screen_ny)) * max(geom.height() - 1, 1)))
        global_pt = QPoint(gx, gy)
        for widget in (
            self.dont_show_checkbox,
            self.skip_button,
            self.prev_button,
            self.next_button,
        ):
            if widget.isVisible() and widget.isEnabled():
                local_pt = widget.mapFromGlobal(global_pt)
                if widget.rect().contains(local_pt):
                    widget.click()
                    return True
        if self._is_point_in_close_button(global_pt):
            self.reject()
            return True
        return False

    def _set_practice_badge(self, text: str, state: str) -> None:
        self.practice_status_label.setText(text)
        self.practice_status_label.setProperty("state", state)
        self.practice_status_label.style().unpolish(self.practice_status_label)
        self.practice_status_label.style().polish(self.practice_status_label)

    def _refresh_practice_badge(self) -> None:
        if self._advance_pending:
            self._set_practice_badge(
                "¡Lo has hecho bien! ✓  Siguiente ejercicio…", "matched"
            )
        elif not self._camera_active:
            self._set_practice_badge("Activa la cámara para practicar", "inactive")
        elif self.practice_checkbox.isChecked() and self._practice_warmup_remaining_s() > 0.0:
            remaining = max(1, math.ceil(self._practice_warmup_remaining_s()))
            self._set_practice_badge(
                f"Preparándose… empezamos en {remaining} s",
                "inactive",
            )
        elif self.practice_checkbox.isChecked():
            if self._rep_count > 0:
                step = TUTORIAL_STEPS[self._index]
                if step.animation_kind == "scroll":
                    direction = "arriba" if self._scroll_down_done else "abajo"
                    self._set_practice_badge(
                        f"¡Bien! Ahora haz scroll hacia {direction} ({self._rep_count} / {self._required_reps})",
                        "progress",
                    )
                else:
                    self._set_practice_badge(
                        f"¡Bien! Repítelo una vez más ({self._rep_count} / {self._required_reps})",
                        "progress",
                    )
            else:
                self._set_practice_badge(
                    f"Practícalo {self._required_reps} veces (0 / {self._required_reps})",
                    "waiting",
                )
        else:
            self._set_practice_badge("Avance manual", "inactive")

    def _reset_practice_progress(self) -> None:
        self._advance_pending = False
        self._rep_count = 0
        self._last_rep_time = -1e9
        self._scroll_down_accum = 0
        self._scroll_up_accum = 0
        self._scroll_down_done = False
        self._scroll_up_done = False
        self._move_accum = 0.0
        self._last_move_xy = None

    def _on_practice_toggled(self, _checked: bool) -> None:
        self._reset_practice_progress()
        self._refresh_practice_badge()

    def _matches_step(self, kind: str, output: GestureOutput) -> bool:
        if kind == "move":
            if not output.hand_detected:
                return False
            cur = (output.x, output.y)
            if self._last_move_xy is not None:
                self._move_accum += math.hypot(
                    cur[0] - self._last_move_xy[0],
                    cur[1] - self._last_move_xy[1],
                )
            self._last_move_xy = cur
            if self._move_accum >= 0.12:
                self._move_accum = 0.0
                return True
            return False
        if kind == "dwell":
            return (
                output.action == PointerAction.LEFT_DOWN
                or output.gesture == GestureType.LEFT_CLICK
            )
        if kind == "scroll":
            return output.action == PointerAction.SCROLL or output.is_scrolling
        if kind == "palm_swipe":
            return output.gesture == GestureType.PALM_SWIPE or output.action in (
                PointerAction.SWITCH_WINDOW_NEXT,
                PointerAction.SWITCH_WINDOW_PREV,
            )
        if kind == "fist":
            return (
                output.gesture == GestureType.FIST
                or output.action == PointerAction.SHOW_DESKTOP
            )
        if kind == "dial":
            return (
                output.gesture == GestureType.DIAL
                or output.action == PointerAction.VOLUME_STEP
                or output.is_dial
            )
        if kind == "two_hand_zoom":
            return (
                output.gesture == GestureType.TWO_HAND_ZOOM
                or output.action == PointerAction.ZOOM
                or output.is_zoom
            )
        if kind == "l_switcher":
            return (
                output.gesture == GestureType.L_SWITCHER
                or output.action == PointerAction.TOGGLE_APP_SWITCHER
            )
        if kind == "two_hand_clear":
            return output.gesture == GestureType.TWO_HAND_CLEAR
        if kind == "shield":
            return (
                output.gesture == GestureType.SHIELD
                or output.action
                in (
                    PointerAction.SHIELD_HOLD,
                    PointerAction.NEXT_TAB,
                    PointerAction.PREV_TAB,
                )
                or output.is_shield
            )
        return False

    def _apply_scroll_practice(self, output: GestureOutput) -> bool:
        """Desplaza el texto real y devuelve True cuando se completa bajada o subida."""
        if output.scroll_delta != 0:
            bar = self.scroll_practice_text.verticalScrollBar()
            step_px = int(round(output.scroll_delta * 0.35))
            if step_px == 0:
                step_px = 1 if output.scroll_delta > 0 else -1
            # En Windows delta > 0 = rueda arriba (valor menor); delta < 0 = rueda abajo (valor mayor)
            bar.setValue(bar.value() - step_px)
            if output.scroll_delta < 0:
                self._scroll_down_accum += abs(output.scroll_delta)
                if not self._scroll_down_done and self._scroll_down_accum >= 60:
                    self._scroll_down_done = True
                    return True
            elif output.scroll_delta > 0:
                self._scroll_up_accum += abs(output.scroll_delta)
                if not self._scroll_up_done and self._scroll_up_accum >= 60:
                    self._scroll_up_done = True
                    return True
        return False

    def on_gesture_output(self, output: GestureOutput) -> None:
        """Evalúa un gesto en vivo y exige repetirlo antes de confirmar y avanzar."""
        if (
            not self.is_practice_enabled()
            or self._advance_pending
            or self._practice_warmup_remaining_s() > 0.0
        ):
            return
        step = TUTORIAL_STEPS[self._index]
        if step.animation_kind == "scroll":
            if not (output.action == PointerAction.SCROLL or output.is_scrolling):
                return
            if not self._apply_scroll_practice(output):
                return
            self._rep_count = int(self._scroll_down_done) + int(self._scroll_up_done)
        else:
            if not self._matches_step(step.animation_kind, output):
                return
            now = time.monotonic()
            if (now - self._last_rep_time) < self._rep_cooldown_s:
                return
            self._last_rep_time = now
            self._rep_count += 1

        if self._rep_count < self._required_reps:
            self._refresh_practice_badge()
            return

        self._advance_pending = True
        self._refresh_practice_badge()
        if self._practice_advance_delay_ms <= 0:
            self._complete_practice_step()
        else:
            QTimer.singleShot(
                self._practice_advance_delay_ms, self._complete_practice_step
            )

    def _complete_practice_step(self) -> None:
        if not self._advance_pending:
            return
        self._advance_pending = False
        if not self.isVisible():
            return
        self._next_step()

    def _render_step(self) -> None:
        self._reset_practice_progress()
        step = TUTORIAL_STEPS[self._index]
        self.kicker_label.setText(step.kicker)
        self.title_label.setText(step.title)
        self.desc_label.setText(step.description)
        if step.animation_kind == "scroll":
            self.media_stack.setCurrentWidget(self.scroll_practice_text)
            self.scroll_practice_text.verticalScrollBar().setValue(0)
        else:
            self.media_stack.setCurrentWidget(self.canvas)
            self.canvas.set_animation_kind(step.animation_kind)
        self.counter_label.setText(f"{self._index + 1:02d} / {len(TUTORIAL_STEPS):02d}")
        self.prev_button.setEnabled(self._index > 0)
        is_last = self._index == len(TUTORIAL_STEPS) - 1
        self.next_button.setText("Finalizar" if is_last else "Siguiente")
        self._refresh_practice_badge()

    def _prev_step(self) -> None:
        if self._index > 0:
            self._index -= 1
            self._render_step()

    def _next_step(self) -> None:
        if self._index < len(TUTORIAL_STEPS) - 1:
            self._index += 1
            self._render_step()
        else:
            self.accept()

    def accept(self) -> None:
        self._warmup_timer.stop()
        super().accept()

    def reject(self) -> None:
        self._warmup_timer.stop()
        super().reject()
