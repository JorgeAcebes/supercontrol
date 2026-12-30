"""Pruebas unitarias para los módulos principales de SuperControl."""

from __future__ import annotations

import ctypes
import os
import sys
from types import SimpleNamespace

import pytest

from supercontrol.config import AppConfig, ControlMode
from supercontrol.eye_gaze import (
    LEFT_EYE_INNER,
    LEFT_EYE_LOWER,
    LEFT_EYE_OUTER,
    LEFT_EYE_UPPER,
    LEFT_IRIS_CENTER,
    NOSE_TIP,
    RIGHT_EYE_INNER,
    RIGHT_EYE_LOWER,
    RIGHT_EYE_OUTER,
    RIGHT_EYE_UPPER,
    RIGHT_IRIS_CENTER,
    EyeGazeRecognizer,
)
from supercontrol.gestures import (
    INDEX_TIP,
    MIDDLE_MCP,
    THUMB_TIP,
    WRIST,
    GestureRecognizer,
    GestureType,
    PointerAction,
)
from supercontrol.input_controller import INPUT
from supercontrol.smoothing import OneEuroFilter, Point2DSmoother


def _make_landmarks(
    index_xy: tuple[float, float] = (0.5, 0.5),
    thumb_xy: tuple[float, float] = (0.65, 0.5),
    wrist_xy: tuple[float, float] = (0.5, 0.8),
    middle_mcp_xy: tuple[float, float] = (0.5, 0.5),
) -> list[SimpleNamespace]:
    lms = [SimpleNamespace(x=0.5, y=0.5, z=0.0) for _ in range(21)]
    lms[WRIST] = SimpleNamespace(x=wrist_xy[0], y=wrist_xy[1], z=0.0)
    lms[MIDDLE_MCP] = SimpleNamespace(x=middle_mcp_xy[0], y=middle_mcp_xy[1], z=0.0)
    lms[INDEX_TIP] = SimpleNamespace(x=index_xy[0], y=index_xy[1], z=0.0)
    lms[THUMB_TIP] = SimpleNamespace(x=thumb_xy[0], y=thumb_xy[1], z=0.0)
    return lms


def test_one_euro_filter_smooths_jitter_and_handles_equal_timestamps() -> None:
    flt = OneEuroFilter(min_cutoff=1.0, beta=0.01, d_cutoff=1.0)
    raw = [0.50, 0.54, 0.46, 0.53, 0.47, 0.52, 0.48, 0.50]
    filtered = [flt.filter(v, i * 0.033) for i, v in enumerate(raw)]

    raw_spread = max(raw[1:]) - min(raw[1:])
    flt_spread = max(filtered[1:]) - min(filtered[1:])
    assert flt_spread < raw_spread

    # No debe fallar ni devolver NaN con timestamps repetidos o hacia atrás
    out = flt.filter(0.51, 0.0)
    assert out == out  # no NaN


def test_one_euro_filter_tracks_large_fast_movement() -> None:
    smoother = Point2DSmoother(min_cutoff=1.2, beta=0.05)
    for i in range(5):
        smoother.filter(0.1, 0.1, i * 0.033)
    x, y = 0.0, 0.0
    for i in range(5, 20):
        x, y = smoother.filter(0.9, 0.8, i * 0.033)
    assert x > 0.75
    assert y > 0.65


def test_active_region_mapping_and_clamping() -> None:
    cfg = AppConfig(margin_left=0.2, margin_right=0.2, margin_top=0.1, margin_bottom=0.3)
    rec = GestureRecognizer(cfg)

    assert rec.map_to_screen(0.2, 0.1) == pytest.approx((0.0, 0.0))
    assert rec.map_to_screen(0.8, 0.7) == pytest.approx((1.0, 1.0))
    assert rec.map_to_screen(0.5, 0.4) == pytest.approx((0.5, 0.5))
    assert rec.map_to_screen(0.0, -0.2) == (0.0, 0.0)
    assert rec.map_to_screen(1.0, 1.2) == (1.0, 1.0)


def test_thumb_index_together_does_not_click_damp_or_block_dwell() -> None:
    cfg = AppConfig(
        margin_left=0.0,
        margin_right=0.0,
        margin_top=0.0,
        margin_bottom=0.0,
        dwell_click_enabled=True,
        dwell_click_duration=1.0,
        dwell_delay=0.2,
        dwell_radius=0.032,
        filter_min_cutoff=10.0,
        filter_beta=1.0,
    )
    rec = GestureRecognizer(cfg)

    # Pulgar e índice completamente juntos: NO debe hacer clic
    t = 0.0
    start = rec.process(_make_landmarks((0.50, 0.50), (0.50, 0.50)), t)
    assert start.action == PointerAction.MOVE
    assert not start.is_pinching

    # NO debe amortiguar el movimiento cuando el pulgar está cerca del índice
    t += 0.033
    moved = rec.process(_make_landmarks((0.60, 0.50), (0.60, 0.50)), t)
    assert moved.action == PointerAction.MOVE
    assert moved.x > 0.56
    assert not moved.is_pinching

    # Mantener quieto con pulgar e índice juntos SÍ dispara clic por permanencia
    fired = None
    for step in range(1, 25):
        t = 0.033 + step * 0.05
        out = rec.process(_make_landmarks((0.60, 0.50), (0.60, 0.50)), t)
        if out.action == PointerAction.LEFT_DOWN:
            fired = out
            break
    assert fired is not None
    assert fired.gesture == GestureType.LEFT_CLICK
    assert not fired.is_pinching


def test_dwell_survives_transient_jitter_and_resets_on_large_move() -> None:
    cfg = AppConfig(
        margin_left=0.0,
        margin_right=0.0,
        margin_top=0.0,
        margin_bottom=0.0,
        dwell_click_enabled=True,
        dwell_click_duration=1.0,
        dwell_delay=0.2,
        dwell_radius=0.032,
        dwell_out_grace_frames=3,
        filter_min_cutoff=10.0,
        filter_beta=1.0,
    )
    rec = GestureRecognizer(cfg)
    still = _make_landmarks((0.50, 0.50), (0.65, 0.50))

    rec.process(still, 0.0)
    mid = rec.process(still, 0.6)
    assert 0.45 < mid.dwell_progress < 0.55

    # Pico de temblor de 2 frames ligeramente fuera de dwell_radius (< 2x):
    # NO debe reiniciar el progreso
    spike = _make_landmarks((0.545, 0.50), (0.65, 0.50))
    j1 = rec.process(spike, 0.65)
    j2 = rec.process(spike, 0.70)
    assert j1.dwell_progress == pytest.approx(mid.dwell_progress)
    assert j2.dwell_progress == pytest.approx(mid.dwell_progress)

    # Vuelve dentro y completa el clic
    back = rec.process(still, 1.0)
    assert back.action == PointerAction.LEFT_DOWN
    assert back.gesture == GestureType.LEFT_CLICK

    # Tras moverse a otro punto, un salto grande (> 2 * dwell_radius) reinicia de inmediato
    far1 = _make_landmarks((0.75, 0.50), (0.85, 0.50))
    rec.process(far1, 1.1)
    prog = rec.process(far1, 1.7)
    assert prog.dwell_progress > 0.3

    big_jump = _make_landmarks((0.90, 0.50), (0.95, 0.50))
    reset_out = rec.process(big_jump, 1.75)
    assert reset_out.action == PointerAction.MOVE
    assert reset_out.dwell_progress == 0.0


def test_dwell_survives_brief_hand_loss_grace_and_expires() -> None:
    cfg = AppConfig(
        margin_left=0.0,
        margin_right=0.0,
        margin_top=0.0,
        margin_bottom=0.0,
        dwell_click_enabled=True,
        dwell_click_duration=1.0,
        dwell_delay=0.2,
        hand_lost_grace_s=0.15,
    )
    rec = GestureRecognizer(cfg)
    still = _make_landmarks((0.50, 0.50), (0.65, 0.50))

    rec.process(still, 0.0)
    mid = rec.process(still, 0.6)
    assert mid.dwell_progress > 0.4

    # Pérdida breve de 1 frame (0.05 s < 0.15 s): mantiene progreso y mano detectada
    hold = rec.process(None, 0.65)
    assert hold.action == PointerAction.MOVE
    assert hold.hand_detected is True
    assert hold.dwell_progress == pytest.approx(mid.dwell_progress)

    # Reaparece y termina el clic normalmente
    fired = rec.process(still, 1.0)
    assert fired.action == PointerAction.LEFT_DOWN
    assert fired.gesture == GestureType.LEFT_CLICK

    # Pérdida prolongada (>= hand_lost_grace_s) -> emite HAND_LOST y reinicia estado
    lost = rec.process(None, 1.20)
    assert lost.action == PointerAction.HAND_LOST
    assert lost.hand_detected is False
    assert lost.dwell_progress == 0.0


def test_dwell_rearms_after_moving_beyond_rearm_radius() -> None:
    cfg = AppConfig(
        margin_left=0.0,
        margin_right=0.0,
        margin_top=0.0,
        margin_bottom=0.0,
        dwell_click_enabled=True,
        dwell_click_duration=1.0,
        dwell_delay=0.2,
        dwell_radius=0.032,
        dwell_rearm_radius=0.025,
        filter_min_cutoff=10.0,
        filter_beta=1.0,
    )
    rec = GestureRecognizer(cfg)
    p1 = _make_landmarks((0.50, 0.50), (0.65, 0.50))
    rec.process(p1, 0.0)
    assert rec.process(p1, 1.0).action == PointerAction.LEFT_DOWN

    # Permanece quieto -> no repite clic
    assert rec.process(p1, 2.5).action == PointerAction.MOVE

    # Se mueve fuera de dwell_rearm_radius -> se rearma y vuelve a hacer clic
    p2 = _make_landmarks((0.56, 0.50), (0.71, 0.50))
    t = 2.6
    refired = False
    for _ in range(30):
        out = rec.process(p2, t)
        if out.action == PointerAction.LEFT_DOWN:
            refired = True
            break
        t += 0.05
    assert refired is True


def test_control_window_shows_click_feedback_for_dwell_click(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from supercontrol.app import ControlWindow
    from supercontrol.gestures import GestureOutput

    app = QApplication.instance() or QApplication([])
    win = ControlWindow(AppConfig(calibrated=True))
    win._tracking_active = True
    monkeypatch.setattr(win.mouse, "left_click", lambda x, y: True)
    monkeypatch.setattr(win.mouse, "force_release_left", lambda: None)

    dwell_click = GestureOutput(
        action=PointerAction.LEFT_DOWN,
        gesture=GestureType.LEFT_CLICK,
        x=0.5,
        y=0.5,
        pinch_ratio=1.0,
        is_pinching=False,
        hand_detected=True,
    )
    win._on_gesture(dwell_click)
    assert "clic izquierdo" in win.status_label.text().lower()
    assert win.overlay._is_pinching is True
    win.close()
    assert app is not None


@pytest.mark.skipif(sys.platform != "win32" or ctypes.sizeof(ctypes.c_void_p) != 8, reason="Windows x64 only")
def test_win32_input_struct_size() -> None:
    assert ctypes.sizeof(INPUT) == 40


def test_pointer_overlay_instantiation_and_update() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from supercontrol.overlay import PointerOverlay

    app = QApplication.instance() or QApplication([])
    overlay = PointerOverlay(AppConfig())
    overlay.update_pointer(0.5, 0.5, False, True)
    overlay.update_pointer(0.3, 0.7, True, True)
    overlay.repaint()
    overlay.update_pointer(0.3, 0.7, False, False)
    overlay.close()
    assert app is not None


def _make_face_landmarks(
    iris_offset_x: float = 0.0,
    iris_offset_y: float = 0.0,
    head_offset_x: float = 0.0,
    head_offset_y: float = 0.0,
    eye_openness: float = 0.03,
) -> list[SimpleNamespace]:
    lms = [SimpleNamespace(x=0.5, y=0.5, z=0.0) for _ in range(478)]
    # Ojo derecho (ancho = 0.10, centro = (0.40, 0.40))
    lms[RIGHT_EYE_OUTER] = SimpleNamespace(x=0.35, y=0.40, z=0.0)
    lms[RIGHT_EYE_INNER] = SimpleNamespace(x=0.45, y=0.40, z=0.0)
    lms[RIGHT_EYE_UPPER] = SimpleNamespace(x=0.40, y=0.40 - eye_openness * 0.5, z=0.0)
    lms[RIGHT_EYE_LOWER] = SimpleNamespace(x=0.40, y=0.40 + eye_openness * 0.5, z=0.0)
    lms[RIGHT_IRIS_CENTER] = SimpleNamespace(x=0.40 + iris_offset_x, y=0.40 + iris_offset_y, z=0.0)

    # Ojo izquierdo (ancho = 0.10, centro = (0.60, 0.40))
    lms[LEFT_EYE_INNER] = SimpleNamespace(x=0.55, y=0.40, z=0.0)
    lms[LEFT_EYE_OUTER] = SimpleNamespace(x=0.65, y=0.40, z=0.0)
    lms[LEFT_EYE_UPPER] = SimpleNamespace(x=0.60, y=0.40 - eye_openness * 0.5, z=0.0)
    lms[LEFT_EYE_LOWER] = SimpleNamespace(x=0.60, y=0.40 + eye_openness * 0.5, z=0.0)
    lms[LEFT_IRIS_CENTER] = SimpleNamespace(x=0.60 + iris_offset_x, y=0.40 + iris_offset_y, z=0.0)

    # Nariz centrada entre ambos ojos en (0.50, 0.50)
    lms[NOSE_TIP] = SimpleNamespace(x=0.50 + head_offset_x, y=0.50 + head_offset_y, z=0.0)
    return lms


def _make_blink_blendshapes(
    left: float = 0.0,
    right: float = 0.0,
    squint: float = 0.0,
) -> list[SimpleNamespace]:
    return [
        SimpleNamespace(category_name="eyeBlinkLeft", score=left),
        SimpleNamespace(category_name="eyeBlinkRight", score=right),
        SimpleNamespace(category_name="eyeSquintLeft", score=squint),
        SimpleNamespace(category_name="eyeSquintRight", score=squint),
    ]


def test_eye_gaze_calibration_and_direction() -> None:
    cfg = AppConfig(eye_calibration_frames=5, filter_min_cutoff=10.0, filter_beta=1.0)
    rec = EyeGazeRecognizer(cfg)
    open_bs = _make_blink_blendshapes(0.0, 0.0)

    t = 0.0
    out = None
    for _ in range(5):
        out = rec.process(_make_face_landmarks(), open_bs, timestamp=t)
        t += 0.033
    assert out is not None
    assert out.x == pytest.approx(0.5, abs=1e-2)
    assert out.y == pytest.approx(0.5, abs=1e-2)

    # Mirar a la derecha aumenta x
    for _ in range(5):
        out_right = rec.process(_make_face_landmarks(iris_offset_x=0.015), open_bs, timestamp=t)
        t += 0.033
    assert out_right.x > 0.65

    # Mirar a la izquierda disminuye x
    for _ in range(5):
        out_left = rec.process(_make_face_landmarks(iris_offset_x=-0.015), open_bs, timestamp=t)
        t += 0.033
    assert out_left.x < 0.35

    # Mirar abajo aumenta y
    for _ in range(5):
        out_down = rec.process(_make_face_landmarks(iris_offset_y=0.012), open_bs, timestamp=t)
        t += 0.033
    assert out_down.y > 0.65

    # Mirar arriba disminuye y
    for _ in range(5):
        out_up = rec.process(_make_face_landmarks(iris_offset_y=-0.012), open_bs, timestamp=t)
        t += 0.033
    assert out_up.y < 0.35

    # Recalibrar con un nuevo desplazamiento re-centra en (0.5, 0.5)
    rec.recalibrate()
    for _ in range(10):
        out_recalib = rec.process(
            _make_face_landmarks(iris_offset_x=0.02, iris_offset_y=0.01),
            open_bs,
            timestamp=t,
        )
        t += 0.033
    assert out_recalib.x == pytest.approx(0.5, abs=0.05)
    assert out_recalib.y == pytest.approx(0.5, abs=0.05)


def test_eye_normal_blink_does_not_click_and_freezes_cursor() -> None:
    cfg = AppConfig(
        eye_calibration_frames=3,
        eye_hard_blink_duration=0.22,
        eye_pre_blink_threshold=0.35,
        eye_blink_down_threshold=0.62,
        filter_min_cutoff=10.0,
        filter_beta=1.0,
    )
    rec = EyeGazeRecognizer(cfg)
    open_bs = _make_blink_blendshapes(0.0, 0.0)
    blink_bs = _make_blink_blendshapes(0.85, 0.85)

    t = 0.0
    for _ in range(3):
        rec.process(_make_face_landmarks(), open_bs, timestamp=t)
        t += 0.033

    base = rec.process(_make_face_landmarks(iris_offset_x=0.01), open_bs, timestamp=t)

    # Parpadeo corto (0.10 s < 0.22 s) con desplazamiento de iris durante cierre
    t += 0.033
    b1 = rec.process(_make_face_landmarks(iris_offset_x=0.04, iris_offset_y=0.03), blink_bs, timestamp=t)
    t += 0.10
    b2 = rec.process(_make_face_landmarks(iris_offset_x=-0.04, iris_offset_y=-0.03), blink_bs, timestamp=t)
    assert b1.action == PointerAction.MOVE
    assert b2.action == PointerAction.MOVE
    assert not b2.is_pinching
    assert b1.x == pytest.approx(base.x)
    assert b1.y == pytest.approx(base.y)
    assert b2.x == pytest.approx(base.x)
    assert b2.y == pytest.approx(base.y)

    # Al abrir los ojos no hay clic
    t += 0.033
    after = rec.process(_make_face_landmarks(iris_offset_x=0.01), open_bs, timestamp=t)
    assert after.action == PointerAction.MOVE
    assert not after.is_pinching


def test_eye_hard_blink_clicks_releases_and_respects_cooldown() -> None:
    cfg = AppConfig(
        eye_calibration_frames=2,
        eye_hard_blink_duration=0.22,
        eye_blink_down_threshold=0.62,
        eye_blink_up_threshold=0.38,
        eye_blink_cooldown=0.35,
    )
    rec = EyeGazeRecognizer(cfg)
    lms = _make_face_landmarks()
    open_bs = _make_blink_blendshapes(0.0, 0.0)
    hard_bs = _make_blink_blendshapes(0.85, 0.85, squint=0.3)
    hysteresis_bs = _make_blink_blendshapes(0.45, 0.45)

    rec.process(lms, open_bs, timestamp=0.00)
    rec.process(lms, open_bs, timestamp=0.03)

    # Inicio del parpadeo fuerte
    r1 = rec.process(lms, hard_bs, timestamp=0.10)
    assert r1.action == PointerAction.MOVE
    assert not r1.is_pinching

    # Sostenido 0.25 s >= 0.22 s -> LEFT_DOWN
    r2 = rec.process(lms, hard_bs, timestamp=0.35)
    assert r2.action == PointerAction.LEFT_DOWN
    assert r2.gesture == GestureType.LEFT_CLICK
    assert r2.is_pinching

    # Zona de histéresis (0.45 >= 0.38): sigue pulsado
    r3 = rec.process(lms, hysteresis_bs, timestamp=0.40)
    assert r3.action == PointerAction.MOVE
    assert r3.is_pinching

    # Ojos abiertos (< 0.38) -> LEFT_UP
    r4 = rec.process(lms, open_bs, timestamp=0.45)
    assert r4.action == PointerAction.LEFT_UP
    assert not r4.is_pinching

    # Re-disparo inmediato dentro del cooldown (0.45 + 0.35 = 0.80) ignorado
    r5 = rec.process(lms, hard_bs, timestamp=0.50)
    r6 = rec.process(lms, hard_bs, timestamp=0.75)
    assert r5.action == PointerAction.MOVE
    assert r6.action == PointerAction.MOVE
    assert not r6.is_pinching


def test_eye_ear_fallback_and_face_lost_release() -> None:
    cfg = AppConfig(
        eye_calibration_frames=2,
        eye_hard_blink_duration=0.20,
        eye_blink_down_threshold=0.62,
    )
    rec = EyeGazeRecognizer(cfg)

    open_lms = _make_face_landmarks(eye_openness=0.035)  # EAR = 0.35 -> abierto
    closed_lms = _make_face_landmarks(eye_openness=0.008)  # EAR = 0.08 -> cerrado

    rec.process(open_lms, None, timestamp=0.00)
    rec.process(open_lms, None, timestamp=0.03)

    r1 = rec.process(closed_lms, None, timestamp=0.10)
    assert r1.action == PointerAction.MOVE
    assert not r1.is_pinching

    r2 = rec.process(closed_lms, None, timestamp=0.35)
    assert r2.action == PointerAction.LEFT_DOWN
    assert r2.is_pinching

    # Si se pierde el rostro durante un clic, suelta el botón izquierdo por seguridad
    lost1 = rec.process(None, None, timestamp=0.40)
    assert lost1.action == PointerAction.LEFT_UP
    assert not lost1.is_pinching
    assert not lost1.hand_detected

    lost2 = rec.process(None, None, timestamp=0.43)
    assert lost2.action == PointerAction.HAND_LOST
    assert not lost2.hand_detected


def test_control_window_mode_switch_ui() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication

    from supercontrol.app import ControlWindow

    app = QApplication.instance() or QApplication([])
    win = ControlWindow(AppConfig())
    assert win.config.control_mode == ControlMode.HAND
    assert win.config.always_on_top is True
    assert bool(win.windowFlags() & Qt.WindowType.WindowStaysOnTopHint)
    assert not hasattr(win, "preview_checkbox")
    assert not hasattr(win, "always_on_top_checkbox")
    assert not hasattr(win, "hover_cursor_checkbox")
    assert not hasattr(win, "pause_button")
    assert not hasattr(win, "advanced_toggle_button")
    assert not hasattr(win, "hand_options_widget")
    # Botones de cámara con la misma altura
    assert win.toggle_button.height() == win.float_camera_button.height()

    win.close()
    assert app is not None


def test_mouse_controller_atomic_click_and_force_release(monkeypatch: pytest.MonkeyPatch) -> None:
    from supercontrol.input_controller import (
        MOUSEEVENTF_ABSOLUTE,
        MOUSEEVENTF_LEFTDOWN,
        MOUSEEVENTF_LEFTUP,
        MOUSEEVENTF_MOVE,
        MouseController,
    )

    captured_flags: list[int] = []
    cursor_calls: list[tuple[float, float]] = []
    mc = MouseController(click_settle_s=0.0, click_hold_s=0.0)
    monkeypatch.setattr(mc, "_set_cursor_pos", lambda x, y: cursor_calls.append((x, y)))
    monkeypatch.setattr(mc, "_send_inputs", lambda inputs: captured_flags.extend(i.union.mi.dwFlags for i in inputs))

    mc.left_click(0.5, 0.5)
    assert mc.left_pressed is False
    assert cursor_calls == [(0.5, 0.5)]
    assert captured_flags == [
        MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE,
        MOUSEEVENTF_LEFTDOWN,
        MOUSEEVENTF_LEFTUP,
    ]

    # Incluso si falla a mitad del clic, finally debe emitir siempre LEFTUP
    captured_flags.clear()
    def _fail_on_down(inputs: list) -> None:
        flags = [i.union.mi.dwFlags for i in inputs]
        captured_flags.extend(flags)
        if MOUSEEVENTF_LEFTDOWN in flags:
            raise RuntimeError("boom")

    monkeypatch.setattr(mc, "_send_inputs", _fail_on_down)
    with pytest.raises(RuntimeError, match="boom"):
        mc.left_click(0.2, 0.3)
    assert mc.left_pressed is False
    assert captured_flags[-1] == MOUSEEVENTF_LEFTUP

    captured_flags.clear()
    monkeypatch.setattr(mc, "_send_inputs", lambda inputs: captured_flags.extend(i.union.mi.dwFlags for i in inputs))
    mc._left_pressed = True
    mc.force_release_left()
    assert mc.left_pressed is False
    assert captured_flags == [MOUSEEVENTF_LEFTUP]


def test_control_window_always_on_top_and_ignores_stale_gestures(monkeypatch: pytest.MonkeyPatch) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication

    from supercontrol.app import ControlWindow
    from supercontrol.gestures import GestureOutput

    app = QApplication.instance() or QApplication([])
    win = ControlWindow()

    # Evitar llamadas reales a SendInput durante la prueba
    clicks: list[tuple[float, float]] = []
    monkeypatch.setattr(win.mouse, "left_click", lambda x, y: clicks.append((x, y)))
    monkeypatch.setattr(win.mouse, "force_release_left", lambda: None)

    # Con tracking inactivo, un LEFT_DOWN encolado no debe hacer clic
    stale = GestureOutput(
        action=PointerAction.LEFT_DOWN,
        gesture=GestureType.LEFT_CLICK,
        x=0.5,
        y=0.5,
        pinch_ratio=0.2,
        is_pinching=True,
        hand_detected=True,
    )
    win._on_gesture(stale)
    assert clicks == []

    # Con tracking activo, debe emitir clic atómico
    win._tracking_active = True
    win._on_gesture(stale)
    assert clicks == [(0.5, 0.5)]

    # Ventana principal Always on top por defecto
    assert bool(win.windowFlags() & Qt.WindowType.WindowStaysOnTopHint)

    # Cámara flotante Always on top y visible por defecto
    assert bool(win.camera_float_window.windowFlags() & Qt.WindowType.WindowStaysOnTopHint)
    assert win.camera_float_window.isVisible()
    assert win.float_camera_button.text() == "Ocultar cámara flotante"

    win._on_toggle_float_camera()
    assert not win.camera_float_window.isVisible()
    assert win.float_camera_button.text() == "Cámara flotante"

    win._on_toggle_float_camera()
    assert win.camera_float_window.isVisible()
    assert win.float_camera_button.text() == "Ocultar cámara flotante"

    win.camera_float_window.close()
    assert win.float_camera_button.text() == "Cámara flotante"

    win.close()
    assert app is not None


def _make_scroll_landmarks(
    index_xy: tuple[float, float],
    middle_xy: tuple[float, float],
    thumb_xy: tuple[float, float] = (0.72, 0.58),
    wrist_xy: tuple[float, float] = (0.50, 0.80),
    middle_mcp_xy: tuple[float, float] = (0.50, 0.50),
    middle_pip_xy: tuple[float, float] = (0.52, 0.42),
    open_hand: bool = False,
) -> list[SimpleNamespace]:
    from supercontrol.gestures import (
        MIDDLE_PIP,
        MIDDLE_TIP,
        PINKY_PIP,
        PINKY_TIP,
        RING_PIP,
        RING_TIP,
    )

    lms = _make_landmarks(
        index_xy=index_xy,
        thumb_xy=thumb_xy,
        wrist_xy=wrist_xy,
        middle_mcp_xy=middle_mcp_xy,
    )
    lms[MIDDLE_PIP] = SimpleNamespace(x=middle_pip_xy[0], y=middle_pip_xy[1], z=0.0)
    lms[MIDDLE_TIP] = SimpleNamespace(x=middle_xy[0], y=middle_xy[1], z=0.0)
    lms[RING_PIP] = SimpleNamespace(x=0.58, y=0.52, z=0.0)
    lms[PINKY_PIP] = SimpleNamespace(x=0.63, y=0.56, z=0.0)
    if open_hand:
        lms[RING_TIP] = SimpleNamespace(x=0.58, y=0.33, z=0.0)
        lms[PINKY_TIP] = SimpleNamespace(x=0.64, y=0.37, z=0.0)
    else:
        lms[RING_TIP] = SimpleNamespace(x=0.58, y=0.62, z=0.0)
        lms[PINKY_TIP] = SimpleNamespace(x=0.63, y=0.66, z=0.0)
    return lms


def test_scroll_enter_direction_deadzone_and_exit() -> None:
    cfg = AppConfig(
        scroll_enter_ratio=0.30,
        scroll_exit_ratio=0.42,
        scroll_debounce_frames=3,
        scroll_neutral_zone=0.025,
        scroll_rate_sensitivity=9000.0,
    )
    rec = GestureRecognizer(cfg)
    t = 0.0

    # Dos dedos extendidos y juntos (dist = 0.02, escala = 0.30 -> ratio = 0.067)
    together = _make_scroll_landmarks((0.50, 0.30), (0.52, 0.30))
    for _ in range(2):
        out = rec.process(together, t)
        assert not out.is_scrolling
        assert out.action == PointerAction.MOVE
        t += 0.033

    # Tercer frame consecutivo -> entra en modo scroll y fija punto neutro en y=0.30
    out = rec.process(together, t)
    assert out.is_scrolling
    assert out.action == PointerAction.SCROLL
    assert out.gesture == GestureType.SCROLL
    assert out.scroll_delta == 0
    t += 0.033

    # Dentro de zona neutra (|offset| = 0.015 < 0.025) -> scroll_delta == 0
    neutral = _make_scroll_landmarks((0.50, 0.285), (0.52, 0.285))
    out = rec.process(neutral, t)
    assert out.is_scrolling
    assert out.scroll_delta == 0
    t += 0.033

    # Mantener dedos ARRIBA del anclaje (y=0.22) -> sigue emitiendo delta POSITIVO continuamente
    up = _make_scroll_landmarks((0.50, 0.22), (0.52, 0.22))
    out1 = rec.process(up, t)
    t += 0.033
    out2 = rec.process(up, t)
    assert out1.is_scrolling and out1.scroll_delta > 0
    assert out2.is_scrolling and out2.scroll_delta > 0
    t += 0.033

    # Mantener dedos ABAJO del anclaje (y=0.38) -> sigue emitiendo delta NEGATIVO continuamente
    down = _make_scroll_landmarks((0.50, 0.38), (0.52, 0.38))
    out1 = rec.process(down, t)
    t += 0.033
    out2 = rec.process(down, t)
    assert out1.is_scrolling and out1.scroll_delta < 0
    assert out2.is_scrolling and out2.scroll_delta < 0
    t += 0.033

    # Separar dedos -> sale de modo scroll
    apart = _make_scroll_landmarks((0.40, 0.32), (0.62, 0.32))
    out = rec.process(apart, t)
    assert not out.is_scrolling
    assert out.action == PointerAction.MOVE
    assert out.gesture == GestureType.POINT


def test_scroll_works_with_thumb_close_and_exits_when_middle_curls() -> None:
    cfg = AppConfig(scroll_debounce_frames=2)
    rec = GestureRecognizer(cfg)

    # Con pulgar cerca del índice ahora también se puede entrar en scroll
    close_thumb_lms = _make_scroll_landmarks(
        index_xy=(0.50, 0.30),
        middle_xy=(0.52, 0.30),
        thumb_xy=(0.51, 0.32),
    )
    rec.process(close_thumb_lms, 0.0)
    out = rec.process(close_thumb_lms, 0.033)
    assert out.is_scrolling
    assert not out.is_pinching

    # Doblar el dedo corazón -> sale de modo scroll
    curled = _make_scroll_landmarks(
        index_xy=(0.50, 0.30),
        middle_xy=(0.52, 0.56),
        middle_pip_xy=(0.52, 0.42),
    )
    out = rec.process(curled, 0.166)
    assert not out.is_scrolling


def test_mouse_controller_scroll_wheel_events(monkeypatch: pytest.MonkeyPatch) -> None:
    from supercontrol.input_controller import MOUSEEVENTF_WHEEL, MouseController

    captured: list[tuple[int, int]] = []
    mc = MouseController()
    monkeypatch.setattr(
        mc,
        "_send_inputs",
        lambda inputs: captured.extend(
            (i.union.mi.dwFlags, i.union.mi.mouseData) for i in inputs
        ),
    )

    mc.scroll(0)
    assert captured == []

    mc.scroll(120)
    mc.scroll(-120)
    assert captured == [
        (MOUSEEVENTF_WHEEL, 120),
        (MOUSEEVENTF_WHEEL, (-120) & 0xFFFFFFFF),
    ]


def test_pointer_overlay_scroll_paint() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from supercontrol.overlay import PointerOverlay

    app = QApplication.instance() or QApplication([])
    overlay = PointerOverlay(AppConfig())
    overlay.update_pointer(0.5, 0.5, False, True, is_scrolling=True)
    overlay.repaint()
    overlay.update_pointer(0.5, 0.5, False, False, is_scrolling=False)
    overlay.close()
    assert app is not None


def test_scroll_rejects_open_hand_and_exits_when_opened() -> None:
    cfg = AppConfig(scroll_debounce_frames=2)
    rec = GestureRecognizer(cfg)

    # Mano abierta (5 dedos extendidos): NO debe activar scroll y prioriza cambio de app
    open_lms = _make_scroll_landmarks((0.50, 0.30), (0.52, 0.30), open_hand=True)
    for i in range(4):
        out = rec.process(open_lms, i * 0.033)
        assert not out.is_scrolling
        assert out.action == PointerAction.NONE
        assert out.gesture == GestureType.PALM_STOP

    # Dos dedos con anular y meñique doblados: SÍ entra en scroll
    two_fingers = _make_scroll_landmarks((0.50, 0.30), (0.52, 0.30), open_hand=False)
    rec.process(two_fingers, 0.2)
    assert rec.process(two_fingers, 0.233).is_scrolling

    # Si abre la mano mientras hace scroll -> sale de scroll
    out = rec.process(open_lms, 0.266)
    assert not out.is_scrolling


def test_scroll_click_cooldown_prevents_accidental_click() -> None:
    cfg = AppConfig(
        scroll_debounce_frames=2,
        scroll_click_cooldown=0.30,
        dwell_click_enabled=True,
        dwell_click_duration=0.50,
        dwell_delay=0.10,
    )
    rec = GestureRecognizer(cfg)

    together = _make_scroll_landmarks((0.50, 0.30), (0.52, 0.30))
    rec.process(together, 0.00)
    assert rec.process(together, 0.033).is_scrolling

    # Sale de scroll en t=0.10
    apart = _make_scroll_landmarks((0.40, 0.30), (0.62, 0.30))
    assert not rec.process(apart, 0.10).is_scrolling

    # Dentro del cooldown (t=0.20, 0.35): NO debe iniciar ni disparar dwell click
    still = _make_scroll_landmarks((0.50, 0.30), (0.65, 0.35))
    out1 = rec.process(still, 0.20)
    out2 = rec.process(still, 0.35)
    assert out1.action != PointerAction.LEFT_DOWN
    assert out1.dwell_progress == 0.0
    assert out2.action != PointerAction.LEFT_DOWN
    assert out2.dwell_progress == 0.0

    # Después del cooldown (t >= 0.40): el dwell click se inicia y dispara tras dwell_click_duration
    rec.process(still, 0.45)
    out_after = rec.process(still, 1.00)
    assert out_after.action == PointerAction.LEFT_DOWN
    assert out_after.gesture == GestureType.LEFT_CLICK


def test_scroll_velocity_acceleration_curve() -> None:
    cfg = AppConfig(
        scroll_debounce_frames=1,
        scroll_neutral_zone=0.025,
        scroll_rate_sensitivity=9000.0,
    )
    rec_near = GestureRecognizer(cfg)
    rec_far = GestureRecognizer(cfg)

    start = _make_scroll_landmarks((0.50, 0.40), (0.52, 0.40))
    assert rec_near.process(start, 0.0).is_scrolling
    assert rec_far.process(start, 0.0).is_scrolling

    # Offset corto (0.045 -> excess=0.020) vs offset mayor (0.105 -> excess=0.080 = 4x excess)
    # Sumamos dos frames (0.10 s total) para superar el umbral mínimo de acumulación (15)
    near_lm = _make_scroll_landmarks((0.50, 0.355), (0.52, 0.355))
    far_lm = _make_scroll_landmarks((0.50, 0.295), (0.52, 0.295))
    near_total = (
        rec_near.process(near_lm, 0.05).scroll_delta
        + rec_near.process(near_lm, 0.10).scroll_delta
    )
    far_total = (
        rec_far.process(far_lm, 0.05).scroll_delta
        + rec_far.process(far_lm, 0.10).scroll_delta
    )

    assert near_total > 0
    assert far_total > near_total * 4


def test_dwell_click_progress_trigger_and_reset() -> None:
    cfg = AppConfig(
        dwell_click_enabled=True,
        dwell_click_duration=3.0,
        dwell_delay=0.25,
        dwell_radius=0.022,
    )
    rec = GestureRecognizer(cfg)
    still = _make_landmarks((0.50, 0.50), (0.72, 0.58))

    # Inicio: dentro del retardo inicial -> progreso 0
    out = rec.process(still, 0.0)
    assert out.action == PointerAction.MOVE
    assert out.dwell_progress == 0.0

    out = rec.process(still, 0.20)
    assert out.dwell_progress == 0.0

    # A mitad del recorrido (1.625s -> ~50% de 0.25..3.0)
    mid = rec.process(still, 1.625)
    assert mid.action == PointerAction.MOVE
    assert 0.45 < mid.dwell_progress < 0.55

    # A los 3.0s -> dispara LEFT_DOWN una sola vez
    fired = rec.process(still, 3.0)
    assert fired.action == PointerAction.LEFT_DOWN
    assert fired.gesture == GestureType.LEFT_CLICK
    assert fired.dwell_progress == 0.0

    # Manteniéndose quieto en el mismo punto -> NO vuelve a clicar
    again = rec.process(still, 6.5)
    assert again.action == PointerAction.MOVE
    assert again.dwell_progress == 0.0

    # Al moverse fuera de dwell_radius -> se reinicia y permite volver a clicar
    moved = _make_landmarks((0.70, 0.50), (0.90, 0.58))
    for i in range(1, 20):
        rec.process(moved, 6.5 + i * 0.02)
    refired_t = 10.5
    assert rec.process(moved, refired_t - 2.0).action == PointerAction.MOVE
    # Verificar que tras moverse y esperar un ciclo completo vuelve a iniciar progreso
    reset_out = rec.process(moved, 10.6)
    assert reset_out.dwell_progress >= 0.0


def test_pointer_overlay_dwell_arc_paint() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from supercontrol.overlay import PointerOverlay

    app = QApplication.instance() or QApplication([])
    overlay = PointerOverlay(AppConfig())
    overlay.update_pointer(0.5, 0.5, False, True, is_scrolling=False, dwell_progress=0.5)
    overlay.repaint()
    overlay.update_pointer(0.5, 0.5, False, True, is_scrolling=False, dwell_progress=1.0)
    overlay.repaint()
    overlay.close()
    assert app is not None


def test_camera_float_window_initializes_offscreen() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from supercontrol.app import CameraFloatWindow

    app = QApplication.instance() or QApplication([])
    win = CameraFloatWindow()
    assert win.width() == 280
    assert win.height() == 210
    win.close()
    assert app is not None


def test_effective_active_rect_and_sensitivity_mapping() -> None:
    cfg = AppConfig(
        margin_left=0.1,
        margin_right=0.1,
        margin_top=0.2,
        margin_bottom=0.2,
        hand_sensitivity=1.0,
    )
    assert cfg.effective_active_rect() == pytest.approx((0.1, 0.2, 0.9, 0.8))

    rec = GestureRecognizer(cfg)
    assert rec.map_to_screen(0.1, 0.2) == pytest.approx((0.0, 0.0))
    assert rec.map_to_screen(0.9, 0.8) == pytest.approx((1.0, 1.0))

    # Con sensibilidad 2.0x el área activa se reduce a la mitad alrededor del centro (0.5, 0.5)
    cfg.hand_sensitivity = 2.0
    assert cfg.effective_active_rect() == pytest.approx((0.3, 0.35, 0.7, 0.65))
    assert rec.map_to_screen(0.3, 0.35) == pytest.approx((0.0, 0.0))
    assert rec.map_to_screen(0.7, 0.65) == pytest.approx((1.0, 1.0))
    assert rec.map_to_screen(0.5, 0.5) == pytest.approx((0.5, 0.5))

    # Con sensibilidad 3.0x requiere aún menos movimiento
    cfg.hand_sensitivity = 3.0
    left, top, right, bottom = cfg.effective_active_rect()
    assert (right - left) == pytest.approx(0.8 / 3.0)
    assert (bottom - top) == pytest.approx(0.6 / 3.0)
    assert rec.map_to_screen(left, top) == pytest.approx((0.0, 0.0))
    assert rec.map_to_screen(right, bottom) == pytest.approx((1.0, 1.0))


def test_user_settings_persistence_roundtrip_and_errors(tmp_path) -> None:
    from supercontrol.config import load_user_settings, save_user_settings

    settings_file = tmp_path / "settings.json"
    missing_cfg = AppConfig()
    assert load_user_settings(missing_cfg, settings_file) is False

    src = AppConfig(
        margin_left=0.22,
        margin_right=0.18,
        margin_top=0.25,
        margin_bottom=0.15,
        hand_sensitivity=1.8,
        calibrated=True,
        dwell_click_enabled=False,
        dwell_click_duration=1.2,
        filter_min_cutoff=1.7,
        scroll_rate_sensitivity=12000.0,
    )
    save_user_settings(src, settings_file)

    dst = AppConfig()
    assert load_user_settings(dst, settings_file) is True
    assert dst.margin_left == pytest.approx(0.22)
    assert dst.margin_right == pytest.approx(0.18)
    assert dst.margin_top == pytest.approx(0.25)
    assert dst.margin_bottom == pytest.approx(0.15)
    assert dst.hand_sensitivity == pytest.approx(1.8)
    assert dst.calibrated is True
    assert dst.dwell_click_enabled is False
    assert dst.dwell_click_duration == pytest.approx(1.2)
    assert dst.filter_min_cutoff == pytest.approx(1.7)
    assert dst.scroll_rate_sensitivity == pytest.approx(12000.0)

    # Valores fuera de rango se recortan y JSON corrupto devuelve False
    settings_file.write_text('{"hand_sensitivity": 99.0, "dwell_click_duration": 0.1}', encoding="utf-8")
    clamped = AppConfig()
    assert load_user_settings(clamped, settings_file) is True
    assert clamped.hand_sensitivity == pytest.approx(3.0)
    assert clamped.dwell_click_duration == pytest.approx(0.5)

    settings_file.write_text("{not valid json", encoding="utf-8")
    corrupt = AppConfig()
    assert load_user_settings(corrupt, settings_file) is False


def test_hand_calibrator_four_corners_stability_capture_and_reject() -> None:
    from supercontrol.calibration import HandCalibrator

    cal = HandCalibrator(
        hold_duration=0.9,
        settle_delay=0.25,
        stability_radius=0.035,
        step_cooldown=0.35,
        min_span=0.04,
    )
    t = 0.0
    # Esquinas cómodas en cámara: x in [0.30, 0.70], y in [0.25, 0.75]
    corners = [
        (0.30, 0.25),
        (0.70, 0.25),
        (0.70, 0.75),
        (0.30, 0.75),
    ]

    # Movimiento brusco reinicia el progreso de estabilidad
    cal.process(0.30, 0.25, t)
    t += 0.5
    mid = cal.process(0.30, 0.25, t)
    assert mid.progress > 0.0
    t += 0.05
    moved = cal.process(0.42, 0.25, t)
    assert moved.progress == 0.0

    # Captura automática de las 4 esquinas con un outlier filtrado por mediana
    result = None
    for idx, (cx, cy) in enumerate(corners):
        t += 0.40  # supera cooldown
        cal.process(cx, cy, t)
        t += 0.30  # supera settle_delay
        cal.process(cx, cy, t)
        if idx == 0:
            # Pequeño temblor dentro del radio para verificar mediana
            t += 0.05
            cal.process(cx + 0.02, cy, t)
            t += 0.05
            cal.process(cx, cy, t)
        t += 0.70  # completa hold_duration
        upd = cal.process(cx, cy, t)
        if idx < 3:
            assert not upd.finished
            assert upd.step_index == idx + 1
        else:
            assert upd.finished
            result = upd.result

    assert result is not None
    # span_x = 0.40, pad_x = 0.40 * (0.08/0.84) ≈ 0.0381
    pad_x = 0.40 * (0.08 / 0.84)
    pad_y = 0.50 * (0.08 / 0.84)
    assert result.margin_left == pytest.approx(0.30 - pad_x, abs=0.005)
    assert result.margin_right == pytest.approx(1.0 - (0.70 + pad_x), abs=0.005)
    assert result.margin_top == pytest.approx(0.25 - pad_y, abs=0.005)
    assert result.margin_bottom == pytest.approx(1.0 - (0.75 + pad_y), abs=0.005)

    # Captura manual con capture_now()
    cal.reset()
    for idx, (cx, cy) in enumerate(corners):
        cal.process(cx, cy, 10.0 + idx)
        upd = cal.capture_now(10.0 + idx + 0.05)
        if idx == 3:
            assert upd.finished and upd.result is not None

    # Rango demasiado pequeño o invertido se rechaza con mensaje de error
    cal.reset()
    for idx in range(4):
        cal.process(0.50, 0.50, 20.0 + idx)
        upd = cal.capture_now(20.0 + idx + 0.05)
    assert not upd.finished
    assert upd.result is None
    assert upd.step_index == 0
    assert upd.error_message != ""


def test_custom_dwell_click_duration() -> None:
    for target_dur in (1.0, 4.5):
        cfg = AppConfig(
            dwell_click_enabled=True,
            dwell_click_duration=target_dur,
            dwell_delay=0.25,
            dwell_radius=0.022,
        )
        rec = GestureRecognizer(cfg)
        still = _make_landmarks((0.50, 0.50), (0.72, 0.58))

        rec.process(still, 0.0)
        mid_t = 0.25 + (target_dur - 0.25) * 0.5
        mid = rec.process(still, mid_t)
        assert mid.action == PointerAction.MOVE
        assert 0.45 < mid.dwell_progress < 0.55

        almost = rec.process(still, target_dur - 0.05)
        assert almost.action == PointerAction.MOVE

        fired = rec.process(still, target_dur)
        assert fired.action == PointerAction.LEFT_DOWN
        assert fired.gesture == GestureType.LEFT_CLICK


def test_calibration_overlay_instantiation_and_paint() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from supercontrol.calibration import HandCalibrator
    from supercontrol.overlay import CalibrationOverlay

    app = QApplication.instance() or QApplication([])
    cal = HandCalibrator()
    upd = cal.process(0.4, 0.3, 0.0)
    overlay = CalibrationOverlay()
    overlay.update_state(upd, raw_x=0.4, raw_y=0.3)
    overlay.repaint()
    overlay.close()
    assert app is not None


def test_control_window_hand_sensitivity_dwell_duration_and_calibration_guard(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from supercontrol.app import ControlWindow
    from supercontrol.gestures import GestureOutput

    app = QApplication.instance() or QApplication([])
    settings_file = tmp_path / "settings.json"
    cfg = AppConfig(calibrated=True)
    win = ControlWindow(cfg, settings_path=settings_file)

    moves: list[tuple[float, float]] = []
    clicks: list[tuple[float, float]] = []
    monkeypatch.setattr(win.mouse, "move_to", lambda x, y: moves.append((x, y)))
    monkeypatch.setattr(win.mouse, "left_click", lambda x, y: clicks.append((x, y)))
    monkeypatch.setattr(win.mouse, "force_release_left", lambda: None)

    # Ajustes internos de sensibilidad de movimiento y dwell click (sin UI avanzada visible)
    win._on_hand_sensitivity_changed(16)
    assert win.config.hand_sensitivity == pytest.approx(1.6)

    win._on_hand_sensitivity_changed(23)
    assert win.config.hand_sensitivity == pytest.approx(2.3)

    win._on_hand_sensitivity_changed(18)
    assert win.config.hand_sensitivity == pytest.approx(1.8)

    # El control de pellizco ya no existe
    assert not hasattr(win, "pinch_slider")

    # Duración del mantenimiento (dwell click)
    win._on_dwell_duration_changed(15)
    assert win.config.dwell_click_duration == pytest.approx(1.5)

    win._on_dwell_click_toggled(False)
    assert win.config.dwell_click_enabled is False
    win._on_dwell_click_toggled(True)
    assert win.config.dwell_click_enabled is True

    # Durante calibración no se deben enviar clics ni movimientos al ratón del sistema
    win._tracking_active = True
    win._begin_hand_calibration()
    assert win._calibrating is True
    sample = GestureOutput(
        action=PointerAction.LEFT_DOWN,
        gesture=GestureType.LEFT_CLICK,
        x=0.5,
        y=0.5,
        pinch_ratio=0.2,
        is_pinching=True,
        hand_detected=True,
        raw_x=0.35,
        raw_y=0.30,
    )
    win._on_gesture(sample)
    assert moves == []
    assert clicks == []

    # Restablecer calibración vuelve a valores por defecto
    win._on_reset_calibration_clicked()
    assert win._calibrating is False
    assert win.config.calibrated is False
    assert win.config.hand_sensitivity == pytest.approx(1.0)
    assert win.config.margin_left == pytest.approx(0.12)
    assert win.config.margin_top == pytest.approx(0.20)
    assert settings_file.exists()

    win.close()
    assert app is not None


def test_mouse_controller_bottom_edge_nudge_and_blocked_click(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from supercontrol.input_controller import BOTTOM_EDGE_MAX_Y, MouseController

    cursor_calls: list[tuple[float, float]] = []
    mc = MouseController(click_settle_s=0.0, click_hold_s=0.0)
    monkeypatch.setattr(mc, "_set_cursor_pos", lambda x, y: cursor_calls.append((x, y)))
    monkeypatch.setattr(mc, "_send_inputs", lambda inputs: True)

    assert mc.left_click(0.5, 1.0) is True
    assert mc.last_click_blocked is False
    assert cursor_calls[-1] == pytest.approx((0.5, BOTTOM_EDGE_MAX_Y))

    assert mc.left_click(0.5, 0.5) is True
    assert cursor_calls[-1] == pytest.approx((0.5, 0.5))

    # Cuando SendInput devuelve False (p. ej. UIPI), reporta clic bloqueado
    monkeypatch.setattr(mc, "_send_inputs", lambda inputs: False)
    assert mc.left_click(0.5, 0.99) is False
    assert mc.last_click_blocked is True


def test_control_window_shows_blocked_click_status(monkeypatch: pytest.MonkeyPatch) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from supercontrol.app import ControlWindow
    from supercontrol.gestures import GestureOutput

    app = QApplication.instance() or QApplication([])
    win = ControlWindow(AppConfig(calibrated=True))
    win._tracking_active = True
    monkeypatch.setattr(win.mouse, "left_click", lambda x, y: False)
    monkeypatch.setattr(win.mouse, "force_release_left", lambda: None)

    click = GestureOutput(
        action=PointerAction.LEFT_DOWN,
        gesture=GestureType.LEFT_CLICK,
        x=0.5,
        y=0.99,
        pinch_ratio=0.2,
        is_pinching=True,
        hand_detected=True,
    )
    win._on_gesture(click)
    assert "bloqueado" in win.status_label.text().lower()
    win.close()
    assert app is not None


def test_pointer_overlay_reapplies_styles_across_show_hide_cycles() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from supercontrol.overlay import PointerOverlay

    app = QApplication.instance() or QApplication([])
    overlay = PointerOverlay(AppConfig())
    for _ in range(3):
        overlay.update_pointer(0.5, 0.99, False, True)
        app.processEvents()
        overlay.update_pointer(0.5, 0.99, False, False)
        app.processEvents()
    overlay.close()
    assert app is not None


def test_scroll_dorsal_orientation_with_z_foreshortening_and_occluded_thumb() -> None:
    from supercontrol.gestures import (
        MIDDLE_PIP,
        MIDDLE_TIP,
        PINKY_PIP,
        PINKY_TIP,
        RING_PIP,
        RING_TIP,
    )

    def _dorsal_landmarks(tip_y: float, tip_z: float) -> list[SimpleNamespace]:
        # Uñas mirando hacia la pantalla: el pulgar queda detrás del índice en Z
        # y el dedo corazón se escorza en Y pero se mantiene extendido en 3D (Z negativo).
        lms = _make_landmarks(
            index_xy=(0.50, tip_y),
            thumb_xy=(0.50, tip_y + 0.01),  # en 2D parece pellizco
            wrist_xy=(0.50, 0.80),
            middle_mcp_xy=(0.50, 0.50),
        )
        lms[INDEX_TIP] = SimpleNamespace(x=0.50, y=tip_y, z=tip_z)
        lms[THUMB_TIP] = SimpleNamespace(x=0.50, y=tip_y + 0.01, z=0.18)  # separado en Z
        lms[MIDDLE_PIP] = SimpleNamespace(x=0.52, y=0.42, z=-0.04)
        lms[MIDDLE_TIP] = SimpleNamespace(x=0.52, y=tip_y, z=tip_z)
        lms[RING_PIP] = SimpleNamespace(x=0.58, y=0.52, z=0.02)
        lms[RING_TIP] = SimpleNamespace(x=0.58, y=0.50, z=0.06)
        lms[PINKY_PIP] = SimpleNamespace(x=0.63, y=0.56, z=0.02)
        lms[PINKY_TIP] = SimpleNamespace(x=0.63, y=0.54, z=0.06)
        return lms

    cfg = AppConfig(scroll_debounce_frames=2)
    rec = GestureRecognizer(cfg)

    # 2D: middle_tip_dist (0.37) < middle_pip_dist (0.38), pero en 3D SÍ está extendido
    neutral_dorsal = _dorsal_landmarks(tip_y=0.43, tip_z=-0.22)
    rec.process(neutral_dorsal, 0.00)
    entered = rec.process(neutral_dorsal, 0.033)
    assert entered.is_scrolling
    assert entered.action == PointerAction.SCROLL

    # Al inclinar hacia abajo (tip_y mayor = más escorzo 2D), sigue en scroll
    # y emite scroll negativo (hacia abajo) continuamente
    down_dorsal = _dorsal_landmarks(tip_y=0.52, tip_z=-0.28)
    d1 = rec.process(down_dorsal, 0.08)
    d2 = rec.process(down_dorsal, 0.13)
    assert d1.is_scrolling and d1.scroll_delta < 0
    assert d2.is_scrolling and d2.scroll_delta < 0


def test_scroll_downward_tilt_does_not_exit_prematurely() -> None:
    from supercontrol.gestures import (
        MIDDLE_PIP,
        MIDDLE_TIP,
        PINKY_PIP,
        PINKY_TIP,
        RING_PIP,
        RING_TIP,
    )

    cfg = AppConfig(scroll_debounce_frames=2)
    rec = GestureRecognizer(cfg)

    start = _make_scroll_landmarks((0.50, 0.30), (0.52, 0.30))
    rec.process(start, 0.00)
    assert rec.process(start, 0.033).is_scrolling

    # Inclinación fuerte hacia abajo: en 2D la punta parece más cerca de la muñeca
    # que el PIP, pero en 3D (z=-0.25) el dedo sigue extendido.
    tilted = _make_landmarks((0.50, 0.44), (0.72, 0.58))
    tilted[INDEX_TIP] = SimpleNamespace(x=0.50, y=0.44, z=-0.25)
    tilted[MIDDLE_PIP] = SimpleNamespace(x=0.52, y=0.42, z=-0.05)
    tilted[MIDDLE_TIP] = SimpleNamespace(x=0.52, y=0.44, z=-0.25)
    tilted[RING_PIP] = SimpleNamespace(x=0.58, y=0.52, z=0.0)
    tilted[RING_TIP] = SimpleNamespace(x=0.58, y=0.62, z=0.0)
    tilted[PINKY_PIP] = SimpleNamespace(x=0.63, y=0.56, z=0.0)
    tilted[PINKY_TIP] = SimpleNamespace(x=0.63, y=0.66, z=0.0)

    out1 = rec.process(tilted, 0.08)
    out2 = rec.process(tilted, 0.13)
    assert out1.is_scrolling and out1.scroll_delta < 0
    assert out2.is_scrolling and out2.scroll_delta < 0


def _make_pose_hand(
    palm_xy: tuple[float, float] = (0.50, 0.50),
    *,
    extended: tuple[bool, bool, bool, bool] = (True, True, True, True),
    curled: tuple[bool, bool, bool, bool] = (False, False, False, False),
    thumb_xy: tuple[float, float] | None = None,
    index_tip_xy: tuple[float, float] | None = None,
    middle_tip_xy: tuple[float, float] | None = None,
    angle_rad: float = 0.0,
    scale: float = 0.20,
) -> list[SimpleNamespace]:
    """Construye una mano de 21 landmarks con pose explícita y rotación opcional."""
    import math as _math
    from supercontrol.gestures import (
        INDEX_PIP,
        MIDDLE_PIP,
        MIDDLE_TIP,
        PINKY_PIP,
        PINKY_TIP,
        RING_PIP,
        RING_TIP,
    )

    cos_a = _math.cos(angle_rad)
    sin_a = _math.sin(angle_rad)

    def _rot(dx: float, dy: float) -> tuple[float, float]:
        rx = dx * cos_a - dy * sin_a
        ry = dx * sin_a + dy * cos_a
        return palm_xy[0] + rx * scale, palm_xy[1] + ry * scale

    lms = [SimpleNamespace(x=palm_xy[0], y=palm_xy[1], z=0.0) for _ in range(21)]
    wx, wy = _rot(0.0, 1.0)
    lms[WRIST] = SimpleNamespace(x=wx, y=wy, z=0.0)
    lms[MIDDLE_MCP] = SimpleNamespace(x=palm_xy[0], y=palm_xy[1], z=0.0)

    specs = [
        (INDEX_PIP, INDEX_TIP, -0.30, -0.25, -0.32, -0.95, -0.24, 0.35),
        (MIDDLE_PIP, MIDDLE_TIP, -0.02, -0.30, -0.02, -1.05, -0.02, 0.35),
        (RING_PIP, RING_TIP, 0.24, -0.25, 0.26, -0.92, 0.22, 0.38),
        (PINKY_PIP, PINKY_TIP, 0.46, -0.10, 0.50, -0.68, 0.42, 0.46),
    ]
    for idx, (pip_i, tip_i, px, py, ex, ey, cx, cy) in enumerate(specs):
        ppx, ppy = _rot(px, py)
        lms[pip_i] = SimpleNamespace(x=ppx, y=ppy, z=0.0)
        if curled[idx]:
            tx, ty = _rot(cx, cy)
        elif extended[idx]:
            tx, ty = _rot(ex, ey)
        else:
            tx, ty = _rot(px, py)
        lms[tip_i] = SimpleNamespace(x=tx, y=ty, z=0.0)

    if thumb_xy is not None:
        lms[THUMB_TIP] = SimpleNamespace(x=thumb_xy[0], y=thumb_xy[1], z=0.0)
    else:
        tx, ty = _rot(-0.78, -0.10)
        lms[THUMB_TIP] = SimpleNamespace(x=tx, y=ty, z=0.0)

    if index_tip_xy is not None:
        lms[INDEX_TIP] = SimpleNamespace(x=index_tip_xy[0], y=index_tip_xy[1], z=0.0)
    if middle_tip_xy is not None:
        lms[MIDDLE_TIP] = SimpleNamespace(x=middle_tip_xy[0], y=middle_tip_xy[1], z=0.0)
    return lms


def test_matrix_mouse_controller_actions(monkeypatch: pytest.MonkeyPatch) -> None:
    from supercontrol.input_controller import (
        INPUT_KEYBOARD,
        KEYEVENTF_KEYUP,
        MOUSEEVENTF_RIGHTDOWN,
        MOUSEEVENTF_RIGHTUP,
        MOUSEEVENTF_WHEEL,
        VK_CONTROL,
        VK_D,
        VK_LWIN,
        VK_MENU,
        VK_SHIFT,
        VK_TAB,
        VK_VOLUME_DOWN,
        VK_VOLUME_UP,
        MouseController,
    )

    events: list[tuple[int, int, int]] = []
    mc = MouseController(click_settle_s=0.0, click_hold_s=0.0)
    monkeypatch.setattr(mc, "_set_cursor_pos", lambda x, y: None)
    monkeypatch.setattr(
        mc,
        "_send_inputs",
        lambda inputs: events.extend(
            (
                i.type,
                i.union.ki.wVk if i.type == INPUT_KEYBOARD else i.union.mi.dwFlags,
                i.union.ki.dwFlags if i.type == INPUT_KEYBOARD else i.union.mi.mouseData,
            )
            for i in inputs
        )
        or True,
    )

    assert mc.right_click(0.4, 0.5) is True
    assert events[-2][1] == MOUSEEVENTF_RIGHTDOWN
    assert events[-1][1] == MOUSEEVENTF_RIGHTUP

    events.clear()
    assert mc.switch_window(reverse=False) is True
    assert [(e[1], e[2]) for e in events] == [
        (VK_MENU, 0),
        (VK_TAB, 0),
        (VK_TAB, KEYEVENTF_KEYUP),
        (VK_MENU, KEYEVENTF_KEYUP),
    ]

    events.clear()
    assert mc.switch_window(reverse=True) is True
    assert [(e[1], e[2]) for e in events] == [
        (VK_MENU, 0),
        (VK_SHIFT, 0),
        (VK_TAB, 0),
        (VK_TAB, KEYEVENTF_KEYUP),
        (VK_SHIFT, KEYEVENTF_KEYUP),
        (VK_MENU, KEYEVENTF_KEYUP),
    ]

    events.clear()
    assert mc.show_desktop() is True
    assert [(e[1], e[2]) for e in events] == [
        (VK_LWIN, 0),
        (VK_D, 0),
        (VK_D, KEYEVENTF_KEYUP),
        (VK_LWIN, KEYEVENTF_KEYUP),
    ]

    events.clear()
    assert mc.switch_tab(reverse=False) is True
    assert [(e[1], e[2]) for e in events] == [
        (VK_CONTROL, 0),
        (VK_TAB, 0),
        (VK_TAB, KEYEVENTF_KEYUP),
        (VK_CONTROL, KEYEVENTF_KEYUP),
    ]

    events.clear()
    assert mc.volume_step(2) is True
    assert [(e[1], e[2]) for e in events] == [
        (VK_VOLUME_UP, 0),
        (VK_VOLUME_UP, KEYEVENTF_KEYUP),
        (VK_VOLUME_UP, 0),
        (VK_VOLUME_UP, KEYEVENTF_KEYUP),
    ]

    events.clear()
    assert mc.volume_step(-1) is True
    assert [(e[1], e[2]) for e in events] == [
        (VK_VOLUME_DOWN, 0),
        (VK_VOLUME_DOWN, KEYEVENTF_KEYUP),
    ]

    events.clear()
    assert mc.zoom(120) is True
    assert events == [
        (INPUT_KEYBOARD, VK_CONTROL, 0),
        (0, MOUSEEVENTF_WHEEL, 120),
        (INPUT_KEYBOARD, VK_CONTROL, KEYEVENTF_KEYUP),
    ]


def test_matrix_palm_stop_does_not_pause_pointer() -> None:
    cfg = AppConfig(matrix_stop_hold_s=0.45, matrix_stop_cooldown_s=0.60)
    rec = GestureRecognizer(cfg)
    palm = _make_pose_hand((0.50, 0.50))

    assert rec.process(palm, 0.00).is_paused is False
    out = rec.process(palm, 0.50)
    assert out.action != PointerAction.TOGGLE_PAUSE
    assert out.is_paused is False

    move = rec.process(_make_landmarks((0.80, 0.20)), 0.70)
    assert move.action != PointerAction.PAUSED
    assert move.is_paused is False


def test_matrix_palm_swipe_switches_windows() -> None:
    cfg = AppConfig(matrix_swipe_threshold=0.16, matrix_swipe_cooldown_s=0.60)
    rec = GestureRecognizer(cfg)

    hold = rec.process(_make_pose_hand((0.35, 0.50)), 0.00)
    # Con mano abierta extendida se prioriza cambiar de app, no apuntar ni mover el cursor
    assert hold.action == PointerAction.NONE
    assert hold.gesture == GestureType.PALM_STOP
    assert hold.dwell_progress == 0.0
    out_next = rec.process(_make_pose_hand((0.58, 0.50)), 0.15)
    assert out_next.action == PointerAction.SWITCH_WINDOW_NEXT
    assert out_next.gesture == GestureType.PALM_SWIPE

    # Dentro del cooldown no repite
    rec.process(_make_pose_hand((0.60, 0.50)), 0.20)
    assert rec.process(_make_pose_hand((0.30, 0.50)), 0.35).action != PointerAction.SWITCH_WINDOW_PREV

    # Pasado el cooldown, barrido a la izquierda -> ventana anterior
    rec.process(_make_pose_hand((0.65, 0.50)), 0.90)
    out_prev = rec.process(_make_pose_hand((0.40, 0.50)), 1.05)
    assert out_prev.action == PointerAction.SWITCH_WINDOW_PREV
    assert out_prev.gesture == GestureType.PALM_SWIPE


def test_matrix_fist_triggers_show_desktop_once_per_hold() -> None:
    cfg = AppConfig(matrix_fist_debounce_frames=3, matrix_fist_cooldown_s=0.80)
    rec = GestureRecognizer(cfg)
    fist = _make_pose_hand((0.50, 0.50), extended=(False, False, False, False), curled=(True, True, True, True))
    open_palm = _make_pose_hand((0.50, 0.50))

    # Cerrar el puño SIN haber pasado antes por mano abierta con dedos separados NO dispara Win+D
    assert rec.process(fist, 0.00).action != PointerAction.SHOW_DESKTOP
    assert rec.process(fist, 0.03).action != PointerAction.SHOW_DESKTOP
    assert rec.process(fist, 0.06).action != PointerAction.SHOW_DESKTOP

    # Transición: mano abierta con dedos separados -> cerrar el puño del tirón -> dispara Win+D
    rec.reset()
    assert rec.process(open_palm, 0.00).action == PointerAction.NONE
    assert rec.process(fist, 0.05).action != PointerAction.SHOW_DESKTOP
    assert rec.process(fist, 0.08).action != PointerAction.SHOW_DESKTOP
    out = rec.process(fist, 0.11)
    assert out.action == PointerAction.SHOW_DESKTOP
    assert out.gesture == GestureType.FIST

    # Mantener el puño cerrado no re-dispara Win+D
    held = rec.process(fist, 0.25)
    assert held.action == PointerAction.NONE
    assert held.gesture == GestureType.FIST

    # Abrir completamente la mano después del puño vuelve a mostrar todo (Win+D)
    assert rec.process(open_palm, 0.55).action == PointerAction.NONE
    restored = rec.process(open_palm, 0.60)
    assert restored.action == PointerAction.SHOW_DESKTOP
    assert "mostrar todo" in restored.status_hint.lower()

    # Una vez restaurado, mantener la mano abierta ya NO vuelve a disparar Win+D
    assert rec.process(open_palm, 0.75).action == PointerAction.NONE


def test_matrix_middle_thumb_pinch_is_disabled() -> None:
    cfg = AppConfig(matrix_rclick_debounce_frames=2, matrix_rclick_cooldown_s=0.40)
    rec = GestureRecognizer(cfg)
    # Índice extendido arriba; corazón + pulgar juntándose ya NO debe emitir clic derecho
    rclick = _make_pose_hand(
        (0.50, 0.50),
        extended=(True, True, False, False),
        curled=(False, False, True, True),
        thumb_xy=(0.48, 0.34),
        index_tip_xy=(0.40, 0.26),
        middle_tip_xy=(0.49, 0.34),
    )

    assert rec.process(rclick, 0.00).action != PointerAction.RIGHT_CLICK
    assert rec.process(rclick, 0.03).action != PointerAction.RIGHT_CLICK
    assert rec.process(rclick, 0.10).action != PointerAction.RIGHT_CLICK


def test_matrix_wrist_dial_emits_volume_steps() -> None:
    cfg = AppConfig(
        matrix_dial_enter_ratio=0.45,
        matrix_dial_exit_ratio=0.32,
        matrix_dial_debounce_frames=2,
        matrix_dial_deadzone_rad=0.14,
        matrix_dial_step_rad=0.12,
    )
    rec = GestureRecognizer(cfg)

    def _v_hand(angle_rad: float) -> list[SimpleNamespace]:
        # Índice y corazón bien separados (en V) y anular/meñique doblados
        import math as _math

        cos_a = _math.cos(angle_rad)
        sin_a = _math.sin(angle_rad)
        sc = 0.20
        itx = 0.50 + (-0.52 * cos_a - (-0.98) * sin_a) * sc
        ity = 0.50 + (-0.52 * sin_a + (-0.98) * cos_a) * sc
        mtx = 0.50 + (0.28 * cos_a - (-1.02) * sin_a) * sc
        mty = 0.50 + (0.28 * sin_a + (-1.02) * cos_a) * sc
        return _make_pose_hand(
            (0.50, 0.50),
            extended=(True, True, False, False),
            curled=(False, False, True, True),
            index_tip_xy=(itx, ity),
            middle_tip_xy=(mtx, mty),
            angle_rad=angle_rad,
            scale=sc,
        )

    assert rec.process(_v_hand(0.0), 0.00).is_dial is False
    entered = rec.process(_v_hand(0.0), 0.03)
    assert entered.is_dial is False
    assert entered.gesture != GestureType.DIAL

    vol_up = rec.process(_v_hand(0.32), 0.10)
    assert vol_up.action != PointerAction.VOLUME_STEP

    vol_down = rec.process(_v_hand(-0.08), 0.20)
    assert vol_down.action != PointerAction.VOLUME_STEP


def test_matrix_two_hand_zoom_clear_and_shield() -> None:
    cfg = AppConfig(
        matrix_zoom_deadzone=0.02,
        matrix_zoom_sensitivity=1000.0,
        matrix_clear_spread_threshold=0.14,
        matrix_clear_cooldown_s=0.80,
        matrix_shield_flick_threshold=0.10,
        matrix_shield_cooldown_s=0.50,
    )
    rec = GestureRecognizer(cfg)

    # 1) Zoom 2M: ambas manos pellizcando y separándose
    def _pinch_hand(cx: float) -> list[SimpleNamespace]:
        return _make_pose_hand(
            (cx, 0.50),
            extended=(True, False, False, False),
            curled=(False, True, True, True),
            thumb_xy=(cx, 0.42),
            index_tip_xy=(cx + 0.01, 0.42),
        )

    z0 = rec.process_hands([_pinch_hand(0.40), _pinch_hand(0.60)], 0.00)
    assert z0.is_zoom is True
    assert z0.action == PointerAction.ZOOM
    assert z0.action_delta == 0

    z_in = rec.process_hands([_pinch_hand(0.30), _pinch_hand(0.70)], 0.10)
    assert z_in.action == PointerAction.ZOOM
    assert z_in.action_delta > 0

    z_out = rec.process_hands([_pinch_hand(0.42), _pinch_hand(0.58)], 0.20)
    assert z_out.action == PointerAction.ZOOM
    assert z_out.action_delta < 0

    # 2) Despejar 2M desactivado: ambas palmas separándose ya no disparan SHOW_DESKTOP/SHIELD_HOLD
    rec.reset()
    c0 = rec.process_hands([_make_pose_hand((0.42, 0.50)), _make_pose_hand((0.58, 0.50))], 0.00)
    assert c0.action != PointerAction.SHIELD_HOLD
    c1 = rec.process_hands([_make_pose_hand((0.28, 0.50)), _make_pose_hand((0.72, 0.50))], 0.20)
    assert c1.action != PointerAction.SHOW_DESKTOP
    assert c1.gesture != GestureType.TWO_HAND_CLEAR

    # 3) Escudo 2M desactivado: palma izquierda abierta + deslizamiento derecho no disparan SHIELD/NEXT_TAB
    rec.reset()
    left_shield = _make_pose_hand((0.30, 0.50))
    right_start = _make_pose_hand((0.62, 0.50), extended=(True, False, False, False), curled=(False, True, True, True))
    right_flick = _make_pose_hand((0.76, 0.50), extended=(True, False, False, False), curled=(False, True, True, True))
    s0 = rec.process_hands([left_shield, right_start], 0.00)
    assert s0.action != PointerAction.SHIELD_HOLD
    assert s0.is_shield is False
    s1 = rec.process_hands([left_shield, right_flick], 0.15)
    assert s1.action != PointerAction.NEXT_TAB
    assert s1.gesture != GestureType.SHIELD


def test_matrix_overlay_and_window_integration(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from supercontrol.app import ControlWindow
    from supercontrol.config import load_user_settings
    from supercontrol.gestures import GestureOutput
    from supercontrol.overlay import PointerOverlay

    app = QApplication.instance() or QApplication([])

    # Overlay pinta los nuevos estados Matrix sin error
    overlay = PointerOverlay(AppConfig())
    for kwargs in (
        {"is_paused": True},
        {"is_shield": True},
        {"is_dial": True},
        {"is_zoom": True},
    ):
        overlay.update_pointer(0.5, 0.5, False, True, **kwargs)
        overlay.repaint()
    overlay.close()

    # ControlWindow enruta acciones Matrix y persiste los checkboxes
    settings_file = tmp_path / "settings.json"
    win = ControlWindow(AppConfig(calibrated=True), settings_path=settings_file)
    win._tracking_active = True

    calls: list[str] = []
    monkeypatch.setattr(win.mouse, "right_click", lambda x, y: calls.append("rclick") or True)
    monkeypatch.setattr(win.mouse, "switch_window", lambda reverse=False: calls.append(f"win:{reverse}") or True)
    monkeypatch.setattr(win.mouse, "show_desktop", lambda: calls.append("desktop") or True)
    monkeypatch.setattr(win.mouse, "volume_step", lambda n: calls.append(f"vol:{n}") or True)
    monkeypatch.setattr(win.mouse, "zoom", lambda d: calls.append(f"zoom:{d}") or True)
    monkeypatch.setattr(win.mouse, "switch_tab", lambda reverse=False: calls.append(f"tab:{reverse}") or True)
    monkeypatch.setattr(win.mouse, "force_release_left", lambda: None)

    for act, delta in (
        (PointerAction.RIGHT_CLICK, 0),
        (PointerAction.SWITCH_WINDOW_NEXT, 0),
        (PointerAction.SWITCH_WINDOW_PREV, 0),
        (PointerAction.SHOW_DESKTOP, 0),
        (PointerAction.VOLUME_STEP, 2),
        (PointerAction.ZOOM, 120),
        (PointerAction.NEXT_TAB, 0),
        (PointerAction.PREV_TAB, 0),
    ):
        win._on_gesture(
            GestureOutput(
                action=act,
                gesture=GestureType.PALM_STOP,
                x=0.5,
                y=0.5,
                pinch_ratio=1.0,
                is_pinching=False,
                hand_detected=True,
                action_delta=delta,
            )
        )

    assert calls == [
        "rclick",
        "win:False",
        "win:True",
        "desktop",
        "vol:2",
        "zoom:120",
        "tab:False",
        "tab:True",
    ]

    # Los ajustes internos persisten configuración aunque el modo avanzado esté oculto
    win._on_two_hand_gestures_toggled(False)
    win._on_matrix_gestures_toggled(False)

    loaded = AppConfig()
    assert load_user_settings(loaded, settings_file) is True
    assert loaded.matrix_gestures_enabled is False
    assert loaded.two_hand_gestures_enabled is False

    win.close()
    assert app is not None


def test_landscape_ui_calibrate_button_and_profiles(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from supercontrol.app import ControlWindow
    from supercontrol.config import (
        apply_calibration_profile,
        delete_calibration_profile,
        load_calibration_profiles,
        save_calibration_profile,
    )

    app = QApplication.instance() or QApplication([])
    settings_file = tmp_path / "settings.json"
    profiles_file = tmp_path / "profiles.json"

    cfg = AppConfig(calibrated=True)
    win = ControlWindow(cfg, settings_path=settings_file)

    # Ventana apaisada para escritorio
    assert win.width() > win.height()

    # Botón Calibrar dedo no lanza NameError ni bloquea con el tutorial
    tutorial_calls: list[bool] = []
    monkeypatch.setattr(win, "_show_tutorial_dialog", lambda: tutorial_calls.append(True))

    class _DummyTracker:
        def isRunning(self) -> bool:
            return True

        def stop(self) -> None:
            pass

        def wait(self, _ms: int = 0) -> None:
            pass

        def set_preview_enabled(self, _enabled: bool) -> None:
            pass

        def reset_recognizer(self) -> None:
            pass

    win.tracker = _DummyTracker()  # type: ignore[assignment]
    win._tracking_active = True
    win.calibrate_hand_button.click()
    assert win._calibrating is True
    assert tutorial_calls == []
    win._cancel_hand_calibration(show_status=False)
    win.tracker = None

    # Perfiles personales guardan calibración + parámetros avanzados emparejados
    cfg.margin_left = 0.21
    cfg.margin_right = 0.19
    cfg.margin_top = 0.24
    cfg.margin_bottom = 0.22
    cfg.hand_sensitivity = 1.9
    cfg.filter_min_cutoff = 0.8
    cfg.dwell_click_duration = 1.4
    cfg.dwell_click_enabled = False
    cfg.scroll_rate_sensitivity = 12000.0
    cfg.matrix_gestures_enabled = False
    cfg.two_hand_gestures_enabled = False
    cfg.calibrated = True

    save_calibration_profile("Escritorio", cfg, path=profiles_file)
    profiles = load_calibration_profiles(path=profiles_file)
    assert "Escritorio" in profiles

    fresh = AppConfig()
    assert apply_calibration_profile("Escritorio", fresh, path=profiles_file) is True
    assert fresh.margin_left == pytest.approx(0.21)
    assert fresh.margin_right == pytest.approx(0.19)
    assert fresh.margin_top == pytest.approx(0.24)
    assert fresh.margin_bottom == pytest.approx(0.22)
    assert fresh.hand_sensitivity == pytest.approx(1.9)
    assert fresh.filter_min_cutoff == pytest.approx(0.8)
    assert fresh.dwell_click_duration == pytest.approx(1.4)
    assert fresh.dwell_click_enabled is False
    assert fresh.scroll_rate_sensitivity == pytest.approx(12000.0)
    assert fresh.matrix_gestures_enabled is False
    assert fresh.two_hand_gestures_enabled is False
    assert fresh.calibrated is True

    assert delete_calibration_profile("Escritorio", path=profiles_file) is True
    assert delete_calibration_profile("Escritorio", path=profiles_file) is False
    assert load_calibration_profiles(path=profiles_file) == {}

    win.close()
    assert app is not None


def test_tutorial_dialog_covers_all_gestures() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from supercontrol.tutorial import TUTORIAL_STEPS, GestureTutorialDialog

    app = QApplication.instance() or QApplication([])
    expected_kinds = [
        "move",
        "dwell",
        "scroll",
        "palm_swipe",
        "fist",
        "two_hand_zoom",
        "l_switcher",
    ]
    assert [step.animation_kind for step in TUTORIAL_STEPS] == expected_kinds

    dialog = GestureTutorialDialog()
    dialog.show()
    for idx in range(len(expected_kinds)):
        assert dialog.counter_label.text() == f"{idx + 1:02d} / {len(expected_kinds):02d}"
        if expected_kinds[idx] == "scroll":
            assert dialog.media_stack.currentWidget() is dialog.scroll_practice_text
        else:
            assert dialog.media_stack.currentWidget() is dialog.canvas
            pixmap = dialog.canvas.grab()
            assert not pixmap.isNull()
        if idx < len(expected_kinds) - 1:
            dialog._next_step()

    assert dialog.next_button.text() == "Finalizar"
    assert not hasattr(dialog, "finish_top_button")
    assert dialog.skip_button.text() == "Saltar tutorial"

    # Botón saltar tutorial cierra el diálogo
    dialog.skip_button.click()
    assert dialog.result() == dialog.DialogCode.Accepted

    dialog.close()
    assert app is not None


def test_smoothness_calibration_dialog_and_reset(tmp_path) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from supercontrol.app import ControlWindow
    from supercontrol.smoothness_dialog import (
        LineTraceCalibrationCanvas,
        SmoothnessCalibrationDialog,
    )

    app = QApplication.instance() or QApplication([])
    settings_file = tmp_path / "settings.json"
    cfg = AppConfig(filter_min_cutoff=0.5, calibrated=True)
    win = ControlWindow(cfg, settings_path=settings_file)

    assert win.config.filter_min_cutoff == pytest.approx(0.5)

    # Métrica automática: trazo recto -> Directo; trazo tembloroso -> Alto
    straight = [(0.14 + i * 0.07, 0.50) for i in range(11)]
    s_val, s_lvl, _ = LineTraceCalibrationCanvas.compute_recommended_smoothing(straight)
    assert s_lvl == "Directo"
    assert s_val == 20

    shaky = [(0.14 + i * 0.07, 0.50 + (0.09 if i % 2 == 0 else -0.09)) for i in range(11)]
    h_val, h_lvl, _ = LineTraceCalibrationCanvas.compute_recommended_smoothing(shaky)
    assert h_lvl == "Alto"
    assert h_val == 33

    dialog = SmoothnessCalibrationDialog(
        initial_slider_value=win._cutoff_to_slider(cfg.filter_min_cutoff),
        parent=win,
    )
    dialog.smoothing_changed.connect(win._on_smoothing_changed)

    # Sin controles manuales ni etiquetas de Hz
    assert not hasattr(dialog, "slider")
    assert "Hz" not in dialog.result_label.text()

    # Trazar la línea completa de inicio a fin aplica la suavidad recomendada
    for nx, ny in straight:
        dialog.trace_canvas.update_finger_norm(nx, ny, True)
    assert "Directo" in dialog.result_label.text()
    assert win.config.filter_min_cutoff == pytest.approx(2.0)

    # Repetir prueba reinicia el estado
    dialog.retry_button.click()
    assert dialog.trace_canvas._state == "waiting"
    assert "inicio" in dialog.result_label.text().lower()

    # Restablecer calibración vuelve la suavidad al valor original (1.2)
    win._on_reset_calibration_clicked()
    assert win.config.filter_min_cutoff == pytest.approx(1.2)

    dialog.close()
    win.close()
    assert app is not None


def test_quick_pause_blocks_input_and_updates_overlay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from supercontrol.app import ControlWindow
    from supercontrol.gestures import GestureOutput

    app = QApplication.instance() or QApplication([])
    win = ControlWindow(AppConfig(calibrated=True))

    assert not hasattr(win, "pause_button")
    win._tracking_active = True

    clicks: list[tuple[float, float]] = []
    moves: list[tuple[float, float]] = []
    releases: list[bool] = []
    monkeypatch.setattr(win.mouse, "left_click", lambda x, y: clicks.append((x, y)) or True)
    monkeypatch.setattr(win.mouse, "move_to", lambda x, y: moves.append((x, y)))
    monkeypatch.setattr(win.mouse, "force_release_left", lambda: releases.append(True))

    win.toggle_pause()
    assert win._manual_paused is True
    assert releases == [True]

    click_out = GestureOutput(
        action=PointerAction.LEFT_DOWN,
        gesture=GestureType.LEFT_CLICK,
        x=0.5,
        y=0.5,
        pinch_ratio=0.2,
        is_pinching=True,
        hand_detected=True,
    )
    move_out = GestureOutput(
        action=PointerAction.MOVE,
        gesture=GestureType.POINT,
        x=0.6,
        y=0.4,
        pinch_ratio=1.0,
        is_pinching=False,
        hand_detected=True,
    )
    win._on_gesture(click_out)
    win._on_gesture(move_out)
    assert clicks == []
    assert moves == []
    assert win.overlay._is_paused is True

    win.toggle_pause()
    assert win._manual_paused is False

    win._on_gesture(click_out)
    assert clicks == [(0.5, 0.5)]
    win.close()
    assert app is not None


def test_profiles_menu_autoload_and_delete_confirmation(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication, QMessageBox

    import supercontrol.app as app_mod
    import supercontrol.config as config_mod

    app = QApplication.instance() or QApplication([])
    settings_file = tmp_path / "settings.json"
    profiles_file = tmp_path / "profiles.json"

    monkeypatch.setattr(
        app_mod,
        "load_calibration_profiles",
        lambda: config_mod.load_calibration_profiles(path=profiles_file),
    )
    monkeypatch.setattr(
        app_mod,
        "apply_calibration_profile",
        lambda name, cfg: config_mod.apply_calibration_profile(name, cfg, path=profiles_file),
    )
    monkeypatch.setattr(
        app_mod,
        "delete_calibration_profile",
        lambda name: config_mod.delete_calibration_profile(name, path=profiles_file),
    )

    p1 = AppConfig(margin_left=0.25, hand_sensitivity=2.1, calibrated=True)
    config_mod.save_calibration_profile("Oficina", p1, path=profiles_file)

    win = app_mod.ControlWindow(AppConfig(calibrated=True), settings_path=settings_file)
    assert hasattr(win, "active_profile_label")
    assert hasattr(win, "save_profile_button")
    assert hasattr(win, "delete_profile_button")
    assert "Ninguno" in win.active_profile_label.text()
    assert not win.save_profile_button.isHidden()
    assert win.profile_combo.isEnabled()
    assert win.profile_combo.findText("Oficina") >= 0

    # Selección automática carga el perfil y lo muestra claramente como activo
    oficina_idx = win.profile_combo.findText("Oficina")
    win._on_profile_activated(oficina_idx)
    assert win.config.margin_left == pytest.approx(0.25)
    assert win.config.hand_sensitivity == pytest.approx(2.1)
    assert "Oficina" in win.active_profile_label.text()
    assert win.save_profile_button.isHidden()

    # Cancelar eliminación conserva el perfil
    monkeypatch.setattr(QMessageBox, "question", lambda *args, **kwargs: QMessageBox.StandardButton.No)
    win._on_delete_profile_clicked()
    assert "Oficina" in config_mod.load_calibration_profiles(path=profiles_file)

    # Confirmar eliminación borra el perfil y vuelve a mostrar opción de guardar
    monkeypatch.setattr(QMessageBox, "question", lambda *args, **kwargs: QMessageBox.StandardButton.Yes)
    win._on_delete_profile_clicked()
    assert config_mod.load_calibration_profiles(path=profiles_file) == {}
    assert not win.profile_combo.isEnabled()
    assert not win.delete_profile_button.isEnabled()
    assert "Ninguno" in win.active_profile_label.text()
    assert not win.save_profile_button.isHidden()

    win.close()
    assert app is not None


def test_tooltips_and_reset_advanced_preserves_calibration(tmp_path) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from supercontrol.app import ControlWindow

    app = QApplication.instance() or QApplication([])
    settings_file = tmp_path / "settings.json"
    cfg = AppConfig(
        margin_left=0.22,
        calibrated=True,
        hand_sensitivity=2.4,
        filter_min_cutoff=0.6,
        dwell_click_enabled=False,
        dwell_click_duration=1.2,
        scroll_rate_sensitivity=15000.0,
        matrix_gestures_enabled=False,
        two_hand_gestures_enabled=False,
    )
    win = ControlWindow(cfg, settings_path=settings_file)

    for widget in (
        win.toggle_button,
        win.float_camera_button,
        win.calibrate_hand_button,
        win.reset_calibration_button,
        win.profile_combo,
        win.save_profile_button,
        win.delete_profile_button,
    ):
        assert widget.toolTip().strip() != ""

    win._on_reset_advanced_clicked()
    assert win.config.margin_left == pytest.approx(0.22)
    assert win.config.calibrated is True
    assert win.config.hand_sensitivity == pytest.approx(1.0)
    assert win.config.filter_min_cutoff == pytest.approx(1.2)
    assert win.config.dwell_click_enabled is True
    assert win.config.dwell_click_duration == pytest.approx(0.6)
    assert win.config.scroll_rate_sensitivity == pytest.approx(9000.0)
    assert win.config.matrix_gestures_enabled is True
    assert win.config.two_hand_gestures_enabled is True

    win.close()
    assert app is not None


def test_onboarding_flow_steps_and_cta(tmp_path) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from supercontrol.app import ControlWindow
    from supercontrol.calibration import CalibrationResult, CalibrationUpdate

    app = QApplication.instance() or QApplication([])
    settings_file = tmp_path / "settings.json"
    win = ControlWindow(AppConfig(calibrated=False), settings_path=settings_file)

    assert not win.onboarding_card.isHidden()
    assert win.calibrate_hand_button.text() == "Calibrar para empezar"
    assert win.step_camera_label.property("state") == "active"

    # Paso 1 completado -> paso 2 activo
    win._tracking_active = True
    win._refresh_onboarding_ui()
    assert win.step_camera_label.property("state") == "done"
    assert win.step_calib_label.property("state") == "active"

    # Paso 2 completado -> paso 3 activo
    upd = CalibrationUpdate(
        step_index=3,
        total_steps=4,
        label="Listo",
        target_x=0.5,
        target_y=0.5,
        progress=1.0,
        hand_detected=True,
        completed_targets=(),
        finished=True,
        result=CalibrationResult(0.15, 0.15, 0.2, 0.2),
    )
    win._handle_calibration_update(upd)
    assert win.calibrate_hand_button.text() == "Calibrar dedo"
    assert win.step_calib_label.property("state") == "done"
    assert win.step_click_label.property("state") == "active"
    assert not win.onboarding_test_click_button.isHidden()

    # Completar prueba de clic oculta la tarjeta
    win.onboarding_test_click_button.click()
    assert win.onboarding_card.isHidden()

    win.close()
    assert app is not None


def test_dark_theme_applies_across_windows_and_dialogs() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from supercontrol.app import ControlWindow
    from supercontrol.smoothness_dialog import SmoothnessCalibrationDialog
    from supercontrol.theme import DARK_PALETTE, LIGHT_PALETTE, detect_system_dark_mode
    from supercontrol.tutorial import GestureTutorialDialog

    app = QApplication.instance() or QApplication([])
    assert isinstance(detect_system_dark_mode(), bool)

    win = ControlWindow(AppConfig(calibrated=True))
    win._apply_theme(True)
    assert DARK_PALETTE.bg in win.styleSheet()
    assert DARK_PALETTE.bg in win.camera_float_window.styleSheet()

    win._apply_theme(False)
    assert LIGHT_PALETTE.bg in win.styleSheet()

    tut = GestureTutorialDialog(dark_mode=True, camera_active=False)
    tut.show()
    assert DARK_PALETTE.bg in tut.styleSheet()
    assert not tut.canvas.grab().isNull()
    tut.apply_theme(False)
    assert LIGHT_PALETTE.bg in tut.styleSheet()
    tut.close()

    sm = SmoothnessCalibrationDialog(dark_mode=True)
    assert DARK_PALETTE.bg in sm.styleSheet()
    sm.apply_theme(False)
    assert LIGHT_PALETTE.bg in sm.styleSheet()
    sm.close()

    win.close()
    assert app is not None


def test_tutorial_practice_mode_auto_advances() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from supercontrol.gestures import GestureOutput
    from supercontrol.tutorial import GestureTutorialDialog

    app = QApplication.instance() or QApplication([])
    dialog = GestureTutorialDialog(camera_active=True)
    dialog._practice_advance_delay_ms = 0
    dialog._rep_cooldown_s = 0.0
    dialog.show()

    assert dialog.is_practice_enabled() is True
    assert dialog.counter_label.text() == "01 / 07"

    # Paso 1 (move): exige 2 repeticiones
    dialog.on_gesture_output(
        GestureOutput(PointerAction.MOVE, GestureType.POINT, 0.2, 0.5, 1.0, False, True)
    )
    dialog.on_gesture_output(
        GestureOutput(PointerAction.MOVE, GestureType.POINT, 0.4, 0.5, 1.0, False, True)
    )
    assert dialog.counter_label.text() == "01 / 07"
    assert "1 / 2" in dialog.practice_status_label.text()
    dialog.on_gesture_output(
        GestureOutput(PointerAction.MOVE, GestureType.POINT, 0.6, 0.5, 1.0, False, True)
    )
    assert dialog.counter_label.text() == "02 / 07"

    # Paso 2 (dwell): 2 clics
    dialog.on_gesture_output(
        GestureOutput(PointerAction.LEFT_DOWN, GestureType.LEFT_CLICK, 0.4, 0.5, 0.2, True, True)
    )
    assert dialog.counter_label.text() == "02 / 07"
    dialog.on_gesture_output(
        GestureOutput(PointerAction.LEFT_DOWN, GestureType.LEFT_CLICK, 0.4, 0.5, 0.2, True, True)
    )
    assert dialog.counter_label.text() == "03 / 07"

    # Paso 3 (scroll): desplaza el texto real hacia abajo y luego hacia arriba
    app.processEvents()
    assert dialog.media_stack.currentWidget() is dialog.scroll_practice_text
    bar = dialog.scroll_practice_text.verticalScrollBar()
    assert bar.maximum() > 0
    start_val = bar.value()
    dialog.on_gesture_output(
        GestureOutput(
            PointerAction.SCROLL,
            GestureType.SCROLL,
            0.4,
            0.5,
            1.0,
            False,
            True,
            is_scrolling=True,
            scroll_delta=-120,
        )
    )
    assert bar.value() > start_val
    assert dialog.counter_label.text() == "03 / 07"
    down_val = bar.value()
    dialog.on_gesture_output(
        GestureOutput(
            PointerAction.SCROLL,
            GestureType.SCROLL,
            0.4,
            0.5,
            1.0,
            False,
            True,
            is_scrolling=True,
            scroll_delta=120,
        )
    )
    assert bar.value() < down_val
    assert dialog.counter_label.text() == "04 / 07"

    dialog.close()
    assert app is not None


def test_tutorial_dont_show_again_and_section_help_buttons(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from supercontrol.app import ControlWindow
    from supercontrol.config import load_user_settings

    app = QApplication.instance() or QApplication([])
    settings_file = tmp_path / "settings.json"
    win = ControlWindow(AppConfig(calibrated=True), settings_path=settings_file)

    assert win.config.show_tutorial_on_start is True
    win._on_tutorial_dont_show_changed(True)
    assert win.config.show_tutorial_on_start is False

    loaded = AppConfig()
    assert load_user_settings(loaded, settings_file) is True
    assert loaded.show_tutorial_on_start is False

    # Con show_tutorial_on_start=False, _schedule_tutorial_dialog no programa apertura
    scheduled: list[bool] = []
    monkeypatch.setattr(win, "_show_tutorial_dialog", lambda *a, **kw: scheduled.append(True))
    win._schedule_tutorial_dialog()
    assert scheduled == []

    # Botones ? abren el tutorial en el índice correspondiente
    opened_indices: list[int] = []
    monkeypatch.setattr(
        win,
        "_show_tutorial_dialog",
        lambda _checked=False, start_index=0: opened_indices.append(start_index),
    )
    win.help_calibration_button.click()
    assert opened_indices == [0]

    win.close()
    assert app is not None


def test_sliders_ignore_wheel_scroll_events() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtGui import QWheelEvent
    from PySide6.QtWidgets import QApplication

    from supercontrol.app import ControlWindow
    from supercontrol.theme import NoWheelSlider

    app = QApplication.instance() or QApplication([])
    win = ControlWindow(AppConfig(calibrated=True))

    slider = NoWheelSlider(Qt.Orientation.Horizontal)
    slider.setRange(0, 100)
    slider.setValue(50)
    before = slider.value()
    ev = QWheelEvent(
        QPointF(10.0, 10.0),
        QPointF(10.0, 10.0),
        QPoint(0, 120),
        QPoint(0, 120),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )
    ev.accept()
    slider.wheelEvent(ev)
    assert ev.isAccepted() is False
    assert slider.value() == before

    win.close()
    assert app is not None


def test_calibration_overlay_follows_app_theme() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from supercontrol.app import ControlWindow
    from supercontrol.calibration import CalibrationUpdate

    app = QApplication.instance() or QApplication([])
    win = ControlWindow(AppConfig(calibrated=True))
    upd = CalibrationUpdate(
        step_index=0,
        total_steps=4,
        label="Arriba izquierda",
        target_x=0.1,
        target_y=0.1,
        progress=0.5,
        hand_detected=True,
        completed_targets=(),
        finished=False,
    )
    win.calibration_overlay.update_state(upd, raw_x=0.2, raw_y=0.2)

    win._apply_theme(True)
    assert win.calibration_overlay._dark_mode is True
    win.calibration_overlay.repaint()

    win._apply_theme(False)
    assert win.calibration_overlay._dark_mode is False
    win.calibration_overlay.repaint()

    win.close()
    assert app is not None


def test_start_tracking_asks_calibration_prompt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from supercontrol.app import ControlWindow

    app = QApplication.instance() or QApplication([])
    win = ControlWindow(AppConfig(calibrated=False))

    begun: list[bool] = []
    asked: list[bool] = []

    class _DummyThread:
        def __init__(self, _cfg) -> None:
            class _Sig:
                def connect(self, _fn) -> None:
                    pass

            self.gesture_signal = _Sig()
            self.frame_signal = _Sig()
            self.status_signal = _Sig()
            self.error_signal = _Sig()
            self.finished = _Sig()

        def set_preview_enabled(self, _e: bool) -> None:
            pass

        def start(self) -> None:
            pass

        def stop(self) -> None:
            pass

        def wait(self, _ms: int = 0) -> None:
            pass

        def isRunning(self) -> bool:
            return False

    monkeypatch.setattr("supercontrol.app.HandTrackerThread", _DummyThread)
    monkeypatch.setattr(win, "_begin_hand_calibration", lambda: begun.append(True))
    monkeypatch.setattr(
        win, "_ask_want_calibration", lambda: (asked.append(True), False)[1]
    )

    win._start_tracking()
    assert asked == [True]
    assert begun == []

    # Si el usuario responde Sí, arranca calibración
    win._calibration_prompted = False
    monkeypatch.setattr(
        win, "_ask_want_calibration", lambda: (asked.append(True), True)[1]
    )
    win._start_tracking()
    assert len(asked) == 2
    assert begun == [True]

    win.close()
    assert app is not None


def test_smoothness_step_clamps_finger_inside_window_and_blocks_os_actions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from supercontrol.app import ControlWindow
    from supercontrol.gestures import GestureOutput

    app = QApplication.instance() or QApplication([])
    win = ControlWindow(AppConfig(calibrated=True))
    win.show()
    win._tracking_active = True
    win._open_smoothness_calibration_step()
    assert win.smoothness_dialog is not None
    assert win.smoothness_dialog.isVisible()

    calls: list[str] = []
    monkeypatch.setattr(win.mouse, "move_to", lambda x, y: calls.append("move"))
    monkeypatch.setattr(win.mouse, "left_click", lambda x, y: calls.append("click") or True)
    monkeypatch.setattr(win.mouse, "show_desktop", lambda: calls.append("desktop") or True)
    monkeypatch.setattr(win.mouse, "force_release_left", lambda: None)

    clamped_positions: list[tuple[float, float]] = []
    monkeypatch.setattr(
        win.overlay,
        "update_pointer",
        lambda x, y, *args, **kwargs: clamped_positions.append((x, y)),
    )

    # Gesto fuera de la ventana con clic / mostrar escritorio no debe disparar nada en el SO
    win._on_gesture(
        GestureOutput(
            action=PointerAction.LEFT_DOWN,
            gesture=GestureType.LEFT_CLICK,
            x=0.0,
            y=0.0,
            pinch_ratio=0.2,
            is_pinching=True,
            hand_detected=True,
        )
    )
    win._on_gesture(
        GestureOutput(
            action=PointerAction.SHOW_DESKTOP,
            gesture=GestureType.FIST,
            x=1.0,
            y=1.0,
            pinch_ratio=1.0,
            is_pinching=False,
            hand_detected=True,
        )
    )
    assert calls == []
    assert len(clamped_positions) == 2

    win.close()
    assert app is not None


def test_camera_float_window_topmost_and_gesture_label(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication

    from supercontrol.app import ControlWindow
    from supercontrol.gestures import GestureOutput

    app = QApplication.instance() or QApplication([])
    win = ControlWindow()
    win._tracking_active = True

    # Flags reforzados para mantenerse siempre encima incluso tras Win+D
    flags = win.camera_float_window.windowFlags()
    assert bool(flags & Qt.WindowType.WindowStaysOnTopHint)
    assert bool(flags & Qt.WindowType.Tool)
    assert win.camera_float_window.testAttribute(
        Qt.WidgetAttribute.WA_ShowWithoutActivating
    )

    events: list[str] = []
    monkeypatch.setattr(win, "_send_main_window_behind", lambda: events.append("behind"))
    monkeypatch.setattr(
        win, "_schedule_post_desktop_restore", lambda: events.append("restore_desktop")
    )
    monkeypatch.setattr(win.mouse, "move_to", lambda x, y: True)
    monkeypatch.setattr(win.mouse, "scroll", lambda d: None)
    monkeypatch.setattr(
        win.mouse, "switch_window", lambda reverse=False: events.append(f"switch:{reverse}") or True
    )
    monkeypatch.setattr(
        win.mouse, "show_desktop", lambda: events.append("show_desktop") or True
    )
    monkeypatch.setattr(win.mouse, "force_release_left", lambda: None)

    # Apuntando / moviendo el dedo
    win._on_gesture(
        GestureOutput(
            action=PointerAction.MOVE,
            gesture=GestureType.POINT,
            x=0.5,
            y=0.5,
            pinch_ratio=1.0,
            is_pinching=False,
            hand_detected=True,
        )
    )
    assert win.camera_float_window.gesture_label.text() == "Apuntando"

    # Scroll
    win._on_gesture(
        GestureOutput(
            action=PointerAction.SCROLL,
            gesture=GestureType.SCROLL,
            x=0.5,
            y=0.5,
            pinch_ratio=1.0,
            is_pinching=False,
            hand_detected=True,
            is_scrolling=True,
            scroll_delta=120,
        )
    )
    assert win.camera_float_window.gesture_label.text() == "Scrolleando"

    # Empuje lateral para cambiar de app baja la ventana principal
    win._on_gesture(
        GestureOutput(
            action=PointerAction.SWITCH_WINDOW_NEXT,
            gesture=GestureType.PALM_SWIPE,
            x=0.5,
            y=0.5,
            pinch_ratio=1.0,
            is_pinching=False,
            hand_detected=True,
        )
    )
    assert "behind" in events
    assert "switch:False" in events
    assert win.camera_float_window.gesture_label.text() == "Cambiando app →"

    # Mostrar escritorio (puño / cerrar) programa restauración del always-on-top
    win._on_gesture(
        GestureOutput(
            action=PointerAction.SHOW_DESKTOP,
            gesture=GestureType.FIST,
            x=0.5,
            y=0.5,
            pinch_ratio=1.0,
            is_pinching=False,
            hand_detected=True,
        )
    )
    assert "show_desktop" in events
    assert "restore_desktop" in events
    assert win.camera_float_window.gesture_label.text() == "Escritorio (Win+D)"

    # Mano no detectada
    win._on_gesture(
        GestureOutput(
            action=PointerAction.HAND_LOST,
            gesture=GestureType.NONE,
            x=0.5,
            y=0.5,
            pinch_ratio=1.0,
            is_pinching=False,
            hand_detected=False,
        )
    )
    assert win.camera_float_window.gesture_label.text() == "Sin mano detectada"

    # Si el usuario la oculta explícitamente, ensure_on_top la respeta
    win._on_toggle_float_camera()
    assert not win.camera_float_window.isVisible()
    win.camera_float_window.ensure_on_top(restore_if_minimized=True)
    assert not win.camera_float_window.isVisible()

    # Al volver a mostrarla, ensure_on_top vuelve a protegerla
    win._on_toggle_float_camera()
    assert win.camera_float_window.isVisible()

    win.close()
    assert app is not None


def test_smoothness_dialog_newton_step_down_and_auto_retry() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from supercontrol.smoothness_dialog import SmoothnessCalibrationDialog

    app = QApplication.instance() or QApplication([])
    dialog = SmoothnessCalibrationDialog(initial_slider_value=30)
    emitted: list[int] = []
    dialog.smoothing_changed.connect(emitted.append)

    # Intento 1: empieza en la línea, se sale dos veces (volviendo al centro entre medias)
    canvas = dialog.trace_canvas
    points = [
        (0.14, 0.50),
        (0.24, 0.50),
        (0.32, 0.72),  # fuera de línea -> 1er paso (-4: 30 -> 26)
        (0.42, 0.50),  # vuelve dentro de la banda
        (0.52, 0.25),  # fuera de línea -> 2do paso amortiguado (-3: 26 -> 23)
        (0.64, 0.50),
        (0.74, 0.50),
        (0.84, 0.50),  # termina -> NO pasa, autorrepite
    ]
    for nx, ny in points:
        canvas.update_finger_norm(nx, ny, True)

    assert len(emitted) == 2
    assert emitted[0] == 26
    assert emitted[1] == 23
    # El paso se va amortiguando (tipo Newton)
    assert (30 - emitted[0]) > (emitted[0] - emitted[1])
    assert dialog._attempt == 2
    assert dialog._converged is False
    assert "Repitiendo prueba" in dialog.result_label.text()
    assert dialog._auto_reset_timer.isActive()

    # Simula el disparo del auto-reset y realiza un intento limpio
    dialog._auto_reset_timer.stop()
    dialog._on_auto_retry()
    assert canvas._state == "waiting"
    assert "Intento 2" in dialog.result_label.text()

    clean = [(0.14 + i * 0.07, 0.50) for i in range(11)]
    for nx, ny in clean:
        canvas.update_finger_norm(nx, ny, True)

    assert dialog._converged is True
    assert "superada en el intento 2" in dialog.result_label.text()
    assert dialog._current_slider_value == 23

    dialog.close()
    assert app is not None


def test_smoothness_dialog_buttons_clickable_with_finger() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QPoint
    from PySide6.QtGui import QGuiApplication
    from PySide6.QtWidgets import QApplication

    from supercontrol.app import ControlWindow
    from supercontrol.gestures import GestureOutput

    app = QApplication.instance() or QApplication([])
    screen = QGuiApplication.primaryScreen()
    assert screen is not None
    geom = screen.geometry()
    sw = max(geom.width() - 1, 1)
    sh = max(geom.height() - 1, 1)

    win = ControlWindow(AppConfig(calibrated=True))
    win.show()
    win._tracking_active = True
    win._open_smoothness_calibration_step()
    dialog = win.smoothness_dialog
    assert dialog is not None
    app.processEvents()

    def _btn_center_norm(btn) -> tuple[float, float]:
        g = btn.mapToGlobal(QPoint(btn.width() // 2, btn.height() // 2))
        return (g.x() - geom.x()) / sw, (g.y() - geom.y()) / sh

    # Clic con el dedo sobre "Repetir prueba"
    dialog.trace_canvas._state = "tracing"
    rx, ry = _btn_center_norm(dialog.retry_button)
    win._on_gesture(
        GestureOutput(
            action=PointerAction.LEFT_DOWN,
            gesture=GestureType.LEFT_CLICK,
            x=rx,
            y=ry,
            pinch_ratio=1.0,
            is_pinching=False,
            hand_detected=True,
        )
    )
    assert dialog.trace_canvas._state == "waiting"

    # Clic con el dedo sobre "Confirmar"
    confirmed_flag: list[bool] = []
    dialog.confirmed.connect(lambda: confirmed_flag.append(True))
    cx, cy = _btn_center_norm(dialog.confirm_button)
    win._on_gesture(
        GestureOutput(
            action=PointerAction.LEFT_DOWN,
            gesture=GestureType.LEFT_CLICK,
            x=cx,
            y=cy,
            pinch_ratio=1.0,
            is_pinching=False,
            hand_detected=True,
        )
    )
    assert confirmed_flag == [True]
    assert win.smoothness_dialog is None

    win.close()
    assert app is not None


def test_calibration_stays_above_floating_camera(monkeypatch: pytest.MonkeyPatch) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from supercontrol.app import ControlWindow

    app = QApplication.instance() or QApplication([])
    win = ControlWindow(AppConfig(calibrated=True))
    win.show()
    win.calibration_overlay.show()
    win._open_smoothness_calibration_step()
    assert win.smoothness_dialog is not None

    order: list[str] = []
    monkeypatch.setattr(
        win.camera_float_window,
        "ensure_on_top",
        lambda restore_if_minimized=True: order.append("camera"),
    )
    monkeypatch.setattr(
        win.calibration_overlay,
        "ensure_on_top",
        lambda: order.append("calibration"),
    )
    monkeypatch.setattr(
        win,
        "_raise_widget_topmost",
        lambda widget: order.append("smoothness") if widget is win.smoothness_dialog else None,
    )
    monkeypatch.setattr(
        win.overlay,
        "ensure_on_top",
        lambda: order.append("pointer"),
    )

    win._keep_floating_windows_on_top()
    assert order == ["camera", "calibration", "smoothness", "pointer"]

    win.close()
    assert app is not None


def test_tutorial_controls_and_close_x_clickable_with_finger() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QPoint
    from PySide6.QtGui import QGuiApplication
    from PySide6.QtWidgets import QApplication

    from supercontrol.app import ControlWindow
    from supercontrol.gestures import GestureOutput
    from supercontrol.tutorial import GestureTutorialDialog

    app = QApplication.instance() or QApplication([])
    screen = QGuiApplication.primaryScreen()
    assert screen is not None
    geom = screen.geometry()
    sw = max(geom.width() - 1, 1)
    sh = max(geom.height() - 1, 1)

    win = ControlWindow(AppConfig(calibrated=True))
    win.show()
    win._tracking_active = True

    dialog = GestureTutorialDialog(win, start_index=0, camera_active=True)
    dialog.show()
    win._active_tutorial_dialog = dialog
    app.processEvents()

    def _pt_norm(pt: QPoint) -> tuple[float, float]:
        return (pt.x() - geom.x()) / sw, (pt.y() - geom.y()) / sh

    def _click_norm(nx: float, ny: float) -> None:
        win._on_gesture(
            GestureOutput(
                action=PointerAction.LEFT_DOWN,
                gesture=GestureType.LEFT_CLICK,
                x=nx,
                y=ny,
                pinch_ratio=1.0,
                is_pinching=False,
                hand_detected=True,
            )
        )

    # 1) "No volver a mostrar"
    initial_checked = dialog.dont_show_checkbox.isChecked()
    cb_pt = dialog.dont_show_checkbox.mapToGlobal(
        QPoint(10, dialog.dont_show_checkbox.height() // 2)
    )
    _click_norm(*_pt_norm(cb_pt))
    assert dialog.dont_show_checkbox.isChecked() is (not initial_checked)

    # 2) "Siguiente"
    next_pt = dialog.next_button.mapToGlobal(
        QPoint(dialog.next_button.width() // 2, dialog.next_button.height() // 2)
    )
    _click_norm(*_pt_norm(next_pt))
    assert dialog._index == 1

    # 3) "Anterior"
    prev_pt = dialog.prev_button.mapToGlobal(
        QPoint(dialog.prev_button.width() // 2, dialog.prev_button.height() // 2)
    )
    _click_norm(*_pt_norm(prev_pt))
    assert dialog._index == 0

    # 4) "Saltar tutorial"
    accepted: list[bool] = []
    dialog.accepted.connect(lambda: accepted.append(True))
    skip_pt = dialog.skip_button.mapToGlobal(
        QPoint(dialog.skip_button.width() // 2, dialog.skip_button.height() // 2)
    )
    _click_norm(*_pt_norm(skip_pt))
    assert accepted == [True]

    # 5) "X" de la ventanita
    dialog2 = GestureTutorialDialog(win, start_index=0, camera_active=True)
    dialog2.show()
    win._active_tutorial_dialog = dialog2
    app.processEvents()
    rejected: list[bool] = []
    dialog2.rejected.connect(lambda: rejected.append(True))
    fgeom = dialog2.frameGeometry()
    close_pt = QPoint(fgeom.right() - 16, fgeom.top() + 12)
    _click_norm(*_pt_norm(close_pt))
    assert rejected == [True]

    win._active_tutorial_dialog = None
    win.close()
    assert app is not None


def test_l_gesture_toggles_left_app_switcher_and_clicks_app(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QPoint
    from PySide6.QtGui import QGuiApplication
    from PySide6.QtWidgets import QApplication

    from supercontrol.app import ControlWindow
    from supercontrol.gestures import (
        INDEX_MCP,
        INDEX_PIP,
        INDEX_TIP,
        MIDDLE_MCP,
        MIDDLE_PIP,
        MIDDLE_TIP,
        PINKY_PIP,
        PINKY_TIP,
        RING_PIP,
        RING_TIP,
        THUMB_TIP,
        WRIST,
        GestureOutput,
        GestureRecognizer,
        GestureType,
        PointerAction,
    )

    rec = GestureRecognizer(AppConfig())

    def _l_hand() -> list[SimpleNamespace]:
        lms = [SimpleNamespace(x=0.50, y=0.50, z=0.0) for _ in range(21)]
        lms[WRIST] = SimpleNamespace(x=0.50, y=0.80, z=0.0)
        lms[MIDDLE_MCP] = SimpleNamespace(x=0.50, y=0.50, z=0.0)
        lms[INDEX_MCP] = SimpleNamespace(x=0.45, y=0.52, z=0.0)
        lms[INDEX_PIP] = SimpleNamespace(x=0.45, y=0.38, z=0.0)
        lms[INDEX_TIP] = SimpleNamespace(x=0.45, y=0.22, z=0.0)
        lms[THUMB_TIP] = SimpleNamespace(x=0.20, y=0.56, z=0.0)  # pulgar abierto en L
        lms[MIDDLE_PIP] = SimpleNamespace(x=0.50, y=0.44, z=0.0)
        lms[MIDDLE_TIP] = SimpleNamespace(x=0.50, y=0.55, z=0.0)
        lms[RING_PIP] = SimpleNamespace(x=0.55, y=0.46, z=0.0)
        lms[RING_TIP] = SimpleNamespace(x=0.55, y=0.58, z=0.0)
        lms[PINKY_PIP] = SimpleNamespace(x=0.60, y=0.50, z=0.0)
        lms[PINKY_TIP] = SimpleNamespace(x=0.60, y=0.60, z=0.0)
        return lms

    hand = _l_hand()
    assert rec.process(hand, 0.00).action != PointerAction.TOGGLE_APP_SWITCHER
    assert rec.process(hand, 0.03).action != PointerAction.TOGGLE_APP_SWITCHER
    assert rec.process(hand, 0.06).action != PointerAction.TOGGLE_APP_SWITCHER
    fired = rec.process(hand, 0.09)
    assert fired.action == PointerAction.TOGGLE_APP_SWITCHER
    assert fired.gesture == GestureType.L_SWITCHER

    # Mantener la L no vuelve a disparar inmediatamente
    assert rec.process(hand, 0.20).action != PointerAction.TOGGLE_APP_SWITCHER

    # Integración con panel lateral en ControlWindow
    app = QApplication.instance() or QApplication([])
    screen = QGuiApplication.primaryScreen()
    assert screen is not None
    geom = screen.geometry()
    sw = max(geom.width() - 1, 1)
    sh = max(geom.height() - 1, 1)

    win = ControlWindow(AppConfig(calibrated=True))
    win._tracking_active = True

    activated: list[int] = []
    monkeypatch.setattr(
        win.mouse,
        "list_open_windows",
        lambda exclude_hwnds=None: [(101, "Chrome"), (202, "Visual Studio Code")],
    )
    monkeypatch.setattr(
        win.mouse, "activate_window", lambda hwnd: activated.append(hwnd) or True
    )
    monkeypatch.setattr(win, "_send_main_window_behind", lambda: None)

    win._on_gesture(fired)
    assert win.app_switcher.isVisible()
    assert len(win.app_switcher._app_buttons) == 2
    assert win.camera_float_window.gesture_label.text() == "Selector de apps"

    # Clic con el dedo sobre la segunda app ("Visual Studio Code")
    app.processEvents()
    _hwnd, btn = win.app_switcher._app_buttons[1]
    pt = btn.mapToGlobal(QPoint(btn.width() // 2, btn.height() // 2))
    nx, ny = (pt.x() - geom.x()) / sw, (pt.y() - geom.y()) / sh
    win._on_gesture(
        GestureOutput(
            action=PointerAction.LEFT_DOWN,
            gesture=GestureType.LEFT_CLICK,
            x=nx,
            y=ny,
            pinch_ratio=1.0,
            is_pinching=False,
            hand_detected=True,
        )
    )
    assert activated == [202]
    assert not win.app_switcher.isVisible()

    win.close()
    assert app is not None


def test_tutorial_waits_3_seconds_after_calibration_before_counting_moves() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from supercontrol.gestures import GestureOutput
    from supercontrol.tutorial import GestureTutorialDialog

    app = QApplication.instance() or QApplication([])
    dialog = GestureTutorialDialog(camera_active=True, practice_start_delay_s=3.0)
    dialog._practice_advance_delay_ms = 0
    dialog._rep_cooldown_s = 0.0
    dialog.show()

    # Durante los 3 segundos iniciales NO debe contabilizar el movimiento del dedo
    assert "empezamos en" in dialog.practice_status_label.text()
    dialog.on_gesture_output(
        GestureOutput(PointerAction.MOVE, GestureType.POINT, 0.2, 0.5, 1.0, False, True)
    )
    dialog.on_gesture_output(
        GestureOutput(PointerAction.MOVE, GestureType.POINT, 0.5, 0.5, 1.0, False, True)
    )
    dialog.on_gesture_output(
        GestureOutput(PointerAction.MOVE, GestureType.POINT, 0.8, 0.5, 1.0, False, True)
    )
    assert dialog._rep_count == 0
    assert dialog.counter_label.text() == "01 / 07"

    # Pasados los 3 segundos ya sí contabiliza el movimiento normalmente
    dialog._practice_ready_at = 0.0
    dialog._on_warmup_tick()
    assert "Practícalo 2 veces" in dialog.practice_status_label.text()
    dialog.on_gesture_output(
        GestureOutput(PointerAction.MOVE, GestureType.POINT, 0.2, 0.5, 1.0, False, True)
    )
    dialog.on_gesture_output(
        GestureOutput(PointerAction.MOVE, GestureType.POINT, 0.5, 0.5, 1.0, False, True)
    )
    assert dialog._rep_count == 1

    dialog.close()
    assert app is not None


def test_window_utils_avoids_redundant_set_window_pos(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ctypes
    import sys
    import types

    from supercontrol import window_utils

    if sys.platform != "win32":
        pytest.skip("Solo aplica en Windows")

    calls: list[tuple[str, tuple]] = []
    state = {"ex_style": window_utils.WS_EX_TOPMOST | window_utils.WS_EX_TOOLWINDOW}

    def fake_get_long(hwnd, index):
        calls.append(("get_long", (hwnd.value, index)))
        return state["ex_style"]

    def fake_set_long(hwnd, index, val):
        calls.append(("set_long", (hwnd.value, index, val)))
        state["ex_style"] = int(val)
        return val

    def fake_set_pos(hwnd, insert_after, x, y, cx, cy, flags):
        calls.append(("set_pos", (hwnd.value, insert_after.value, flags)))
        return True

    fake_user32 = types.SimpleNamespace(
        GetWindowLongPtrW=fake_get_long,
        SetWindowLongPtrW=fake_set_long,
        SetWindowPos=fake_set_pos,
    )
    monkeypatch.setattr(ctypes, "windll", types.SimpleNamespace(user32=fake_user32))

    # Si ya tiene WS_EX_TOPMOST y estilos requeridos, no debe llamar SetWindowPos ni SetWindowLongPtrW
    assert (
        window_utils.ensure_hwnd_topmost(
            1234, extra_ex_style=window_utils.WS_EX_TOOLWINDOW, force=False
        )
        is False
    )
    assert [c[0] for c in calls] == ["get_long"]

    # Con force=True, reposiciona con SWP_NOOWNERZORDER y sin SWP_FRAMECHANGED
    calls.clear()
    assert (
        window_utils.ensure_hwnd_topmost(
            1234, extra_ex_style=window_utils.WS_EX_TOOLWINDOW, force=True
        )
        is True
    )
    assert len(calls) == 2
    assert calls[1][0] == "set_pos"
    flags = calls[1][1][2]
    assert flags & window_utils.SWP_NOOWNERZORDER
    assert not (flags & window_utils.SWP_FRAMECHANGED)

    # Si perdió WS_EX_TOPMOST, lo restaura con SWP_FRAMECHANGED y SWP_NOOWNERZORDER
    calls.clear()
    state["ex_style"] = 0
    assert (
        window_utils.ensure_hwnd_topmost(
            1234, extra_ex_style=window_utils.WS_EX_TOOLWINDOW, force=False
        )
        is True
    )
    assert [c[0] for c in calls] == ["get_long", "set_long", "set_pos"]
    flags = calls[2][1][2]
    assert flags & window_utils.SWP_NOOWNERZORDER
    assert flags & window_utils.SWP_FRAMECHANGED

    # send_hwnd_behind también incluye SWP_NOOWNERZORDER
    calls.clear()
    assert window_utils.send_hwnd_behind(1234) is True
    assert [c[0] for c in calls] == ["set_pos", "set_pos"]
    for _, (_, _, f) in calls:
        assert f & window_utils.SWP_NOOWNERZORDER
