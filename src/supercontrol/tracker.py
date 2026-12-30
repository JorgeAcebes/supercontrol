"""Hilo de captura de webcam y detección de mano con MediaPipe Tasks."""

from __future__ import annotations

import os
from pathlib import Path
import time
import urllib.request

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    FaceLandmarker,
    FaceLandmarkerOptions,
    HandLandmarker,
    HandLandmarkerOptions,
    RunningMode,
)
import numpy as np
from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QImage

from supercontrol.config import AppConfig
from supercontrol.eye_gaze import (
    LEFT_EYE_INNER,
    LEFT_EYE_OUTER,
    LEFT_IRIS_CENTER,
    RIGHT_EYE_INNER,
    RIGHT_EYE_OUTER,
    RIGHT_IRIS_CENTER,
    EyeGazeRecognizer,
)
from supercontrol.gestures import INDEX_TIP, MIDDLE_TIP, GestureRecognizer, PointerAction


def _download_model_file(model_path: Path, model_url: str) -> Path:
    """Descarga un modelo MediaPipe Tasks de forma atómica si no existe."""
    model_path = Path(model_path)
    if model_path.exists() and model_path.stat().st_size > 0:
        return model_path

    model_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = model_path.with_suffix(model_path.suffix + ".tmp")
    try:
        urllib.request.urlretrieve(model_url, str(tmp_path))
        if not tmp_path.exists() or tmp_path.stat().st_size == 0:
            raise RuntimeError("El archivo del modelo descargado está vacío.")
        os.replace(tmp_path, model_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return model_path


def ensure_model_file(config: AppConfig) -> Path:
    """Garantiza que el modelo hand_landmarker.task exista localmente."""
    return _download_model_file(config.model_path, config.model_url)


def ensure_face_model_file(config: AppConfig) -> Path:
    """Garantiza que el modelo face_landmarker.task exista localmente."""
    return _download_model_file(config.face_model_path, config.face_model_url)


def _open_camera(config: AppConfig) -> cv2.VideoCapture:
    """Abre la webcam usando DirectShow en Windows con fallback genérico."""
    cap = cv2.VideoCapture(config.camera_index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(config.camera_index)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(
            f"No se pudo abrir la cámara {config.camera_index}. "
            "Comprueba que no esté siendo usada por otra aplicación."
        )
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.camera_width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.camera_height)
    cap.set(cv2.CAP_PROP_FPS, config.camera_fps)
    return cap


def _create_landmarker(model_path: Path, num_hands: int = 2) -> HandLandmarker:
    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        running_mode=RunningMode.VIDEO,
        num_hands=num_hands,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.6,
    )
    return HandLandmarker.create_from_options(options)


def _create_face_landmarker(model_path: Path) -> FaceLandmarker:
    options = FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        running_mode=RunningMode.VIDEO,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        output_face_blendshapes=True,
    )
    return FaceLandmarker.create_from_options(options)


class HandTrackerThread(QThread):
    """Captura vídeo de la cámara, detecta la mano y emite gestos y vista previa."""

    gesture_signal = Signal(object)
    frame_signal = Signal(QImage)
    status_signal = Signal(str)
    error_signal = Signal(str)

    PREVIEW_WIDTH = 360
    PREVIEW_HEIGHT = 270
    PREVIEW_INTERVAL_S = 0.05  # ~20 FPS para la vista previa

    def __init__(self, config: AppConfig) -> None:
        super().__init__()
        self.config = config
        self.recognizer = GestureRecognizer(config)
        self._running = False
        self._preview_enabled = True
        self._reset_requested = False

    def set_preview_enabled(self, enabled: bool) -> None:
        """Activa o desactiva el envío de fotogramas de vista previa a la UI."""
        self._preview_enabled = enabled

    def sync_config(self) -> None:
        """Aplica cambios de configuración de suavizado en caliente."""
        self.recognizer.sync_smoothing_params()

    def reset_recognizer(self) -> None:
        """Solicita reiniciar el estado del reconocedor en el siguiente fotograma."""
        self._reset_requested = True

    def stop(self) -> None:
        """Solicita la detención ordenada del hilo de captura."""
        self._running = False

    def _build_preview_image(
        self,
        bgr_frame: np.ndarray,
        hands: list | None,
        is_clicking: bool,
        is_scrolling: bool = False,
        is_paused: bool = False,
        is_shield: bool = False,
        is_dial: bool = False,
        is_zoom: bool = False,
    ) -> QImage:
        preview = cv2.resize(
            bgr_frame,
            (self.PREVIEW_WIDTH, self.PREVIEW_HEIGHT),
            interpolation=cv2.INTER_AREA,
        )
        h, w = preview.shape[:2]
        cfg = self.config

        # Rectángulo base calibrado (sutil) cuando la sensibilidad escala la zona
        if abs(cfg.hand_sensitivity - 1.0) > 0.01:
            bx1 = int(round(cfg.margin_left * w))
            by1 = int(round(cfg.margin_top * h))
            bx2 = int(round((1.0 - cfg.margin_right) * w))
            by2 = int(round((1.0 - cfg.margin_bottom) * h))
            cv2.rectangle(preview, (bx1, by1), (bx2, by2), (110, 115, 130), 1)

        # Rectángulo del área activa efectiva de apuntado
        eff_left, eff_top, eff_right, eff_bottom = cfg.effective_active_rect()
        x1 = int(round(eff_left * w))
        y1 = int(round(eff_top * h))
        x2 = int(round(eff_right * w))
        y2 = int(round(eff_bottom * h))
        rect_color = (
            (36, 191, 251) if is_paused
            else (153, 211, 52) if is_shield
            else (248, 189, 56) if is_zoom
            else (220, 220, 220)
        )
        cv2.rectangle(preview, (x1, y1), (x2, y2), rect_color, 1)

        hand_list = hands if hands else []
        index_pts: list[tuple[int, int]] = []
        for lms in hand_list:
            if not lms or len(lms) <= INDEX_TIP:
                continue
            ix = int(round(lms[INDEX_TIP].x * w))
            iy = int(round(lms[INDEX_TIP].y * h))
            index_pts.append((ix, iy))
            if (is_scrolling or is_dial) and len(lms) > MIDDLE_TIP:
                mx = int(round(lms[MIDDLE_TIP].x * w))
                my = int(round(lms[MIDDLE_TIP].y * h))
                pair_color = (153, 211, 52) if is_dial else (248, 189, 56)
                cv2.line(preview, (ix, iy), (mx, my), pair_color, 3, cv2.LINE_AA)
                cv2.circle(preview, (ix, iy), 6, pair_color, -1, cv2.LINE_AA)
                cv2.circle(preview, (mx, my), 6, pair_color, -1, cv2.LINE_AA)
            else:
                if is_paused:
                    dot_color = (36, 191, 251)
                elif is_shield:
                    dot_color = (153, 211, 52)
                elif is_zoom:
                    dot_color = (248, 189, 56)
                elif is_clicking:
                    dot_color = (90, 255, 140)
                else:
                    dot_color = (255, 255, 255)
                cv2.circle(preview, (ix, iy), 6, dot_color, -1, cv2.LINE_AA)

        if is_zoom and len(index_pts) >= 2:
            cv2.line(preview, index_pts[0], index_pts[1], (248, 189, 56), 2, cv2.LINE_AA)

        rgb = cv2.cvtColor(preview, cv2.COLOR_BGR2RGB)
        rgb = np.ascontiguousarray(rgb)
        bytes_per_line = rgb.strides[0]
        return QImage(
            rgb.data,
            rgb.shape[1],
            rgb.shape[0],
            bytes_per_line,
            QImage.Format.Format_RGB888,
        ).copy()

    def run(self) -> None:
        self._running = True
        self.recognizer.reset()
        cap: cv2.VideoCapture | None = None
        landmarker: HandLandmarker | None = None
        last_timestamp_ms = -1
        last_preview_time = 0.0

        try:
            self.status_signal.emit("Cargando modelo de detección de mano...")
            model_path = ensure_model_file(self.config)

            self.status_signal.emit("Iniciando cámara...")
            cap = _open_camera(self.config)
            landmarker = _create_landmarker(model_path)

            self.status_signal.emit("Cámara activa, muestra tu mano")
            t0 = time.monotonic()

            while self._running:
                ok, frame = cap.read()
                if not ok or frame is None:
                    self.msleep(10)
                    continue

                if self._reset_requested:
                    self._reset_requested = False
                    self.recognizer.reset()

                # Espejar una sola vez para alinear vista previa y pantalla
                mirrored = cv2.flip(frame, 1)
                rgb_frame = np.ascontiguousarray(cv2.cvtColor(mirrored, cv2.COLOR_BGR2RGB))

                now = time.monotonic()
                timestamp_ms = int((now - t0) * 1000.0)
                if timestamp_ms <= last_timestamp_ms:
                    timestamp_ms = last_timestamp_ms + 1
                last_timestamp_ms = timestamp_ms

                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                result = landmarker.detect_for_video(mp_image, timestamp_ms)

                all_hands = (
                    list(result.hand_landmarks)
                    if result.hand_landmarks and len(result.hand_landmarks) > 0
                    else []
                )
                output = self.recognizer.process_hands(all_hands, timestamp=now)
                self.gesture_signal.emit(output)

                if self._preview_enabled and (now - last_preview_time) >= self.PREVIEW_INTERVAL_S:
                    last_preview_time = now
                    qimg = self._build_preview_image(
                        mirrored,
                        all_hands,
                        output.action == PointerAction.LEFT_DOWN,
                        output.is_scrolling,
                        is_paused=output.is_paused,
                        is_shield=output.is_shield,
                        is_dial=output.is_dial,
                        is_zoom=output.is_zoom,
                    )
                    self.frame_signal.emit(qimg)
        except Exception as exc:
            self.error_signal.emit(str(exc))
        finally:
            self._running = False
            if landmarker is not None:
                try:
                    landmarker.close()
                except Exception:
                    pass
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass


class EyeTrackerThread(QThread):
    """Captura vídeo de la cámara, detecta mirada/parpadeos y emite acciones."""

    gesture_signal = Signal(object)
    frame_signal = Signal(QImage)
    status_signal = Signal(str)
    error_signal = Signal(str)

    PREVIEW_WIDTH = 360
    PREVIEW_HEIGHT = 270
    PREVIEW_INTERVAL_S = 0.05  # ~20 FPS para la vista previa

    def __init__(self, config: AppConfig) -> None:
        super().__init__()
        self.config = config
        self.recognizer = EyeGazeRecognizer(config)
        self._running = False
        self._preview_enabled = True
        self._recalibrate_requested = False

    def set_preview_enabled(self, enabled: bool) -> None:
        """Activa o desactiva el envío de fotogramas de vista previa a la UI."""
        self._preview_enabled = enabled

    def sync_config(self) -> None:
        """Aplica cambios de configuración de suavizado en caliente."""
        self.recognizer.sync_smoothing_params()

    def recalibrate(self) -> None:
        """Solicita recalibrar el centro de mirada en el siguiente fotograma."""
        self._recalibrate_requested = True

    def stop(self) -> None:
        """Solicita la detención ordenada del hilo de captura."""
        self._running = False

    def _build_preview_image(
        self,
        bgr_frame: np.ndarray,
        landmarks: list | None,
        blink_score: float,
        is_clicking: bool,
    ) -> QImage:
        preview = cv2.resize(
            bgr_frame,
            (self.PREVIEW_WIDTH, self.PREVIEW_HEIGHT),
            interpolation=cv2.INTER_AREA,
        )
        h, w = preview.shape[:2]

        if landmarks and len(landmarks) > LEFT_IRIS_CENTER:
            if is_clicking:
                iris_color = (90, 255, 140)
            elif blink_score >= self.config.eye_pre_blink_threshold:
                iris_color = (0, 191, 255)
            else:
                iris_color = (255, 255, 255)

            for corner_idx in (
                RIGHT_EYE_OUTER,
                RIGHT_EYE_INNER,
                LEFT_EYE_INNER,
                LEFT_EYE_OUTER,
            ):
                cx = int(round(landmarks[corner_idx].x * w))
                cy = int(round(landmarks[corner_idx].y * h))
                cv2.circle(preview, (cx, cy), 2, (180, 200, 220), -1, cv2.LINE_AA)

            for iris_idx in (RIGHT_IRIS_CENTER, LEFT_IRIS_CENTER):
                ix = int(round(landmarks[iris_idx].x * w))
                iy = int(round(landmarks[iris_idx].y * h))
                cv2.circle(preview, (ix, iy), 4, iris_color, -1, cv2.LINE_AA)

        # Barra compacta de intensidad de parpadeo en la parte inferior
        bar_margin = 16
        bar_h = 8
        bar_y1 = h - 18
        bar_y2 = bar_y1 + bar_h
        bar_w = w - 2 * bar_margin
        cv2.rectangle(
            preview,
            (bar_margin, bar_y1),
            (bar_margin + bar_w, bar_y2),
            (45, 52, 68),
            -1,
        )
        fill_w = int(round(max(0.0, min(1.0, blink_score)) * bar_w))
        if is_clicking:
            bar_color = (90, 255, 140)
        elif blink_score >= self.config.eye_pre_blink_threshold:
            bar_color = (0, 191, 255)
        else:
            bar_color = (240, 240, 240)
        if fill_w > 0:
            cv2.rectangle(
                preview,
                (bar_margin, bar_y1),
                (bar_margin + fill_w, bar_y2),
                bar_color,
                -1,
            )

        # Marca vertical del umbral de parpadeo fuerte
        thresh_x = bar_margin + int(round(self.config.eye_blink_down_threshold * bar_w))
        cv2.line(preview, (thresh_x, bar_y1 - 2), (thresh_x, bar_y2 + 2), (255, 120, 120), 1)

        rgb = cv2.cvtColor(preview, cv2.COLOR_BGR2RGB)
        rgb = np.ascontiguousarray(rgb)
        bytes_per_line = rgb.strides[0]
        return QImage(
            rgb.data,
            rgb.shape[1],
            rgb.shape[0],
            bytes_per_line,
            QImage.Format.Format_RGB888,
        ).copy()

    def run(self) -> None:
        self._running = True
        self.recognizer.reset()
        cap: cv2.VideoCapture | None = None
        landmarker: FaceLandmarker | None = None
        last_timestamp_ms = -1
        last_preview_time = 0.0

        try:
            self.status_signal.emit("Cargando modelo de seguimiento ocular...")
            model_path = ensure_face_model_file(self.config)

            self.status_signal.emit("Iniciando cámara...")
            cap = _open_camera(self.config)
            landmarker = _create_face_landmarker(model_path)

            self.status_signal.emit("Cámara activa, mira al centro para calibrar")
            t0 = time.monotonic()

            while self._running:
                ok, frame = cap.read()
                if not ok or frame is None:
                    self.msleep(10)
                    continue

                if self._recalibrate_requested:
                    self._recalibrate_requested = False
                    self.recognizer.recalibrate()

                mirrored = cv2.flip(frame, 1)
                rgb_frame = np.ascontiguousarray(cv2.cvtColor(mirrored, cv2.COLOR_BGR2RGB))

                now = time.monotonic()
                timestamp_ms = int((now - t0) * 1000.0)
                if timestamp_ms <= last_timestamp_ms:
                    timestamp_ms = last_timestamp_ms + 1
                last_timestamp_ms = timestamp_ms

                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                result = landmarker.detect_for_video(mp_image, timestamp_ms)

                landmarks = (
                    result.face_landmarks[0]
                    if result.face_landmarks and len(result.face_landmarks) > 0
                    else None
                )
                blendshapes = (
                    result.face_blendshapes[0]
                    if result.face_blendshapes and len(result.face_blendshapes) > 0
                    else None
                )
                output = self.recognizer.process(landmarks, blendshapes, timestamp=now)
                self.gesture_signal.emit(output)

                if self._preview_enabled and (now - last_preview_time) >= self.PREVIEW_INTERVAL_S:
                    last_preview_time = now
                    qimg = self._build_preview_image(
                        mirrored,
                        landmarks,
                        output.pinch_ratio,
                        output.is_pinching,
                    )
                    self.frame_signal.emit(qimg)
        except Exception as exc:
            self.error_signal.emit(str(exc))
        finally:
            self._running = False
            if landmarker is not None:
                try:
                    landmarker.close()
                except Exception:
                    pass
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
