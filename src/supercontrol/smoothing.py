"""Filtro One-Euro para suavizado de baja latencia del puntero."""

from __future__ import annotations

import math


def _smoothing_factor(dt: float, cutoff: float) -> float:
    r = 2.0 * math.pi * cutoff * dt
    return r / (r + 1.0)


def _exponential_smoothing(alpha: float, x: float, x_prev: float) -> float:
    return alpha * x + (1.0 - alpha) * x_prev


class OneEuroFilter:
    """Implementación estándar del filtro One-Euro (Casiez et al., 2012)."""

    def __init__(
        self,
        min_cutoff: float = 1.2,
        beta: float = 0.025,
        d_cutoff: float = 1.0,
    ) -> None:
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._x_prev: float | None = None
        self._dx_prev: float = 0.0
        self._t_prev: float | None = None

    def reset(self) -> None:
        """Reinicia el estado interno del filtro."""
        self._x_prev = None
        self._dx_prev = 0.0
        self._t_prev = None

    def filter(self, value: float, timestamp: float) -> float:
        """Filtra una muestra escalar dada su marca temporal en segundos."""
        if self._t_prev is None or self._x_prev is None:
            self._x_prev = value
            self._dx_prev = 0.0
            self._t_prev = timestamp
            return value

        dt = max(timestamp - self._t_prev, 1e-4)

        # Derivada filtrada
        a_d = _smoothing_factor(dt, self.d_cutoff)
        dx = (value - self._x_prev) / dt
        dx_hat = _exponential_smoothing(a_d, dx, self._dx_prev)

        # Frecuencia de corte adaptativa según la velocidad
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = _smoothing_factor(dt, cutoff)
        x_hat = _exponential_smoothing(a, value, self._x_prev)

        self._x_prev = x_hat
        self._dx_prev = dx_hat
        self._t_prev = timestamp
        return x_hat


class Point2DSmoother:
    """Suavizador 2D basado en dos filtros One-Euro independientes."""

    def __init__(
        self,
        min_cutoff: float = 1.2,
        beta: float = 0.025,
        d_cutoff: float = 1.0,
    ) -> None:
        self._x_filter = OneEuroFilter(min_cutoff, beta, d_cutoff)
        self._y_filter = OneEuroFilter(min_cutoff, beta, d_cutoff)

    def update_params(
        self,
        min_cutoff: float,
        beta: float,
        d_cutoff: float | None = None,
    ) -> None:
        """Actualiza los parámetros del filtro en caliente."""
        self._x_filter.min_cutoff = float(min_cutoff)
        self._x_filter.beta = float(beta)
        self._y_filter.min_cutoff = float(min_cutoff)
        self._y_filter.beta = float(beta)
        if d_cutoff is not None:
            self._x_filter.d_cutoff = float(d_cutoff)
            self._y_filter.d_cutoff = float(d_cutoff)

    def reset(self) -> None:
        """Reinicia el suavizado de ambos ejes."""
        self._x_filter.reset()
        self._y_filter.reset()

    def filter(self, x: float, y: float, timestamp: float) -> tuple[float, float]:
        """Suaviza una coordenada 2D normalizada."""
        return (
            self._x_filter.filter(x, timestamp),
            self._y_filter.filter(y, timestamp),
        )
