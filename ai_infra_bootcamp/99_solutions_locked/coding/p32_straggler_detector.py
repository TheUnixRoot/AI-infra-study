"""p32 · Detector de stragglers — solución de referencia (NO abrir antes de intentarlo)."""
from __future__ import annotations

import math
import time
from collections import deque
from typing import Callable

MIN_GPUS = 3  # menos GPUs activas con media y no hay estadística robusta
MAD_SCALE = 1.4826  # MAD * 1.4826 ≈ desviación típica si los datos fueran normales
MIN_REL_SIGMA = 0.05  # sigma mínima = 5 % de la mediana (suelo para MAD = 0)


def _median_sorted(values: list[float]) -> float:
    """Mediana estándar de una lista YA ordenada y no vacía."""
    n = len(values)
    mid = n // 2
    return values[mid] if n % 2 else (values[mid - 1] + values[mid]) / 2.0


class _GpuState:
    """Estado por GPU: ventana de muestras, últimas `patience` medias móviles y último ts aceptado."""

    __slots__ = ("samples", "means", "last_ts")

    def __init__(self, window: int, patience: int, ts: float) -> None:
        self.samples: deque[float] = deque(maxlen=window)
        self.means: deque[float] = deque(maxlen=patience)
        self.last_ts = ts


class StragglerDetector:
    """Detector de stragglers con mediana + MAD sobre las medias móviles de cada GPU.

    `observe` es O(window) y no toca la estadística del clúster; todo el cálculo robusto
    (mediana, MAD, umbral) se hace bajo demanda en `stragglers()`.
    """

    def __init__(
        self,
        window: int,
        k: float,
        patience: int,
        stale_after: float,
        time_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        if window < 1:
            raise ValueError("window debe ser >= 1")
        if patience < 1:
            raise ValueError("patience debe ser >= 1")
        if k <= 0:
            raise ValueError("k debe ser > 0")
        if stale_after <= 0:
            raise ValueError("stale_after debe ser > 0")
        self._window = window
        self._k = k
        self._patience = patience
        self._stale_after = stale_after
        self._time_fn = time_fn
        self._gpus: dict[str, _GpuState] = {}

    def observe(self, gpu_id: str, step_time: float, ts: float | None = None) -> bool:
        if not (math.isfinite(step_time) and step_time > 0):
            return False  # nan / ±inf / <= 0: se descarta sin tocar nada (tampoco refresca el ts)
        if ts is None:
            ts = self._time_fn()
        state = self._gpus.get(gpu_id)
        if state is None:
            state = self._gpus[gpu_id] = _GpuState(self._window, self._patience, ts)
        state.last_ts = ts
        state.samples.append(step_time)
        if len(state.samples) == self._window:  # ventana llena: cada muestra nueva da una media móvil
            state.means.append(sum(state.samples) / self._window)
        return True

    def stale_gpus(self) -> list[str]:
        now = self._time_fn()
        return sorted(g for g, s in self._gpus.items() if now - s.last_ts > self._stale_after)

    def stragglers(self) -> list[str]:
        now = self._time_fn()
        # GPUs activas (no stale) que ya han producido alguna media móvil
        active = [(g, s) for g, s in self._gpus.items() if s.means and now - s.last_ts <= self._stale_after]
        if len(active) < MIN_GPUS:
            return []
        latest = sorted(s.means[-1] for _, s in active)
        median = _median_sorted(latest)
        mad = _median_sorted(sorted(abs(m - median) for m in latest))
        sigma = max(MAD_SCALE * mad, MIN_REL_SIGMA * median)
        threshold = median + self._k * sigma
        patience = self._patience
        return sorted(
            g for g, s in active if len(s.means) == patience and all(m > threshold for m in s.means)
        )
