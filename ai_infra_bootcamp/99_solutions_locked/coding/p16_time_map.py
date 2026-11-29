"""p16 · Time Based Key-Value Store — solución de referencia (NO abrir antes de intentarlo)."""
from __future__ import annotations

from bisect import bisect_right


class TimeMap:
    def __init__(self) -> None:
        # Por clave, dos listas paralelas: timestamps (crecientes, porque set llega ordenado) y sus valores.
        self._times: dict[str, list[int]] = {}
        self._values: dict[str, list[str]] = {}

    def set(self, key: str, value: str, timestamp: int) -> None:
        self._times.setdefault(key, []).append(timestamp)  # append mantiene el orden: O(1) amortizado
        self._values.setdefault(key, []).append(value)

    def get(self, key: str, timestamp: int) -> str:
        times = self._times.get(key)
        if not times:
            return ""
        i = bisect_right(times, timestamp)  # cuántos timestamps son <= timestamp
        return self._values[key][i - 1] if i else ""  # el último de ellos; i == 0 => aún no había nada
