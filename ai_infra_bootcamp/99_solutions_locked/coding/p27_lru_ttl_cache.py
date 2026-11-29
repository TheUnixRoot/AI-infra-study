"""p27 · LRU Cache con TTL y métricas de hit-rate — solución de referencia (NO abrir antes de intentarlo)."""
from __future__ import annotations

import math
import time
from collections import OrderedDict
from typing import Any, Callable, Hashable


def _check_ttl(ttl: float) -> float:
    """Un TTL válido es un número > 0 (math.inf significa «no caduca»). NaN, 0 y negativos son un error."""
    if not (ttl > 0):  # también rechaza NaN
        raise ValueError(f"ttl debe ser un número > 0 (o math.inf); recibido {ttl!r}")
    return float(ttl)


class LRUCacheTTL:
    """Caché LRU de capacidad fija con caducidad (TTL) perezosa y contadores de hits/misses/evictions/expirations.

    Estructura: un `OrderedDict` clave -> (valor, instante_de_caducidad). El orden del dict es el orden de uso
    (primero la menos reciente) y `move_to_end` / `popitem(last=False)` son O(1). Las entradas caducadas se
    eliminan cuando alguna operación las encuentra (o en `purge_expired`), nunca recorriendo la caché entera.
    """

    def __init__(self, capacity: int, ttl: float | None = None, time_fn: Callable[[], float] = time.monotonic) -> None:
        if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < 1:
            raise ValueError(f"capacity debe ser un entero >= 1 (recibido {capacity!r})")
        self._capacity = capacity
        self._default_ttl = math.inf if ttl is None else _check_ttl(ttl)
        self._time_fn = time_fn
        self._data: OrderedDict[Hashable, tuple[Any, float]] = OrderedDict()
        self._hits = self._misses = self._evictions = self._expirations = 0

    def get(self, key: Hashable, default: Any = None) -> Any:
        now = self._time_fn()
        entry = self._data.get(key)
        if entry is None:
            self._misses += 1
            return default
        value, expires_at = entry
        if now >= expires_at:  # caducada: se retira, cuenta como expiración y como miss
            del self._data[key]
            self._expirations += 1
            self._misses += 1
            return default
        self._data.move_to_end(key)  # se refresca la recencia, NO el TTL
        self._hits += 1
        return value

    def put(self, key: Hashable, value: Any, ttl: float | None = None) -> None:
        ttl_s = self._default_ttl if ttl is None else _check_ttl(ttl)  # validar antes de tocar nada
        now = self._time_fn()
        expires_at = now + ttl_s
        old = self._data.get(key)
        if old is not None:
            if now >= old[1]:  # la entrada anterior ya estaba caducada: «desaparece» y se re-inserta
                self._expirations += 1
        elif len(self._data) >= self._capacity:
            _, (_, victim_expires) = self._data.popitem(last=False)  # la menos recientemente usada
            if now >= victim_expires:
                self._expirations += 1
            else:
                self._evictions += 1
        self._data[key] = (value, expires_at)
        self._data.move_to_end(key)

    def delete(self, key: Hashable) -> bool:
        now = self._time_fn()
        entry = self._data.pop(key, None)
        if entry is None:
            return False
        if now >= entry[1]:
            self._expirations += 1
            return False
        return True

    def purge_expired(self) -> int:
        now = self._time_fn()
        dead = [k for k, (_, expires_at) in self._data.items() if now >= expires_at]
        for k in dead:
            del self._data[k]
        self._expirations += len(dead)
        return len(dead)

    def stats(self) -> dict[str, float]:
        total = self._hits + self._misses
        return {
            "hits": self._hits,
            "misses": self._misses,
            "evictions": self._evictions,
            "expirations": self._expirations,
            "hit_rate": self._hits / total if total else 0.0,
        }

    def __len__(self) -> int:
        return len(self._data)

    def __contains__(self, key: Hashable) -> bool:
        entry = self._data.get(key)  # consulta pura: ni recencia, ni contadores, ni borrado
        return entry is not None and self._time_fn() < entry[1]
