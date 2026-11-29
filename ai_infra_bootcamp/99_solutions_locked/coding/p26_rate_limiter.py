"""p26 · Token Bucket y Sliding Window Rate Limiter — solución de referencia (NO abrir antes de intentarlo)."""
from __future__ import annotations

import math
import threading
import time
from collections import deque
from typing import Callable, Hashable


def _check_positive(name: str, value: float) -> float:
    """Convierte a float y exige 0 < value < inf (rechaza NaN, 0, negativos e infinito)."""
    value = float(value)
    if not (0.0 < value < math.inf):
        raise ValueError(f"{name} debe ser un número finito > 0 (recibido {value!r})")
    return value


class TokenBucket:
    """Cubo de fichas: `capacity` fichas máximas, recarga continua de `rate` fichas/segundo.

    Thread-safe: todo el ciclo «recargar -> comprobar -> consumir» ocurre bajo un único `Lock`.
    """

    def __init__(self, rate: float, capacity: float, time_fn: Callable[[], float] = time.monotonic) -> None:
        self._rate = _check_positive("rate", rate)
        self._capacity = _check_positive("capacity", capacity)
        self._time_fn = time_fn
        self._tokens = self._capacity  # nace lleno
        self._last = time_fn()  # última marca de tiempo observada (nunca retrocede)
        self._lock = threading.Lock()

    def _refill(self) -> None:
        """Recarga hasta «ahora». Debe llamarse con el lock tomado."""
        now = self._time_fn()
        if now > self._last:  # un reloj que retrocede (o no avanza) no recarga ni mueve la marca
            self._tokens = min(self._capacity, self._tokens + (now - self._last) * self._rate)
            self._last = now

    def _check_tokens(self, tokens: float) -> None:
        if not (0 < tokens <= self._capacity):
            raise ValueError(f"tokens debe cumplir 0 < tokens <= capacity ({self._capacity}); recibido {tokens!r}")

    def try_acquire(self, tokens: float = 1) -> bool:
        """Consume `tokens` fichas si las hay (True); si no, no consume nada (False)."""
        self._check_tokens(tokens)
        with self._lock:
            self._refill()
            if self._tokens >= tokens:
                self._tokens -= tokens
                return True
            return False

    def retry_after(self, tokens: float = 1) -> float:
        """Segundos hasta poder conseguir `tokens` fichas (0.0 si ya se puede). No consume."""
        self._check_tokens(tokens)
        with self._lock:
            self._refill()
            deficit = tokens - self._tokens
            return 0.0 if deficit <= 0 else deficit / self._rate


class SlidingWindowLimiter:
    """Ventana deslizante (log de timestamps) por clave: como mucho `limit` peticiones admitidas por `window` s.

    Memoria O(limit) por clave activa. Las claves inactivas se barren como mucho una vez por ventana, de forma
    que el coste del barrido se amortiza contra las peticiones que lo provocan.
    """

    def __init__(self, limit: int, window: float, time_fn: Callable[[], float] = time.monotonic) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError(f"limit debe ser un entero >= 1 (recibido {limit!r})")
        self._limit = limit
        self._window = _check_positive("window", window)
        self._time_fn = time_fn
        self._hits: dict[Hashable, deque[float]] = {}
        start = time_fn()
        self._now = start  # mayor instante observado: el tiempo no retrocede
        self._last_sweep = start
        self._lock = threading.Lock()

    def _tick(self) -> float:
        """Lee el reloj (con el lock tomado, así los timestamps de cada deque salen ordenados) y lo hace monótono."""
        now = self._time_fn()
        if now > self._now:
            self._now = now
        return self._now

    def _sweep(self, now: float) -> int:
        """Elimina las claves cuya ventana ya está vacía. Una deque no vacía cuyo último timestamp ha caducado
        tiene TODOS los timestamps caducados."""
        dead = [k for k, dq in self._hits.items() if now - dq[-1] >= self._window]
        for k in dead:
            del self._hits[k]
        self._last_sweep = now
        return len(dead)

    def allow(self, key: Hashable) -> bool:
        with self._lock:
            now = self._tick()
            if now - self._last_sweep >= self._window:
                self._sweep(now)
            dq = self._hits.get(key)
            if dq is None:
                dq = self._hits[key] = deque()
            while dq and now - dq[0] >= self._window:  # caducadas: salen de la ventana
                dq.popleft()
            if len(dq) < self._limit:
                dq.append(now)
                return True
            return False  # las peticiones rechazadas NO se registran

    def cleanup(self) -> int:
        """Barre ahora mismo las claves sin peticiones vivas y devuelve cuántas eliminó."""
        with self._lock:
            return self._sweep(self._tick())

    def __len__(self) -> int:
        with self._lock:
            return len(self._hits)
