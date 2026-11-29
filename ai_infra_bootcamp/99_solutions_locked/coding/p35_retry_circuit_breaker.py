"""p35 · Retry con Exponential Backoff + Full Jitter + Circuit Breaker — solución de referencia (NO abrir antes de intentarlo)."""
from __future__ import annotations

import random
import threading
import time
from typing import Any, Callable


class CircuitOpenError(Exception):
    """El circuito está abierto (o ya hay una llamada de prueba en curso): no se ha llamado a la función."""


class RetryError(Exception):
    """Se agotaron los intentos. `attempts` = llamadas hechas; `last_exception` = el último error (también en __cause__)."""

    def __init__(self, attempts: int, last_exception: BaseException) -> None:
        super().__init__(f"agotados {attempts} intentos: {last_exception!r}")
        self.attempts = attempts
        self.last_exception = last_exception


def full_jitter_delay(retry_index: int, base: float, cap: float, rng: random.Random) -> float:
    """Espera antes del reintento `retry_index` (0 = el primero): uniforme en [0, min(cap, base * 2**k)]."""
    return rng.uniform(0, min(cap, base * 2 ** retry_index))


class CircuitBreaker:
    CLOSED, OPEN, HALF_OPEN = "closed", "open", "half_open"

    def __init__(self, failure_threshold: int, recovery_timeout: float, clock: Callable[[], float] = time.monotonic) -> None:
        if isinstance(failure_threshold, bool) or not isinstance(failure_threshold, int) or failure_threshold < 1:
            raise ValueError("failure_threshold debe ser un entero >= 1")
        if recovery_timeout <= 0:
            raise ValueError("recovery_timeout debe ser > 0")
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self._clock = clock
        self._lock = threading.Lock()  # protege el estado; NUNCA se mantiene mientras se ejecuta fn
        self._opened = False
        self._opened_at = 0.0
        self._failures = 0  # fallos consecutivos en estado cerrado
        self._trial = False  # hay una llamada de prueba (half-open) en curso

    @property
    def state(self) -> str:
        with self._lock:
            return self._state_locked()

    def _state_locked(self) -> str:
        if not self._opened:
            return self.CLOSED
        if self._clock() - self._opened_at >= self.recovery_timeout:
            return self.HALF_OPEN
        return self.OPEN

    def call(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        with self._lock:
            st = self._state_locked()
            if st == self.OPEN or (st == self.HALF_OPEN and self._trial):
                raise CircuitOpenError(f"circuito {st}: llamada rechazada sin ejecutar")
            trial = st == self.HALF_OPEN
            if trial:
                self._trial = True
        try:
            result = fn(*args, **kwargs)
        except Exception:
            with self._lock:
                if trial:
                    self._trial = False
                    self._opened_at = self._clock()  # la prueba falló: otra ventana completa abierto
                else:
                    self._failures += 1
                    if self._failures >= self.failure_threshold and not self._opened:
                        self._opened, self._opened_at = True, self._clock()
            raise
        with self._lock:
            if trial:
                self._trial = False
                self._opened = False
            self._failures = 0
        return result


def retry(
    fn: Callable[[], Any],
    *,
    max_attempts: int = 5,
    base: float = 0.1,
    cap: float = 10.0,
    retry_on: tuple[type[BaseException], ...] = (Exception,),
    rng: random.Random | None = None,
    sleep: Callable[[float], None] = time.sleep,
    breaker: CircuitBreaker | None = None,
) -> Any:
    if isinstance(max_attempts, bool) or not isinstance(max_attempts, int) or max_attempts < 1:
        raise ValueError("max_attempts debe ser un entero >= 1")
    if base <= 0 or cap < base:
        raise ValueError("se necesita 0 < base <= cap")
    rng = rng if rng is not None else random.Random()
    for attempt in range(1, max_attempts + 1):
        try:
            return breaker.call(fn) if breaker is not None else fn()
        except CircuitOpenError:
            raise  # fallar rápido: reintentar contra un circuito abierto es justo lo que el breaker evita
        except retry_on as exc:
            if attempt == max_attempts:
                raise RetryError(attempt, exc) from exc
            sleep(full_jitter_delay(attempt - 1, base, cap, rng))
    raise AssertionError("inalcanzable")
