"""p35 · Retry con Exponential Backoff + Full Jitter + Circuit Breaker

## Enunciado
Un cliente del API de inferencia sufre errores transitorios (timeouts, 503) y, a veces, caídas largas del backend.
Implementa las dos defensas clásicas y su combinación. **Nada de tiempo real en los tests**: el reloj, la espera y el
generador aleatorio se inyectan.

**1. `full_jitter_delay(retry_index, base, cap, rng) -> float`**
Espera antes del reintento número `retry_index` (`0` = el primer reintento, tras el primer fallo), con *Full Jitter*:
`rng.uniform(0, min(cap, base * 2 ** retry_index))`. Llama a `rng.uniform` **exactamente una vez** (los tests usan
`random.Random(semilla)` y comparan con esa misma fórmula).

**2. `retry(fn, *, max_attempts=5, base=0.1, cap=10.0, retry_on=(Exception,), rng=None, sleep=time.sleep, breaker=None)`**
- Llama a `fn()` (sin argumentos) hasta `max_attempts` veces y devuelve su resultado en cuanto una llamada tiene éxito.
- Si `fn` lanza una excepción que es instancia de `retry_on` y quedan intentos: `sleep(full_jitter_delay(k, base, cap, rng))`
  con `k` = número de fallos previos (0, 1, 2...) y vuelve a intentarlo. **No duerme después del último intento.**
- Si se agotan los intentos: lanza `RetryError(attempts, last_exception)` **encadenada** (`raise ... from last_exception`).
- Una excepción que **no** está en `retry_on` se propaga tal cual, de inmediato (sin dormir ni reintentar).
- Con `breaker`, cada intento se hace con `breaker.call(fn)`. Si el breaker lanza `CircuitOpenError`, se propaga **tal cual
  y de inmediato** (nunca se reintenta ni se envuelve en `RetryError`): reintentar contra un circuito abierto es lo que se quiere evitar.
- `ValueError` si `max_attempts` no es un `int >= 1` o si no se cumple `0 < base <= cap`. Si `rng` es `None`, usa un
  `random.Random()` nuevo.

**3. `CircuitBreaker(failure_threshold, recovery_timeout, clock=time.monotonic)`**
- `ValueError` si `failure_threshold` no es un `int >= 1` o si `recovery_timeout <= 0`.
- Propiedad `state`: `"closed"`, `"open"` o `"half_open"`.
- **closed**: `call(fn, *args, **kwargs)` ejecuta `fn`. Un éxito pone a 0 el contador de fallos **consecutivos**; un fallo
  (cualquier `Exception`) lo incrementa y, al llegar a `failure_threshold`, el circuito pasa a **open** (anota `clock()`).
  La excepción de `fn` siempre se relanza tal cual.
- **open**: `call` lanza `CircuitOpenError` **sin llamar a `fn`**. Cuando han pasado `recovery_timeout` segundos desde
  que se abrió (`clock() - abierto_en >= recovery_timeout`), `state` pasa a ser `"half_open"`.
- **half_open**: se deja pasar **una** llamada de prueba. Éxito → **closed** (contador a 0). Fallo → **open** otra vez, con una
  ventana nueva completa desde ese instante. Mientras la prueba está en curso, cualquier otra llamada (de otro hilo, o una
  llamada anidada desde la propia `fn`) recibe `CircuitOpenError`.
- Debe ser seguro con hilos (`threading.Lock`), pero **sin** mantener el lock mientras se ejecuta `fn` (una `fn` lenta no puede
  bloquear a los demás, y una llamada anidada no puede provocar un *deadlock*).

## Ejemplos
```python
rng = random.Random(7)
full_jitter_delay(3, 0.1, 1.0, rng)     # un valor uniforme en [0, 0.8]
full_jitter_delay(9, 0.1, 1.0, rng)     # uniforme en [0, 1.0]: el tope `cap` manda

calls = []
def flaky():
    calls.append(1)
    if len(calls) < 3:
        raise TimeoutError("backend lento")
    return "ok"
slept = []
retry(flaky, max_attempts=5, base=0.1, cap=1.0, rng=random.Random(1), sleep=slept.append)
# → "ok" tras 3 llamadas; slept tiene 2 esperas: uniforme en [0, 0.1] y en [0, 0.2]

clock = FakeClock()                      # clock() devuelve un float que el test avanza a mano
cb = CircuitBreaker(failure_threshold=2, recovery_timeout=30, clock=clock)
# 2 fallos seguidos → cb.state == "open"; cb.call(...) → CircuitOpenError sin ejecutar nada
# clock avanza 30 → cb.state == "half_open"; la siguiente llamada es la prueba: si va bien, "closed"
```

## Restricciones
- Solo stdlib. Hasta 100 000 llamadas en el test de rendimiento (O(1) por llamada, sin listas que crezcan).
- Los tests con hilos reales solo corren en local; en el navegador hay tests equivalentes deterministas.

## Complejidad esperada
**O(1)** por llamada en tiempo y memoria (el breaker solo guarda un contador, un instante y el estado).
"""
from __future__ import annotations

import random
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
    raise NotImplementedError


class CircuitBreaker:
    def __init__(self, failure_threshold: int, recovery_timeout: float, clock: Callable[[], float] = time.monotonic) -> None:
        raise NotImplementedError

    @property
    def state(self) -> str:
        raise NotImplementedError

    def call(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError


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
    raise NotImplementedError
