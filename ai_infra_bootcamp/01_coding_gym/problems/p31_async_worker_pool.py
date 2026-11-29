"""p31 · Worker Pool asyncio con backpressure, timeouts y graceful shutdown

## Enunciado
Implementa `WorkerPool`: un pool de workers **asyncio** (una sola hebra, sin `threading`: el mismo código
corre en el navegador) que ejecuta corrutinas con concurrencia limitada, cola acotada, timeout por tarea
y apagado ordenado. Es la pieza que hay detrás de cualquier cliente de inferencia o *data loader* serio.

```python
pool = WorkerPool(num_workers=2, queue_size=4, task_timeout=1.0)
fut = await pool.submit(fetch, url)     # se suspende si la cola está llena (backpressure)
result = await fut                      # valor de fetch(url), o su excepción
await pool.shutdown()                   # graceful
```

**API**
- `WorkerPool(num_workers, queue_size, task_timeout=None)`: se crea **dentro de un bucle asyncio en ejecución** y
  arranca `num_workers` workers (tareas asyncio). `ValueError` si `num_workers < 1`, `queue_size < 1` o
  `task_timeout` no es `None` y es `<= 0`.
- `await pool.submit(coro_fn, *args) -> asyncio.Future`: encola la tarea "llamar a `coro_fn(*args)` y esperar la
  corrutina que devuelve" (la llamada a `coro_fn(*args)` la hace el **worker**, no `submit`).
  Si hay hueco en la cola, `submit` retorna enseguida con un `Future`; si la cola está **llena**, `submit`
  **se suspende** hasta que un worker libere un hueco (backpressure). Lanza `PoolClosedError` si el pool está
  cerrado o **se cierra mientras `submit` está suspendido** (en ese caso la tarea NO se encola nunca).
- `pool.try_submit(coro_fn, *args) -> asyncio.Future`: versión **no bloqueante** (es un `def` normal): lanza
  `QueueFullError` si la cola está llena y `PoolClosedError` si el pool está cerrado.
- `queue_size` es el máximo de tareas **esperando** en la cola: las que ya está ejecutando un worker no cuentan.
  La cola es FIFO. Se ejecutan como mucho `num_workers` tareas a la vez.
- El `Future` devuelto se completa con el valor de retorno de la tarea. Si la tarea lanza una excepción, el
  `await fut` lanza **esa misma excepción** y el worker sigue vivo atendiendo la siguiente tarea.
- **Timeout:** si `task_timeout` no es `None`, cada tarea puede ejecutarse como mucho `task_timeout` segundos,
  contados **desde que un worker la empieza** (no desde que se encola). Al vencer, la tarea se cancela, su `Future`
  falla con `TaskTimeoutError` y el worker sigue vivo.
- Si el llamador cancela con `fut.cancel()` el `Future` de una tarea que **sigue en cola**, el worker no la ejecuta.
- `await pool.shutdown(drain=True, timeout=None)`:
  - Cierra el pool al instante: `submit`/`try_submit` posteriores lanzan `PoolClosedError`, y los `submit`
    suspendidos en ese momento también.
  - `drain=True`: espera a que terminen las tareas encoladas y las que están en ejecución. Si `timeout` no es `None`
    y vence antes, **cancela** lo que quede (encolado y en ejecución).
  - `drain=False`: cancela todo de inmediato (`timeout` se ignora).
  - Cancelar una tarea = cancelar su `Future` (`fut.cancelled()` es `True`; `await fut` lanza
    `asyncio.CancelledError`). Una tarea en ejecución recibe `CancelledError`; una encolada no llega a ejecutarse.
  - Cuando `shutdown` retorna ya no queda ningún worker vivo (ninguna tarea asyncio del pool pendiente).
  - Es **idempotente**: llamarlo otra vez (también a la vez, desde otra tarea) no falla; la primera llamada fija
    el modo, y las siguientes solo esperan a que termine el cierre.
- `pool.metrics() -> dict[str, int]`: copia (no una vista) con las claves `completed`, `failed`, `timed_out` y
  `cancelled`. Cada tarea cuenta **una sola vez**, en cuanto termina: `completed` (retornó), `failed` (lanzó una
  excepción que no es el timeout), `timed_out`, `cancelled` (cancelada por `shutdown`, o descartada por el worker
  porque su `Future` ya estaba cancelado).

## Ejemplos
```python
async def square(x):
    await asyncio.sleep(0)
    return x * x

pool = WorkerPool(num_workers=2, queue_size=4)
futs = [await pool.submit(square, i) for i in range(5)]   # el 5.º submit espera hueco
[await f for f in futs]            # → [0, 1, 4, 9, 16]
await pool.shutdown()
pool.metrics()                     # → {'completed': 5, 'failed': 0, 'timed_out': 0, 'cancelled': 0}
pool.try_submit(square, 1)         # → lanza PoolClosedError
```
Con `WorkerPool(1, 1)` y un worker ocupado: un `submit` entra en la cola, el siguiente se suspende y
`try_submit` lanza `QueueFullError`.

## Restricciones
- `1 <= num_workers <= 64`, `1 <= queue_size <= 100_000`, hasta 20 000 tareas por prueba.
- Solo `asyncio` (sin hilos, sin `time.sleep`). No uses `asyncio.timeout()` (solo existe en Python 3.11+):
  para el timeout por tarea usa `asyncio.wait_for`.
- No se especifica qué ocurre si el llamador cancela el `Future` de una tarea **ya en ejecución**.

## Complejidad esperada
**O(1)** por tarea (encolar, despertar a quien toca, contar). Despertar con un *broadcast* a todos los productores
suspendidos sería O(P) por tarea y no pasa el test de rendimiento (miles de productores a la vez).
"""
from __future__ import annotations

import asyncio
from typing import Any, Awaitable, Callable


class QueueFullError(Exception):
    """`try_submit` con la cola llena."""


class PoolClosedError(Exception):
    """`submit`/`try_submit` sobre un pool cerrado (o cerrado mientras `submit` esperaba hueco)."""


class TaskTimeoutError(Exception):
    """La tarea superó `task_timeout` segundos de ejecución."""


class WorkerPool:
    def __init__(self, num_workers: int, queue_size: int, task_timeout: float | None = None) -> None:
        raise NotImplementedError

    async def submit(self, coro_fn: Callable[..., Awaitable[Any]], *args: Any) -> asyncio.Future:
        raise NotImplementedError

    def try_submit(self, coro_fn: Callable[..., Awaitable[Any]], *args: Any) -> asyncio.Future:
        raise NotImplementedError

    async def shutdown(self, drain: bool = True, timeout: float | None = None) -> None:
        raise NotImplementedError

    def metrics(self) -> dict[str, int]:
        raise NotImplementedError
