"""p31 · Worker Pool asyncio — solución de referencia (NO abrir antes de intentarlo)."""
from __future__ import annotations

import asyncio
import contextlib
from collections import deque
from typing import Any, Awaitable, Callable


class QueueFullError(Exception):
    """`try_submit` con la cola llena."""


class PoolClosedError(Exception):
    """`submit`/`try_submit` sobre un pool cerrado (o cerrado mientras `submit` esperaba hueco)."""


class TaskTimeoutError(Exception):
    """La tarea superó `task_timeout` segundos de ejecución."""


class _Job:
    __slots__ = ("fn", "args", "future")

    def __init__(self, fn: Callable[..., Awaitable[Any]], args: tuple, future: asyncio.Future) -> None:
        self.fn = fn
        self.args = args
        self.future = future


class WorkerPool:
    """Pool de workers asyncio con cola acotada FIFO.

    Diseño: una `deque` de trabajos pendientes y dos colas FIFO de "esperadores" (futures de un solo uso):
    productores suspendidos en `submit` (cola llena) y workers ociosos (cola vacía). Cada evento despierta
    exactamente a UNO (O(1), sin thundering herd) y el orden de llegada se respeta.
    """

    def __init__(self, num_workers: int, queue_size: int, task_timeout: float | None = None) -> None:
        if num_workers < 1:
            raise ValueError("num_workers debe ser >= 1")
        if queue_size < 1:
            raise ValueError("queue_size debe ser >= 1")
        if task_timeout is not None and task_timeout <= 0:
            raise ValueError("task_timeout debe ser None o > 0")
        loop = asyncio.get_running_loop()  # RuntimeError si no hay bucle: el pool vive en uno
        self._queue_size = queue_size
        self._task_timeout = task_timeout
        self._pending: deque[_Job] = deque()
        self._producers: deque[asyncio.Future] = deque()  # submit suspendidos (cola llena)
        self._consumers: deque[asyncio.Future] = deque()  # workers ociosos (cola vacía)
        self._closed = False
        self._stopper: asyncio.Task | None = None
        self._stats = {"completed": 0, "failed": 0, "timed_out": 0, "cancelled": 0}
        self._workers = [loop.create_task(self._worker_loop()) for _ in range(num_workers)]

    # ------------------------------------------------------------------ API pública
    async def submit(self, coro_fn: Callable[..., Awaitable[Any]], *args: Any) -> asyncio.Future:
        while True:
            self._check_open()
            if len(self._pending) < self._queue_size:
                return self._enqueue(coro_fn, args)
            await self._suspend(self._producers)  # backpressure; al despertar se revalida todo

    def try_submit(self, coro_fn: Callable[..., Awaitable[Any]], *args: Any) -> asyncio.Future:
        self._check_open()
        if len(self._pending) >= self._queue_size:
            raise QueueFullError(f"cola llena ({self._queue_size} tareas esperando)")
        return self._enqueue(coro_fn, args)

    async def shutdown(self, drain: bool = True, timeout: float | None = None) -> None:
        if self._stopper is None:  # la primera llamada fija el modo; las demás solo esperan
            self._closed = True
            self._wake_all(self._producers)  # los submit suspendidos reintentan y ven PoolClosedError
            self._wake_all(self._consumers)  # los workers ociosos ven "cerrado y sin trabajo" y salen
            self._stopper = asyncio.ensure_future(self._stop(drain, timeout))
        # shield: si cancelan a quien llama a shutdown, el cierre en curso no se aborta a medias
        await asyncio.shield(self._stopper)

    def metrics(self) -> dict[str, int]:
        return dict(self._stats)

    # ------------------------------------------------------------------ internos
    def _check_open(self) -> None:
        if self._closed:
            raise PoolClosedError("el pool está cerrado")

    def _enqueue(self, fn: Callable[..., Awaitable[Any]], args: tuple) -> asyncio.Future:
        future = asyncio.get_running_loop().create_future()
        self._pending.append(_Job(fn, args, future))
        self._wake_one(self._consumers)
        return future

    @staticmethod
    def _wake_one(waiters: deque[asyncio.Future]) -> None:
        while waiters:
            waiter = waiters.popleft()
            if not waiter.done():  # los cancelados se saltan
                waiter.set_result(None)
                return

    @staticmethod
    def _wake_all(waiters: deque[asyncio.Future]) -> None:
        while waiters:
            waiter = waiters.popleft()
            if not waiter.done():
                waiter.set_result(None)

    async def _suspend(self, waiters: deque[asyncio.Future]) -> None:
        """Se apunta al final de `waiters` y duerme hasta que alguien lo despierte."""
        waiter = asyncio.get_running_loop().create_future()
        waiters.append(waiter)
        try:
            await waiter
        except BaseException:
            waiter.cancel()
            with contextlib.suppress(ValueError):
                waiters.remove(waiter)
            if not waiter.cancelled():  # nos despertaron y nos cancelaron a la vez: cede el turno al siguiente
                self._wake_one(waiters)
            raise

    async def _worker_loop(self) -> None:
        while True:
            job = await self._next_job()
            if job is None:
                return
            await self._run(job)

    async def _next_job(self) -> _Job | None:
        while not self._pending:
            if self._closed:
                return None  # cerrado y sin trabajo: el worker termina
            await self._suspend(self._consumers)
        job = self._pending.popleft()
        self._wake_one(self._producers)  # se ha liberado un hueco en la cola
        return job

    async def _run(self, job: _Job) -> None:
        future = job.future
        if future.done():  # el llamador canceló el future mientras esperaba en la cola
            self._stats["cancelled"] += 1
            return
        inner: asyncio.Future | None = None
        try:
            inner = asyncio.ensure_future(job.fn(*job.args))
            result = await asyncio.wait_for(inner, self._task_timeout)
        except asyncio.CancelledError:  # cancelan al worker (shutdown): la tarea en vuelo se cancela con él
            future.cancel()
            self._stats["cancelled"] += 1
            raise
        except Exception as exc:  # noqa: BLE001 - cualquier fallo de la tarea llega al llamador
            if isinstance(exc, asyncio.TimeoutError) and inner is not None and inner.cancelled():
                # wait_for cancela `inner` al vencer; un TimeoutError propio de la tarea NO deja `inner` cancelado
                exc = TaskTimeoutError(f"la tarea superó task_timeout={self._task_timeout} s")
                self._stats["timed_out"] += 1
            else:
                self._stats["failed"] += 1
            if not future.done():
                future.set_exception(exc)
        else:
            self._stats["completed"] += 1
            if not future.done():
                future.set_result(result)

    async def _stop(self, drain: bool, timeout: float | None) -> None:
        if drain:
            # asyncio.wait NO cancela nada al vencer el plazo (a diferencia de wait_for sobre un gather)
            _, still_running = await asyncio.wait(self._workers, timeout=timeout)
            if not still_running:
                return
        self._cancel_everything()
        await asyncio.wait(self._workers)  # no retornamos hasta que todos los workers hayan terminado

    def _cancel_everything(self) -> None:
        while self._pending:
            job = self._pending.popleft()
            job.future.cancel()
            self._stats["cancelled"] += 1
        for worker in self._workers:
            worker.cancel()  # las tareas en vuelo se cancelan y se cuentan en `_run`
