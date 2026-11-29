import asyncio
import contextlib
import time

from _gym import SLOWDOWN, GymTestCase


async def within(aw, seconds=2.0, what="la operación"):
    """Espera `aw` como mucho `seconds` (escalado). Si se cuelga, falla con un mensaje claro en vez de bloquear."""
    task = asyncio.ensure_future(aw)
    done, _ = await asyncio.wait({task}, timeout=seconds * SLOWDOWN)
    if not done:
        task.cancel()
        raise AssertionError(
            f"{what} no terminó en {seconds * SLOWDOWN:.1f} s (¿deadlock, espera infinita o demasiado lento?)"
        )
    return task.result()


async def settle(turns=5):
    """Cede el control al bucle unas cuantas veces para que los workers avancen."""
    for _ in range(turns):
        await asyncio.sleep(0)


async def ok(value, delay=0.0):
    if delay:
        await asyncio.sleep(delay)
    return value


async def cleanup(pool):
    """Cierra el pool de un test sin enmascarar el fallo real si el shutdown del alumno tampoco funciona."""
    with contextlib.suppress(Exception):
        await within(pool.shutdown(drain=False), 2.0, "shutdown de limpieza")


class TestWorkerPool(GymTestCase):
    PROBLEM = "p31_async_worker_pool"

    async def test_01_ejemplos_del_enunciado(self):
        """El ejemplo del enunciado: 5 cuadrados, métricas y try_submit tras el cierre."""

        async def square(x):
            await asyncio.sleep(0)
            return x * x

        pool = self.m.WorkerPool(num_workers=2, queue_size=4)
        try:
            futs = [await within(pool.submit(square, i), 1.0, "submit") for i in range(5)]
            self.assertTrue(all(isinstance(f, asyncio.Future) for f in futs), "submit debe devolver un asyncio.Future")
            self.expect([await within(f) for f in futs], [0, 1, 4, 9, 16], tareas=5)
            await within(pool.shutdown(), 2.0, "shutdown")
            self.expect(pool.metrics(), {"completed": 5, "failed": 0, "timed_out": 0, "cancelled": 0})
            with self.assertRaises(self.m.PoolClosedError):
                pool.try_submit(square, 1)
        finally:
            await cleanup(pool)

    async def test_02_resultado_y_argumentos(self):
        """La tarea recibe los argumentos posicionales y el future devuelve su resultado."""

        async def add(a, b, c):
            return a + b + c

        pool = self.m.WorkerPool(2, 8)
        try:
            fut = await pool.submit(add, 1, 20, 300)
            self.expect(await within(fut), 321, args=(1, 20, 300))
            fut = pool.try_submit(add, 4, 5, 6)
            self.expect(await within(fut), 15, args=(4, 5, 6))
        finally:
            await cleanup(pool)

    async def test_03_excepcion_llega_al_llamador_y_el_worker_sigue(self):
        """Si una tarea lanza, el await del future la relanza y el worker atiende la siguiente."""
        boom = ValueError("boom")

        async def failing():
            raise boom

        pool = self.m.WorkerPool(1, 4)
        try:
            bad = await pool.submit(failing)
            good = await pool.submit(ok, "sigo vivo")
            with self.assertRaises(ValueError) as cm:
                await within(bad)
            self.assertIs(cm.exception, boom, "debe llegar la MISMA excepción que lanzó la tarea")
            self.expect(await within(good, 1.0, "la tarea posterior al fallo"), "sigo vivo")
            self.expect(pool.metrics(), {"completed": 1, "failed": 1, "timed_out": 0, "cancelled": 0})
        finally:
            await cleanup(pool)

    async def test_04_concurrencia_maxima_igual_a_num_workers(self):
        """Nunca más de num_workers tareas a la vez, y se llega a num_workers."""
        pool = self.m.WorkerPool(3, 20)
        gate, three = asyncio.Event(), asyncio.Event()
        state = {"running": 0, "peak": 0}

        async def job(i):
            state["running"] += 1
            state["peak"] = max(state["peak"], state["running"])
            if state["running"] >= 3:
                three.set()
            try:
                await gate.wait()
            finally:
                state["running"] -= 1
            return i

        try:
            futs = [await pool.submit(job, i) for i in range(8)]
            await within(three.wait(), 1.0, "que arranquen 3 tareas a la vez")
            await asyncio.sleep(0.03)  # margen para que una 4.ª tarea intente arrancar (no debe)
            self.assertEqual(state["running"], 3, "con 3 workers deben ejecutarse exactamente 3 tareas a la vez")
            gate.set()
            self.expect([await within(f) for f in futs], list(range(8)))
            self.assertEqual(state["peak"], 3, "el pico de concurrencia debe ser num_workers")
        finally:
            await cleanup(pool)

    async def test_05_orden_fifo(self):
        """Con un solo worker las tareas se ejecutan en el orden en que se enviaron."""
        pool = self.m.WorkerPool(1, 10)
        order = []

        async def job(i):
            order.append(i)
            await asyncio.sleep(0)

        try:
            futs = [await pool.submit(job, i) for i in range(9)]
            for f in futs:
                await within(f)
            self.expect(order, list(range(9)))
        finally:
            await cleanup(pool)

    async def test_06_try_submit_lanza_queue_full(self):
        """try_submit no espera: con la cola llena lanza QueueFullError y la tarea rechazada no se ejecuta."""
        pool = self.m.WorkerPool(1, 1)
        gate, started = asyncio.Event(), asyncio.Event()
        ran = []

        async def blocker():
            started.set()
            await gate.wait()
            ran.append("A")

        async def quick(name):
            ran.append(name)

        try:
            fa = await pool.submit(blocker)
            await within(started.wait(), 1.0, "que el worker empiece la tarea A")
            fb = pool.try_submit(quick, "B")  # hay hueco: A ya no está en la cola, la ejecuta el worker
            self.assertIsInstance(fb, asyncio.Future)
            with self.assertRaises(self.m.QueueFullError):
                pool.try_submit(quick, "C")
            gate.set()
            await within(fa)
            await within(fb)
            self.expect(ran, ["A", "B"], nota="C fue rechazada: no debe ejecutarse nunca")
            fd = pool.try_submit(quick, "D")  # vuelve a haber hueco
            await within(fd)
            self.expect(ran, ["A", "B", "D"])
        finally:
            await cleanup(pool)

    async def test_07_submit_hace_backpressure(self):
        """Con la cola llena submit se suspende hasta que un worker libera un hueco."""
        pool = self.m.WorkerPool(1, 1)
        gate, started = asyncio.Event(), asyncio.Event()

        async def blocker():
            started.set()
            await gate.wait()

        try:
            fa = await pool.submit(blocker)
            await within(started.wait(), 1.0, "que el worker empiece la tarea A")
            # queue_size=1 cuenta solo tareas ESPERANDO: A ya la ejecuta el worker, así que B cabe sin suspenderse
            task_b = asyncio.ensure_future(pool.submit(ok, "B"))
            await asyncio.sleep(0.03)
            self.assertTrue(task_b.done(), "B debe aceptarse sin esperar: la tarea en ejecución no ocupa hueco de cola")
            fb = task_b.result()
            # ahora la cola está llena: C debe quedarse suspendida
            task_c = asyncio.ensure_future(pool.submit(ok, "C"))
            await asyncio.sleep(0.05)
            self.assertFalse(task_c.done(), "con la cola llena, submit debe suspenderse (backpressure)")
            gate.set()
            fc = await within(task_c, 1.0, "submit de C tras liberarse un hueco")
            self.expect([await within(fb), await within(fc)], ["B", "C"])
            await within(fa)
        finally:
            await cleanup(pool)

    async def test_08_timeout_por_tarea(self):
        """Una tarea que supera task_timeout falla con TaskTimeoutError, se cancela y el worker sigue."""
        pool = self.m.WorkerPool(1, 4, task_timeout=0.03)
        seen = {"cancelled": False}

        async def slow():
            try:
                await asyncio.sleep(5)
            except asyncio.CancelledError:
                seen["cancelled"] = True
                raise

        try:
            f_slow = await pool.submit(slow)
            f_next = await pool.submit(ok, "después")
            t0 = time.perf_counter()
            with self.assertRaises(self.m.TaskTimeoutError):
                await within(f_slow, 1.5, "el timeout de la tarea lenta")
            self.assertLess(time.perf_counter() - t0, 1.0, "el timeout debe vencer a los task_timeout segundos, no esperar a la tarea")
            self.expect(await within(f_next, 1.0, "la tarea posterior al timeout"), "después")
            self.assertTrue(seen["cancelled"], "la tarea que vence el timeout debe cancelarse (recibir CancelledError)")
            self.expect(pool.metrics(), {"completed": 1, "failed": 0, "timed_out": 1, "cancelled": 0})
        finally:
            await cleanup(pool)

    async def test_09_el_timeout_cuenta_desde_que_empieza_la_tarea(self):
        """El tiempo en cola no cuenta para task_timeout: solo el de ejecución."""
        pool = self.m.WorkerPool(1, 4, task_timeout=0.12)
        try:
            f1 = await pool.submit(ok, "uno", 0.08)
            f2 = await pool.submit(ok, "dos", 0.08)  # espera ~0.08 en cola y ejecuta ~0.08: total > 0.12, pero su ejecución < 0.12
            self.expect(await within(f1), "uno")
            self.expect(await within(f2), "dos", nota="la espera en cola no debe contar como tiempo de ejecución")
            self.expect(pool.metrics()["timed_out"], 0)
        finally:
            await cleanup(pool)

    async def test_10_sin_timeout_por_defecto(self):
        """Con task_timeout=None las tareas pueden tardar lo que necesiten."""
        pool = self.m.WorkerPool(1, 2)
        try:
            self.expect(await within(await pool.submit(ok, "lenta", 0.06)), "lenta")
        finally:
            await cleanup(pool)

    async def test_11_shutdown_drain_termina_lo_encolado(self):
        """shutdown() espera a todas las tareas encoladas y rechaza las nuevas."""
        before = asyncio.all_tasks()
        pool = self.m.WorkerPool(1, 8)
        try:
            futs = [await pool.submit(ok, i, 0.005) for i in range(6)]
            await within(pool.shutdown(), 3.0, "shutdown(drain=True)")
            self.assertTrue(all(f.done() and not f.cancelled() for f in futs), "todas las tareas encoladas deben terminar")
            self.expect([f.result() for f in futs], list(range(6)))
            self.expect(pool.metrics()["completed"], 6)
            with self.assertRaises(self.m.PoolClosedError):
                await pool.submit(ok, 1)
            with self.assertRaises(self.m.PoolClosedError):
                pool.try_submit(ok, 1)
            leaked = asyncio.all_tasks() - before
            self.assertEqual(leaked, set(), "al retornar shutdown no debe quedar ninguna tarea asyncio del pool viva")
        finally:
            await cleanup(pool)

    async def test_12_shutdown_espera_a_las_tareas_en_vuelo(self):
        """Mientras hay tareas en vuelo shutdown no retorna, rechaza nuevas y entrega los resultados."""
        pool = self.m.WorkerPool(2, 4)
        gate = asyncio.Event()

        async def held(name):
            await gate.wait()
            return name

        try:
            fa = await pool.submit(held, "A")
            fb = await pool.submit(held, "B")
            fc = await pool.submit(held, "C")  # en cola
            await settle()
            closing = asyncio.ensure_future(pool.shutdown())
            await asyncio.sleep(0.03)
            self.assertFalse(closing.done(), "shutdown(drain=True) no puede retornar con tareas pendientes")
            with self.assertRaises(self.m.PoolClosedError):
                await pool.submit(held, "D")
            with self.assertRaises(self.m.PoolClosedError):
                pool.try_submit(held, "D")
            gate.set()
            await within(closing, 2.0, "shutdown tras liberar las tareas")
            self.expect([fa.result(), fb.result(), fc.result()], ["A", "B", "C"])
            self.expect(pool.metrics(), {"completed": 3, "failed": 0, "timed_out": 0, "cancelled": 0})
        finally:
            await cleanup(pool)

    async def test_13_shutdown_con_timeout_cancela_pendiente_y_en_vuelo(self):
        """Si vence el timeout de shutdown se cancela lo encolado y lo que se ejecuta, y retorna."""
        before = asyncio.all_tasks()
        pool = self.m.WorkerPool(1, 5)
        never = asyncio.Event()
        ran, seen = [], {"cancelled": False}

        async def stuck():
            ran.append("A")
            try:
                await never.wait()
            except asyncio.CancelledError:
                seen["cancelled"] = True
                raise

        async def queued(name):
            ran.append(name)

        try:
            fa = await pool.submit(stuck)
            fb = await pool.submit(queued, "B")
            fc = await pool.submit(queued, "C")
            await settle()
            t0 = time.perf_counter()
            await within(pool.shutdown(drain=True, timeout=0.05), 2.0, "shutdown con timeout")
            self.assertLess(time.perf_counter() - t0, 1.5)
            self.assertTrue(fa.cancelled(), "la tarea en vuelo debe quedar cancelada")
            self.assertTrue(fb.cancelled() and fc.cancelled(), "las tareas encoladas deben quedar canceladas")
            self.assertTrue(seen["cancelled"], "la tarea en vuelo debe recibir CancelledError")
            self.expect(ran, ["A"], nota="las encoladas canceladas no deben ejecutarse")
            self.expect(pool.metrics(), {"completed": 0, "failed": 0, "timed_out": 0, "cancelled": 3})
            self.assertEqual(asyncio.all_tasks() - before, set(), "no debe quedar ninguna tarea del pool viva")
        finally:
            await cleanup(pool)

    async def test_14_shutdown_sin_drain_cancela_todo_de_inmediato(self):
        """drain=False cancela lo en vuelo y lo encolado sin esperar."""
        pool = self.m.WorkerPool(2, 5)
        never = asyncio.Event()
        ran = []

        async def stuck(name):
            ran.append(name)
            await never.wait()

        try:
            futs = [await pool.submit(stuck, i) for i in range(5)]  # 2 en vuelo + 3 en cola
            await settle()
            t0 = time.perf_counter()
            await within(pool.shutdown(drain=False, timeout=30), 2.0, "shutdown(drain=False)")
            self.assertLess(time.perf_counter() - t0, 1.0, "drain=False no debe esperar (ni siquiera al timeout)")
            self.assertTrue(all(f.cancelled() for f in futs), "todos los futures deben quedar cancelados")
            self.expect(sorted(ran), [0, 1], nota="solo las 2 en vuelo llegaron a empezar")
            self.expect(pool.metrics()["cancelled"], 5)
        finally:
            await cleanup(pool)

    async def test_15_shutdown_es_idempotente(self):
        """Llamar a shutdown varias veces (también a la vez) no falla ni cambia las métricas."""
        pool = self.m.WorkerPool(1, 4)
        gate = asyncio.Event()

        async def held():
            await gate.wait()
            return "fin"

        try:
            fut = await pool.submit(held)
            await settle()
            s1 = asyncio.ensure_future(pool.shutdown())
            s2 = asyncio.ensure_future(pool.shutdown(drain=False))  # la primera llamada fijó el modo (drain=True)
            await asyncio.sleep(0.03)
            self.assertFalse(s1.done() or s2.done(), "ambas llamadas deben esperar al cierre en curso")
            gate.set()
            await within(s1, 2.0, "primer shutdown")
            await within(s2, 2.0, "segundo shutdown concurrente")
            self.expect(await within(fut), "fin", nota="la segunda llamada no debe cancelar lo que la primera esperaba")
            snapshot = pool.metrics()
            await within(pool.shutdown(), 1.0, "shutdown repetido")
            await within(pool.shutdown(drain=False), 1.0, "shutdown repetido sin drain")
            self.expect(pool.metrics(), snapshot)
            self.expect(snapshot, {"completed": 1, "failed": 0, "timed_out": 0, "cancelled": 0})
        finally:
            await cleanup(pool)

    async def test_16_shutdown_despierta_a_los_submit_suspendidos(self):
        """Un submit suspendido cuando se cierra el pool lanza PoolClosedError y su tarea nunca se ejecuta."""
        pool = self.m.WorkerPool(1, 1)
        gate, started = asyncio.Event(), asyncio.Event()
        ran = []

        async def blocker():
            started.set()
            await gate.wait()
            ran.append("A")

        async def tagged(name):
            ran.append(name)

        try:
            fa = await pool.submit(blocker)
            await within(started.wait(), 1.0, "que el worker empiece A")
            fb = await pool.submit(tagged, "B")  # llena la cola
            producer = asyncio.ensure_future(pool.submit(tagged, "P"))
            await asyncio.sleep(0.03)
            self.assertFalse(producer.done(), "P debe estar suspendido: la cola está llena")
            closing = asyncio.ensure_future(pool.shutdown())
            with self.assertRaises(self.m.PoolClosedError):
                await within(producer, 1.0, "que el submit suspendido se entere del cierre")
            gate.set()
            await within(closing, 2.0, "shutdown")
            await within(fa)
            await within(fb)
            self.expect(ran, ["A", "B"], nota="la tarea P no fue aceptada: no debe ejecutarse")
        finally:
            await cleanup(pool)

    async def test_17_cancelar_el_future_en_cola_evita_ejecutarla(self):
        """Si el llamador cancela el future de una tarea aún en cola, nadie la ejecuta (y no rompe al worker)."""
        pool = self.m.WorkerPool(1, 4)
        gate, started = asyncio.Event(), asyncio.Event()
        ran = []

        async def blocker():
            started.set()
            await gate.wait()
            ran.append("A")

        async def tagged(name):
            ran.append(name)

        try:
            fa = await pool.submit(blocker)
            await within(started.wait(), 1.0, "que el worker empiece A")
            fb = await pool.submit(tagged, "B")
            fc = await pool.submit(tagged, "C")
            self.assertTrue(fb.cancel())
            gate.set()
            await within(fa)
            await within(fc, 1.0, "la tarea C tras la cancelada")
            await within(pool.shutdown(), 2.0, "shutdown")
            self.expect(ran, ["A", "C"], nota="B se canceló antes de empezar")
            self.expect(pool.metrics(), {"completed": 2, "failed": 0, "timed_out": 0, "cancelled": 1})
        finally:
            await cleanup(pool)

    async def test_18_cancelar_un_submit_suspendido_no_rompe_el_pool(self):
        """Cancelar la tarea de un productor suspendido no pierde el turno de los demás productores."""
        pool = self.m.WorkerPool(1, 1)
        gate, started = asyncio.Event(), asyncio.Event()

        async def blocker():
            started.set()
            await gate.wait()

        try:
            fa = await pool.submit(blocker)
            await within(started.wait(), 1.0, "que el worker empiece A")
            fb = await pool.submit(ok, "B")
            p1 = asyncio.ensure_future(pool.submit(ok, "P1"))
            p2 = asyncio.ensure_future(pool.submit(ok, "P2"))
            await asyncio.sleep(0.03)
            p1.cancel()
            await settle()
            self.assertTrue(p1.cancelled())
            self.assertFalse(p2.done(), "P2 sigue esperando hueco")
            gate.set()
            f2 = await within(p2, 1.5, "que P2 consiga hueco tras cancelar P1")
            self.expect([await within(fb), await within(f2)], ["B", "P2"])
            await within(fa)
            self.expect(pool.metrics()["completed"], 3)
        finally:
            await cleanup(pool)

    async def test_19_metricas_son_una_copia_y_cuentan_cada_tarea_una_vez(self):
        """metrics() distingue completed/failed/timed_out y devuelve una copia."""

        async def failing():
            raise RuntimeError("x")

        async def slow():
            await asyncio.sleep(5)

        pool = self.m.WorkerPool(1, 8, task_timeout=0.03)
        try:
            f_ok = await pool.submit(ok, 1)
            f_bad = await pool.submit(failing)
            f_slow = await pool.submit(slow)
            await within(f_ok)
            with self.assertRaises(RuntimeError):
                await within(f_bad)
            with self.assertRaises(self.m.TaskTimeoutError):
                await within(f_slow, 1.5, "el timeout")
            snap = pool.metrics()
            self.expect(snap, {"completed": 1, "failed": 1, "timed_out": 1, "cancelled": 0})
            snap["completed"] = 999
            self.expect(pool.metrics()["completed"], 1, nota="metrics() debe devolver una copia")
        finally:
            await cleanup(pool)

    async def test_20_validacion_de_parametros(self):
        """Parámetros inválidos lanzan ValueError."""
        with self.assertRaises(ValueError):
            self.m.WorkerPool(0, 1)
        with self.assertRaises(ValueError):
            self.m.WorkerPool(1, 0)
        with self.assertRaises(ValueError):
            self.m.WorkerPool(1, 1, task_timeout=0)
        with self.assertRaises(ValueError):
            self.m.WorkerPool(1, 1, task_timeout=-1.0)
        pool = self.m.WorkerPool(1, 1, task_timeout=None)  # válido
        await cleanup(pool)

    async def test_99_rendimiento(self):
        """20 000 tareas por un productor y 1 500 productores concurrentes: O(1) por tarea."""

        async def noop(i):
            return i

        pool = self.m.WorkerPool(8, 64)
        try:
            t0 = time.perf_counter()
            futs = []
            for i in range(20_000):
                futs.append(await pool.submit(noop, i))
            results = await within(asyncio.gather(*futs), 5.0, "20 000 tareas")
            self.assertEqual(results[:3] + results[-1:], [0, 1, 2, 19_999])
            self.assertLess(time.perf_counter() - t0, 3.0 * SLOWDOWN, "20 000 tareas tardaron demasiado")
        finally:
            await cleanup(pool)

        pool = self.m.WorkerPool(2, 4)
        try:
            with self.time_limit(2.0, "1 500 productores concurrentes sobre una cola de 4"):
                futs = await within(
                    asyncio.gather(*(pool.submit(noop, i) for i in range(1_500))), 4.0,
                    "1 500 productores concurrentes (¿despiertas a todos a la vez en cada hueco?)",
                )
                results = await within(asyncio.gather(*futs), 4.0, "resultados de los 1 500 productores")
            self.assertEqual(sorted(results), list(range(1_500)))
            await within(pool.shutdown(), 2.0, "shutdown final")
            self.expect(pool.metrics()["completed"], 1_500)
        finally:
            await cleanup(pool)
