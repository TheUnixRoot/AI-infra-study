import random
import sys
import threading

from _gym import FakeClock, GymTestCase, requires_threads


def hammer(fn, threads: int, attempts: int) -> list:
    """Lanza `threads` hilos que llaman `attempts` veces a `fn(thread_id, i)`; devuelve la lista de resultados por hilo.

    Arranque sincronizado (Barrier) e intervalo de cambio de hilo mínimo para provocar carreras si falta el lock.
    """
    barrier = threading.Barrier(threads)
    results: list = [None] * threads
    errors: list = []

    def worker(tid: int) -> None:
        try:
            out = []
            barrier.wait()
            for i in range(attempts):
                out.append(fn(tid, i))
            results[tid] = out
        except BaseException as exc:  # noqa: BLE001 - lo reenviamos al hilo principal
            errors.append(exc)

    old = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        pool = [threading.Thread(target=worker, args=(t,)) for t in range(threads)]
        for th in pool:
            th.start()
        for th in pool:
            th.join(timeout=60)
    finally:
        sys.setswitchinterval(old)
    if errors:
        raise errors[0]
    return results


class TestRateLimiter(GymTestCase):
    PROBLEM = "p26_rate_limiter"

    # ------------------------------------------------------------------ ejemplos y TokenBucket
    def test_01_ejemplos_del_enunciado(self):
        """Los ejemplos del enunciado (token bucket y ventana deslizante)."""
        clock = FakeClock()
        tb = self.m.TokenBucket(rate=2, capacity=4, time_fn=clock)
        self.expect([tb.try_acquire() for _ in range(5)], [True, True, True, True, False])
        self.expect(tb.retry_after(), 0.5)
        clock.advance(0.25)
        self.expect(tb.try_acquire(), False)
        clock.advance(0.25)
        self.expect(tb.try_acquire(), True)
        self.expect(tb.retry_after(3), 1.5)

        clock = FakeClock()
        sw = self.m.SlidingWindowLimiter(limit=2, window=10, time_fn=clock)
        self.expect(sw.allow("a"), True)
        clock.advance(1)
        self.expect(sw.allow("a"), True)
        clock.advance(8.5)
        self.expect(sw.allow("a"), False)
        self.expect(sw.allow("b"), True)
        clock.advance(0.5)
        self.expect(sw.allow("a"), True)

    def test_02_token_bucket_rafaga_inicial_y_recarga_fraccional(self):
        """El cubo nace lleno, admite la ráfaga y recarga de forma fraccional."""
        clock = FakeClock()
        tb = self.m.TokenBucket(rate=1, capacity=5, time_fn=clock)
        self.expect([tb.try_acquire() for _ in range(6)], [True] * 5 + [False])
        clock.advance(0.5)
        self.expect(tb.try_acquire(), False)  # 0.5 fichas: no basta y no se pierde nada
        clock.advance(0.5)
        self.expect(tb.try_acquire(), True)  # 0.5 + 0.5 = 1.0
        self.expect(tb.try_acquire(), False)
        clock.advance(2.75)
        self.expect(tb.try_acquire(2), True)  # 2.75 fichas -> quedan 0.75
        self.expect(tb.try_acquire(), False)
        clock.advance(0.25)
        self.expect(tb.try_acquire(), True)  # 0.75 + 0.25

    def test_03_token_bucket_peticion_fallida_no_consume(self):
        """Una petición que no cabe (`False`) no consume ninguna ficha."""
        clock = FakeClock()
        tb = self.m.TokenBucket(rate=1, capacity=4, time_fn=clock)
        self.expect(tb.try_acquire(3), True)  # quedan 1
        self.expect(tb.try_acquire(2), False)
        self.expect(tb.try_acquire(2), False)
        self.expect(tb.try_acquire(1), True)  # la ficha restante seguía ahí
        self.expect(tb.try_acquire(0.5), False)
        clock.advance(0.5)
        self.expect(tb.try_acquire(0.5), True)  # tokens fraccionales

    def test_04_token_bucket_tope_de_capacidad(self):
        """Tras mucho tiempo inactivo solo se acumulan `capacity` fichas."""
        clock = FakeClock(100.0)
        tb = self.m.TokenBucket(rate=8, capacity=3, time_fn=clock)
        self.expect([tb.try_acquire() for _ in range(3)], [True, True, True])
        clock.advance(1_000_000)
        self.expect([tb.try_acquire() for _ in range(4)], [True, True, True, False])
        # recarga parcial por debajo del tope y luego exceso: sigue sin pasar de capacity
        clock.advance(0.125)  # 1 ficha
        self.expect(tb.try_acquire(), True)
        clock.advance(50)
        self.expect(tb.try_acquire(3), True)
        self.expect(tb.try_acquire(), False)

    def test_05_token_bucket_tokens_mayores_que_la_capacidad(self):
        """tokens > capacity (o tokens <= 0) lanza ValueError en try_acquire y retry_after."""
        tb = self.m.TokenBucket(rate=1, capacity=4, time_fn=FakeClock())
        for bad in (4.5, 5, 100, 0, -1):
            with self.assertRaises(ValueError, msg=f"try_acquire({bad}) debería lanzar ValueError"):
                tb.try_acquire(bad)
            with self.assertRaises(ValueError, msg=f"retry_after({bad}) debería lanzar ValueError"):
                tb.retry_after(bad)
        self.expect(tb.try_acquire(4), True)  # tokens == capacity sí es válido

    def test_06_token_bucket_retry_after(self):
        """retry_after: 0.0 si ya hay fichas, déficit/rate si no, y no consume."""
        clock = FakeClock()
        tb = self.m.TokenBucket(rate=4, capacity=8, time_fn=clock)
        self.expect(tb.retry_after(8), 0.0)
        self.expect(tb.try_acquire(8), True)
        self.expect(tb.retry_after(1), 0.25)
        self.expect(tb.retry_after(3), 0.75)
        self.expect(tb.retry_after(3), 0.75)  # idempotente: no consume ni avanza nada
        clock.advance(0.5)  # 2 fichas
        self.expect(tb.retry_after(1), 0.0)
        self.expect(tb.retry_after(2), 0.0)
        self.expect(tb.retry_after(5), 0.75)  # faltan 3 fichas
        self.assertIsInstance(tb.retry_after(5), float)
        # coherencia: esperar exactamente retry_after basta; esperar un poco menos, no
        wait = tb.retry_after(5)
        clock.advance(wait * 0.5)
        self.expect(tb.try_acquire(5), False)
        clock.advance(wait * 0.5)
        self.expect(tb.try_acquire(5), True)

    def test_07_token_bucket_el_reloj_no_retrocede(self):
        """Si el reloj retrocede no se recarga ni se pierde la referencia: el intervalo no se cuenta dos veces."""
        clock = FakeClock(10.0)
        tb = self.m.TokenBucket(rate=2, capacity=4, time_fn=clock)
        self.expect(tb.try_acquire(4), True)
        clock.t = 5.0  # retrocede 5 s
        self.expect(tb.try_acquire(), False)
        clock.t = 10.0  # vuelve al instante de la última marca: no ha pasado tiempo real
        self.expect(tb.try_acquire(), False)
        clock.t = 10.5  # 0.5 s desde la marca (10.0): 1 ficha. Si la marca hubiera retrocedido a 5.0 serían 4.
        self.expect(tb.try_acquire(), True)
        self.expect(tb.try_acquire(), False)

    def test_08_validacion_de_parametros_del_token_bucket(self):
        """rate o capacity <= 0 (o NaN) lanzan ValueError."""
        for rate, cap in ((0, 1), (-1, 1), (1, 0), (1, -5), (float("nan"), 1), (1, float("nan"))):
            with self.assertRaises(ValueError, msg=f"TokenBucket(rate={rate}, capacity={cap}) debería lanzar ValueError"):
                self.m.TokenBucket(rate, cap, time_fn=FakeClock())

    def test_09_reloj_por_defecto_monotonic(self):
        """Sin time_fn funciona con el reloj real (rate bajísimo: solo se admite la ráfaga)."""
        tb = self.m.TokenBucket(rate=0.001, capacity=2)
        self.expect([tb.try_acquire() for _ in range(3)], [True, True, False])
        sw = self.m.SlidingWindowLimiter(limit=2, window=3600)
        self.expect([sw.allow("k") for _ in range(3)], [True, True, False])

    # ------------------------------------------------------------------ SlidingWindowLimiter
    def test_10_ventana_limite_y_borde_exacto(self):
        """La ventana admite `limit` y libera cada petición exactamente en t + window."""
        clock = FakeClock()
        sw = self.m.SlidingWindowLimiter(limit=3, window=10, time_fn=clock)
        for t in (0, 2, 4):
            clock.t = t
            self.expect(sw.allow("a"), True, t=t)
        clock.t = 9.75
        self.expect(sw.allow("a"), False)
        clock.t = 10  # justo en el borde: la de t=0 ya no cuenta
        self.expect(sw.allow("a"), True)
        clock.t = 11.5
        self.expect(sw.allow("a"), False)  # vivas: 2, 4, 10
        clock.t = 12  # la de t=2 sale exactamente ahora
        self.expect(sw.allow("a"), True)
        clock.t = 13.99
        self.expect(sw.allow("a"), False)  # vivas: 4, 10, 12
        clock.t = 14
        self.expect(sw.allow("a"), True)

    def test_11_ventana_claves_independientes_y_rechazos_no_cuentan(self):
        """Las claves no se afectan entre sí y las peticiones rechazadas no se registran."""
        clock = FakeClock()
        sw = self.m.SlidingWindowLimiter(limit=1, window=10, time_fn=clock)
        self.expect(sw.allow("a"), True)
        self.expect(sw.allow("b"), True)
        self.expect(sw.allow(("tupla", 1)), True)  # cualquier hashable
        self.expect(sw.allow("a"), False)
        clock.advance(5)
        self.expect(sw.allow("a"), False)  # este rechazo (t=5) no debe alargar la espera
        clock.advance(5)
        self.expect(sw.allow("a"), True)  # t=10: solo cuenta la admitida de t=0
        self.expect(sw.allow("b"), True)

    def test_12_ventana_el_reloj_no_retrocede(self):
        """Si el reloj retrocede, la ventana usa el mayor instante visto (nada caduca ni se desordena)."""
        clock = FakeClock(100.0)
        sw = self.m.SlidingWindowLimiter(limit=2, window=10, time_fn=clock)
        self.expect(sw.allow("a"), True)
        clock.advance(1)
        self.expect(sw.allow("a"), True)  # t=101
        clock.t = 50.0
        self.expect(sw.allow("a"), False)
        self.expect(sw.allow("zzz"), True)  # otra clave, mismo reloj roto
        clock.t = 105.0
        self.expect(sw.allow("a"), False)  # sigue dentro de la ventana
        clock.t = 110.0
        self.expect(sw.allow("a"), True)  # la de t=100 sale en 110
        clock.t = 110.5
        self.expect(sw.allow("a"), False)  # vivas: 101 y 110

    def test_13_validacion_de_parametros_de_la_ventana(self):
        """limit < 1, no entero, o window <= 0 lanzan ValueError."""
        for limit, window in ((0, 1), (-3, 1), (1.5, 1), (2, 0), (2, -1), (2, float("nan"))):
            with self.assertRaises(ValueError, msg=f"SlidingWindowLimiter(limit={limit}, window={window}) debería fallar"):
                self.m.SlidingWindowLimiter(limit, window, time_fn=FakeClock())

    def test_14_ventana_equivale_a_un_modelo_ingenuo(self):
        """5 000 operaciones aleatorias (semilla fija) coinciden con un modelo ingenuo de listas."""
        rng = random.Random(26)
        clock = FakeClock()
        limit, window = 3, 5.0
        sw = self.m.SlidingWindowLimiter(limit=limit, window=window, time_fn=clock)
        model: dict[int, list[float]] = {}
        for step in range(5000):
            clock.advance(rng.choice((0, 0, 0.25, 0.5, 1, 2.75)))
            key = rng.randrange(12)
            alive = [t for t in model.get(key, []) if clock.t - t < window]
            expected = len(alive) < limit
            if expected:
                alive.append(clock.t)
            model[key] = alive
            got = sw.allow(key)
            if got != expected:
                self.fail(f"operación {step}: allow({key}) en t={clock.t} devolvió {got}, esperado {expected}")

    def test_15_ventana_limpieza_explicita(self):
        """cleanup() elimina las claves caducadas, devuelve cuántas y len() lo refleja."""
        clock = FakeClock()
        sw = self.m.SlidingWindowLimiter(limit=2, window=10, time_fn=clock)
        for k in range(5):
            sw.allow(f"early-{k}")
        clock.advance(6)
        sw.allow("late")
        self.expect(len(sw), 6)
        clock.advance(3.5)  # t=9.5: nada ha caducado todavía
        self.expect(sw.cleanup(), 0)
        self.expect(len(sw), 6)
        clock.advance(0.5)  # t=10: las 5 «early» caducan justo ahora
        self.expect(sw.cleanup(), 5)
        self.expect(len(sw), 1)
        clock.advance(6)  # t=16: «late» (t=6) caduca en 16
        self.expect(sw.cleanup(), 1)
        self.expect(len(sw), 0)
        self.expect(sw.cleanup(), 0)
        self.expect(sw.allow("early-0"), True)  # una clave barrida vuelve a empezar de cero
        self.expect(len(sw), 1)

    def test_16_ventana_limpieza_automatica(self):
        """allow() barre solo las claves inactivas (sin llamar a cleanup): no hay fuga de memoria."""
        clock = FakeClock()
        sw = self.m.SlidingWindowLimiter(limit=5, window=10, time_fn=clock)
        for k in range(1000):
            sw.allow(f"ip-{k}")
        self.expect(len(sw), 1000)
        clock.advance(20)  # dos ventanas después
        sw.allow("recien-llegada")
        self.expect(len(sw), 1)

    @requires_threads
    def test_17_hilos_token_bucket(self):
        """Con rate≈0 y capacity 1000, 8 hilos × 500 intentos admiten exactamente 1000."""
        bucket = self.m.TokenBucket(rate=1e-9, capacity=1000)
        results = hammer(lambda tid, i: bucket.try_acquire(), threads=8, attempts=500)
        admitted = sum(sum(r) for r in results)
        self.assertEqual(admitted, 1000, f"se admitieron {admitted} peticiones; debían ser exactamente 1000")
        self.assertFalse(bucket.try_acquire(), "el cubo debería estar vacío")

    @requires_threads
    def test_18_hilos_ventana_deslizante(self):
        """8 hilos × 500 intentos sobre 4 claves con limit=100: cada clave admite exactamente 100."""
        sw = self.m.SlidingWindowLimiter(limit=100, window=3600)

        def attempt(tid, i):
            key = f"k{(tid + i) % 4}"
            return key, sw.allow(key)

        results = hammer(attempt, threads=8, attempts=500)
        per_key: dict[str, int] = {}
        for out in results:
            for key, ok in out:
                per_key[key] = per_key.get(key, 0) + int(ok)
        self.assertEqual(per_key, {f"k{j}": 100 for j in range(4)}, "cada clave debe admitir exactamente 100")
        self.assertEqual(len(sw), 4)

    def test_99_rendimiento(self):
        """200 000 peticiones sobre una clave con ventana llena y 100 000 claves efímeras: O(1) amortizado."""
        clock = FakeClock()
        sw = self.m.SlidingWindowLimiter(limit=2000, window=1000, time_fn=clock)
        admitted = 0
        with self.time_limit(1.5, "100 000 allow() con 2 000 timestamps vivos"):
            for _ in range(100_000):
                clock.advance(0.5)  # 2 peticiones/s: 2 000 vivas en régimen estacionario, todas admitidas
                admitted += sw.allow("hot")
        self.expect(admitted, 100_000)

        clock = FakeClock()
        sw = self.m.SlidingWindowLimiter(limit=1, window=500, time_fn=clock)
        with self.time_limit(1.5, "100 000 claves distintas (hay que limpiar sin recorrerlas todas en cada petición)"):
            for i in range(100_000):
                clock.advance(1)
                sw.allow(i)
        self.assertLessEqual(len(sw), 1100, "las claves caducadas no se están limpiando (fuga de memoria)")

        clock = FakeClock()
        tb = self.m.TokenBucket(rate=1000, capacity=100, time_fn=clock)
        with self.time_limit(1.0, "100 000 try_acquire()"):
            for _ in range(100_000):
                clock.advance(0.001)
                tb.try_acquire()
