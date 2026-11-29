import random
import threading
import time

from _gym import FakeClock, GymTestCase, requires_threads


class Boom(Exception):
    """Error transitorio de prueba."""


class Fatal(Exception):
    """Error no reintentable de prueba."""


def expected_delays(seed, base, cap, n):
    rng = random.Random(seed)
    return [rng.uniform(0, min(cap, base * 2 ** k)) for k in range(n)]


class Flaky:
    """Falla las primeras `fails` llamadas con `exc` y luego devuelve `value`."""

    def __init__(self, fails, exc=Boom, value="ok"):
        self.fails, self.exc, self.value, self.calls = fails, exc, value, 0

    def __call__(self, *args, **kwargs):
        self.calls += 1
        if self.calls <= self.fails:
            raise self.exc(f"fallo {self.calls}")
        return self.value


class TestRetryCircuitBreaker(GymTestCase):
    PROBLEM = "p35_retry_circuit_breaker"

    def breaker(self, threshold=3, timeout=30.0):
        clock = FakeClock(1000.0)
        return self.m.CircuitBreaker(threshold, timeout, clock=clock), clock

    def fail_with(self, cb, exc=Boom):
        def bad():
            raise exc("x")
        with self.assertRaises(exc):
            cb.call(bad)

    def test_01_full_jitter_formula(self):
        """full_jitter_delay = rng.uniform(0, min(cap, base * 2**k)), una llamada a uniform por espera."""
        for seed, base, cap in [(1, 0.1, 10.0), (7, 0.1, 1.0), (42, 0.5, 4.0)]:
            rng = random.Random(seed)
            got = [self.m.full_jitter_delay(k, base, cap, rng) for k in range(12)]
            self.expect(got, expected_delays(seed, base, cap, 12), seed=seed, base=base, cap=cap)
        rng = random.Random(3)
        for k in range(30):
            d = self.m.full_jitter_delay(k, 0.2, 5.0, rng)
            self.assertTrue(0 <= d <= min(5.0, 0.2 * 2 ** k), f"k={k}: {d} fuera de [0, min(cap, base*2^k)]")

    def test_02_retry_exito_a_la_primera(self):
        """Si la primera llamada va bien, devuelve el resultado sin dormir."""
        slept = []
        fn = Flaky(0, value=123)
        self.expect(self.m.retry(fn, rng=random.Random(0), sleep=slept.append), 123)
        self.expect((fn.calls, slept), (1, []), detalle="(llamadas, esperas)")

    def test_03_retry_ejemplo_del_enunciado(self):
        """Falla 2 veces y luego funciona: 3 llamadas y 2 esperas con full jitter."""
        slept = []
        fn = Flaky(2)
        res = self.m.retry(fn, max_attempts=5, base=0.1, cap=1.0, rng=random.Random(1), sleep=slept.append)
        self.expect((res, fn.calls), ("ok", 3), detalle="(resultado, llamadas)")
        self.expect(slept, expected_delays(1, 0.1, 1.0, 2), detalle="esperas")

    def test_04_retry_agota_los_intentos(self):
        """Tras max_attempts fallos: RetryError(attempts, last_exception) encadenada y sin dormir tras el último."""
        slept = []
        fn = Flaky(100)
        with self.assertRaises(self.m.RetryError) as ctx:
            self.m.retry(fn, max_attempts=4, base=0.5, cap=2.0, rng=random.Random(9), sleep=slept.append)
        err = ctx.exception
        self.expect((err.attempts, fn.calls), (4, 4), detalle="(attempts, llamadas)")
        self.assertIsInstance(err.last_exception, Boom)
        self.assertEqual(str(err.last_exception), "fallo 4", "last_exception debe ser el ÚLTIMO error")
        self.assertIs(err.__cause__, err.last_exception, "usa `raise RetryError(...) from last_exception`")
        self.expect(slept, expected_delays(9, 0.5, 2.0, 3), detalle="esperas (3, no 4)")
        fn = Flaky(100)
        with self.assertRaises(self.m.RetryError):
            self.m.retry(fn, max_attempts=1, rng=random.Random(0), sleep=slept.append)
        self.expect(fn.calls, 1, detalle="max_attempts=1: una sola llamada")

    def test_05_retry_no_reintenta_lo_que_no_esta_en_retry_on(self):
        """Una excepción fuera de retry_on se propaga tal cual y de inmediato."""
        slept = []
        fn = Flaky(1, exc=Fatal)
        with self.assertRaises(Fatal):
            self.m.retry(fn, retry_on=(Boom, TimeoutError), rng=random.Random(0), sleep=slept.append)
        self.expect((fn.calls, slept), (1, []), detalle="(llamadas, esperas)")
        fn = Flaky(2, exc=TimeoutError)
        self.expect(self.m.retry(fn, retry_on=(Boom, TimeoutError), rng=random.Random(0), sleep=slept.append), "ok")

    def test_06_retry_validacion(self):
        """max_attempts inválido o base/cap incoherentes lanzan ValueError."""
        for kw in [dict(max_attempts=0), dict(max_attempts=True), dict(max_attempts=2.0), dict(base=0),
                   dict(base=-1.0), dict(base=2.0, cap=1.0)]:
            with self.assertRaises(ValueError, msg=f"retry(..., {kw}) debería lanzar ValueError"):
                self.m.retry(Flaky(0), sleep=lambda s: None, **kw)

    def test_07_breaker_validacion(self):
        """failure_threshold o recovery_timeout inválidos lanzan ValueError; empieza cerrado."""
        for args in [(0, 10), (True, 10), (1.5, 10), (3, 0), (3, -1)]:
            with self.assertRaises(ValueError, msg=f"CircuitBreaker{args} debería lanzar ValueError"):
                self.m.CircuitBreaker(*args, clock=FakeClock())
        cb, _ = self.breaker()
        self.expect(cb.state, "closed")

    def test_08_se_abre_tras_n_fallos_consecutivos(self):
        """Abre al llegar al umbral de fallos CONSECUTIVOS; un éxito reinicia la cuenta; relanza el error original."""
        cb, _ = self.breaker(threshold=3)
        self.fail_with(cb)
        self.fail_with(cb)
        self.expect(cb.call(lambda: "ok"), "ok")
        self.fail_with(cb)
        self.fail_with(cb)
        self.expect(cb.state, "closed", detalle="2 fallos tras un éxito no abren con umbral 3")
        err = Boom("el original")

        def bad():
            raise err
        with self.assertRaises(Boom) as ctx:
            cb.call(bad)
        self.assertIs(ctx.exception, err, "relanza la misma excepción de fn")
        self.expect(cb.state, "open")

    def test_09_abierto_no_llama_a_fn(self):
        """Con el circuito abierto, call lanza CircuitOpenError sin ejecutar la función."""
        cb, clock = self.breaker(threshold=1, timeout=30)
        self.fail_with(cb)
        fn = Flaky(0)
        for _ in range(5):
            clock.advance(5.9)
            with self.assertRaises(self.m.CircuitOpenError):
                cb.call(fn)
        self.expect((fn.calls, cb.state), (0, "open"), detalle="(llamadas a fn, estado) a los 29.5 s")

    def test_10_half_open_exito_y_fallo(self):
        """A los recovery_timeout s pasa a half_open; la prueba buena cierra, la mala reabre con ventana nueva."""
        cb, clock = self.breaker(threshold=2, timeout=30)
        self.fail_with(cb)
        self.fail_with(cb)
        clock.advance(29.999)
        self.expect(cb.state, "open", t="29.999 s")
        clock.advance(0.001)
        self.expect(cb.state, "half_open", t="30 s exactos")
        self.fail_with(cb)  # la prueba falla
        self.expect(cb.state, "open", detalle="tras fallar la prueba")
        clock.advance(29)
        self.expect(cb.state, "open", detalle="ventana nueva: 29 s después del fallo de la prueba")
        clock.advance(1)
        self.expect(cb.state, "half_open")
        self.expect(cb.call(lambda x, y=0: x + y, 2, y=3), 5, detalle="pasa args y kwargs")
        self.expect(cb.state, "closed", detalle="tras una prueba buena")
        self.fail_with(cb)
        self.expect(cb.state, "closed", detalle="al cerrar, el contador de fallos vuelve a 0 (umbral 2)")

    def test_11_una_sola_prueba_a_la_vez(self):
        """En half_open solo pasa una llamada: otra llamada (anidada) durante la prueba recibe CircuitOpenError, sin deadlock."""
        cb, clock = self.breaker(threshold=1, timeout=10)
        self.fail_with(cb)
        clock.advance(10)
        seen = {}

        def probe():
            try:
                cb.call(lambda: "anidada")
                seen["nested"] = "ejecutada"
            except self.m.CircuitOpenError:
                seen["nested"] = "rechazada"
            return "prueba ok"
        self.expect(cb.call(probe), "prueba ok")
        self.expect(seen.get("nested"), "rechazada", detalle="llamada anidada durante la prueba")
        self.expect(cb.state, "closed")
        self.expect(cb.call(lambda: 7), 7, detalle="después de cerrar, las llamadas pasan")

    def test_12_retry_con_breaker_falla_rapido(self):
        """retry + breaker: al abrirse el circuito, CircuitOpenError se propaga sin envolver ni reintentar."""
        cb, clock = self.breaker(threshold=3, timeout=60)
        slept = []

        def sleep(s):
            slept.append(s)
            clock.advance(s)
        fn = Flaky(100)
        with self.assertRaises(self.m.CircuitOpenError):
            self.m.retry(fn, max_attempts=6, base=0.1, cap=1.0, rng=random.Random(5), sleep=sleep, breaker=cb)
        self.expect((fn.calls, len(slept)), (3, 3), detalle="(llamadas a fn, esperas): 3 fallos abren y el 4.º intento falla rápido")
        clock.advance(60)
        fn2 = Flaky(0, value="recuperado")
        self.expect(self.m.retry(fn2, rng=random.Random(5), sleep=sleep, breaker=cb), "recuperado")
        self.expect(cb.state, "closed")

    @requires_threads
    def test_13_hilos_una_sola_prueba(self):
        """(Local, hilos) 8 hilos a la vez en half_open: exactamente 1 ejecuta la prueba."""
        cb, clock = self.breaker(threshold=1, timeout=5)
        self.fail_with(cb)
        clock.advance(5)
        ran, rejected, lock = [], [], threading.Lock()
        barrier = threading.Barrier(8)

        def slow():
            time.sleep(0.15)
            with lock:
                ran.append(1)

        def worker():
            barrier.wait()
            try:
                cb.call(slow)
            except self.m.CircuitOpenError:
                with lock:
                    rejected.append(1)
        threads = [threading.Thread(target=worker) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(5)
        self.expect((len(ran), len(rejected)), (1, 7), detalle="(pruebas ejecutadas, rechazadas)")
        self.expect(cb.state, "closed")

    @requires_threads
    def test_14_hilos_no_bloquea_mientras_ejecuta_fn(self):
        """(Local, hilos) una fn lenta en un hilo no bloquea las llamadas de otros hilos (no se mantiene el lock)."""
        cb, _ = self.breaker()
        started = threading.Event()

        def slow():
            started.set()
            time.sleep(0.4)
        t = threading.Thread(target=cb.call, args=(slow,))
        t.start()
        self.assertTrue(started.wait(2))
        t0 = time.perf_counter()
        self.expect(cb.call(lambda: "rápida"), "rápida")
        elapsed = time.perf_counter() - t0
        t.join(2)
        self.assertLess(elapsed, 0.2, f"la llamada rápida esperó {elapsed:.2f}s: ¿mantienes el lock durante fn?")

    @requires_threads
    def test_15_hilos_cuenta_de_fallos(self):
        """(Local, hilos) 8 hilos fallando a la vez: el circuito se abre y ningún fallo se pierde por carreras."""
        cb, _ = self.breaker(threshold=400, timeout=60)

        def worker():
            for _ in range(50):
                try:
                    cb.call(Flaky(1))
                except (Boom, self.m.CircuitOpenError):
                    pass
        threads = [threading.Thread(target=worker) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(5)
        self.expect(cb.state, "open", detalle="400 fallos con umbral 400")

    def test_99_rendimiento(self):
        """100 000 llamadas con breaker y retry: O(1) por llamada."""
        cb, clock = self.breaker(threshold=5, timeout=1)
        ok = lambda: 1  # noqa: E731
        rng = random.Random(0)
        with self.time_limit(2.0, "100 000 llamadas"):
            total = 0
            for _ in range(50_000):
                total += cb.call(ok)
            for _ in range(50_000):
                total += self.m.retry(ok, rng=rng, sleep=lambda s: None, breaker=cb)
        self.expect(total, 100_000)
