import math
import random
import statistics
import time

from _gym import SLOWDOWN, FakeClock, GymTestCase


def feed(det, values):
    """Una 'ronda': cada GPU reporta un paso (el reloj no se toca)."""
    for gpu, step_time in values.items():
        det.observe(gpu, step_time)


class OracleDetector:
    """Implementación ingenua de la regla del enunciado (listas y statistics.median): solo para comparar."""

    def __init__(self, window, k, patience, stale_after):
        self.window, self.k, self.patience, self.stale_after = window, k, patience, stale_after
        self.gpus = {}

    def observe(self, gpu, x, ts):
        if not (math.isfinite(x) and x > 0):
            return
        g = self.gpus.setdefault(gpu, {"samples": [], "means": [], "ts": ts})
        g["ts"] = ts
        g["samples"] = (g["samples"] + [x])[-self.window:]
        if len(g["samples"]) == self.window:
            g["means"].append(sum(g["samples"]) / self.window)

    def stragglers(self, now):
        active = {n: g for n, g in self.gpus.items() if g["means"] and now - g["ts"] <= self.stale_after}
        if len(active) < 3:
            return []
        latest = [g["means"][-1] for g in active.values()]
        med = statistics.median(latest)
        mad = statistics.median([abs(m - med) for m in latest])
        threshold = med + self.k * max(1.4826 * mad, 0.05 * med)
        return sorted(
            n for n, g in active.items()
            if len(g["means"]) >= self.patience and all(m > threshold for m in g["means"][-self.patience:])
        )


class TestStragglerDetector(GymTestCase):
    PROBLEM = "p32_straggler_detector"

    def make(self, window=3, k=3.0, patience=2, stale_after=60.0, clock=None):
        clock = clock if clock is not None else FakeClock()
        return self.m.StragglerDetector(window=window, k=k, patience=patience, stale_after=stale_after, time_fn=clock), clock

    def test_01_ejemplos_del_enunciado(self):
        """El ejemplo del enunciado: g3 es straggler en la 2.ª media y todo queda stale a los 61 s."""
        det, clock = self.make()
        for _ in range(3):
            for g in ("g0", "g1", "g2"):
                self.assertIs(det.observe(g, 1.0), True, "observe debe devolver True si acepta la muestra")
            det.observe("g3", 2.0)
        self.expect(det.stragglers(), [], ronda=3)
        for g in ("g0", "g1", "g2"):
            det.observe(g, 1.0)
        det.observe("g3", 2.0)
        self.expect(det.stragglers(), ["g3"], ronda=4)
        clock.advance(61.0)
        self.expect(det.stragglers(), [])
        self.expect(det.stale_gpus(), ["g0", "g1", "g2", "g3"])

    def test_02_con_menos_de_3_gpus_no_hay_stragglers(self):
        """Con 1 o 2 GPUs activas no hay estadística: nunca hay stragglers (aunque k sea minúsculo); con 3 sí."""
        det, _ = self.make(window=2, patience=2, k=0.1)
        for _ in range(6):
            feed(det, {"solo": 50.0})
        self.expect(det.stragglers(), [], gpus=1)
        det, _ = self.make(window=2, patience=2, k=0.1)
        for _ in range(6):
            feed(det, {"a": 1.0, "b": 10.0})
        self.expect(det.stragglers(), [], gpus=2)
        for _ in range(4):
            feed(det, {"a": 1.0, "b": 1.0, "c": 10.0})  # b vuelve a la normalidad; c es 10x
        self.expect(det.stragglers(), ["c"], gpus=3)

    def test_03_mad_cero_usa_el_suelo_relativo(self):
        """Con MAD = 0 el umbral es mediana·(1 + 0.05·k): una GPU un 10 % más lenta no es straggler, una 20 % sí."""
        det, _ = self.make(window=2, patience=2, k=3.0)
        for _ in range(4):
            feed(det, {"a": 1.0, "b": 1.0, "c": 1.0, "d": 1.0, "lenta10": 1.1, "lenta20": 1.2})
        # M = [1,1,1,1,1.1,1.2]: mediana 1.0, MAD 0 -> sigma 0.05 -> umbral 1.15
        self.expect(det.stragglers(), ["lenta20"])
        det, _ = self.make(window=2, patience=2)
        for _ in range(4):
            feed(det, {"a": 1.0, "b": 1.0, "c": 1.0})
        self.expect(det.stragglers(), [], nota="todas iguales: nadie supera estrictamente el umbral")

    def test_04_el_umbral_es_estrictamente_mayor(self):
        """Una GPU exactamente en el umbral no es straggler; un poco por encima sí."""
        for value, esperado in ((2.2, []), (2.21, ["e"])):
            det, _ = self.make(window=1, patience=1, k=2.0)
            feed(det, {"a": 2.0, "b": 2.0, "c": 2.0, "d": 2.0, "e": value})
            # M = [2,2,2,2,e]: mediana 2.0, MAD 0 -> sigma = 0.05 * 2.0 = 0.1 -> umbral = 2.0 + 2.0 * 0.1 = 2.2
            self.expect(det.stragglers(), esperado, valor_de_e=value)

    def test_05_con_dispersion_se_usa_la_mad_escalada(self):
        """Con dispersión real el umbral es mediana + k·1.4826·MAD (no k·MAD sin escalar)."""
        base = {"g1": 1.0, "g2": 1.1, "g3": 0.9, "g4": 1.0, "g5": 1.05, "g6": 0.95}

        def run(extra, k):
            det, _ = self.make(window=1, patience=1, k=k)
            feed(det, {**base, **extra})
            return det.stragglers()

        # con X = 1.2: M ordenado = [.9,.95,1,1,1.05,1.1,1.2], mediana 1.0, MAD 0.05 -> sigma 0.0741
        self.expect(run({"x": 1.2}, 3.0), [], nota="umbral 1.2224: 1.2 no lo supera (con MAD sin escalar sí lo haría)")
        self.expect(run({"x": 1.3}, 3.0), ["x"], nota="umbral 1.2224")
        self.expect(run({"x": 1.2}, 1.0), ["g2", "x"], nota="umbral 1.0741: superan 1.1 y 1.2")

    def test_06_patience_exige_medias_consecutivas(self):
        """La GPU debe superar el umbral en `patience` medias seguidas; una sola ronda buena lo rompe."""
        det, _ = self.make(window=1, patience=3)
        pattern = [2.0, 2.0, 1.0, 2.0, 2.0, 2.0, 1.0]
        esperado = [[], [], [], [], [], ["s"], []]
        obtenido = []
        for slow in pattern:
            feed(det, {"a": 1.0, "b": 1.0, "c": 1.0, "s": slow})
            obtenido.append(det.stragglers())
        self.expect(obtenido, esperado, patron_de_s=pattern)

    def test_07_un_pico_aislado_contamina_window_medias(self):
        """Con window=3 un pico contamina 3 medias seguidas: patience=3 lo marca, patience=4 no."""
        for patience, esperado in ((4, [[]] * 8), (3, [[], [], [], [], [], ["s"], [], []])):
            det, _ = self.make(window=3, patience=patience)
            obtenido = []
            for i in range(8):
                spike = 3.0 if i == 3 else 1.0  # pico en la 4.ª ronda
                feed(det, {"a": 1.0, "b": 1.0, "c": 1.0, "s": spike})
                obtenido.append(det.stragglers())
            self.expect(obtenido, esperado, patience=patience)

    def test_08_la_ventana_se_desliza(self):
        """Las muestras antiguas salen de la ventana: la media móvil se recupera al volver a la normalidad."""
        det, _ = self.make(window=3, patience=1)
        obtenido = []
        for slow in [3.0, 3.0, 3.0, 1.0, 1.0, 1.0]:
            feed(det, {"a": 1.0, "b": 1.0, "c": 1.0, "s": slow})
            obtenido.append(det.stragglers())
        # medias de s: -, -, 3.0, 2.33, 1.67, 1.0  (umbral 1.15)
        self.expect(obtenido, [[], [], ["s"], ["s"], ["s"], []])

    def test_09_gpus_stale_no_cuentan_y_pueden_volver(self):
        """Una GPU que deja de reportar sale de la estadística; la frontera es estricta; puede volver."""
        det, clock = self.make(window=2, patience=2, stale_after=10.0)
        for _ in range(3):
            feed(det, {"a": 1.0, "b": 1.0, "c": 1.0, "d": 2.0, "x1": 5.0, "x2": 5.0, "x3": 5.0, "x4": 5.0})
        # con las x activas: M = [1,1,1,2,5,5,5,5] -> mediana 3.5, umbral > 10: nadie es straggler
        self.expect(det.stragglers(), [], t=0)
        clock.t = 9.0
        feed(det, {"a": 1.0, "b": 1.0, "c": 1.0, "d": 2.0})  # las x callan desde t=0
        clock.t = 10.0  # justo en la frontera para las x: 10 - 0 = 10, no es > 10
        self.expect(det.stale_gpus(), [], nota="stale exige estrictamente más de stale_after")
        self.expect(det.stragglers(), [], nota="en la frontera las x siguen activas y cuentan en la mediana")
        clock.t = 10.5
        feed(det, {"a": 1.0, "b": 1.0, "c": 1.0, "d": 2.0})
        self.expect(det.stale_gpus(), ["x1", "x2", "x3", "x4"])
        self.expect(det.stragglers(), ["d"], nota="las stale no deben contar en la mediana")
        det.observe("x1", 5.0)  # vuelve a reportar: conserva su ventana (5, 5) y suma otra media de 5.0
        self.expect(det.stale_gpus(), ["x2", "x3", "x4"])
        self.expect(det.stragglers(), ["d", "x1"])

    def test_10_usa_el_ts_de_la_muestra_si_se_da(self):
        """`ts` explícito manda sobre el reloj; sin `ts` se usa time_fn()."""
        det, clock = self.make(window=1, patience=1, stale_after=50.0)
        clock.t = 1000.0
        det.observe("vieja", 1.0, ts=900.0)  # 100 s de antigüedad > 50: stale desde el principio
        det.observe("fresca", 1.0, ts=990.0)
        det.observe("sin_ts", 1.0)  # ts = reloj = 1000
        self.expect(det.stale_gpus(), ["vieja"])
        clock.t = 1055.0  # sin_ts: 55 s, fresca: 65 s, vieja: 155 s, todas > 50
        self.expect(det.stale_gpus(), ["fresca", "sin_ts", "vieja"])
        det.observe("sin_ts", 1.0)  # ts = 1055 (reloj)
        self.expect(det.stale_gpus(), ["fresca", "vieja"])

    def test_11_muestras_no_finitas_se_descartan(self):
        """nan, ±inf y step_time <= 0 devuelven False, no entran en la ventana ni refrescan el ts."""
        det, clock = self.make(window=2, patience=1, stale_after=60.0)
        for bad in (float("nan"), float("inf"), float("-inf"), 0.0, -1.0):
            self.assertIs(det.observe("g", bad), False, f"debe descartar step_time={bad}")
        self.expect(det.stale_gpus(), [], nota="una GPU sin muestras aceptadas no existe para el detector")
        self.assertIs(det.observe("g", 1.0), True)
        self.assertIs(det.observe("g", float("nan")), False)  # no ocupa sitio en la ventana
        det.observe("g", 1.0)  # ventana (1.0, 1.0) llena
        for g in ("a", "b"):
            feed(det, {g: 1.0})
            feed(det, {g: 1.0})
        feed(det, {"s": 3.0})
        feed(det, {"s": 3.0})
        self.expect(det.stragglers(), ["s"], nota="g tiene ventana llena (el nan no cuenta): hay 4 GPUs con media")
        # un inf nunca puede convertirse en straggler: no se acepta, así que no hay ventana
        det2, _ = self.make(window=2, patience=1)
        for _ in range(3):
            feed(det2, {"a": 1.0, "b": 1.0, "c": 1.0, "roto": float("inf")})
        self.expect(det2.stragglers(), [])
        self.expect(det2.stale_gpus(), [])
        # los descartes no refrescan el ts: la GPU se vuelve stale aunque siga mandando basura
        det.observe("g", 1.0)  # ts = 0
        clock.t = 100.0
        det.observe("g", float("nan"))
        self.expect(det.stale_gpus(), ["a", "b", "g", "s"])

    def test_12_orden_alfabetico_y_listas_nuevas(self):
        """stragglers() devuelve ids ordenados como str y una lista nueva en cada llamada."""
        det, _ = self.make(window=2, patience=2)
        normales = {f"ok-{i}": 1.0 for i in range(5)}
        for _ in range(4):
            feed(det, {**normales, "gpu-9": 3.0, "gpu-10": 3.0, "gpu-2": 3.0})
        res = det.stragglers()
        self.expect(res, ["gpu-10", "gpu-2", "gpu-9"])
        res.append("basura")
        self.expect(det.stragglers(), ["gpu-10", "gpu-2", "gpu-9"], nota="mutar el resultado no debe afectar al detector")

    def test_13_si_la_mayoria_es_lenta_la_mediana_lo_es(self):
        """La referencia es el propio clúster: si 3 de 5 GPUs son lentas, la mediana es lenta y nadie es straggler."""
        det, _ = self.make(window=2, patience=2)
        for _ in range(4):
            feed(det, {"a": 1.0, "b": 1.0, "l1": 3.0, "l2": 3.0, "l3": 3.0})
        self.expect(det.stragglers(), [])

    def test_14_validacion_de_parametros(self):
        """Parámetros inválidos lanzan ValueError."""
        ctor = self.m.StragglerDetector
        for kwargs in (
            dict(window=0, k=3.0, patience=1, stale_after=1.0),
            dict(window=1, k=3.0, patience=0, stale_after=1.0),
            dict(window=1, k=0.0, patience=1, stale_after=1.0),
            dict(window=1, k=-1.0, patience=1, stale_after=1.0),
            dict(window=1, k=3.0, patience=1, stale_after=0.0),
        ):
            with self.assertRaises(ValueError, msg=str(kwargs)):
                ctor(**kwargs)
        ctor(window=1, k=0.5, patience=1, stale_after=0.001)  # válido

    def test_15_coincide_con_la_regla_aplicada_ingenuamente(self):
        """Simulación con semilla (ruido, GPUs que callan, nan): mismo resultado que una versión ingenua de la regla."""
        rng = random.Random(2024)
        window, k, patience, stale_after = 4, 3.0, 3, 5.0
        det, clock = self.make(window=window, k=k, patience=patience, stale_after=stale_after)
        oracle = OracleDetector(window, k, patience, stale_after)
        gpus = [f"gpu-{i:02d}" for i in range(12)]
        slow_from = {"gpu-03": 10, "gpu-07": 25, "gpu-08": 30}  # GPU -> paso desde el que degrada
        silent = {"gpu-05": range(15, 30), "gpu-11": range(40, 55)}  # pasos en los que no reporta
        flagged_rounds = 0
        for step in range(70):
            clock.t = float(step)
            for g in gpus:
                if step in silent.get(g, ()):
                    continue
                x = rng.uniform(0.95, 1.05)
                if step >= slow_from.get(g, 10**9):
                    x *= 1.6
                if rng.random() < 0.03:
                    x = float("nan")
                det.observe(g, x)
                oracle.observe(g, x, clock.t)
            expected = oracle.stragglers(clock.t)
            flagged_rounds += bool(expected)
            self.expect(det.stragglers(), expected, paso=step)
        self.assertGreater(flagged_rounds, 10, "la simulación debería producir stragglers (test mal calibrado)")

    def test_99_rendimiento(self):
        """1 000 GPUs x 500 pasos: observe no puede recalcular la estadística del clúster entera."""
        n_gpus, steps = 1_000, 500
        names = [f"gpu-{i:04d}" for i in range(n_gpus)]
        slow = {f"gpu-{i:04d}" for i in range(0, n_gpus, 100)}
        det, clock = self.make(window=20, k=3.0, patience=5, stale_after=1e9)
        budget = 10.0 * SLOWDOWN
        t0 = time.perf_counter()
        for step in range(steps):
            for i, g in enumerate(names):
                x = 1.0 + ((i * 7 + step * 13) % 10) / 100.0
                det.observe(g, x * 1.8 if g in slow else x, ts=float(step))
            if step % 25 == 24:
                det.stragglers()
            if time.perf_counter() - t0 > budget:
                self.fail(
                    f"Demasiado lento: tras {step + 1} de {steps} pasos ya van {time.perf_counter() - t0:.1f}s "
                    f"(límite {budget:.0f}s). ¿Recalculas medianas en cada observe?"
                )
        with self.time_limit(2.0, "stragglers() con 1 000 GPUs"):
            res = det.stragglers()
        self.expect(res, sorted(slow))
