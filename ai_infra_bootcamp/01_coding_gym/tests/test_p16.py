import random
import time

from _gym import SLOWDOWN, GymTestCase


class BruteTimeMap:
    """Referencia obviamente correcta: historial por clave y recorrido completo en cada get."""

    def __init__(self):
        self.data = {}

    def set(self, key, value, timestamp):
        self.data.setdefault(key, []).append((timestamp, value))

    def get(self, key, timestamp):
        best_ts, best = -1, ""
        for ts, value in self.data.get(key, []):
            if ts <= timestamp and ts > best_ts:
                best_ts, best = ts, value
        return best


class TestTimeMap(GymTestCase):
    PROBLEM = "p16_time_map"

    def get(self, tm, key, ts, expected):
        got = tm.get(key, ts)
        self.assertIsInstance(got, str, "get debe devolver una cadena (\"\" si no hay valor)")
        self.expect(got, expected, get=(key, ts))

    def test_01_ejemplo_del_enunciado(self):
        """El ejemplo del enunciado."""
        tm = self.m.TimeMap()
        tm.set("foo", "bar", 1)
        self.get(tm, "foo", 1, "bar")
        self.get(tm, "foo", 3, "bar")
        tm.set("foo", "bar2", 4)
        self.get(tm, "foo", 4, "bar2")
        self.get(tm, "foo", 5, "bar2")
        self.get(tm, "foo", 3, "bar")
        self.get(tm, "foo", 0, "")
        self.get(tm, "baz", 1, "")

    def test_02_clave_inexistente_y_almacen_vacio(self):
        """Claves que nunca se han guardado devuelven cadena vacía."""
        tm = self.m.TimeMap()
        self.get(tm, "nada", 0, "")
        self.get(tm, "nada", 10**9, "")
        tm.set("a", "x", 5)
        self.get(tm, "b", 5, "")
        self.get(tm, "", 5, "")

    def test_03_timestamp_anterior_al_primer_valor(self):
        """Pedir un instante anterior al primer set devuelve cadena vacía."""
        tm = self.m.TimeMap()
        tm.set("k", "v1", 10)
        tm.set("k", "v2", 20)
        for ts in (0, 1, 9):
            self.get(tm, "k", ts, "")

    def test_04_exacto_intermedio_y_posterior(self):
        """Timestamp exacto, entre dos valores y posterior al último."""
        tm = self.m.TimeMap()
        for ts, v in [(10, "a"), (20, "b"), (30, "c"), (40, "d")]:
            tm.set("k", v, ts)
        expected = {10: "a", 15: "a", 19: "a", 20: "b", 21: "b", 30: "c", 39: "c", 40: "d", 41: "d", 10**9: "d"}
        for ts, v in expected.items():
            self.get(tm, "k", ts, v)

    def test_05_claves_independientes(self):
        """Cada clave tiene su propio historial (timestamps entremezclados entre claves)."""
        tm = self.m.TimeMap()
        tm.set("a", "a1", 5)
        tm.set("b", "b1", 2)
        tm.set("a", "a2", 9)
        tm.set("b", "b2", 3)
        tm.set("c", "c1", 1)
        self.get(tm, "a", 4, "")
        self.get(tm, "a", 8, "a1")
        self.get(tm, "a", 9, "a2")
        self.get(tm, "b", 2, "b1")
        self.get(tm, "b", 100, "b2")
        self.get(tm, "c", 100, "c1")
        self.get(tm, "c", 0, "")

    def test_06_get_no_altera_el_estado(self):
        """Consultar varias veces (y en cualquier orden) devuelve siempre lo mismo."""
        tm = self.m.TimeMap()
        for ts, v in [(1, "a"), (5, "b"), (9, "c")]:
            tm.set("k", v, ts)
        for _ in range(3):
            for ts, v in [(9, "c"), (1, "a"), (6, "b"), (0, ""), (100, "c"), (5, "b")]:
                self.get(tm, "k", ts, v)

    def test_07_valores_repetidos_y_cadenas_especiales(self):
        """Mismo valor en varios instantes, espacios y caracteres no ASCII."""
        tm = self.m.TimeMap()
        tm.set("k", "igual", 1)
        tm.set("k", "igual", 2)
        tm.set("k", "con espacios y ñ ✓", 3)
        tm.set("k", "igual", 4)
        self.get(tm, "k", 1, "igual")
        self.get(tm, "k", 3, "con espacios y ñ ✓")
        self.get(tm, "k", 4, "igual")

    def test_08_timestamps_extremos(self):
        """Timestamps en los extremos del rango (1 y 10^9) y espaciados."""
        tm = self.m.TimeMap()
        tm.set("k", "primero", 1)
        tm.set("k", "medio", 500_000_000)
        tm.set("k", "ultimo", 10**9)
        for ts, v in [(0, ""), (1, "primero"), (499_999_999, "primero"), (500_000_000, "medio"),
                      (999_999_999, "medio"), (10**9, "ultimo")]:
            self.get(tm, "k", ts, v)

    def test_09_instancias_independientes(self):
        """Dos objetos TimeMap no comparten estado."""
        a, b = self.m.TimeMap(), self.m.TimeMap()
        a.set("k", "de-a", 1)
        self.get(a, "k", 1, "de-a")
        self.get(b, "k", 1, "")
        b.set("k", "de-b", 1)
        self.get(a, "k", 1, "de-a")
        self.get(b, "k", 1, "de-b")

    def test_10_contra_fuerza_bruta_aleatorio(self):
        """Miles de operaciones aleatorias (semilla fija) frente a un recorrido completo."""
        rng = random.Random(1618)
        for _ in range(60):
            tm, ref = self.m.TimeMap(), BruteTimeMap()
            keys = ["a", "b", "c", "clave larga", "ñ"]
            last = {}
            for _ in range(rng.randint(5, 80)):
                if rng.random() < 0.45:
                    key = rng.choice(keys)
                    ts = last.get(key, 0) + rng.randint(1, 6)  # estrictamente creciente por clave
                    last[key] = ts
                    value = f"v{rng.randint(0, 9)}"
                    tm.set(key, value, ts)
                    ref.set(key, value, ts)
                else:
                    key = rng.choice(keys + ["inexistente"])
                    ts = rng.randint(0, max(last.values(), default=0) + 5)
                    if rng.random() < 0.3 and ref.data.get(key):  # a veces, justo un timestamp guardado
                        ts = rng.choice(ref.data[key])[0]
                    self.get(tm, key, ts, ref.get(key, ts))

    def test_99_rendimiento(self):
        """100 000 valores en una clave y 100 000 consultas: exige get en O(log n)."""
        n, step = 100_000, 10_000  # timestamps step, 2*step, ..., n*step = 10^9
        values = [f"v{i}" for i in range(n + 1)]
        rng = random.Random(16)
        queries = [rng.randint(0, 10**9) for _ in range(100_000)]
        queries[0], queries[1], queries[2] = 0, 10**9, step  # extremos y un instante exacto
        expected = [values[min(q // step, n)] if q >= step else "" for q in queries]  # nº de timestamps <= q
        got = []
        budget = 1.2 * SLOWDOWN
        t0 = time.perf_counter()
        with self.time_limit(1.2, "100 000 set y 100 000 get sobre una misma clave"):
            tm = self.m.TimeMap()
            put = tm.set
            for i in range(1, n + 1):
                put("k", values[i], i * step)
            fetch = tm.get
            for j, q in enumerate(queries):
                got.append(fetch("k", q))
                if j % 100 == 99 and time.perf_counter() - t0 > budget:  # corta antes de que un O(n) tarde minutos
                    self.fail(f"Demasiado lento: abortado tras {j + 1} de {len(queries)} consultas "
                              f"(límite {budget:.2f}s). Revisa la complejidad esperada del enunciado.")
        self.assertTrue(got == expected, "algún get devolvió un valor incorrecto en el test grande")
