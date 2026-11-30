import copy
import random
from fractions import Fraction

from _gym import GymTestCase, brief


def model(capacity, demands, max_tasks=None, weights=None):
    """Llenado progresivo literal del enunciado, con Fraction y búsqueda lineal (solo para casos pequeños)."""
    max_tasks, weights = max_tasks or {}, weights or {}
    free = dict(capacity)
    alloc = {t: 0 for t in demands}
    cand = {t for t in demands if max_tasks.get(t, -1) != 0}

    def share(t):
        return max(Fraction(alloc[t] * v, capacity[r]) for r, v in demands[t].items()) / weights.get(t, 1)
    while cand:
        t = min(cand, key=lambda x: (share(x), x))
        if any(free[r] < v for r, v in demands[t].items()):
            cand.discard(t)
            continue
        for r, v in demands[t].items():
            free[r] -= v
        alloc[t] += 1
        if alloc[t] == max_tasks.get(t, -1):
            cand.discard(t)
    return alloc


class TestDRF(GymTestCase):
    PROBLEM = "p37_drf_fair_share"

    def test_01_ejemplos_del_enunciado(self):
        """Los cuatro ejemplos del enunciado (incluido el del artículo de DRF)."""
        f = self.m.drf_allocate
        self.expect(f({"cpu": 9, "mem": 18}, {"A": {"cpu": 1, "mem": 4}, "B": {"cpu": 3, "mem": 1}}), {"A": 3, "B": 2})
        self.expect(f({"gpu": 8}, {"vision": {"gpu": 1}, "nlp": {"gpu": 2}}), {"vision": 4, "nlp": 2})
        self.expect(f({"gpu": 8}, {"vision": {"gpu": 1}, "nlp": {"gpu": 2}}, max_tasks={"nlp": 1}),
                    {"vision": 6, "nlp": 1})
        self.expect(f({"gpu": 8}, {"a": {"gpu": 1}, "b": {"gpu": 1}}, weights={"a": 3}), {"a": 6, "b": 2})

    def test_02_casos_base(self):
        """Sin equipos, un solo equipo, y un equipo cuya tarea no cabe nunca."""
        f = self.m.drf_allocate
        self.expect(f({"gpu": 8}, {}), {})
        self.expect(f({"gpu": 8, "cpu": 64}, {"solo": {"gpu": 1, "cpu": 4}}), {"solo": 8})
        self.expect(f({"gpu": 8, "cpu": 64}, {"solo": {"gpu": 1, "cpu": 20}}), {"solo": 3})
        self.expect(f({"gpu": 8}, {"big": {"gpu": 9}, "small": {"gpu": 1}}), {"big": 0, "small": 8})
        self.expect(f({"gpu": 8}, {"a": {"gpu": 1}}, max_tasks={"a": 0}), {"a": 0})

    def test_03_recurso_ausente_cuenta_como_cero(self):
        """Un recurso que no aparece en la demanda cuenta como 0 (y demandas con ceros explícitos)."""
        f = self.m.drf_allocate
        cap = {"gpu": 4, "cpu": 16}
        self.expect(f(cap, {"cpu_only": {"cpu": 2}, "gpu_only": {"gpu": 1, "cpu": 0}}), {"cpu_only": 8, "gpu_only": 4})

    def test_04_empates_exactos(self):
        """Las cuotas se comparan de forma exacta: 3 · 2/9 empata con 2 · 1/3 y gana el nombre menor."""
        f = self.m.drf_allocate
        # 0.1 + 0.2 != 0.3 en float: capacidades "incómodas" para forzar empates que un float rompería mal
        cap = {"a": 10, "b": 30, "c": 7}
        dem = {"x": {"a": 1}, "y": {"b": 3}, "w": {"c": 1}, "z": {"a": 3, "b": 1}}
        self.expect(f(cap, dem), model(cap, dem), capacity=cap, demands=dem)
        cap2 = {"cpu": 9, "mem": 18}
        dem2 = {"B": {"cpu": 3, "mem": 1}, "A": {"cpu": 1, "mem": 4}}
        self.expect(f(cap2, dem2), {"A": 3, "B": 2}, que="el orden de las claves no importa")

    def test_05_pesos(self):
        """Con pesos, la cuota dominante se divide por el peso."""
        f = self.m.drf_allocate
        cap = {"gpu": 12, "cpu": 48}
        dem = {"prod": {"gpu": 1, "cpu": 2}, "research": {"gpu": 1, "cpu": 2}, "batch": {"cpu": 8}}
        w = {"prod": 2}
        self.expect(f(cap, dem, weights=w), model(cap, dem, weights=w))
        self.expect(f({"gpu": 9}, {"a": {"gpu": 1}, "b": {"gpu": 1}, "c": {"gpu": 1}}, weights={"a": 2, "b": 1}),
                    {"a": 5, "b": 2, "c": 2})

    def test_06_validacion(self):
        """Entradas no válidas lanzan ValueError."""
        f = self.m.drf_allocate
        bad = [
            ({"gpu": 0}, {"a": {"gpu": 1}}, None, None),
            ({"gpu": 2.0}, {"a": {"gpu": 1}}, None, None),
            ({"gpu": True}, {"a": {"gpu": 1}}, None, None),
            ({"gpu": 8}, {"a": {"tpu": 1}}, None, None),
            ({"gpu": 8}, {"a": {"gpu": -1}}, None, None),
            ({"gpu": 8}, {"a": {"gpu": 0.5}}, None, None),
            ({"gpu": 8}, {"a": {"gpu": 0}}, None, None),
            ({"gpu": 8}, {"a": {}}, None, None),
            ({"gpu": 8}, {"a": {"gpu": 1}}, {"b": 1}, None),
            ({"gpu": 8}, {"a": {"gpu": 1}}, {"a": -1}, None),
            ({"gpu": 8}, {"a": {"gpu": 1}}, None, {"a": 0}),
            ({"gpu": 8}, {"a": {"gpu": 1}}, None, {"b": 2}),
            ({"gpu": 8}, {"a": {"gpu": 1}}, None, {"a": 1.5}),
        ]
        for cap, dem, mt, w in bad:
            with self.assertRaises(ValueError, msg=f"capacity={cap} demands={dem} max_tasks={mt} weights={w}"):
                f(cap, dem, max_tasks=mt, weights=w)

    def test_07_no_modifica_argumentos(self):
        """No modifica capacity, demands, max_tasks ni weights."""
        cap = {"gpu": 8, "cpu": 32}
        dem = {"a": {"gpu": 1, "cpu": 2}, "b": {"cpu": 4}}
        mt, w = {"a": 3}, {"b": 2}
        before = copy.deepcopy((cap, dem, mt, w))
        self.m.drf_allocate(cap, dem, max_tasks=mt, weights=w)
        self.expect((cap, dem, mt, w), before)

    def test_08_aleatorio_contra_modelo(self):
        """200 clústeres aleatorios comparados con el llenado progresivo del enunciado."""
        rng = random.Random(37)
        for _ in range(200):
            res = [f"r{i}" for i in range(rng.randint(1, 4))]
            cap = {r: rng.randint(1, 40) for r in res}
            dem = {}
            for t in range(rng.randint(1, 6)):
                d = {r: rng.randint(0, 6) for r in res if rng.random() < 0.8}
                if not any(d.values()):
                    d[res[0]] = rng.randint(1, 3)
                dem[f"team{rng.randint(0, 99):02d}_{t}"] = d
            mt = {t: rng.randint(0, 8) for t in dem if rng.random() < 0.3}
            w = {t: rng.randint(1, 4) for t in dem if rng.random() < 0.3}
            got = self.m.drf_allocate(cap, dem, max_tasks=mt, weights=w)
            want = model(cap, dem, mt, w)
            self.assertEqual(got, want, f"capacity={brief(cap)} demands={brief(dem)} max_tasks={mt} weights={w}")

    def test_09_propiedades(self):
        """Nunca supera la capacidad, respeta max_tasks y no queda ninguna tarea que quepa sin asignar."""
        rng = random.Random(370)
        for _ in range(50):
            cap = {"gpu": rng.randint(8, 64), "cpu": rng.randint(32, 512), "mem": rng.randint(64, 2048)}
            dem = {f"t{i}": {"gpu": rng.randint(0, 2), "cpu": rng.randint(1, 16), "mem": rng.randint(0, 64)}
                   for i in range(rng.randint(2, 30))}
            mt = {t: rng.randint(0, 20) for t in dem if rng.random() < 0.5}
            alloc = self.m.drf_allocate(cap, dem, max_tasks=mt)
            self.assertEqual(set(alloc), set(dem), "debe haber una entrada por equipo")
            used = {r: sum(alloc[t] * dem[t].get(r, 0) for t in dem) for r in cap}
            for r in cap:
                self.assertLessEqual(used[r], cap[r], f"se supera la capacidad de {r}")
            for t in dem:
                self.assertLessEqual(alloc[t], mt.get(t, alloc[t]), f"{t} supera max_tasks")
                if alloc[t] < mt.get(t, float("inf")):
                    fits = all(cap[r] - used[r] >= dem[t].get(r, 0) for r in cap)
                    self.assertFalse(fits, f"a {t} todavía le cabe una tarea y quedó sin asignar")

    def test_99_rendimiento(self):
        """1 000 equipos, 8 recursos y ~60 000 tareas asignadas."""
        rng = random.Random(3799)
        res = [f"r{i}" for i in range(8)]
        cap = {r: rng.randint(1_400_000, 1_800_000) for r in res}
        dem = {f"team{i:04d}": {r: rng.randint(1, 50) for r in res} for i in range(1000)}
        with self.time_limit(2.5, "drf_allocate con 1 000 equipos"):
            alloc = self.m.drf_allocate(cap, dem)
        total = sum(alloc.values())
        self.assertGreater(total, 40_000, f"se esperaban decenas de miles de tareas asignadas, hay {total}")
