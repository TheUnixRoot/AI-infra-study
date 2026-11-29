import copy
import random

from _gym import GymTestCase, brief

DEPS = {"train": ["preprocess", "download_ckpt"], "preprocess": ["download_data"], "eval": ["train"], "export": ["train"]}
DUR = {"download_data": 3, "download_ckpt": 5, "preprocess": 4, "train": 10, "eval": 2, "export": 1}


def random_dag(rng, n, p, prefix="j"):
    """DAG aleatorio: el job i solo depende de jobs j < i (nombres con relleno para que el orden alfabético no sea el de i)."""
    names = [f"{prefix}{rng.randrange(10**6):06d}_{i}" for i in range(n)]
    deps = {}
    for i in range(n):
        ds = [names[j] for j in range(i) if rng.random() < p]
        if ds or rng.random() < 0.5:
            deps[names[i]] = ds
    return names, deps


def critical(durations, deps):
    """Camino crítico (bottom level) de cada job, independiente de la solución (para grafos pequeños)."""
    succs = {n: set() for n in durations}
    for job, ds in deps.items():
        for d in ds:
            succs[d].add(job)
    memo = {}

    def cp(n):
        if n not in memo:
            memo[n] = durations[n] + max((cp(s) for s in succs[n]), default=0)
        return memo[n]
    return {n: cp(n) for n in durations}


class TestDagJobs(GymTestCase):
    PROBLEM = "p34_dag_job_scheduler"

    def assert_cycle(self, deps, what):
        with self.assertRaises(self.m.CycleError, msg=f"{what}: debería lanzar CycleError") as ctx:
            self.m.levels(deps)
        cyc = ctx.exception.cycle
        self.assertIsInstance(cyc, list, "CycleError.cycle debe ser una lista")
        self.assertTrue(len(cyc) >= 2 and cyc[0] == cyc[-1], f"{what}: el ciclo debe empezar y acabar en el mismo job: {brief(cyc)}")
        for a, b in zip(cyc, cyc[1:]):
            self.assertIn(b, deps.get(a, []), f"{what}: {brief(cyc)} no es un ciclo: {a!r} no depende de {b!r}")
        self.assertEqual(len(set(cyc[:-1])), len(cyc) - 1, f"{what}: el ciclo no debe repetir jobs: {brief(cyc)}")

    def check_schedule(self, durations, deps, workers, makespan, start):
        ends = {n: start[n] + durations[n] for n in durations}
        self.assertEqual(sorted(start), sorted(durations), "start debe tener exactamente un instante por job")
        self.assertEqual(makespan, max(ends.values(), default=0), "makespan = fin del último job")
        for job, ds in deps.items():
            for d in ds:
                self.assertGreaterEqual(start[job], ends[d], f"{job!r} empieza en {start[job]} antes de que acabe {d!r} ({ends[d]})")
        rank = critical(durations, deps)
        for t in sorted(set(start.values())):
            running = [n for n in durations if start[n] <= t < ends[n]]
            self.assertLessEqual(len(running), workers, f"en t={t} hay {len(running)} jobs a la vez con {workers} workers")
            ready_waiting = [k for k in durations if start[k] > t and all(ends[d] <= t for d in deps.get(k, []))]
            if ready_waiting:
                self.assertEqual(len(running), workers, f"en t={t} hay workers libres y jobs listos esperando: {brief(ready_waiting)}")
                started = [n for n in durations if start[n] == t]
                for j in started:
                    for k in ready_waiting:
                        self.assertLess((-rank[j], j), (-rank[k], k),
                                        f"en t={t} arrancó {j!r} (camino crítico {rank[j]}) antes que {k!r} ({rank[k]})")

    def test_01_levels_ejemplo_del_enunciado(self):
        """Niveles del pipeline del enunciado, ordenados alfabéticamente."""
        self.expect(self.m.levels(DEPS), [["download_ckpt", "download_data"], ["preprocess"], ["train"], ["eval", "export"]], deps=DEPS)

    def test_02_levels_bordes(self):
        """Grafo vacío, jobs implícitos, duplicados, componentes desconectadas y el camino más largo decide el nivel."""
        self.expect(self.m.levels({}), [], deps={})
        self.expect(self.m.levels({"b": ["a"]}), [["a"], ["b"]], deps={"b": ["a"]})
        self.expect(self.m.levels({"x": [], "y": []}), [["x", "y"]], deps={"x": [], "y": []})
        d = {"c": ["a", "a", "b"], "b": ["a"], "z": []}
        self.expect(self.m.levels(d), [["a", "z"], ["b"], ["c"]], deps=d)
        d = {"d": ["a", "c"], "c": ["b"], "b": ["a"]}  # d está a distancia 1 de a, pero 3 por el camino largo
        self.expect(self.m.levels(d), [["a"], ["b"], ["c"], ["d"]], deps=d)

    def test_03_no_modifica_deps(self):
        """`levels` y `schedule` no modifican `deps` ni `durations`."""
        deps, dur = copy.deepcopy(DEPS), dict(DUR)
        self.m.levels(deps)
        self.m.schedule(dur, deps, 2)
        self.assertEqual((deps, dur), (DEPS, DUR), "no modifiques deps ni durations")

    def test_04_ciclos(self):
        """Autodependencia, ciclos de 2 y 3, y un ciclo escondido tras una parte acíclica: CycleError con un ciclo real."""
        self.assert_cycle({"a": ["a"]}, "autodependencia")
        self.assert_cycle({"a": ["b"], "b": ["a"]}, "ciclo de 2")
        self.assert_cycle({"a": ["b"], "b": ["c"], "c": ["a"]}, "ciclo de 3")
        self.assert_cycle({"x": [], "y": ["x"], "a": ["y", "b"], "b": ["c"], "c": ["d"], "d": ["b"], "e": ["a"]}, "ciclo b-c-d")
        self.assert_cycle({"a": ["b", "x"], "b": ["x"], "x": ["y"], "y": ["z"], "z": ["x"]}, "ciclo alcanzable por dos caminos")

    def test_05_cycleerror_es_valueerror(self):
        """CycleError hereda de ValueError (y schedule también la lanza)."""
        self.assertTrue(issubclass(self.m.CycleError, ValueError))
        with self.assertRaises(self.m.CycleError):
            self.m.schedule({"a": 1, "b": 1}, {"a": ["b"], "b": ["a"]}, 2)

    def test_06_schedule_ejemplos_del_enunciado(self):
        """Los ejemplos con 1 y 2 workers; con muchos workers el makespan es el camino crítico."""
        self.expect(self.m.schedule(DUR, DEPS, 1),
                    (25, {"download_data": 0, "download_ckpt": 3, "preprocess": 8, "train": 12, "eval": 22, "export": 24}), workers=1)
        self.expect(self.m.schedule(DUR, DEPS, 2),
                    (19, {"download_data": 0, "download_ckpt": 0, "preprocess": 3, "train": 7, "eval": 17, "export": 17}), workers=2)
        self.expect(self.m.schedule(DUR, DEPS, 100)[0], 19, workers=100)

    def test_07_schedule_prioridad_y_empates(self):
        """Gana el camino crítico más largo (no el job más largo); en empate, el nombre menor."""
        dur = {"a": 1, "b": 5, "c": 10}
        deps = {"c": ["a"]}  # caminos críticos: a 11, b 5, c 10
        self.expect(self.m.schedule(dur, deps, 1), (16, {"a": 0, "c": 1, "b": 11}), durations=dur, deps=deps, workers=1)
        dur = {"z": 2, "y": 2, "x": 2}
        self.expect(self.m.schedule(dur, {}, 2), (4, {"x": 0, "y": 0, "z": 2}), durations=dur, workers=2)

    def test_08_schedule_fines_simultaneos(self):
        """Los jobs que terminan en el mismo instante liberan a sus dependientes antes de elegir."""
        dur = {"a": 2, "b": 2, "c": 1, "d": 5}
        deps = {"d": ["a", "b"]}  # en t=2 acaban a y b: d (camino 5) debe ganar a c (1)
        self.expect(self.m.schedule(dur, deps, 2), (7, {"a": 0, "b": 0, "d": 2, "c": 2}), durations=dur, deps=deps, workers=2)
        self.expect(self.m.schedule(dur, deps, 1), (10, {"a": 0, "b": 2, "d": 4, "c": 9}), durations=dur, deps=deps, workers=1)

    def test_09_schedule_validacion(self):
        """workers o duraciones inválidos y jobs sin duración lanzan ValueError; sin jobs → (0, {})."""
        self.expect(self.m.schedule({}, {}, 3), (0, {}))
        for args in [({"a": 1}, {}, 0), ({"a": 1}, {}, True), ({"a": 1}, {}, 1.5), ({"a": 0}, {}, 1), ({"a": True}, {}, 1),
                     ({"a": 1.5}, {}, 1), ({"a": 1}, {"a": ["b"]}, 1), ({"a": 1}, {"c": []}, 1)]:
            with self.assertRaises(ValueError, msg=f"schedule{brief(args)} debería lanzar ValueError"):
                self.m.schedule(*args)

    def test_10_aleatorio_niveles(self):
        """DAGs aleatorios (semilla fija): cada job está justo un nivel por debajo de su dependencia más profunda."""
        rng = random.Random(3410)
        for _ in range(40):
            names, deps = random_dag(rng, rng.randint(1, 25), 0.15)
            lv = self.m.levels(deps)
            where = {n: i for i, lvl in enumerate(lv) for n in lvl}
            self.assertEqual(sorted(where), sorted(set(deps) | {d for ds in deps.values() for d in ds}), "cada job aparece una vez")
            for lvl in lv:
                self.assertEqual(lvl, sorted(lvl), "cada nivel debe ir ordenado alfabéticamente")
            for n, i in where.items():
                ds = deps.get(n, [])
                self.assertEqual(i, 1 + max((where[d] for d in ds), default=-1), f"nivel incorrecto para {n!r}")

    def test_11_aleatorio_schedule(self):
        """DAGs aleatorios: dependencias, capacidad, sin workers ociosos y regla de prioridad en cada instante."""
        rng = random.Random(3411)
        for _ in range(40):
            names, deps = random_dag(rng, rng.randint(1, 18), 0.2)
            dur = {n: rng.randint(1, 6) for n in names}
            workers = rng.randint(1, 4)
            makespan, start = self.m.schedule(dur, deps, workers)
            self.check_schedule(dur, deps, workers, makespan, start)

    def test_99_rendimiento(self):
        """Cadenas largas (sin recursión) y 50 000 jobs / ~200 000 dependencias: O(V + E) y O((V + E) log V)."""
        # etapa 1: cadena de 3 000 jobs (recorrer todos los jobs en cada nivel es O(V²))
        n = 3000
        deps = {f"c{i:05d}": [f"c{i - 1:05d}"] for i in range(1, n)}
        with self.time_limit(0.3, "levels de una cadena de 3 000 jobs"):
            lv = self.m.levels(deps)
        self.expect(len(lv), n, detalle="número de niveles de la cadena")
        # etapa 2: cadena de 40 000 jobs que acaba en un ciclo (DFS recursiva: RecursionError)
        n = 40_000
        deps = {f"c{i:05d}": [f"c{i - 1:05d}"] for i in range(1, n)}
        deps["c00000"] = [f"c{n - 1:05d}"]
        with self.time_limit(1.5, "detectar el ciclo de 40 000 jobs"):
            try:
                self.m.levels(deps)
                self.fail("debería lanzar CycleError")
            except self.m.CycleError as e:
                self.expect(len(e.cycle), n + 1, detalle="longitud del ciclo")
        # etapa 3: 50 000 jobs, cada uno depende de hasta 4 anteriores cercanos
        rng = random.Random(9934)
        n = 50_000
        names = [f"j{rng.randrange(10**6):06d}_{i}" for i in range(n)]
        deps = {names[i]: [names[i - rng.randint(1, min(i, 200))] for _ in range(4)] for i in range(1, n)}
        dur = {nm: rng.randint(1, 20) for nm in names}
        with self.time_limit(4.0, "levels + schedule de 50 000 jobs"):
            lv = self.m.levels(deps)
            makespan, start = self.m.schedule(dur, deps, 64)
        self.expect(sum(map(len, lv)), n, detalle="jobs en los niveles")
        self.assertEqual(len(start), n)
        for job, ds in list(deps.items())[:2000]:
            for d in ds:
                self.assertGreaterEqual(start[job], start[d] + dur[d], f"{job!r} empieza antes de que acabe {d!r}")
