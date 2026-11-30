import random

from _gym import GymTestCase, brief


class Model:
    """Implementación literal y lenta del enunciado (recalcula los usos sumando): solo para casos pequeños."""

    def __init__(self, nominal, limit=None):
        self.nominal, self.limit = dict(nominal), dict(limit or {})
        self.cap = sum(nominal.values())
        self.wls = {}           # name -> [queue, gpus, prio, seq, admitted_seq or None]
        self.seq = self.aseq = 0

    def submit(self, name, q, g, p=0):
        self.seq += 1
        self.wls[name] = [q, g, p, self.seq, None]

    def finish(self, name):
        del self.wls[name]

    def usage(self, q):
        return sum(w[1] for w in self.wls.values() if w[0] == q and w[4] is not None)

    def total(self):
        return sum(w[1] for w in self.wls.values() if w[4] is not None)

    def schedule(self):
        ev = []
        pend = sorted((n for n, w in self.wls.items() if w[4] is None), key=lambda n: (-self.wls[n][2], self.wls[n][3]))
        for n in pend:
            q, g = self.wls[n][0], self.wls[n][1]
            fits = self.total() + g <= self.cap and (q not in self.limit or self.usage(q) + g - self.nominal[q] <= self.limit[q])
            if not fits:
                if self.usage(q) + g > self.nominal[q]:
                    continue
                cands = [m for m, w in self.wls.items() if w[4] is not None and w[0] != q
                         and self.usage(w[0]) > self.nominal[w[0]]]
                cands.sort(key=lambda m: (self.wls[m][2], -self.wls[m][4]))
                sim = {self.wls[m][0]: self.usage(self.wls[m][0]) for m in cands}
                need, chosen = self.total() + g - self.cap, []
                for m in cands:
                    if need <= 0:
                        break
                    vq = self.wls[m][0]
                    if sim[vq] <= self.nominal[vq]:
                        continue
                    chosen.append(m)
                    sim[vq] -= self.wls[m][1]
                    need -= self.wls[m][1]
                if need > 0:
                    continue
                for m in chosen:
                    self.wls[m][4] = None
                    ev.append(("preempt", m))
            self.aseq += 1
            self.wls[n][4] = self.aseq
            ev.append(("admit", n))
        return ev


class TestCohortQuota(GymTestCase):
    PROBLEM = "p38_cohort_quota_admission"

    def test_01_ejemplos_del_enunciado(self):
        """Los ejemplos del enunciado: préstamo, recuperación, no bloqueo y límite de préstamo."""
        s = self.m.CohortScheduler({"team-a": 4, "team-b": 4})
        s.submit("a1", "team-a", 6)
        s.submit("b1", "team-b", 2)
        self.expect(s.schedule(), [("admit", "a1"), ("admit", "b1")])
        self.expect((s.usage("team-a"), s.usage("team-b")), (6, 2))
        s.submit("b2", "team-b", 2)
        self.expect(s.schedule(), [("preempt", "a1"), ("admit", "b2")])
        s.submit("a2", "team-a", 3)
        self.expect(s.schedule(), [("admit", "a2")])
        self.expect(s.state("a1"), "PENDING")
        self.expect(s.usage("team-a"), 3)
        t = self.m.CohortScheduler({"x": 4, "y": 4}, borrowing_limit={"x": 1})
        t.submit("big", "x", 6)
        self.expect(t.schedule(), [])
        self.expect(t.state("big"), "PENDING")

    def test_02_prioridad_y_orden_fifo(self):
        """Se recorren por prioridad descendente y, a igualdad, por orden de submit."""
        s = self.m.CohortScheduler({"q": 3})
        s.submit("low1", "q", 1, priority=0)
        s.submit("high", "q", 1, priority=10)
        s.submit("mid", "q", 1, priority=5)
        s.submit("low2", "q", 1, priority=0)
        self.expect(s.schedule(), [("admit", "high"), ("admit", "mid"), ("admit", "low1")])
        self.expect(s.state("low2"), "PENDING")
        s.finish("mid")
        self.expect(s.schedule(), [("admit", "low2")])
        self.expect(s.schedule(), [], que="sin cambios no pasa nada")

    def test_03_sin_bloqueo_de_cabeza(self):
        """Una carga grande que no cabe no impide admitir otras más pequeñas detrás."""
        s = self.m.CohortScheduler({"q": 4, "r": 0})
        s.submit("small0", "q", 1)
        self.expect(s.schedule(), [("admit", "small0")])
        s.submit("huge", "q", 4)
        s.submit("small1", "q", 2)
        s.submit("small2", "q", 2)
        self.expect(s.schedule(), [("admit", "small1")])
        self.expect([s.state(w) for w in ("huge", "small2")], ["PENDING", "PENDING"])

    def test_04_recuperacion_elige_victimas(self):
        """Recupera expulsando primero la de menor prioridad y, a igualdad, la admitida más recientemente."""
        s = self.m.CohortScheduler({"a": 2, "b": 6})
        for name, prio in (("a1", 1), ("a2", 0), ("a3", 0), ("a4", 1)):
            s.submit(name, "a", 2, priority=prio)
        self.expect(s.schedule(), [("admit", "a1"), ("admit", "a4"), ("admit", "a2"), ("admit", "a3")])
        s.submit("b1", "b", 3)
        # libres 0; b1 necesita 3: candidatas por (prio, más reciente): a3, a2, a4, a1 -> a3 (2) + a2 (2)
        self.expect(s.schedule(), [("preempt", "a3"), ("preempt", "a2"), ("admit", "b1")])
        self.expect((s.usage("a"), s.usage("b")), (4, 3))

    def test_05_recuperacion_no_baja_del_nominal(self):
        """Solo se expulsan cargas de colas que siguen tomando prestado; si no basta, no se expulsa a nadie."""
        s = self.m.CohortScheduler({"a": 4, "b": 4, "c": 4})
        s.submit("b1", "b", 6)       # b: 6 (presta 2)
        s.submit("a1", "a", 3)
        s.submit("a2", "a", 3)       # a: 6 (presta 2)
        self.expect(s.schedule(), [("admit", "b1"), ("admit", "a1"), ("admit", "a2")])
        s.submit("c1", "c", 4)       # necesita 4; libres 0. Tras a2, 'a' queda en 3 (< 4): a1 ya no es candidata
        self.expect(s.schedule(), [("preempt", "a2"), ("preempt", "b1"), ("admit", "c1")])
        self.expect([s.state(w) for w in ("a1", "a2", "b1")], ["ADMITTED", "PENDING", "PENDING"])
        s2 = self.m.CohortScheduler({"a": 4, "b": 4})
        s2.submit("a1", "a", 5)
        self.expect(s2.schedule(), [("admit", "a1")])
        s2.submit("b0", "b", 3)
        self.expect(s2.schedule(), [("admit", "b0")])
        s2.submit("b2", "b", 4)      # fuera de su nominal (3 + 4 > 4): no puede recuperar
        self.expect(s2.schedule(), [])
        self.expect(s2.state("a1"), "ADMITTED")

    def test_06_recupera_solo_de_quien_presta(self):
        """Recupera de la cola que toma prestado aunque otras colas estén llenas dentro de su nominal."""
        s = self.m.CohortScheduler({"a": 2, "b": 4, "c": 2})
        s.submit("a1", "a", 3)       # a presta 1
        s.submit("c1", "c", 2)
        s.submit("b1", "b", 3)
        self.expect(s.schedule(), [("admit", "a1"), ("admit", "c1"), ("admit", "b1")])
        s.submit("b2", "b", 1)       # b: 3 + 1 <= 4; libres 0; candidata a1 (3) -> basta
        self.expect(s.schedule(), [("preempt", "a1"), ("admit", "b2")])
        t = self.m.CohortScheduler({"a": 2, "b": 4})
        t.submit("b1", "b", 1)
        t.submit("a1", "a", 3)       # a presta 1
        self.expect(t.schedule(), [("admit", "b1"), ("admit", "a1")])
        t.submit("b2", "b", 3)       # b: 1 + 3 = 4 <= 4; libres 2; necesita 1 más -> a1 sí está prestando
        self.expect(t.schedule(), [("preempt", "a1"), ("admit", "b2")])

    def test_07_expulsada_no_se_reconsidera_en_el_mismo_ciclo(self):
        """Una carga expulsada vuelve a pendiente pero no se reconsidera hasta el siguiente schedule()."""
        s = self.m.CohortScheduler({"a": 1, "b": 5})
        s.submit("a1", "a", 5)
        s.submit("a2", "a", 1)       # a: 6 (presta 5), cohorte llena
        self.expect(s.schedule(), [("admit", "a1"), ("admit", "a2")])
        s.submit("b1", "b", 2)       # necesita 2: a2 (1) y luego a1 (5); quedan 4 libres
        self.expect(s.schedule(), [("preempt", "a2"), ("preempt", "a1"), ("admit", "b1")],
                    que="a2 cabría en los 4 libres, pero no se reconsidera en este ciclo")
        self.expect(s.schedule(), [("admit", "a2")], que="siguiente ciclo: a1 (5) no cabe, a2 sí")

    def test_08_finish_y_errores(self):
        """finish libera cuota o cancela pendientes; errores con ValueError/KeyError."""
        s = self.m.CohortScheduler({"a": 2})
        s.submit("x", "a", 2)
        s.submit("y", "a", 1)
        self.expect(s.schedule(), [("admit", "x")])
        s.finish("y")                # cancelar una pendiente
        with self.assertRaises(KeyError):
            s.state("y")
        s.finish("x")
        self.expect(s.usage("a"), 0)
        with self.assertRaises(KeyError):
            s.finish("x")
        with self.assertRaises(KeyError):
            s.usage("zz")
        s.submit("z", "a", 1)
        with self.assertRaises(ValueError, msg="carga duplicada"):
            s.submit("z", "a", 1)
        for args in (("w", "nope", 1), ("w", "a", 0), ("w", "a", 1.5), ("w", "a", True)):
            with self.assertRaises(ValueError, msg=f"submit{args}"):
                s.submit(*args)
        for nominal, limit in (({"a": -1}, None), ({"a": 1.0}, None), ({"a": 1}, {"b": 1}), ({"a": 1}, {"a": -1})):
            with self.assertRaises(ValueError, msg=f"nominal={nominal} borrowing_limit={limit}"):
                self.m.CohortScheduler(nominal, borrowing_limit=limit)

    def test_09_aleatorio_contra_modelo(self):
        """300 escenarios aleatorios comparados con una implementación literal del enunciado."""
        rng = random.Random(38)
        for case in range(300):
            queues = {f"q{i}": rng.randint(0, 6) for i in range(rng.randint(1, 4))}
            limit = {q: rng.randint(0, 4) for q in queues if rng.random() < 0.3}
            s, m = self.m.CohortScheduler(queues, borrowing_limit=limit), Model(queues, limit)
            live, k = [], 0
            for step in range(40):
                r = rng.random()
                if r < 0.5 or not live:
                    name, q = f"w{k}", rng.choice(sorted(queues))
                    g, p = rng.randint(1, 5), rng.randint(0, 2)
                    k += 1
                    s.submit(name, q, g, priority=p)
                    m.submit(name, q, g, p)
                    live.append(name)
                elif r < 0.7:
                    name = live.pop(rng.randrange(len(live)))
                    s.finish(name)
                    m.finish(name)
                else:
                    got, want = s.schedule(), m.schedule()
                    self.assertEqual(got, want, f"caso {case}, paso {step}: nominal={queues} límite={limit}\n"
                                                f"  esperado {brief(want)}\n  obtenido {brief(got)}")
                    for q in queues:
                        self.assertEqual(s.usage(q), m.usage(q), f"caso {case}: usage({q})")

    def test_99_rendimiento(self):
        """150 colas, 30 000 cargas y 1 500 ciclos de schedule() con préstamos y recuperaciones."""
        rng = random.Random(3899)
        queues = {f"team{i:03d}": rng.randint(4, 32) for i in range(150)}
        names = sorted(queues)
        s = self.m.CohortScheduler(queues)
        admitted_events = 0
        with self.time_limit(6.0, "1 500 ciclos de schedule() con 30 000 cargas"):
            k = 0
            running = []
            for cycle in range(1500):
                for _ in range(20):
                    s.submit(f"w{k}", rng.choice(names), rng.randint(1, 8), priority=rng.randint(0, 3))
                    running.append(f"w{k}")
                    k += 1
                for ev, name in s.schedule():
                    admitted_events += ev == "admit"
                # terminan unas cuantas cargas (admitidas o pendientes)
                for _ in range(19):
                    if running:
                        s.finish(running.pop(rng.randrange(len(running))))
        self.assertGreater(admitted_events, 1000, "deberían admitirse muchas cargas")
