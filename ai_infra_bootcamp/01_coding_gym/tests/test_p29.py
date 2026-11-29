import random

from _gym import GymTestCase, brief


def summary(trace):
    """Traza como tuplas (paso, decode, prefill, preempted, finished, used_blocks) para comparar y mostrar."""
    return [(t.step, list(t.decode), [tuple(p) for p in t.prefill], list(t.preempted), list(t.finished), t.used_blocks)
            for t in trace]


def workload(seed, n, max_arrival, prompt=(1, 40), new=(1, 12)):
    rng = random.Random(seed)
    return [(i + 1, rng.randint(0, max_arrival), rng.randint(*prompt), rng.randint(*new)) for i in range(n)]


class TestContinuousBatching(GymTestCase):
    PROBLEM = "p29_continuous_batching"

    def sim(self, cfg, reqs):
        sched = self.m.Scheduler(*cfg)
        res = sched.run([self.m.Request(*r) for r in reqs])
        return sched, [(r.id, r.first_token_step, r.finish_step, r.preemptions) for r in res]

    def check(self, cfg, reqs, results, trace):
        sched, got = self.sim(cfg, reqs)
        self.expect(got, results, config=cfg, requests=reqs)
        got_trace = summary(sched.trace)
        for i, (g, e) in enumerate(zip(got_trace, trace)):
            if g != e:
                self.fail(f"config={cfg} requests={brief(reqs)}\n  paso #{i} de la traza\n  esperado: {e}\n  obtenido: {g}\n"
                          "  (formato: paso, decode, prefill, preempted, finished, used_blocks)")
        self.assertEqual(len(got_trace), len(trace), f"número de pasos en la traza (config={cfg})")

    def check_invariants(self, cfg, reqs, sched, results):
        budget, max_seqs, num_blocks, _ = cfg
        by_id = {r[0]: r for r in reqs}
        steps = [t.step for t in sched.trace]
        self.assertEqual(steps, sorted(set(steps)), "los pasos de la traza deben ser estrictamente crecientes")
        preempts, finish_at = {}, {}
        gen = {rid: 0 for rid in by_id}  # tokens producidos, reconstruidos desde la traza
        left = {}  # tokens de prefill pendientes de la admisión actual (sin entrada = no está admitida)
        for t in sched.trace:
            used = len(t.decode) + sum(n for _, n in t.prefill)
            self.assertLessEqual(used, budget, f"paso {t.step}: {used} tokens superan max_tokens_per_step={budget}")
            self.assertLessEqual(len(t.decode), max_seqs, f"paso {t.step}: más decodes que max_seqs")
            self.assertLessEqual(t.used_blocks, num_blocks, f"paso {t.step}: used_blocks supera num_kv_blocks")
            produced = list(t.decode)
            for i in t.preempted:
                preempts[i] = preempts.get(i, 0) + 1
                left.pop(i, None)  # pierde su KV: la próxima admisión recalcula prompt + generados
            for i, n in t.prefill:
                if i not in left:
                    left[i] = by_id[i][2] + gen[i]
                self.assertTrue(0 < n <= left[i], f"paso {t.step}: la petición {i} procesa {n} tokens de prefill y le faltan {left[i]}")
                left[i] -= n
                if left[i] == 0:
                    produced.append(i)
            for i in produced:
                gen[i] += 1
            for i in t.finished:
                left.pop(i, None)
                self.assertNotIn(i, finish_at, f"la petición {i} termina dos veces")
                finish_at[i] = t.step
        self.assertEqual(sorted(finish_at), sorted(by_id), "todas las peticiones deben terminar exactamente una vez")
        for rid, first, finish, pre in results:
            _, arrival, _, new = by_id[rid]
            self.assertTrue(arrival <= first <= finish, f"petición {rid}: llegada {arrival} <= primer token {first} <= fin {finish}")
            self.assertEqual(finish, finish_at[rid], f"petición {rid}: finish_step no coincide con la traza")
            self.assertEqual(pre, preempts.get(rid, 0), f"petición {rid}: preemptions no coincide con la traza")
            # cada prefill completado produce 1 token y cada decode otro
            self.assertEqual(gen[rid], new, f"petición {rid}: tokens producidos según la traza != max_new_tokens")

    def test_01_ejemplo_1_del_enunciado(self):
        """Ejemplo 1: chunked prefill, primer token al completar el prefill y límite de max_seqs."""
        self.check((8, 2, 6, 4), [(1, 0, 10, 3), (2, 0, 3, 2), (3, 1, 2, 1)],
                   [(1, 1, 3, 0), (2, 1, 2, 0), (3, 3, 3, 0)],
                   [(0, [], [(1, 8)], [], [], 3),
                    (1, [], [(1, 2), (2, 3)], [], [], 4),
                    (2, [1, 2], [], [], [2], 4),
                    (3, [1], [(3, 2)], [], [1, 3], 4)])

    def test_02_ejemplo_2_preemption(self):
        """Ejemplo 2: sin bloques se expulsa la más reciente, no se admite en ese paso y se recalcula prompt + generados."""
        self.check((16, 3, 4, 2), [(1, 0, 3, 3), (2, 0, 3, 3)],
                   [(1, 0, 2, 0), (2, 0, 3, 1)],
                   [(0, [], [(1, 3), (2, 3)], [], [], 4),
                    (1, [1, 2], [], [], [], 4),
                    (2, [1], [], [2], [1], 3),
                    (3, [], [(2, 5)], [], [2], 3)])

    def test_03_una_peticion_con_prefill_troceado(self):
        """Un prompt mayor que el presupuesto se procesa en trozos; el primer token sale al terminar el último trozo."""
        self.check((4, 1, 10, 4), [(7, 0, 10, 2)],
                   [(7, 2, 3, 0)],
                   [(0, [], [(7, 4)], [], [], 3), (1, [], [(7, 4)], [], [], 3),
                    (2, [], [(7, 2)], [], [], 3), (3, [7], [], [], [7], 3)])

    def test_04_max_new_tokens_1_termina_en_el_prefill(self):
        """Con max_new_tokens=1 la petición termina en el mismo paso en que completa su prefill."""
        self.check((8, 2, 4, 4), [(1, 0, 5, 1), (2, 0, 2, 1)],
                   [(1, 0, 0, 0), (2, 0, 0, 0)],
                   [(0, [], [(1, 5), (2, 2)], [], [1, 2], 3)])

    def test_05_decode_antes_que_prefill_y_reparto_del_presupuesto(self):
        """El decode va primero; luego se continúan prefills a medias y solo después se admite."""
        self.check((3, 3, 10, 4), [(1, 0, 2, 4), (2, 0, 2, 4), (3, 1, 5, 1)],
                   [(1, 0, 3, 0), (2, 1, 4, 0), (3, 4, 4, 0)],
                   [(0, [], [(1, 2), (2, 1)], [], [], 2),
                    (1, [1], [(2, 1), (3, 1)], [], [], 4),
                    (2, [1, 2], [(3, 1)], [], [], 4),
                    (3, [1, 2], [(3, 1)], [], [1], 5),
                    (4, [2], [(3, 2)], [], [2, 3], 4)])

    def test_06_max_seqs_limita_las_secuencias_activas(self):
        """Con max_seqs=1 las peticiones se atienden de una en una aunque sobre presupuesto."""
        self.check((10, 1, 10, 4), [(1, 0, 2, 2), (2, 0, 2, 2), (3, 0, 2, 2)],
                   [(1, 0, 1, 0), (2, 2, 3, 0), (3, 4, 5, 0)],
                   [(0, [], [(1, 2)], [], [], 1), (1, [1], [], [], [1], 1),
                    (2, [], [(2, 2)], [], [], 1), (3, [2], [], [], [2], 1),
                    (4, [], [(3, 2)], [], [], 1), (5, [3], [], [], [3], 1)])

    def test_07_admision_fcfs_estricta(self):
        """Si la primera de la cola no cabe en la KV-cache, las de detrás esperan aunque cupieran."""
        self.check((16, 4, 4, 4), [(1, 0, 8, 4), (2, 0, 9, 1), (3, 0, 1, 1)],
                   [(1, 0, 3, 0), (2, 4, 4, 0), (3, 4, 4, 0)],
                   [(0, [], [(1, 8)], [], [], 2), (1, [1], [], [], [], 3), (2, [1], [], [], [], 3),
                    (3, [1], [], [], [1], 3), (4, [], [(2, 9), (3, 1)], [], [2, 3], 4)])

    def test_08_bloques_nuevos_al_llenar_el_ultimo(self):
        """En decode se pide un bloque nuevo solo cuando `computed` es múltiplo de block_size."""
        self.check((4, 1, 10, 2), [(1, 0, 1, 6)],
                   [(1, 0, 5, 0)],
                   [(0, [], [(1, 1)], [], [], 1), (1, [1], [], [], [], 1), (2, [1], [], [], [], 2),
                    (3, [1], [], [], [], 2), (4, [1], [], [], [], 3), (5, [1], [], [], [1], 3)])

    def test_09_varias_expulsiones_y_autoexpulsion(self):
        """Una secuencia puede expulsarse a sí misma; las expulsadas vuelven al principio de la cola en orden de admisión."""
        self.check((16, 3, 6, 2), [(1, 0, 4, 4), (2, 0, 2, 4), (3, 0, 2, 4)],
                   [(1, 0, 3, 0), (2, 0, 4, 1), (3, 0, 6, 1)],
                   [(0, [], [(1, 4), (2, 2), (3, 2)], [], [], 4),
                    (1, [1, 2], [], [3], [], 5),
                    (2, [1, 2], [], [], [], 5),
                    (3, [1], [], [2], [1], 4),
                    (4, [], [(2, 5), (3, 3)], [], [2], 5),
                    (5, [3], [], [], [], 2),
                    (6, [3], [], [], [3], 3)])

    def test_10_pasos_ociosos_y_orden_de_resultados(self):
        """Sin trabajo el reloj salta a la siguiente llegada; los resultados salen en el orden de la entrada."""
        self.check((8, 2, 8, 4), [(1, 100, 3, 2), (2, 105, 2, 1)],
                   [(1, 100, 101, 0), (2, 105, 105, 0)],
                   [(100, [], [(1, 3)], [], [], 1), (101, [1], [], [], [1], 1), (105, [], [(2, 2)], [], [2], 1)])
        self.check((4, 4, 20, 4), [(30, 2, 2, 1), (10, 0, 2, 1), (20, 2, 2, 1)],
                   [(30, 2, 2, 0), (10, 0, 0, 0), (20, 2, 2, 0)],
                   [(0, [], [(10, 2)], [], [10], 1), (2, [], [(30, 2), (20, 2)], [], [30, 20], 2)])

    def test_11_validacion(self):
        """Parámetros o peticiones inválidos lanzan ValueError (incluida una petición que nunca cabe en la caché)."""
        S, R = self.m.Scheduler, self.m.Request
        for cfg in [(0, 1, 1, 1), (4, 0, 1, 1), (4, 1, 0, 1), (4, 1, 1, 0), (2, 3, 4, 4), (True, 1, 4, 4), (4.0, 1, 4, 4)]:
            with self.assertRaises(ValueError, msg=f"Scheduler{cfg} debería lanzar ValueError"):
                S(*cfg)
        bad = [[R(1, 0, 2, 2), R(1, 1, 2, 2)], [R(1, -1, 2, 2)], [R(1, 0, 0, 2)], [R(1, 0, 2, 0)],
               [R(1, 0, 8, 2)]]  # la última necesitaría ceil((8+2-1)/4) = 3 bloques y solo hay 2
        for reqs in bad:
            with self.assertRaises(ValueError, msg=f"run({brief(reqs)}) debería lanzar ValueError"):
                S(4, 1, 2, 4).run(reqs)
        res = S(4, 1, 2, 4).run([R(1, 0, 7, 2)])  # justo cabe: ceil((7+2-1)/4) = 2
        self.assertEqual(len(res), 1)

    def test_12_invariantes_en_cargas_aleatorias(self):
        """Cargas aleatorias (semilla fija): presupuesto, bloques, tokens producidos y coherencia traza/resultados."""
        for seed, cfg, n, arr in [(1, (16, 4, 12, 4), 40, 30), (2, (32, 8, 20, 8), 60, 10),
                                  (3, (8, 8, 9, 2), 30, 5), (4, (64, 16, 40, 16), 80, 50)]:
            reqs = workload(seed, n, arr, prompt=(1, 30), new=(1, 10))
            bs, blocks = cfg[3], cfg[2]
            reqs = [r for r in reqs if -(-(r[2] + r[3] - 1) // bs) <= blocks]
            sched, res = self.sim(cfg, reqs)
            self.assertEqual([r[0] for r in res], [r[0] for r in reqs], "un resultado por petición, en el orden de la entrada")
            self.check_invariants(cfg, reqs, sched, res)

    def test_13_resultado_exacto_con_presion_de_memoria(self):
        """Carga con muchas preemptions: resultados exactos (comprueba todas las reglas a la vez)."""
        cfg = (12, 6, 10, 4)
        reqs = [r for r in workload(29, 24, 12, prompt=(1, 20), new=(1, 16)) if -(-(r[2] + r[3] - 1) // 4) <= 10]
        sched, res = self.sim(cfg, reqs)
        self.check_invariants(cfg, reqs, sched, res)
        self.expect(sum(r[3] for r in res) > 0, True, detalle="esta carga debe provocar preemptions")
        self.expect(res, EXPECTED_13, config=cfg, requests=reqs)

    def test_14_run_es_independiente(self):
        """Dos llamadas a run dan lo mismo y la traza se sobrescribe (no se acumula)."""
        cfg = (16, 4, 12, 4)
        reqs = [self.m.Request(*r) for r in workload(7, 20, 10, prompt=(1, 20), new=(1, 8))]
        sched = self.m.Scheduler(*cfg)
        first = sched.run(reqs)
        t1 = summary(sched.trace)
        second = sched.run(reqs)
        self.assertEqual(first, second, "run no debe depender de llamadas anteriores")
        self.assertEqual(summary(sched.trace), t1, "la traza debe ser la de la última simulación (sin acumular)")

    def test_99_rendimiento(self):
        """6 000 peticiones y ~9 000 pasos: O(pasos × activas), sin recorrer todas las peticiones en cada paso."""
        cfg = (64, 32, 2000, 16)
        rng = random.Random(9929)
        reqs = [self.m.Request(i, rng.randint(0, 9_000), rng.randint(8, 60), rng.randint(1, 8)) for i in range(6_000)]
        sched = self.m.Scheduler(*cfg)
        with self.time_limit(1.0, "simular 6 000 peticiones"):
            res = sched.run(reqs)
        self.assertEqual(len(res), len(reqs))
        self.assertTrue(all(r.finish_step >= r.first_token_step >= 0 for r in res[:200]), "resultados incoherentes")


# (id, first_token_step, finish_step, preemptions) de la carga del test 13, obtenidos con la solución de referencia
# (cuyas reglas se comprobaron a mano con los ejemplos de los tests 01-10).
EXPECTED_13 = [
    (1, 64, 80, 1), (2, 93, 102, 0), (3, 2, 23, 1), (4, 58, 58, 0), (5, 0, 14, 0), (6, 120, 140, 1),
    (7, 18, 34, 1), (8, 104, 117, 1), (9, 132, 146, 0), (10, 26, 42, 1), (11, 144, 150, 0), (12, 66, 89, 1),
    (13, 44, 51, 1), (14, 60, 64, 0), (15, 147, 156, 0), (16, 105, 129, 1), (17, 119, 133, 2), (18, 26, 40, 1),
    (19, 135, 142, 1), (20, 82, 91, 1), (21, 64, 78, 0), (22, 46, 56, 1), (23, 54, 62, 0), (24, 0, 12, 0),
]
