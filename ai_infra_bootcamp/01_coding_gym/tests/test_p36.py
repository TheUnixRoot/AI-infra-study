import random

from _gym import GymTestCase, brief


class TestJobLifecycle(GymTestCase):
    PROBLEM = "p36_job_lifecycle"

    def run_to_running(self, s, job):
        s.admit(job)
        s.start(job)

    # ------------------------------------------------------------------ enunciado
    def test_01_ejemplos_del_enunciado(self):
        """El ejemplo completo del enunciado (submit idempotente, reintento, preemption y cancelación)."""
        s = self.m.JobStore(max_retries=1)
        a = s.submit({"image": "train:v3", "gpus": 8}, idempotency_key="run-42")
        self.expect(a, "job-1")
        self.expect(s.submit({"image": "train:v3", "gpus": 8}, idempotency_key="run-42"), "job-1")
        with self.assertRaises(self.m.IdempotencyConflict, msg="misma clave con otro spec"):
            s.submit({"image": "train:v4", "gpus": 8}, idempotency_key="run-42")
        self.run_to_running(s, a)
        s.finish(a, ok=False, retryable=True)
        self.expect(s.status(a), {"state": "PENDING", "attempt": 2, "preemptions": 0})
        s.admit(a)
        s.preempt(a)
        self.expect(s.status(a), {"state": "PENDING", "attempt": 2, "preemptions": 1})
        self.run_to_running(s, a)
        self.expect(s.cancel(a), "CANCELLING")
        s.finish(a, ok=True)
        self.expect(s.status(a)["state"], "CANCELLED")
        self.expect(s.history(a), ["PENDING", "ADMITTED", "RUNNING", "PENDING", "ADMITTED", "PENDING",
                                   "ADMITTED", "RUNNING", "CANCELLING", "CANCELLED"])
        self.expect(s.jobs("CANCELLED"), ["job-1"])
        self.expect(s.jobs(), ["job-1"])

    # ------------------------------------------------------------------ submit e idempotencia
    def test_02_ids_y_submit_sin_clave(self):
        """Ids consecutivos job-1, job-2...; sin clave cada submit crea un job nuevo."""
        s = self.m.JobStore()
        ids = [s.submit({"gpus": 1}) for _ in range(3)]
        self.expect(ids, ["job-1", "job-2", "job-3"])
        self.expect(s.status("job-2"), {"state": "PENDING", "attempt": 1, "preemptions": 0})
        self.expect(s.history("job-3"), ["PENDING"])
        self.expect(s.jobs("PENDING"), ids)

    def test_03_idempotencia_en_cualquier_estado(self):
        """Repetir submit con la misma clave y spec devuelve el job original aunque ya haya terminado."""
        s = self.m.JobStore()
        spec = {"image": "x", "args": ["--lr", 0.1], "env": {"A": "1"}, "dry": False, "n": None}
        a = s.submit(spec, idempotency_key="k")
        self.run_to_running(s, a)
        s.finish(a, ok=True)
        again = s.submit({"image": "x", "args": ["--lr", 0.1], "env": {"A": "1"}, "dry": False, "n": None},
                         idempotency_key="k")
        self.expect(again, a)
        self.expect(s.jobs(), [a], que="no debe crear un job nuevo")
        b = s.submit(spec, idempotency_key="otra")
        self.expect(b, "job-2")
        with self.assertRaises(self.m.IdempotencyConflict):
            s.submit({**spec, "image": "y"}, idempotency_key="k")
        self.expect(s.jobs(), [a, b], que="un conflicto no crea jobs")
        # un submit sin clave nunca se deduplica
        self.expect(s.submit(spec), "job-3")

    def test_04_copia_del_spec(self):
        """El job guarda una copia: mutar el dict del cliente (o el devuelto por spec) no lo cambia."""
        s = self.m.JobStore()
        spec = {"image": "train:v1", "resources": {"gpus": 8}, "args": ["a"]}
        a = s.submit(spec, idempotency_key="k")
        spec["resources"]["gpus"] = 64
        spec["args"].append("b")
        self.expect(s.spec(a), {"image": "train:v1", "resources": {"gpus": 8}, "args": ["a"]})
        got = s.spec(a)
        got["image"] = "hack"
        got["resources"]["gpus"] = 1
        self.expect(s.spec(a), {"image": "train:v1", "resources": {"gpus": 8}, "args": ["a"]})
        # el spec mutado del cliente ya no es igual al original: es un conflicto, no un duplicado
        with self.assertRaises(self.m.IdempotencyConflict):
            s.submit(spec, idempotency_key="k")

    # ------------------------------------------------------------------ máquina de estados
    def test_05_camino_feliz_y_fallo_sin_reintento(self):
        """PENDING → ADMITTED → RUNNING → SUCCEEDED, y un error no reintentable acaba en FAILED."""
        s = self.m.JobStore()
        a, b = s.submit({"n": 1}), s.submit({"n": 2})
        self.run_to_running(s, a)
        s.finish(a, ok=True)
        self.expect(s.history(a), ["PENDING", "ADMITTED", "RUNNING", "SUCCEEDED"])
        self.run_to_running(s, b)
        s.finish(b, ok=False)          # retryable=False por defecto (error del usuario)
        self.expect(s.status(b), {"state": "FAILED", "attempt": 1, "preemptions": 0})

    def test_06_reintentos_agotados(self):
        """Con max_retries=2 hay como mucho 3 intentos; con max_retries=0, ninguno extra."""
        s = self.m.JobStore(max_retries=2)
        a = s.submit({})
        for attempt in (1, 2, 3):
            self.expect(s.status(a)["attempt"], attempt)
            self.run_to_running(s, a)
            s.finish(a, ok=False, retryable=True)
        self.expect(s.status(a), {"state": "FAILED", "attempt": 3, "preemptions": 0})
        z = self.m.JobStore(max_retries=0)
        b = z.submit({})
        self.run_to_running(z, b)
        z.finish(b, ok=False, retryable=True)
        self.expect(z.status(b), {"state": "FAILED", "attempt": 1, "preemptions": 0})

    def test_07_preemption_no_gasta_reintentos(self):
        """Preempt desde ADMITTED o RUNNING vuelve a PENDING sin cambiar attempt; varias veces seguidas."""
        s = self.m.JobStore(max_retries=0)
        a = s.submit({})
        for _ in range(5):
            self.run_to_running(s, a)
            s.preempt(a)
            s.admit(a)
            s.preempt(a)
        self.expect(s.status(a), {"state": "PENDING", "attempt": 1, "preemptions": 10})
        self.run_to_running(s, a)
        s.finish(a, ok=True)
        self.expect(s.status(a)["state"], "SUCCEEDED")

    def test_08_cancelacion(self):
        """cancel: PENDING/ADMITTED → CANCELLED; RUNNING → CANCELLING → CANCELLED; idempotente en terminales."""
        s = self.m.JobStore()
        p, ad, r, done, r2 = (s.submit({"i": i}) for i in range(5))
        self.expect(s.cancel(p), "CANCELLED")
        s.admit(ad)
        self.expect(s.cancel(ad), "CANCELLED")
        self.run_to_running(s, r)
        self.expect(s.cancel(r), "CANCELLING")
        self.expect(s.cancel(r), "CANCELLING", que="cancelar dos veces no hace nada")
        s.finish(r, ok=False, retryable=True)   # aunque sea reintentable: se quería cancelar
        self.expect(s.status(r), {"state": "CANCELLED", "attempt": 1, "preemptions": 0})
        self.expect(s.cancel(r), "CANCELLED")
        self.run_to_running(s, done)
        s.finish(done, ok=True)
        self.expect(s.cancel(done), "SUCCEEDED")
        self.expect(s.history(done), ["PENDING", "ADMITTED", "RUNNING", "SUCCEEDED"])
        self.run_to_running(s, r2)
        s.cancel(r2)
        s.preempt(r2)
        self.expect(s.status(r2), {"state": "CANCELLED", "attempt": 1, "preemptions": 0})
        self.expect(s.history(p), ["PENDING", "CANCELLED"])

    def test_09_transiciones_invalidas(self):
        """Las operaciones no permitidas lanzan InvalidTransition y no cambian el job."""
        s = self.m.JobStore()
        a = s.submit({})
        bad = [("start", a), ("finish", a), ("preempt", a)]
        for op, job in bad:
            with self.assertRaises(self.m.InvalidTransition, msg=f"{op} sobre PENDING"):
                getattr(s, op)(job, *((True,) if op == "finish" else ()))
        s.admit(a)
        for op in ("admit", "finish"):
            with self.assertRaises(self.m.InvalidTransition, msg=f"{op} sobre ADMITTED"):
                getattr(s, op)(a, *((True,) if op == "finish" else ()))
        s.start(a)
        for op in ("admit", "start"):
            with self.assertRaises(self.m.InvalidTransition, msg=f"{op} sobre RUNNING"):
                getattr(s, op)(a)
        s.cancel(a)
        for op in ("admit", "start"):
            with self.assertRaises(self.m.InvalidTransition, msg=f"{op} sobre CANCELLING"):
                getattr(s, op)(a)
        s.finish(a, ok=True)
        for op, args in (("admit", ()), ("start", ()), ("finish", (True,)), ("preempt", ())):
            with self.assertRaises(self.m.InvalidTransition, msg=f"{op} sobre CANCELLED"):
                getattr(s, op)(a, *args)
        self.expect(s.history(a), ["PENDING", "ADMITTED", "RUNNING", "CANCELLING", "CANCELLED"])
        self.expect(s.status(a), {"state": "CANCELLED", "attempt": 1, "preemptions": 0})

    def test_10_errores_de_entrada(self):
        """Id desconocido → JobNotFound (es un KeyError); estado desconocido → ValueError; max_retries < 0 → ValueError."""
        self.assertTrue(issubclass(self.m.JobNotFound, KeyError), "JobNotFound debe heredar de KeyError")
        s = self.m.JobStore()
        for op, args in (("admit", ()), ("start", ()), ("finish", (True,)), ("preempt", ()), ("cancel", ()),
                         ("status", ()), ("history", ()), ("spec", ())):
            with self.assertRaises(self.m.JobNotFound, msg=f"{op}('job-9')"):
                getattr(s, op)("job-9", *args)
        with self.assertRaises(ValueError):
            s.jobs("DONE")
        for bad in (-1, 1.5, True):
            with self.assertRaises(ValueError, msg=f"max_retries={bad!r}"):
                self.m.JobStore(max_retries=bad)

    def test_11_listado_por_estado_en_orden_de_creacion(self):
        """jobs(state) devuelve los ids en orden de creación (job-2 antes que job-10), aunque cambien de estado."""
        s = self.m.JobStore()
        ids = [s.submit({"i": i}) for i in range(12)]
        for j in reversed(ids):          # admitidos en orden inverso
            s.admit(j)
        for j in (ids[10], ids[1], ids[5]):
            s.start(j)
        self.expect(s.jobs("RUNNING"), ["job-2", "job-6", "job-11"])
        s.preempt(ids[10])
        s.preempt(ids[0])
        self.expect(s.jobs("PENDING"), ["job-1", "job-11"])
        self.expect(len(s.jobs("ADMITTED")), 8)
        self.expect(s.jobs("SUCCEEDED"), [])
        self.expect(s.jobs(), ids)

    def test_12_aleatorio_contra_modelo(self):
        """Secuencias aleatorias de operaciones contra un modelo simple del enunciado."""
        rng = random.Random(36)
        allowed = {"admit": {"PENDING": "ADMITTED"}, "start": {"ADMITTED": "RUNNING"}}
        for _ in range(30):
            mr = rng.randrange(0, 3)
            s = self.m.JobStore(max_retries=mr)
            model = {}
            for _step in range(200):
                if not model or rng.random() < 0.15:
                    j = s.submit({"x": rng.randrange(5)})
                    model[j] = {"state": "PENDING", "attempt": 1, "preemptions": 0}
                    continue
                j = rng.choice(sorted(model))
                st = model[j]
                op = rng.choice(["admit", "start", "finish", "preempt", "cancel"])
                ok, retry = rng.random() < 0.5, rng.random() < 0.5
                expect_err = False
                if op in allowed:
                    if st["state"] in allowed[op]:
                        st["state"] = allowed[op][st["state"]]
                    else:
                        expect_err = True
                elif op == "finish":
                    if st["state"] == "CANCELLING":
                        st["state"] = "CANCELLED"
                    elif st["state"] != "RUNNING":
                        expect_err = True
                    elif ok:
                        st["state"] = "SUCCEEDED"
                    elif retry and st["attempt"] <= mr:
                        st["state"], st["attempt"] = "PENDING", st["attempt"] + 1
                    else:
                        st["state"] = "FAILED"
                elif op == "preempt":
                    if st["state"] == "CANCELLING":
                        st["state"] = "CANCELLED"
                    elif st["state"] in ("ADMITTED", "RUNNING"):
                        st["state"], st["preemptions"] = "PENDING", st["preemptions"] + 1
                    else:
                        expect_err = True
                else:
                    st["state"] = {"PENDING": "CANCELLED", "ADMITTED": "CANCELLED",
                                   "RUNNING": "CANCELLING"}.get(st["state"], st["state"])
                args = (ok, retry) if op == "finish" else ()
                if expect_err:
                    with self.assertRaises(self.m.InvalidTransition, msg=f"{op} sobre {st['state']}"):
                        getattr(s, op)(j, *args)
                else:
                    getattr(s, op)(j, *args)
                self.assertEqual(s.status(j), st, f"tras {op}{args} sobre {j}")
            for state in ("PENDING", "ADMITTED", "RUNNING", "CANCELLING", "SUCCEEDED", "FAILED", "CANCELLED"):
                want = [j for j in sorted(model, key=lambda k: int(k[4:])) if model[j]["state"] == state]
                self.assertEqual(s.jobs(state), want, f"jobs({state!r}): {brief(s.jobs(state))}")

    # ------------------------------------------------------------------ rendimiento
    def test_99_rendimiento(self):
        """100 000 jobs con clave, reintentos del cliente y consultas jobs('RUNNING') frecuentes."""
        s = self.m.JobStore(max_retries=1)
        n = 100_000
        with self.time_limit(4.0, "100 000 submits + 100 000 reintentos + transiciones + 2 000 listados"):
            ids = [s.submit({"run": i, "gpus": 8}, idempotency_key=f"k{i}") for i in range(n)]
            for i in range(n):
                if s.submit({"run": i, "gpus": 8}, idempotency_key=f"k{i}") != ids[i]:
                    self.fail(f"el reintento de k{i} devolvió otro id")
            for j in ids:
                s.admit(j)
            running = []
            for i, j in enumerate(ids):
                s.start(j)
                running.append(j)
                if len(running) > 5:
                    s.finish(running.pop(0), ok=True)
                if i % 50 == 0:
                    if len(s.jobs("RUNNING")) > 6:
                        self.fail("demasiados jobs en RUNNING")
        self.expect(len(s.jobs("SUCCEEDED")), n - 5)
