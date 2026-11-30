"""Extremo a extremo con procesos REALES: Platform + LocalExecutor + training/train_ddp.py (2 workers, gloo, CPU).

El worker 1 falla en el paso 12 con exit 75 (fallo de infraestructura) -> la plataforma lo clasifica, reintenta, y el
intento 2 reanuda desde el checkpoint del paso 10 -> SUCCEEDED con attempt=2. Depende de los ejercicios 1, 3 y 4.
Si defines ``B56_E2E_OUT=<fichero.json>``, escribe ahí el resumen medido (lo usa tools/smoke.py para el artefacto).
"""
from __future__ import annotations

import json
import os
import tempfile
import time
import unittest
from pathlib import Path

import yaml
from _target import LAB_DIR, TARGET, LabTestCase, skip_unless, tenants_cfg

STEPS, CRASH_AT, CKPT_EVERY = 30, 12, 5


def wait_terminal(platform, job_id, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = platform.get(job_id)
        if job.state in ("SUCCEEDED", "FAILED", "CANCELLED"):
            return job
        time.sleep(0.1)
    raise TimeoutError(f"{job_id} sigue en {platform.get(job_id).state}")


@skip_unless("torch", "pydantic")
class TestEndToEndLocal(LabTestCase):
    def setUp(self):
        from mlp.controller import Platform
        from mlp.executors import LocalExecutor
        from mlp.quota import QuotaManager
        from mlp.store import JobStore
        self.tmp = tempfile.TemporaryDirectory(prefix="b56_e2e_")
        self.ex = LocalExecutor(Path(self.tmp.name), cwd=LAB_DIR, grace_s=3)
        self.p = Platform(JobStore(), QuotaManager.from_config(tenants_cfg()), self.ex)

    def tearDown(self):
        time.sleep(0.2)
        self.tmp.cleanup()

    def spec(self, **over):
        from mlp.spec import JobSpec
        d = yaml.safe_load((LAB_DIR / "examples" / "job_torch_local.yaml").read_text(encoding="utf-8"))
        d.update(over)
        return JobSpec(**d)

    def test_infra_crash_then_resume_from_checkpoint(self):
        t0 = time.perf_counter()
        job, _ = self.p.submit(self.spec(), idempotency_key="e2e-1")
        job = wait_terminal(self.p, job.id, timeout=90)
        elapsed = time.perf_counter() - t0
        ckpt_dir = self.ex.checkpoint_dir(job)
        events = [json.loads(line) for line in (ckpt_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()]
        result = json.loads((ckpt_dir / "result.json").read_text(encoding="utf-8"))
        starts = [e for e in events if e["event"] == "start"]
        crash = next(e for e in events if e["event"] == "crash")
        out = {
            "target": TARGET, "job_state": job.state, "attempts": job.attempt, "exit_code_last": job.exit_code,
            "history": [h["state"] for h in job.history],
            "workers": 2, "backend": "gloo", "steps": STEPS, "ckpt_every": CKPT_EVERY,
            "crash": {"step": crash["step"], "rank": crash["rank"], "kind": crash["kind"], "exit_code": 75,
                      "classified_as": "infra"},
            "attempt_starts": [{"attempt": s["attempt"], "resumed_from_step": s["resumed_from_step"]} for s in starts],
            "final_step": result["final_step"], "final_loss": result["final_loss"], "first_loss": result["first_loss"],
            "losses": result["losses"], "seconds": round(elapsed, 2),
        }
        if os.environ.get("B56_E2E_OUT"):
            Path(os.environ["B56_E2E_OUT"]).write_text(json.dumps(out, indent=2), encoding="utf-8")
        self.assertEqual(job.state, "SUCCEEDED", job.message)
        self.assertEqual(job.attempt, 2)
        self.assertEqual(out["history"], ["PENDING", "ADMITTED", "RUNNING", "PENDING", "ADMITTED", "RUNNING", "SUCCEEDED"])
        self.assertEqual([s["resumed_from_step"] for s in starts], [0, (CRASH_AT - 1) // CKPT_EVERY * CKPT_EVERY])
        self.assertEqual((result["final_step"], len(result["losses"])), (STEPS, STEPS))
        self.assertLess(result["final_loss"], result["first_loss"])
        self.assertEqual(self.p.quota.usage()["team-a"], {"cpu": 0.0, "gpu": 0.0})   # cuota liberada

    # Procesos reales pero baratos (sin torch): exit codes, gang y cancelación del LocalExecutor.
    def py(self, code: str, **over):
        return self.spec(entrypoint=["python", "-c", code], **over)

    def test_user_error_is_not_retried_and_gang_stops_peers(self):
        code = "import os,sys,time; r=int(os.environ['RANK']); time.sleep(0.2) if r==1 else time.sleep(30); sys.exit(3)"
        t0 = time.perf_counter()
        job = wait_terminal(self.p, self.p.submit(self.py(code))[0].id, timeout=20)
        self.assertEqual((job.state, job.attempt, job.failure_class, job.exit_code), ("FAILED", 1, "user", 3))
        self.assertLess(time.perf_counter() - t0, 15)      # el rank 0 (dormido 30 s) se paró al fallar el rank 1

    def test_infra_exit_retries_until_exhausted(self):
        job = wait_terminal(self.p, self.p.submit(self.py("import sys; sys.exit(75)", max_retries=1))[0].id, timeout=20)
        self.assertEqual((job.state, job.attempt, job.failure_class), ("FAILED", 2, "infra"))

    def test_cancel_running_real_processes(self):
        job, _ = self.p.submit(self.py("import time; time.sleep(60)"))
        time.sleep(0.3)
        self.assertEqual(self.p.cancel(job.id).state, "CANCELLING")
        job = wait_terminal(self.p, job.id, timeout=15)
        self.assertEqual(job.state, "CANCELLED")
        self.assertEqual(self.p.quota.usage()["team-a"], {"cpu": 0.0, "gpu": 0.0})


if __name__ == "__main__":
    unittest.main()
