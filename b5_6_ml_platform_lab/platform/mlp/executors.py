"""Executors: CÓMO se ejecuta un job admitido. La plataforma solo conoce esta interfaz (enchufable).

- ``LocalExecutor``: lanza de verdad los workers como subprocesos en esta máquina (CPU), con las variables de entorno que
  pondría ``torchrun`` (RANK, WORLD_SIZE, MASTER_ADDR...), vigila sus códigos de salida y aplica semántica de *gang*: si
  un worker falla, se para al resto (como torchrun o JobSet) y el código del primer fallo es la causa raíz.
- ``FakeExecutor``: para tests; los "procesos" terminan cuando el test llama a ``complete``.
- En un clúster, el executor sería un cliente de Kubernetes que crea el RayJob de ``kuberay.py`` (no incluido: ver k8s/).

Contrato: ``launch(job, token, on_exit)`` no bloquea; cuando TODOS los procesos del intento han terminado se llama una
sola vez ``on_exit(job_id, token, exit_code, reason)``. ``token`` identifica el intento (la plataforma ignora callbacks
de intentos antiguos). ``stop`` pide parar (cancelación o expropiación) y tampoco bloquea.
"""
from __future__ import annotations

import os
import socket
import subprocess
import sys
import threading
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Callable

from . import LAB_DIR
from .store import Job

OnExit = Callable[[str, int, "int | None", "str | None"], None]


class Executor(ABC):
    @abstractmethod
    def launch(self, job: Job, token: int, on_exit: OnExit) -> None: ...

    @abstractmethod
    def stop(self, job_id: str, token: int) -> None: ...


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class LocalExecutor(Executor):
    def __init__(self, workdir: str | Path, cwd: str | Path = LAB_DIR, grace_s: float = 3.0, poll_s: float = 0.05):
        self.workdir = Path(workdir)
        self.cwd = Path(cwd)
        self.grace_s = grace_s
        self.poll_s = poll_s
        self._runs: dict[tuple[str, int], dict] = {}
        self._lock = threading.Lock()

    # -------------------------------------------------------------------------------------------
    def checkpoint_dir(self, job: Job) -> Path:
        """Persistente entre intentos: el reintento reanuda desde aquí (el contrato checkpoint + resume)."""
        d = Path(job.spec.checkpoint_dir) if job.spec.checkpoint_dir else Path("jobs") / job.id / "checkpoints"
        return d if d.is_absolute() else self.workdir / d

    def _argv(self, job: Job) -> list[str]:
        argv = list(job.spec.entrypoint)
        if argv[0] in ("python", "python3"):
            argv[0] = sys.executable   # la imagen del job no existe en local: se usa el intérprete actual
        return argv

    def _env(self, job: Job, rank: int, world: int, port: int, ckpt: Path) -> dict[str, str]:
        env = {**os.environ, **job.spec.env,
               "RANK": str(rank), "LOCAL_RANK": str(rank), "WORLD_SIZE": str(world), "LOCAL_WORLD_SIZE": str(world),
               "MASTER_ADDR": "127.0.0.1", "MASTER_PORT": str(port), "OMP_NUM_THREADS": "1",
               "MLP_JOB_ID": job.id, "MLP_TENANT": job.tenant, "MLP_ATTEMPT": str(job.attempt),
               "MLP_NUM_WORKERS": str(job.spec.num_workers), "CHECKPOINT_DIR": str(ckpt),
               "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
        if sys.platform == "win32":
            env["USE_LIBUV"] = "0"   # PyTorch para Windows se compila sin libuv (ver README, sección Windows)
        return env

    def launch(self, job: Job, token: int, on_exit: OnExit) -> None:
        ckpt = self.checkpoint_dir(job)
        ckpt.mkdir(parents=True, exist_ok=True)
        logdir = self.workdir / "jobs" / job.id / f"run-{token}-attempt-{job.attempt}"
        logdir.mkdir(parents=True, exist_ok=True)
        # torch: un proceso por worker (lo que haría torchrun). ray: un único driver; Ray reparte el trabajo.
        world = job.spec.num_workers if job.spec.framework == "torch" else 1
        port = free_port()
        procs = []
        for rank in range(world):
            log = open(logdir / f"rank-{rank}.log", "w", encoding="utf-8")
            p = subprocess.Popen(self._argv(job), cwd=self.cwd, env=self._env(job, rank, world, port, ckpt),
                                 stdout=log, stderr=subprocess.STDOUT)
            procs.append((p, log))
        run = {"procs": procs, "stopping": False, "logdir": logdir}
        with self._lock:
            self._runs[(job.id, token)] = run
        threading.Thread(target=self._watch, args=(job.id, token, run, on_exit), daemon=True,
                         name=f"watch-{job.id}-{token}").start()

    def _terminate_all(self, run: dict) -> None:
        for p, _ in run["procs"]:
            if p.poll() is None:
                p.terminate()        # POSIX: SIGTERM (ventana para un último checkpoint). Windows: TerminateProcess.
        deadline = time.monotonic() + self.grace_s
        for p, _ in run["procs"]:
            try:
                p.wait(timeout=max(0.0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                p.kill()

    def _watch(self, job_id: str, token: int, run: dict, on_exit: OnExit) -> None:
        root_cause: int | None = None
        while True:
            codes = [p.poll() for p, _ in run["procs"]]
            if root_cause is None:
                failed = [c for c in codes if c not in (None, 0)]
                if failed:
                    root_cause = failed[0]
                    self._terminate_all(run)       # gang: un worker caído deja colgados a los demás en el allreduce
                    continue
            if all(c is not None for c in codes):
                break
            time.sleep(self.poll_s)
        for _, log in run["procs"]:
            log.close()
        with self._lock:
            self._runs.pop((job_id, token), None)
        reason = "Stopped" if run["stopping"] else None
        on_exit(job_id, token, root_cause if root_cause is not None else 0, reason)

    def stop(self, job_id: str, token: int) -> None:
        with self._lock:
            run = self._runs.get((job_id, token))
        if run is not None:
            run["stopping"] = True
            threading.Thread(target=self._terminate_all, args=(run,), daemon=True).start()


class FakeExecutor(Executor):
    """Executor de mentira para tests: nada se ejecuta; el test decide cuándo y cómo termina cada intento."""

    def __init__(self) -> None:
        self.launched: list[tuple[str, int, int]] = []   # (job_id, token, attempt)
        self.stopped: list[tuple[str, int]] = []
        self._live: dict[str, tuple[int, OnExit]] = {}

    def launch(self, job: Job, token: int, on_exit: OnExit) -> None:
        self.launched.append((job.id, token, job.attempt))
        self._live[job.id] = (token, on_exit)

    def stop(self, job_id: str, token: int) -> None:
        self.stopped.append((job_id, token))

    def complete(self, job_id: str, exit_code: int | None, reason: str | None = None) -> None:
        token, on_exit = self._live.pop(job_id)
        on_exit(job_id, token, exit_code, reason)
