"""JobStore: máquina de estados de los jobs (solución de referencia de los EJERCICIOS 1 y 2).

Mismos estados y semántica que el gym p36 (``01_coding_gym/problems/p36_job_lifecycle.py``):

    submit -> PENDING --admit--> ADMITTED --start--> RUNNING --finish--> SUCCEEDED | FAILED
                 ^                  |                  |   (o PENDING si la clase de fallo lo permite)
                 +----- preempt ----+------------------+
    cancel: PENDING/ADMITTED -> CANCELLED;  RUNNING -> CANCELLING --(los procesos paran)--> CANCELLED

Diferencias con p36: el spec es un ``JobSpec`` (pydantic), la idempotencia se compara por huella (hash del JSON canónico)
y se acota por tenant, y ``finish`` recibe una ``FailureClass`` y delega en ``failures.retry_decision``.
Hilo-seguro: la API (FastAPI) y los hilos vigilantes del executor llaman a la vez.
"""
from __future__ import annotations

import copy
import threading
import time
from dataclasses import asdict, dataclass, field
from typing import Callable

from .failures import Decision, FailureClass, retry_decision
from .spec import JobSpec

STATES = ("PENDING", "ADMITTED", "RUNNING", "CANCELLING", "SUCCEEDED", "FAILED", "CANCELLED")
TERMINAL = frozenset({"SUCCEEDED", "FAILED", "CANCELLED"})


class JobNotFound(KeyError):
    """El id no corresponde a ningún job."""


class InvalidTransition(Exception):
    """La operación no está permitida desde el estado actual."""


class IdempotencyConflict(Exception):
    """La clave de idempotencia ya se usó (en este tenant) con un spec distinto."""


@dataclass
class Job:
    id: str
    spec: JobSpec
    spec_hash: str
    idempotency_key: str | None
    created_at: float
    state: str = "PENDING"
    attempt: int = 1
    preemptions: int = 0
    exit_code: int | None = None
    failure_class: str | None = None
    message: str = ""
    history: list[dict] = field(default_factory=list)
    updated_at: float = 0.0

    @property
    def tenant(self) -> str:
        return self.spec.tenant

    def to_dict(self) -> dict:
        d = asdict(self)
        d["spec"] = self.spec.model_dump(mode="json")
        d["tenant"] = self.tenant
        return d


class JobStore:
    def __init__(self, clock: Callable[[], float] = time.time) -> None:
        self._clock = clock
        self._lock = threading.RLock()
        self._jobs: dict[str, Job] = {}
        self._by_key: dict[tuple[str, str], str] = {}   # (tenant, idempotency_key) -> job_id
        self._next = 1

    # ------------------------------------------------------------------ utilidades
    def _get(self, job_id: str) -> Job:
        job = self._jobs.get(job_id)
        if job is None:
            raise JobNotFound(job_id)
        return job

    def _move(self, job: Job, new_state: str, message: str = "") -> None:
        now = self._clock()
        job.state, job.updated_at = new_state, now
        if message:
            job.message = message
        job.history.append({"state": new_state, "at": now, "attempt": job.attempt})

    @staticmethod
    def _require(job: Job, op: str, *allowed: str) -> None:
        if job.state not in allowed:
            raise InvalidTransition(f"{op} no está permitido desde {job.state} ({job.id})")

    # ------------------------------------------------------------------ EJERCICIO 1
    def submit(self, spec: JobSpec, idempotency_key: str | None = None) -> tuple[Job, bool]:
        """Crea un job en PENDING y devuelve ``(copia_del_job, creado)``.

        Con clave: misma (tenant, clave) y misma huella -> devuelve el job original con ``creado=False`` (el cliente
        reintentó tras perder la respuesta), esté en el estado que esté. Misma clave y huella distinta ->
        ``IdempotencyConflict``. La comprobación y el alta van bajo el mismo lock (si no, dos reintentos concurrentes
        podrían crear dos jobs).
        """
        fp = spec.fingerprint()
        with self._lock:
            if idempotency_key is not None:
                existing = self._by_key.get((spec.tenant, idempotency_key))
                if existing is not None:
                    job = self._jobs[existing]
                    if job.spec_hash != fp:
                        raise IdempotencyConflict(
                            f"la clave {idempotency_key!r} ya se usó en {spec.tenant} con otro spec ({existing})")
                    return copy.deepcopy(job), False
            job_id = f"job-{self._next}"
            self._next += 1
            now = self._clock()
            job = Job(id=job_id, spec=spec, spec_hash=fp, idempotency_key=idempotency_key, created_at=now,
                      updated_at=now, history=[{"state": "PENDING", "at": now, "attempt": 1}])
            self._jobs[job_id] = job
            if idempotency_key is not None:
                self._by_key[(spec.tenant, idempotency_key)] = job_id
            return copy.deepcopy(job), True

    # ------------------------------------------------------------------ EJERCICIO 2
    def cancel(self, job_id: str) -> tuple[Job, str]:
        """Cancelación en dos fases e idempotente. Devuelve ``(copia_del_job, estado_previo)``.

        PENDING/ADMITTED -> CANCELLED (no hay procesos). RUNNING -> CANCELLING (hay que esperar a que paren: lo cierra
        ``finish``). CANCELLING o terminal: no-op. El llamador usa ``estado_previo`` para saber si debe parar procesos
        (RUNNING) o liberar cuota ya reservada (ADMITTED).
        """
        with self._lock:
            job = self._get(job_id)
            prev = job.state
            if prev in ("PENDING", "ADMITTED"):
                self._move(job, "CANCELLED", "cancelado antes de arrancar")
            elif prev == "RUNNING":
                self._move(job, "CANCELLING", "cancelación solicitada: esperando a que paren los procesos")
            return copy.deepcopy(job), prev

    # ------------------------------------------------------------------ resto de transiciones
    def admit(self, job_id: str) -> Job:
        with self._lock:
            job = self._get(job_id)
            self._require(job, "admit", "PENDING")
            self._move(job, "ADMITTED")
            return copy.deepcopy(job)

    def start(self, job_id: str) -> Job:
        with self._lock:
            job = self._get(job_id)
            self._require(job, "start", "ADMITTED")
            self._move(job, "RUNNING")
            return copy.deepcopy(job)

    def finish(self, job_id: str, failure: FailureClass, exit_code: int | None = None, message: str = "") -> Job:
        """Los procesos del intento actual terminaron. Desde CANCELLING siempre acaba en CANCELLED."""
        with self._lock:
            job = self._get(job_id)
            self._require(job, "finish", "RUNNING", "CANCELLING")
            job.exit_code, job.failure_class = exit_code, failure.value
            if job.state == "CANCELLING":
                self._move(job, "CANCELLED", "cancelado: procesos parados")
                return copy.deepcopy(job)
            decision = retry_decision(failure, job.attempt, job.spec.max_retries)
            if decision is Decision.SUCCEED:
                self._move(job, "SUCCEEDED", message or "ok")
            elif decision is Decision.RETRY:
                job.attempt += 1
                self._move(job, "PENDING", message or f"fallo {failure.value} (exit {exit_code}): reintento")
            elif decision is Decision.REQUEUE:
                job.preemptions += 1
                self._move(job, "PENDING", message or "expropiado: reencolado sin gastar reintento")
            else:
                self._move(job, "FAILED", message or f"fallo {failure.value} (exit {exit_code})")
            return copy.deepcopy(job)

    def preempt(self, job_id: str) -> Job:
        """El planificador lo expulsa. ADMITTED/RUNNING -> PENDING sin gastar reintento; CANCELLING -> CANCELLED."""
        with self._lock:
            job = self._get(job_id)
            self._require(job, "preempt", "ADMITTED", "RUNNING", "CANCELLING")
            if job.state == "CANCELLING":
                self._move(job, "CANCELLED", "cancelado (y además expropiado)")
            else:
                job.preemptions += 1
                self._move(job, "PENDING", "expropiado: reencolado sin gastar reintento")
            return copy.deepcopy(job)

    # ------------------------------------------------------------------ lectura
    def get(self, job_id: str) -> Job:
        with self._lock:
            return copy.deepcopy(self._get(job_id))

    def list(self, tenant: str | None = None, state: str | None = None) -> list[Job]:
        if state is not None and state not in STATES:
            raise ValueError(f"estado desconocido: {state!r}")
        with self._lock:
            return [copy.deepcopy(j) for j in self._jobs.values()   # dict conserva el orden de creación
                    if (tenant is None or j.tenant == tenant) and (state is None or j.state == state)]
