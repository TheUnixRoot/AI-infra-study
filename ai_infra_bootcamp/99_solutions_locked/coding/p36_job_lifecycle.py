"""p36 · Ciclo de vida de un job (solución de referencia)."""
from __future__ import annotations

import copy

STATES = ("PENDING", "ADMITTED", "RUNNING", "CANCELLING", "SUCCEEDED", "FAILED", "CANCELLED")
TERMINAL = frozenset({"SUCCEEDED", "FAILED", "CANCELLED"})


class JobNotFound(KeyError):
    """El id no corresponde a ningún job."""


class InvalidTransition(Exception):
    """La operación no está permitida desde el estado actual del job."""


class IdempotencyConflict(Exception):
    """La clave de idempotencia ya se usó con un spec distinto."""


class _Job:
    __slots__ = ("seq", "spec", "state", "attempt", "preemptions", "history")

    def __init__(self, seq: int, spec: dict) -> None:
        self.seq = seq
        self.spec = spec
        self.state = "PENDING"
        self.attempt = 1
        self.preemptions = 0
        self.history = ["PENDING"]


class JobStore:
    def __init__(self, max_retries: int = 2) -> None:
        if not isinstance(max_retries, int) or isinstance(max_retries, bool) or max_retries < 0:
            raise ValueError("max_retries debe ser un int >= 0")
        self._max_retries = max_retries
        self._jobs: dict[str, _Job] = {}
        self._by_key: dict[str, str] = {}
        # Índice por estado: dict como conjunto ordenado (O(1) para meter y sacar).
        self._by_state: dict[str, dict[str, None]] = {s: {} for s in STATES}
        self._next = 1

    # -------------------------------------------------------------- utilidades
    def _get(self, job_id: str) -> _Job:
        job = self._jobs.get(job_id)
        if job is None:
            raise JobNotFound(job_id)
        return job

    def _move(self, job_id: str, job: _Job, new_state: str) -> None:
        del self._by_state[job.state][job_id]
        self._by_state[new_state][job_id] = None
        job.state = new_state
        job.history.append(new_state)

    def _require(self, job: _Job, op: str, *allowed: str) -> None:
        if job.state not in allowed:
            raise InvalidTransition(f"{op} no está permitido desde {job.state}")

    # -------------------------------------------------------------- API
    def submit(self, spec: dict, idempotency_key: str | None = None) -> str:
        if not isinstance(spec, dict):
            raise TypeError("spec debe ser un dict")
        if idempotency_key is not None:
            existing = self._by_key.get(idempotency_key)
            if existing is not None:
                if self._jobs[existing].spec != spec:
                    raise IdempotencyConflict(f"la clave {idempotency_key!r} ya se usó con otro spec")
                return existing
        job_id = f"job-{self._next}"
        self._jobs[job_id] = _Job(self._next, copy.deepcopy(spec))
        self._by_state["PENDING"][job_id] = None
        self._next += 1
        if idempotency_key is not None:
            self._by_key[idempotency_key] = job_id
        return job_id

    def admit(self, job_id: str) -> None:
        job = self._get(job_id)
        self._require(job, "admit", "PENDING")
        self._move(job_id, job, "ADMITTED")

    def start(self, job_id: str) -> None:
        job = self._get(job_id)
        self._require(job, "start", "ADMITTED")
        self._move(job_id, job, "RUNNING")

    def finish(self, job_id: str, ok: bool, retryable: bool = False) -> None:
        job = self._get(job_id)
        self._require(job, "finish", "RUNNING", "CANCELLING")
        if job.state == "CANCELLING":
            self._move(job_id, job, "CANCELLED")
        elif ok:
            self._move(job_id, job, "SUCCEEDED")
        elif retryable and job.attempt <= self._max_retries:
            job.attempt += 1
            self._move(job_id, job, "PENDING")
        else:
            self._move(job_id, job, "FAILED")

    def preempt(self, job_id: str) -> None:
        job = self._get(job_id)
        self._require(job, "preempt", "ADMITTED", "RUNNING", "CANCELLING")
        if job.state == "CANCELLING":
            self._move(job_id, job, "CANCELLED")
        else:
            job.preemptions += 1
            self._move(job_id, job, "PENDING")

    def cancel(self, job_id: str) -> str:
        job = self._get(job_id)
        if job.state in ("PENDING", "ADMITTED"):
            self._move(job_id, job, "CANCELLED")
        elif job.state == "RUNNING":
            self._move(job_id, job, "CANCELLING")
        return job.state  # CANCELLING o terminal: no-op

    def status(self, job_id: str) -> dict:
        job = self._get(job_id)
        return {"state": job.state, "attempt": job.attempt, "preemptions": job.preemptions}

    def history(self, job_id: str) -> list[str]:
        return list(self._get(job_id).history)

    def spec(self, job_id: str) -> dict:
        return copy.deepcopy(self._get(job_id).spec)

    def jobs(self, state: str | None = None) -> list[str]:
        if state is None:
            return list(self._jobs)  # dict conserva el orden de creación
        if state not in self._by_state:
            raise ValueError(f"estado desconocido: {state!r}")
        return sorted(self._by_state[state], key=lambda j: self._jobs[j].seq)
