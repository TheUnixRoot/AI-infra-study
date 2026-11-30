"""Platform: el "controlador" que une store (estado), quota (cuándo) y executor (cómo).

Bucle de reconciliación simplificado y dirigido por eventos (submit, cancel, fin de procesos):

    submit --> store.submit --> _schedule() --> quota.try_admit --> store.admit --> executor.launch --> store.start
    procesos terminan --> _on_exit --> quota.release --> classify_exit --> store.finish --> _schedule()
    cancel --> store.cancel --(RUNNING)--> executor.stop --> ... --> _on_exit --> CANCELLED

La cuota se libera cuando los procesos han terminado DE VERDAD (en ``_on_exit``), no cuando el usuario cancela: por eso
existe CANCELLING. Si se liberase antes, otro job podría arrancar sobre GPUs que aún están ocupadas.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass

from .executors import Executor
from .failures import classify_exit
from .quota import QuotaManager, UnknownTenant
from .spec import JobSpec
from .store import Job, JobStore


class SubmitRejected(Exception):
    """La petición no cabría nunca en la cuota del tenant (o el tenant no existe)."""


@dataclass
class _Run:
    token: int
    tenant: str
    req: dict[str, float]


class Platform:
    def __init__(self, store: JobStore, quota: QuotaManager, executor: Executor) -> None:
        self.store, self.quota, self.executor = store, quota, executor
        self._lock = threading.RLock()
        self._token = 0
        self._live: dict[str, _Run] = {}      # job_id -> intento en curso (con cuota reservada)
        self._held: dict[int, _Run] = {}      # token -> cuota retenida hasta que los procesos terminen

    # ---------------------------------------------------------------------------- API pública
    def submit(self, spec: JobSpec, idempotency_key: str | None = None) -> tuple[Job, bool]:
        try:
            reason = self.quota.never_fits(spec.tenant, spec.resources())
        except UnknownTenant:
            raise SubmitRejected(f"el tenant {spec.tenant!r} no tiene cuota en la plataforma") from None
        if reason:
            raise SubmitRejected(reason)
        job, created = self.store.submit(spec, idempotency_key)
        if created:
            self._schedule()
        return self.store.get(job.id), created

    def cancel(self, job_id: str) -> Job:
        with self._lock:
            job, prev = self.store.cancel(job_id)
            run = self._live.get(job_id)
            if prev == "RUNNING" and run is not None:
                self.executor.stop(job_id, run.token)          # fase 1; la fase 2 llega en _on_exit
            elif prev == "ADMITTED" and run is not None:      # admitido sin procesos: liberar ya
                self._release(self._live.pop(job_id))
        self._schedule()
        return self.store.get(job_id)

    def preempt(self, job_id: str) -> Job:
        """Operación de administrador (o de la cola): expulsa el job; vuelve a PENDING sin gastar reintento."""
        with self._lock:
            job = self.store.preempt(job_id)
            run = self._live.pop(job_id, None)
            if run is not None:
                self.executor.stop(job_id, run.token)          # la cuota sigue retenida (_held) hasta que paren
        return job

    def get(self, job_id: str) -> Job:
        return self.store.get(job_id)

    def list(self, tenant: str | None = None, state: str | None = None) -> list[Job]:
        return self.store.list(tenant=tenant, state=state)

    # ---------------------------------------------------------------------------- internos
    def _release(self, run: _Run) -> None:
        if self._held.pop(run.token, None) is not None:
            self.quota.release(run.tenant, run.req)

    def _schedule(self) -> None:
        """BestEffortFIFO por prioridad: recorre los PENDING (prioridad desc., luego antigüedad) y admite los que caben."""
        with self._lock:
            pending = sorted(self.store.list(state="PENDING"),
                             key=lambda j: (-j.spec.priority_value, j.created_at, int(j.id.split("-")[1])))
            for job in pending:
                req = job.spec.resources()
                if not self.quota.try_admit(job.tenant, req):
                    continue
                self._token += 1
                run = _Run(self._token, job.tenant, req)
                self._live[job.id] = self._held[run.token] = run
                job = self.store.admit(job.id)
                try:
                    self.executor.launch(job, run.token, self._on_exit)
                except Exception as e:  # noqa: BLE001 - no poder lanzar es un fallo de infraestructura
                    self._live.pop(job.id, None)
                    self._release(run)
                    self.store.start(job.id)
                    self.store.finish(job.id, classify_exit(None), None, f"no se pudo lanzar: {e}")
                    continue
                self.store.start(job.id)

    def _on_exit(self, job_id: str, token: int, exit_code: int | None, reason: str | None) -> None:
        with self._lock:
            run = self._held.get(token)
            if run is not None:
                self._release(run)
            current = self._live.get(job_id)
            if current is None or current.token != token:
                pass   # intento antiguo (p. ej. expropiado): el estado ya se decidió; solo se liberó su cuota
            else:
                del self._live[job_id]
                failure = classify_exit(exit_code, None if reason == "Stopped" else reason)
                self.store.finish(job_id, failure, exit_code)
        self._schedule()
