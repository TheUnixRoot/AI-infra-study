"""API HTTP de la plataforma, versionada en /v1 (FastAPI).

    POST /v1/jobs                     crear (cabecera opcional Idempotency-Key)   201 nuevo · 200 repetición
    GET  /v1/jobs/{id}                estado
    GET  /v1/jobs?tenant=&state=      listar
    POST /v1/jobs/{id}:cancel         cancelar (método personalizado estilo AIP-136; idempotente)  202
    GET  /v1/jobs/{id}/manifest       RayJob que se enviaría al clúster (solo framework=ray)
    GET  /healthz

Errores: 403 tenant ajeno (cabecera X-Tenant) · 404 no existe · 409 misma clave con otro spec · 422 spec inválido o que
nunca cabría en la cuota. Nota: el borrador IETF ``Idempotency-Key`` propone 422 para "misma clave, otro cuerpo" y 409
para "la original sigue en curso"; aquí se usa 409 (como el gym p36) porque la petición entra en conflicto con un recurso
existente. Decídelo y documéntalo en tu API: lo importante es que el cliente no reintente a ciegas.

Aislamiento multi-tenant mínimo: si llega la cabecera ``X-Tenant`` (en producción la pondría el gateway a partir de la
identidad autenticada, no el cliente), solo se ven y cancelan jobs de ese tenant.
"""
from __future__ import annotations

from typing import Annotated, Literal

from fastapi import FastAPI, Header, HTTPException, Query, Response, status
from pydantic import BaseModel

from .controller import Platform, SubmitRejected
from .kuberay import KubeRayRenderer
from .spec import JobSpec
from .store import STATES, IdempotencyConflict, Job, JobNotFound

TenantHeader = Annotated[str | None, Header(alias="X-Tenant")]


class JobView(BaseModel):
    id: str
    tenant: str
    name: str
    state: Literal["PENDING", "ADMITTED", "RUNNING", "CANCELLING", "SUCCEEDED", "FAILED", "CANCELLED"]
    attempt: int
    max_retries: int
    preemptions: int
    exit_code: int | None
    failure_class: str | None
    message: str
    history: list[dict]
    spec: JobSpec
    created_at: float
    updated_at: float

    @classmethod
    def of(cls, job: Job) -> "JobView":
        return cls(id=job.id, tenant=job.tenant, name=job.spec.name, state=job.state, attempt=job.attempt,
                   max_retries=job.spec.max_retries, preemptions=job.preemptions, exit_code=job.exit_code,
                   failure_class=job.failure_class, message=job.message, history=job.history, spec=job.spec,
                   created_at=job.created_at, updated_at=job.updated_at)


def create_app(platform: Platform, renderer: KubeRayRenderer | None = None) -> FastAPI:
    renderer = renderer or KubeRayRenderer()
    app = FastAPI(title="ML Platform (B5.6)", version="1.0.0")

    def visible(job_id: str, tenant: str | None) -> Job:
        try:
            job = platform.get(job_id)
        except JobNotFound:
            raise HTTPException(404, f"no existe el job {job_id}") from None
        if tenant is not None and job.tenant != tenant:
            raise HTTPException(404, f"no existe el job {job_id}")   # 404, no 403: no revelar que existe
        return job

    @app.get("/healthz")
    def healthz() -> dict:
        return {"ok": True}

    @app.post("/v1/jobs", response_model=JobView, status_code=status.HTTP_201_CREATED)
    def create_job(spec: JobSpec, response: Response, x_tenant: TenantHeader = None,
                   idempotency_key: Annotated[str | None, Header(alias="Idempotency-Key", max_length=255)] = None):
        if x_tenant is not None and spec.tenant != x_tenant:
            raise HTTPException(403, f"no puedes enviar jobs al tenant {spec.tenant!r}")
        try:
            job, created = platform.submit(spec, idempotency_key)
        except IdempotencyConflict as e:
            raise HTTPException(409, str(e)) from None
        except SubmitRejected as e:
            raise HTTPException(422, str(e)) from None
        if not created:
            response.status_code = status.HTTP_200_OK
            response.headers["Idempotent-Replayed"] = "true"
        response.headers["Location"] = f"/v1/jobs/{job.id}"
        return JobView.of(job)

    @app.get("/v1/jobs", response_model=list[JobView])
    def list_jobs(tenant: str | None = None, state: Annotated[str | None, Query()] = None,
                  x_tenant: TenantHeader = None):
        if x_tenant is not None:
            if tenant is not None and tenant != x_tenant:
                raise HTTPException(403, f"no puedes listar el tenant {tenant!r}")
            tenant = x_tenant
        if state is not None and state not in STATES:
            raise HTTPException(422, f"estado desconocido {state!r}; válidos: {', '.join(STATES)}")
        return [JobView.of(j) for j in platform.list(tenant=tenant, state=state)]

    @app.get("/v1/jobs/{job_id}", response_model=JobView)
    def get_job(job_id: str, x_tenant: TenantHeader = None):
        return JobView.of(visible(job_id, x_tenant))

    @app.post("/v1/jobs/{job_id}:cancel", response_model=JobView, status_code=status.HTTP_202_ACCEPTED)
    def cancel_job(job_id: str, x_tenant: TenantHeader = None):
        visible(job_id, x_tenant)
        return JobView.of(platform.cancel(job_id))

    @app.get("/v1/jobs/{job_id}/manifest")
    def manifest(job_id: str, x_tenant: TenantHeader = None) -> dict:
        job = visible(job_id, x_tenant)
        try:
            return renderer.render(job)
        except ValueError as e:
            raise HTTPException(422, str(e)) from None

    return app
