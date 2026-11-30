"""MLPClient: SDK mínimo de la plataforma (lo que usaría un data scientist en lugar de escribir YAML de Kueue/KubeRay).

Reintentos: ante errores de red (``httpx.TransportError``: conexión rechazada, timeout de lectura...) y ante
429/502/503/504 se reintenta con *backoff* exponencial con *jitter* completo (gym p35). Reintentar ``submit`` es SEGURO
solo porque la clave de idempotencia se genera UNA vez por llamada y se reutiliza en cada reintento: si la primera
petición llegó al servidor pero se perdió la respuesta, el reintento devuelve el mismo job en vez de crear otro.
"""
from __future__ import annotations

import random
import time
import uuid
from pathlib import Path
from typing import Any, Callable

import httpx

TERMINAL = frozenset({"SUCCEEDED", "FAILED", "CANCELLED"})
RETRY_STATUS = frozenset({429, 502, 503, 504})


class MLPError(Exception):
    def __init__(self, status: int, detail: Any):
        super().__init__(f"HTTP {status}: {detail}")
        self.status, self.detail = status, detail


class ConflictError(MLPError):
    """409: la clave de idempotencia ya se usó con otro spec. NO se reintenta: cambia la clave o el spec."""


class NotFoundError(MLPError):
    """404."""


class RejectedError(MLPError):
    """403/422: spec inválido, tenant ajeno o petición que nunca cabría en la cuota."""


def load_spec(path: str | Path) -> dict:
    text = Path(path).read_text(encoding="utf-8")
    if str(path).endswith((".yaml", ".yml")):
        import yaml
        return yaml.safe_load(text)
    import json
    return json.loads(text)


class MLPClient:
    def __init__(self, base_url: str = "http://127.0.0.1:8080", tenant: str | None = None, timeout: float = 10.0,
                 max_attempts: int = 5, backoff_base: float = 0.2, backoff_max: float = 5.0,
                 transport: httpx.BaseTransport | None = None, sleep: Callable[[float], None] = time.sleep,
                 rng: Callable[[], float] = random.random) -> None:
        headers = {"X-Tenant": tenant} if tenant else {}
        self._http = httpx.Client(base_url=base_url, timeout=timeout, transport=transport, headers=headers)
        self.max_attempts, self.backoff_base, self.backoff_max = max_attempts, backoff_base, backoff_max
        self._sleep, self._rng = sleep, rng
        self.attempts_log: list[str] = []      # qué pasó en cada intento (útil para depurar y para los tests)

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> "MLPClient":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # ---------------------------------------------------------------------------------- transporte
    def _backoff(self, attempt: int) -> float:
        return self._rng() * min(self.backoff_max, self.backoff_base * 2 ** (attempt - 1))   # full jitter

    def _request(self, method: str, path: str, **kw) -> Any:
        for attempt in range(1, self.max_attempts + 1):
            try:
                r = self._http.request(method, path, **kw)
            except httpx.TransportError as e:
                self.attempts_log.append(f"{method} {path}: {type(e).__name__}")
                if attempt == self.max_attempts:
                    raise
            else:
                self.attempts_log.append(f"{method} {path}: {r.status_code}")
                if r.status_code not in RETRY_STATUS or attempt == self.max_attempts:
                    return self._decode(r)
            self._sleep(self._backoff(attempt))
        raise AssertionError("inalcanzable")

    @staticmethod
    def _decode(r: httpx.Response) -> Any:
        if r.status_code < 400:
            return r.json()
        try:
            detail = r.json().get("detail", r.text)
        except ValueError:
            detail = r.text
        cls = {409: ConflictError, 404: NotFoundError, 403: RejectedError, 422: RejectedError}.get(r.status_code, MLPError)
        raise cls(r.status_code, detail)

    # ---------------------------------------------------------------------------------- API
    def submit(self, spec: dict | str | Path, idempotency_key: str | None = None) -> dict:
        body = load_spec(spec) if isinstance(spec, (str, Path)) else spec
        key = idempotency_key or str(uuid.uuid4())       # una clave por llamada, la misma en todos los reintentos
        return self._request("POST", "/v1/jobs", json=body, headers={"Idempotency-Key": key})

    def get(self, job_id: str) -> dict:
        return self._request("GET", f"/v1/jobs/{job_id}")

    def list(self, tenant: str | None = None, state: str | None = None) -> list[dict]:
        params = {k: v for k, v in (("tenant", tenant), ("state", state)) if v}
        return self._request("GET", "/v1/jobs", params=params)

    def cancel(self, job_id: str) -> dict:
        return self._request("POST", f"/v1/jobs/{job_id}:cancel")   # idempotente: reintentar es seguro

    def manifest(self, job_id: str) -> dict:
        return self._request("GET", f"/v1/jobs/{job_id}/manifest")

    def wait(self, job_id: str, timeout: float = 600.0, poll: float = 1.0) -> dict:
        deadline = time.monotonic() + timeout
        while True:
            job = self.get(job_id)
            if job["state"] in TERMINAL:
                return job
            if time.monotonic() >= deadline:
                raise TimeoutError(f"{job_id} sigue en {job['state']} tras {timeout:g} s")
            self._sleep(poll)
