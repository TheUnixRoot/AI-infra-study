"""p36 · Ciclo de vida de un job: submit idempotente, reintentos, preemption y cancelación

## Enunciado
Estás construyendo el plano de control de una plataforma *self-service* de entrenamiento: los data scientists envían jobs con
un SDK (`client.submit(spec, idempotency_key=...)`) y unos controladores mueven cada job por su máquina de estados.
Implementa `JobStore`, el almacén en memoria que hace cumplir esa máquina de estados.

Estados: `PENDING`, `ADMITTED`, `RUNNING`, `CANCELLING` y los **terminales** `SUCCEEDED`, `FAILED`, `CANCELLED`.

```text
 submit ─► PENDING ──admit──► ADMITTED ──start──► RUNNING ──finish(ok)──► SUCCEEDED
              ▲                   │                  │  └──finish(error)──► FAILED
              └────── preempt ────┴──────────────────┤      (o PENDING si quedan reintentos)
   cancel: PENDING/ADMITTED ─► CANCELLED             └──cancel──► CANCELLING ──finish/preempt──► CANCELLED
```

**`JobStore(max_retries=2)`**: `max_retries` es un `int >= 0` (si no, `ValueError`).

- **`submit(spec, idempotency_key=None) -> str`**: crea un job en `PENDING` con `attempt = 1` y devuelve su id:
  `"job-1"`, `"job-2"`, ... (contador global, sin huecos). Guarda una **copia** de `spec` (un `dict`): si quien llama muta su
  `dict` después, el job no cambia.
  - Con `idempotency_key`: si esa clave ya se usó con un `spec` **igual** (`==`), devuelve el id del job original **sin crear
    otro** (el cliente reintentó tras un timeout de red), esté el job en el estado que esté. Si se usó con un `spec`
    distinto, lanza `IdempotencyConflict`. Sin clave, cada llamada crea un job nuevo.
- **`admit(job_id)`**: `PENDING → ADMITTED` (la cola le ha concedido cuota).
- **`start(job_id)`**: `ADMITTED → RUNNING` (los pods han arrancado).
- **`finish(job_id, ok, retryable=False)`**: solo desde `RUNNING` o `CANCELLING`.
  - Desde `CANCELLING`: pasa a `CANCELLED` sea cual sea `ok` (el job paró porque se canceló).
  - Desde `RUNNING`: `ok=True` → `SUCCEEDED`. `ok=False` y `retryable=True` y `attempt <= max_retries` → vuelve a `PENDING`
    con `attempt + 1`. En cualquier otro caso de error → `FAILED`. (Con `max_retries=2` hay como mucho 3 intentos.)
- **`preempt(job_id)`**: el planificador expulsa el job para dar sitio a otro más prioritario.
  `ADMITTED` o `RUNNING` → `PENDING` **sin** gastar reintento (`attempt` no cambia) y `preemptions + 1`.
  Desde `CANCELLING` → `CANCELLED` (lo han matado, y además se quería cancelar).
- **`cancel(job_id) -> str`**: **idempotente**, devuelve el estado resultante.
  `PENDING`/`ADMITTED` → `CANCELLED` (aún no hay pods). `RUNNING` → `CANCELLING` (hay que esperar a que paren).
  En `CANCELLING` o en un estado terminal no hace nada (devuelve el estado actual).
- **`status(job_id) -> dict`**: `{"state": str, "attempt": int, "preemptions": int}`.
- **`history(job_id) -> list[str]`**: los estados por los que ha pasado, en orden, empezando por `"PENDING"`
  (una operación que no cambia el estado no añade nada).
- **`spec(job_id) -> dict`**: copia del `spec` guardado.
- **`jobs(state=None) -> list[str]`**: ids de los jobs en ese estado (todos si `None`), en **orden de creación**
  (`job-2` antes que `job-10`). Un estado que no existe → `ValueError`.

Errores: id desconocido → `JobNotFound` (subclase de `KeyError`); transición no permitida (p. ej. `start` sobre un
`PENDING`, `admit` sobre un `SUCCEEDED`, `finish` sobre un `ADMITTED`) → `InvalidTransition` y el job **no cambia**.

## Ejemplos
```python
s = JobStore(max_retries=1)
a = s.submit({"image": "train:v3", "gpus": 8}, idempotency_key="run-42")    # "job-1"
s.submit({"image": "train:v3", "gpus": 8}, idempotency_key="run-42")        # "job-1" (reintento del cliente)
s.submit({"image": "train:v4", "gpus": 8}, idempotency_key="run-42")        # IdempotencyConflict
s.admit(a); s.start(a)
s.finish(a, ok=False, retryable=True)     # error de infraestructura (XID): reintento
s.status(a)                               # {"state": "PENDING", "attempt": 2, "preemptions": 0}
s.admit(a); s.preempt(a)                  # expulsado: no gasta reintento
s.admit(a); s.start(a)
s.cancel(a)                               # "CANCELLING"
s.finish(a, ok=True)                      # CANCELLED: paró porque se canceló
s.history(a)
# ["PENDING", "ADMITTED", "RUNNING", "PENDING", "ADMITTED", "PENDING", "ADMITTED", "RUNNING", "CANCELLING", "CANCELLED"]
s.jobs("CANCELLED")                       # ["job-1"]
```

## Restricciones
- Hasta 10^5 jobs y 10^6 operaciones. `submit` con clave, cada transición y `status` en **O(1)**;
  `jobs(state)` proporcional al número de jobs **en ese estado** (no al total).
- Los `spec` son `dict` con valores JSON (str, números, bool, None, listas y dicts anidados).

## Complejidad esperada
O(1) por operación (copiar el `spec` es O(tamaño del spec)); `jobs(state)` O(k log k) con k = jobs en ese estado.

## Notas
Es el contrato que hay detrás de `kubectl`/SDKs de plataformas como Ray Jobs, Flyte o un `JobSet` con Kueue: el cliente
**siempre** puede reintentar `submit` sin duplicar un entrenamiento de 64 GPUs, y cancelar dos veces no es un error.
"""
from __future__ import annotations

STATES = ("PENDING", "ADMITTED", "RUNNING", "CANCELLING", "SUCCEEDED", "FAILED", "CANCELLED")
TERMINAL = frozenset({"SUCCEEDED", "FAILED", "CANCELLED"})


class JobNotFound(KeyError):
    """El id no corresponde a ningún job."""


class InvalidTransition(Exception):
    """La operación no está permitida desde el estado actual del job."""


class IdempotencyConflict(Exception):
    """La clave de idempotencia ya se usó con un spec distinto."""


class JobStore:
    def __init__(self, max_retries: int = 2) -> None:
        raise NotImplementedError

    def submit(self, spec: dict, idempotency_key: str | None = None) -> str:
        raise NotImplementedError

    def admit(self, job_id: str) -> None:
        raise NotImplementedError

    def start(self, job_id: str) -> None:
        raise NotImplementedError

    def finish(self, job_id: str, ok: bool, retryable: bool = False) -> None:
        raise NotImplementedError

    def preempt(self, job_id: str) -> None:
        raise NotImplementedError

    def cancel(self, job_id: str) -> str:
        raise NotImplementedError

    def status(self, job_id: str) -> dict:
        raise NotImplementedError

    def history(self, job_id: str) -> list[str]:
        raise NotImplementedError

    def spec(self, job_id: str) -> dict:
        raise NotImplementedError

    def jobs(self, state: str | None = None) -> list[str]:
        raise NotImplementedError
