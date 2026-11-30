"""Clasificación de fallos y política de reintentos (solución de referencia del EJERCICIO 3).

Contrato de la plataforma (diseño propio, alineado con convenciones documentadas):

| Señal observada                                   | Clase      | Por qué                                                  |
| :------------------------------------------------ | :--------- | :------------------------------------------------------- |
| exit 0                                            | NONE       | éxito                                                    |
| exit 75 (EX_TEMPFAIL de sysexits.h)               | INFRA      | "temp failure; user is invited to retry"                 |
| SIGTERM (-15 en Popen, 143 = 128+15 en un shell)  | PREEMPTED  | terminación ordenada: desalojo/expropiación              |
| SIGKILL / SIGBUS (-9/137, -7/135)                 | INFRA      | matado desde fuera o fallo de hardware (sin más contexto)|
| exit_code None (el proceso/nodo desapareció)      | INFRA      | nodo perdido                                             |
| cualquier otro exit != 0                          | USER       | excepción o error del código del usuario                 |

Si el orquestador aporta un ``reason`` (Kubernetes/Kueue), manda sobre el código de salida:
- condición ``DisruptionTarget`` del pod (estable desde K8s 1.31): ``PreemptionByScheduler``/``EvictionByEvictionAPI`` ->
  PREEMPTED; ``DeletionByTaintManager``/``DeletionByPodGC``/``TerminationByKubelet`` -> INFRA.
- condición ``Evicted`` del Workload de Kueue con reason ``Preempted`` -> PREEMPTED.
- ``OOMKilled`` (reason del contenedor terminado) -> USER: se repetiría al reintentar (lo dice la doc de disruptions).
- ``Xid`` (diagnóstico propio de la plataforma a partir de DCGM, guía 03) -> INFRA.
"""
from __future__ import annotations

from enum import Enum

EX_TEMPFAIL = 75
SIGBUS, SIGKILL, SIGTERM = 7, 9, 15  # números POSIX (en Windows no existen como señales de proceso)

PREEMPT_REASONS = frozenset({"PreemptionByScheduler", "EvictionByEvictionAPI", "Preempted"})
INFRA_REASONS = frozenset({"DeletionByTaintManager", "DeletionByPodGC", "TerminationByKubelet", "NodeLost", "Xid"})
USER_REASONS = frozenset({"OOMKilled"})


class FailureClass(str, Enum):
    NONE = "none"
    USER = "user"
    INFRA = "infra"
    PREEMPTED = "preempted"


class Decision(str, Enum):
    SUCCEED = "succeed"   # -> SUCCEEDED
    FAIL = "fail"         # -> FAILED
    RETRY = "retry"       # -> PENDING con attempt + 1 (gasta un reintento)
    REQUEUE = "requeue"   # -> PENDING sin gastar reintento (preemptions + 1)


def _signal_of(exit_code: int) -> int | None:
    """Popen devuelve -N si el proceso murió por la señal N (POSIX); un shell/contenedor informa 128 + N."""
    if exit_code < 0:
        return -exit_code
    if 128 < exit_code < 160:
        return exit_code - 128
    return None


def classify_exit(exit_code: int | None, reason: str | None = None) -> FailureClass:
    if reason:
        if reason in PREEMPT_REASONS:
            return FailureClass.PREEMPTED
        if reason in INFRA_REASONS:
            return FailureClass.INFRA
        if reason in USER_REASONS:
            return FailureClass.USER
    if exit_code is None:
        return FailureClass.INFRA
    if exit_code == 0:
        return FailureClass.NONE
    if exit_code == EX_TEMPFAIL:
        return FailureClass.INFRA
    sig = _signal_of(exit_code)
    if sig == SIGTERM:
        return FailureClass.PREEMPTED
    if sig in (SIGKILL, SIGBUS):
        return FailureClass.INFRA
    return FailureClass.USER


def retry_decision(failure: FailureClass, attempt: int, max_retries: int) -> Decision:
    """``attempt`` empieza en 1; con ``max_retries=2`` hay como mucho 3 intentos (mismo contrato que el gym p36)."""
    if failure is FailureClass.NONE:
        return Decision.SUCCEED
    if failure is FailureClass.PREEMPTED:
        return Decision.REQUEUE
    if failure is FailureClass.INFRA and attempt <= max_retries:
        return Decision.RETRY
    return Decision.FAIL
