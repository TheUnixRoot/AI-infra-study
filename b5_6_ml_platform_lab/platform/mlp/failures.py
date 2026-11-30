"""Clasificación de fallos y política de reintentos.  >>> EJERCICIO 3 (LAB_EXERCISES.md) <<<

Contrato de la plataforma (diseño propio, alineado con convenciones documentadas):

| Señal observada                                   | Clase      |
| :------------------------------------------------ | :--------- |
| exit 0                                            | NONE       |
| exit 75 (EX_TEMPFAIL de sysexits.h: "temp failure; user is invited to retry") | INFRA |
| SIGTERM (-15 en Popen, 143 = 128+15 en un shell)  | PREEMPTED  |
| SIGKILL / SIGBUS (-9/137, -7/135)                 | INFRA      |
| exit_code None (el proceso/nodo desapareció)      | INFRA      |
| cualquier otro exit != 0                          | USER       |

Si llega un ``reason`` del orquestador, manda sobre el código de salida (ver PREEMPT/INFRA/USER_REASONS):
condición ``DisruptionTarget`` del pod (K8s >= 1.31), condición ``Evicted`` con reason ``Preempted`` del Workload de
Kueue, ``OOMKilled`` del contenedor (se repetiría al reintentar: es del usuario) y ``Xid`` (diagnóstico propio, guía 03).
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


def classify_exit(exit_code: int | None, reason: str | None = None) -> FailureClass:
    """Devuelve la clase de fallo según la tabla del docstring del módulo.

    Recuerda: Popen devuelve -N si el proceso murió por la señal N; un shell o un contenedor informan 128 + N.
    """
    # TODO(ejercicio 3): 1) reason conocido; 2) None; 3) 0; 4) EX_TEMPFAIL; 5) señales; 6) resto = USER.
    raise NotImplementedError("classify_exit")


def retry_decision(failure: FailureClass, attempt: int, max_retries: int) -> Decision:
    """``attempt`` empieza en 1; con ``max_retries=2`` hay como mucho 3 intentos (mismo contrato que el gym p36).

    NONE -> SUCCEED · PREEMPTED -> REQUEUE (no gasta) · INFRA con intentos -> RETRY · resto -> FAIL.
    """
    # TODO(ejercicio 3)
    raise NotImplementedError("retry_decision")
