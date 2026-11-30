"""mlp · plano de control mínimo de una plataforma ML self-service (laboratorio B5.6).

Módulos:
    spec       JobSpec (pydantic): lo que pide el usuario, versionado y validado.
    store      JobStore: máquina de estados + idempotencia + cancelación en dos fases.   [EJERCICIOS 1 y 2]
    failures   clasificación de fallos (usuario / infraestructura / expropiación) y política de reintentos. [EJERCICIO 3]
    quota      cuota nominal por tenant con préstamo dentro de una cohorte (estilo Kueue, simplificado).
    executors  interfaz Executor + LocalExecutor (subprocesos reales) + FakeExecutor (tests).
    kuberay    KubeRayRenderer: JobSpec -> RayJob (ray.io/v1) para Kueue.                 [EJERCICIO 6]
    controller Platform: une store + quota + executor (submit, schedule, cancel, on_exit).
    app        API HTTP versionada (FastAPI): /v1/jobs.

Selector de objetivo (mismo patrón que el Coding Gym y B5.4): con ``MLP_TARGET=solutions`` los submódulos que existan en
``ai_infra_bootcamp/99_solutions_locked/platform/mlp/`` (solución de referencia) se cargan antes que los de esta carpeta.
Por defecto (``template``) se usa tu código. Ruta alternativa de la solución: ``MLP_SOLUTIONS_DIR``.
"""
from __future__ import annotations

import os
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parents[2]
REPO_ROOT = LAB_DIR.parent
SOLUTIONS_ROOT = Path(os.environ.get("MLP_SOLUTIONS_DIR")
                      or REPO_ROOT / "ai_infra_bootcamp" / "99_solutions_locked" / "platform")


def target() -> str:
    t = os.environ.get("MLP_TARGET", "template")
    if t not in ("template", "solutions"):
        raise SystemExit(f"MLP_TARGET={t!r} no válido: usa 'template' o 'solutions'")
    return t


if target() == "solutions":
    _sol = SOLUTIONS_ROOT / "mlp"
    if not _sol.is_dir():
        raise SystemExit(f"MLP_TARGET=solutions pero no existe {_sol} (define MLP_SOLUTIONS_DIR)")
    __path__.insert(0, str(_sol))  # noqa: F821  (__path__ existe en un paquete)
