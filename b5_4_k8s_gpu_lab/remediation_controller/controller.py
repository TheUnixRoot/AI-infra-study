#!/usr/bin/env python3
"""EJERCICIO B5.4 · Mini Node Problem Detector / auto-remediation para nodos GPU.

Completa las funciones marcadas con ``raise NotImplementedError``. Son funciones PURAS (salvo ``execute_plan``,
que solo habla con la interfaz ``KubeAPI``), así que se testean sin clúster::

    # desde b5_4_k8s_gpu_lab/
    python -m unittest discover -s remediation_controller/tests -v        # contra esta plantilla (tu código)

Contra el clúster del laboratorio (con ``pip install --no-cache-dir kubernetes`` y el port-forward del simulador)::

    python remediation_controller/controller.py --metrics-url http://127.0.0.1:9400/metrics --once --dry-run

Ciclo que implementas (guía 03, micro-lectura 4)::

    métricas DCGM -> detect_faults -> plan_remediation (idempotencia + límite de N nodos) -> execute_plan
                                         |-> cordon + taint gpu-health=<causa>:NoSchedule + Event Warning
                                         '-> page_human si se supera el límite

Pistas escalonadas y solución de referencia: ``ai_infra_bootcamp/99_solutions_locked/k8s/`` (no las abras antes
de intentarlo; mismo protocolo que el Coding Gym).
"""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from remediation_common import (  # noqa: E402,F401  (los imports son parte de la API del ejercicio)
    CLOCK_EVENT_METRICS,
    ECC_DBE_METRICS,
    HOSTNAME_LABELS,
    XID_METRICS,
    Action,
    Finding,
    KubeAPI,
    NodeView,
    Plan,
    Policy,
    Sample,
    run_loop,
    utc_iso,
)


def detect_faults(samples: list[Sample], policy: Policy) -> dict[str, list[Finding]]:
    """Convierte muestras DCGM en hallazgos por nodo.

    Reglas:

    - ``XID_METRICS`` con valor != 0 -> ``Finding(kind="xid", code=<valor>)``; ``severity="critical"`` si el código
      está en ``policy.critical_xids``, ``"warning"`` en otro caso.
    - ``ECC_DBE_METRICS`` con valor > 0 -> ``Finding(kind="ecc_dbe", code=None, severity="critical")``.
    - ``CLOCK_EVENT_METRICS`` con etiqueta ``clock_event == "hw_thermal"`` y valor > 0
      -> ``Finding(kind="thermal", code=None, severity="warning")``.
    - El nodo sale de la etiqueta ``hostname`` (o ``Hostname``, ver ``HOSTNAME_LABELS``); muestras sin ella se ignoran.
    - Devuelve solo nodos con algún hallazgo; cada lista ordenada por ``(gpu como entero, kind, code)``.
    """
    raise NotImplementedError("detect_faults: clasifica XID / ECC DBE / thermal por nodo")


def choose_taint(findings: list[Finding], policy: Policy) -> dict:
    """Taint que documenta la causa en el nodo: ``{"key": policy.taint_key, "value": ..., "effect": policy.taint_effect}``.

    Usa el hallazgo crítico más relevante: los ``xid`` antes que los ``ecc_dbe``; a igualdad, la GPU de menor índice y
    luego el código menor. Valor ``"xid<code>"`` (p. ej. ``"xid79"``) o ``"ecc-dbe"``. Si no hay hallazgos críticos,
    lanza ``ValueError``.
    """
    raise NotImplementedError("choose_taint: elige el hallazgo crítico principal y construye el taint")


def build_event(node: str, findings: list[Finding], taint: dict, policy: Policy, now: datetime) -> dict:
    """Cuerpo de un ``core/v1 Event`` de tipo ``Warning`` sobre el objeto ``Node``.

    Campos obligatorios: ``apiVersion: v1``, ``kind: Event``, ``metadata.generateName`` (``"<node>.gpu-fault-"``) y
    ``metadata.namespace`` (``policy.event_namespace``), ``involvedObject`` (``apiVersion: v1``, ``kind: Node``,
    ``name``), ``reason: "GpuHardwareFault"``, ``type: "Warning"``, ``source.component`` (``policy.component``),
    ``firstTimestamp`` = ``lastTimestamp`` = ``utc_iso(now)``, ``count: 1`` y un ``message`` legible que incluya,
    para cada hallazgo crítico, la GPU y la causa (``XID <code>`` o ``ECC DBE``) y el taint aplicado
    (``key=value:effect``).
    """
    raise NotImplementedError("build_event: construye el Event de Kubernetes")


def merge_taints(existing: list[dict], new: dict) -> list[dict]:
    """Devuelve una lista NUEVA con ``new`` añadido sin duplicados.

    - No modifiques ``existing``.
    - Un taint con la misma ``key`` y el mismo ``effect`` que ``new`` se sustituye (no se duplica).
    - El resto de taints (p. ej. ``nvidia.com/gpu=present:NoSchedule``) se conserva en su orden; ``new`` va al final.
    """
    raise NotImplementedError("merge_taints: fusión idempotente de taints")


def plan_remediation(findings_by_node: dict[str, list[Finding]], nodes: dict[str, NodeView], policy: Policy,
                     now: datetime) -> Plan:
    """Decide qué hacer, sin tocar el clúster.

    - Un nodo ya está remediado si tiene un taint con ``key == policy.taint_key`` (cualquier valor).
    - Presupuesto: ``policy.max_remediated_nodes`` menos los nodos ya remediados de TODO el clúster (``nodes``).
    - Recorre los nodos con algún hallazgo ``critical`` en orden alfabético:
        * no está en ``nodes``          -> ``skipped[node] = "unknown-node"``
        * ya remediado                  -> ``skipped[node] = "already-remediated"`` (idempotencia)
        * presupuesto agotado           -> ``skipped[node] = "rate-limited"`` y ``page_human = True``
        * si no: acciones en este orden: ``Action("cordon", node)`` (solo si no está ya ``unschedulable``),
          ``Action("taint", node, {"taint": choose_taint(...)})`` y
          ``Action("event", node, {"event": build_event(...)})``; consume 1 de presupuesto.
    - ``plan.warnings``: todos los hallazgos ``warning`` (de cualquier nodo), ordenados por ``(node, gpu como entero, kind)``.
    """
    raise NotImplementedError("plan_remediation: idempotencia + límite de N nodos")


def execute_plan(plan: Plan, api: KubeAPI, nodes: dict[str, NodeView]) -> list[str]:
    """Aplica ``plan.actions`` en orden usando ``api`` y devuelve un log (una línea por acción).

    - ``cordon`` -> ``api.cordon(node)``; línea ``"cordon <node>"``.
    - ``taint``  -> ``api.set_taints(node, merge_taints(<taints actuales del nodo>, taint))``; ``"taint <node>"``.
    - ``event``  -> ``api.create_event(event)``; ``"event <node>"``.
    - Si una llamada lanza una excepción, registra ``"error <node>: <mensaje>"``, salta el RESTO de acciones de ese
      nodo y continúa con los demás nodos.
    """
    raise NotImplementedError("execute_plan: aplica el plan con la API (tolerante a fallos por nodo)")


if __name__ == "__main__":
    raise SystemExit(run_loop(sys.modules[__name__]))
