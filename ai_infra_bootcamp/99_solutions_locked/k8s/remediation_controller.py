#!/usr/bin/env python3
"""SOLUCIÓN DE REFERENCIA · B5.4 mini Node Problem Detector / auto-remediation (no abrir antes de intentarlo).

Misma API que ``b5_4_k8s_gpu_lab/remediation_controller/controller.py``. Auditoría::

    # desde b5_4_k8s_gpu_lab/
    K8S_LAB_TARGET=solutions python -m unittest discover -s remediation_controller/tests -v

También se puede ejecutar contra el clúster del laboratorio::

    python ai_infra_bootcamp/99_solutions_locked/k8s/remediation_controller.py \
        --metrics-url http://127.0.0.1:9400/metrics --once --dry-run
"""
from __future__ import annotations

import os
import sys
from datetime import datetime
from pathlib import Path

_LAB_DIR = Path(os.environ.get("B54_LAB_DIR") or Path(__file__).resolve().parents[3] / "b5_4_k8s_gpu_lab")
sys.path.insert(0, str(_LAB_DIR / "remediation_controller"))
from remediation_common import (  # noqa: E402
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

_KIND_RANK = {"xid": 0, "ecc_dbe": 1, "thermal": 2}


def _node_of(labels: dict) -> str | None:
    for key in HOSTNAME_LABELS:
        if labels.get(key):
            return labels[key]
    return None


def _finding_key(f: Finding) -> tuple:
    return (int(f.gpu), f.kind, -1 if f.code is None else f.code)


def detect_faults(samples: list[Sample], policy: Policy) -> dict[str, list[Finding]]:
    found: dict[str, set[Finding]] = {}
    for s in samples:
        node = _node_of(s.labels)
        if node is None:
            continue
        gpu = s.labels.get("gpu", "0")
        f: Finding | None = None
        if s.name in XID_METRICS and s.value != 0:
            code = int(s.value)
            sev = "critical" if code in policy.critical_xids else "warning"
            f = Finding(node, gpu, "xid", code, sev, s.labels.get("err_msg", ""))
        elif s.name in ECC_DBE_METRICS and s.value > 0:
            f = Finding(node, gpu, "ecc_dbe", None, "critical", f"{int(s.value)} DBE")
        elif s.name in CLOCK_EVENT_METRICS and s.labels.get("clock_event") == "hw_thermal" and s.value > 0:
            f = Finding(node, gpu, "thermal", None, "warning", "hw_thermal")
        if f is not None:
            found.setdefault(node, set()).add(f)  # set: una muestra repetida no duplica el hallazgo
    return {node: sorted(fs, key=_finding_key) for node, fs in found.items()}


def choose_taint(findings: list[Finding], policy: Policy) -> dict:
    critical = sorted((f for f in findings if f.severity == "critical"),
                      key=lambda f: (_KIND_RANK[f.kind], int(f.gpu), -1 if f.code is None else f.code))
    if not critical:
        raise ValueError("no hay hallazgos críticos: no se aplica taint")
    top = critical[0]
    value = f"xid{top.code}" if top.kind == "xid" else "ecc-dbe"
    return {"key": policy.taint_key, "value": value, "effect": policy.taint_effect}


def _describe(f: Finding) -> str:
    cause = f"XID {f.code}" if f.kind == "xid" else "ECC DBE"
    extra = f" ({f.detail})" if f.detail else ""
    return f"gpu {f.gpu}: {cause}{extra}"


def build_event(node: str, findings: list[Finding], taint: dict, policy: Policy, now: datetime) -> dict:
    ts = utc_iso(now)
    causes = "; ".join(_describe(f) for f in sorted(findings, key=_finding_key) if f.severity == "critical")
    return {
        "apiVersion": "v1",
        "kind": "Event",
        "metadata": {"generateName": f"{node}.gpu-fault-", "namespace": policy.event_namespace},
        "involvedObject": {"apiVersion": "v1", "kind": "Node", "name": node},
        "reason": "GpuHardwareFault",
        "type": "Warning",
        "message": f"{causes}. Remediation: cordon + taint {taint['key']}={taint['value']}:{taint['effect']}",
        "source": {"component": policy.component},
        "firstTimestamp": ts,
        "lastTimestamp": ts,
        "count": 1,
    }


def merge_taints(existing: list[dict], new: dict) -> list[dict]:
    kept = [dict(t) for t in existing
            if not (t.get("key") == new.get("key") and t.get("effect") == new.get("effect"))]
    return kept + [dict(new)]


def _is_remediated(view: NodeView, policy: Policy) -> bool:
    return any(t.get("key") == policy.taint_key for t in view.taints)


def plan_remediation(findings_by_node: dict[str, list[Finding]], nodes: dict[str, NodeView], policy: Policy,
                     now: datetime) -> Plan:
    plan = Plan()
    already = {name for name, view in nodes.items() if _is_remediated(view, policy)}
    budget = policy.max_remediated_nodes - len(already)
    for node in sorted(findings_by_node):
        findings = findings_by_node[node]
        if not any(f.severity == "critical" for f in findings):
            continue
        view = nodes.get(node)
        if view is None:
            plan.skipped[node] = "unknown-node"
            continue
        if node in already:
            plan.skipped[node] = "already-remediated"
            continue
        if budget <= 0:
            plan.skipped[node] = "rate-limited"
            plan.page_human = True
            continue
        taint = choose_taint(findings, policy)
        if not view.unschedulable:
            plan.actions.append(Action("cordon", node))
        plan.actions.append(Action("taint", node, {"taint": taint}))
        plan.actions.append(Action("event", node, {"event": build_event(node, findings, taint, policy, now)}))
        budget -= 1
    plan.warnings = sorted((f for fs in findings_by_node.values() for f in fs if f.severity == "warning"),
                           key=lambda f: (f.node, int(f.gpu), f.kind))
    return plan


def execute_plan(plan: Plan, api: KubeAPI, nodes: dict[str, NodeView]) -> list[str]:
    log: list[str] = []
    failed: set[str] = set()
    for action in plan.actions:
        if action.node in failed:
            continue
        try:
            if action.kind == "cordon":
                api.cordon(action.node)
            elif action.kind == "taint":
                current = nodes[action.node].taints if action.node in nodes else []
                api.set_taints(action.node, merge_taints(current, action.payload["taint"]))
            elif action.kind == "event":
                api.create_event(action.payload["event"])
            else:
                raise ValueError(f"acción desconocida {action.kind!r}")
            log.append(f"{action.kind} {action.node}")
        except Exception as e:  # noqa: BLE001 - un fallo en un nodo no debe parar al resto
            failed.add(action.node)
            log.append(f"error {action.node}: {e}")
    return log


if __name__ == "__main__":
    raise SystemExit(run_loop(sys.modules[__name__]))
