"""Fontanería común del controlador de remediación del lab B5.4 (NO es parte del ejercicio).

Contiene lo que no hace falta inventar para aprender la lógica de decisión:

- tipos de datos (``Sample``, ``Finding``, ``NodeView``, ``Action``, ``Plan``, ``Policy``);
- un parser mínimo del formato de exposición de texto de Prometheus (``parse_prometheus_text``);
- el adaptador ``KubernetesAPI`` sobre el cliente oficial ``kubernetes`` de Python (import perezoso: los tests
  no lo necesitan) y el bucle ``run_loop`` que usan tanto la plantilla como la solución.

La lógica de decisión (funciones puras) vive en ``controller.py`` y es lo que tienes que completar.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.request
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Protocol

# Nombres de métrica que entiende el controlador (dcgm-exporter <= 4.8.4 y 4.9.0, ver gpu_fault_simulator/exporter.py)
XID_METRICS = ("DCGM_FI_DEV_XID_ERRORS", "DCGM_FI_DEV_XID_ERROR")
ECC_DBE_METRICS = ("DCGM_FI_DEV_ECC_DBE_VOL_TOTAL",)
CLOCK_EVENT_METRICS = ("DCGM_EXP_CLOCK_EVENTS_COUNT",)
# dcgm-exporter usaba "Hostname" y pasó a "hostname" (release 4.6.0-4.8.3): acepta ambas.
HOSTNAME_LABELS = ("hostname", "Hostname")

# Política del laboratorio. Los XID "críticos" son los que, según la columna "Tenant In-Operation Action" del
# NVIDIA Xid Catalog, no se resuelven reiniciando la aplicación (RESET_GPU, CONTACT_SUPPORT, workflows DBE/NVLink).
# Es una decisión de diseño ilustrativa: en producción se ajusta con el catálogo y, en drivers recientes, con XID 154.
DEFAULT_CRITICAL_XIDS = frozenset({48, 64, 74, 79, 95, 119, 120})


@dataclass(frozen=True)
class Policy:
    critical_xids: frozenset = DEFAULT_CRITICAL_XIDS
    max_remediated_nodes: int = 2               # "no remediar más de N nodos a la vez" (ilustrativo)
    taint_key: str = "gpu-health"               # clave propia, como sugiere la guía 03 (gpu-health=xid79)
    taint_effect: str = "NoSchedule"
    event_namespace: str = "default"            # los Events de objetos Node se suelen crear en "default"
    component: str = "gpu-remediation-controller"


@dataclass
class Sample:
    name: str
    labels: dict
    value: float


@dataclass(frozen=True)
class Finding:
    node: str
    gpu: str          # índice de GPU como string (tal como llega en la etiqueta "gpu")
    kind: str         # "xid" | "ecc_dbe" | "thermal"
    code: int | None  # código XID (kind == "xid"); None en el resto
    severity: str     # "critical" | "warning"
    detail: str = ""


@dataclass
class NodeView:
    name: str
    unschedulable: bool = False
    taints: list = field(default_factory=list)  # [{"key": ..., "value": ..., "effect": ...}]


@dataclass
class Action:
    kind: str           # "cordon" | "taint" | "event"
    node: str
    payload: dict = field(default_factory=dict)  # taint: {"taint": {...}}; event: {"event": {...}}


@dataclass
class Plan:
    actions: list = field(default_factory=list)   # list[Action], en orden de ejecución
    skipped: dict = field(default_factory=dict)   # nodo -> motivo ("already-remediated", "rate-limited", "unknown-node")
    page_human: bool = False                      # True si se superó el límite de nodos remediados
    warnings: list = field(default_factory=list)  # list[Finding] de severidad "warning" (no se actúa)

    def to_dict(self) -> dict:
        return {
            "actions": [asdict(a) for a in self.actions],
            "skipped": dict(self.skipped),
            "page_human": self.page_human,
            "warnings": [asdict(w) for w in self.warnings],
        }


class KubeAPI(Protocol):
    def list_nodes(self) -> dict[str, NodeView]: ...
    def cordon(self, node: str) -> None: ...
    def set_taints(self, node: str, taints: list[dict]) -> None: ...
    def create_event(self, body: dict) -> None: ...


# --------------------------------------------------------------------------------------------------------------
# Parser del formato de exposición de texto de Prometheus (subconjunto: sin timestamps ni exemplars)
# https://prometheus.io/docs/instrumenting/exposition_formats/
# --------------------------------------------------------------------------------------------------------------
_LINE = re.compile(r"^(?P<name>[a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{(?P<labels>.*)\})?\s+(?P<value>\S+)(?:\s+\S+)?$")
_LABEL = re.compile(r'\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*=\s*"((?:[^"\\]|\\.)*)"\s*,?')


def _unescape(v: str) -> str:
    return v.replace(r"\n", "\n").replace(r"\"", '"').replace(r"\\", "\\")


def parse_prometheus_text(text: str) -> list[Sample]:
    samples: list[Sample] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        m = _LINE.match(line)
        if not m:
            raise ValueError(f"línea de exposición inválida: {raw!r}")
        labels: dict[str, str] = {}
        body = m.group("labels") or ""
        pos = 0
        while pos < len(body):
            lm = _LABEL.match(body, pos)
            if not lm:
                raise ValueError(f"etiquetas inválidas en: {raw!r}")
            labels[lm.group(1)] = _unescape(lm.group(2))
            pos = lm.end()
        v = m.group("value")
        value = float("nan") if v == "NaN" else float(v.replace("+Inf", "inf").replace("-Inf", "-inf"))
        samples.append(Sample(m.group("name"), labels, value))
    return samples


def utc_iso(now: datetime) -> str:
    """Formato RFC 3339 en UTC con 'Z' y sin microsegundos (el de firstTimestamp/lastTimestamp de un Event)."""
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    return now.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# --------------------------------------------------------------------------------------------------------------
# Adaptador sobre el cliente oficial de Kubernetes (pip install kubernetes). Solo se usa contra un clúster real.
# --------------------------------------------------------------------------------------------------------------
class KubernetesAPI:
    def __init__(self, context: str | None = None, in_cluster: bool = False):
        try:
            from kubernetes import client, config  # type: ignore
        except ImportError as e:  # pragma: no cover - depende del entorno
            raise SystemExit("[ERROR] falta el paquete 'kubernetes': pip install --no-cache-dir kubernetes") from e
        if in_cluster:
            config.load_incluster_config()
        else:
            config.load_kube_config(context=context)
        self.v1 = client.CoreV1Api()

    def list_nodes(self) -> dict[str, NodeView]:
        out = {}
        for n in self.v1.list_node().items:
            taints = [{"key": t.key, "value": t.value, "effect": t.effect} for t in (n.spec.taints or [])]
            out[n.metadata.name] = NodeView(n.metadata.name, bool(n.spec.unschedulable), taints)
        return out

    def cordon(self, node: str) -> None:
        self.v1.patch_node(node, {"spec": {"unschedulable": True}})

    def set_taints(self, node: str, taints: list[dict]) -> None:
        clean = [{k: v for k, v in t.items() if v is not None} for t in taints]
        self.v1.patch_node(node, {"spec": {"taints": clean}})

    def create_event(self, body: dict) -> None:
        ns = body.get("metadata", {}).get("namespace", "default")
        self.v1.create_namespaced_event(ns, body)


def fetch_metrics(url: str, timeout: float = 5.0) -> str:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return resp.read().decode("utf-8")


def run_loop(logic, argv: list[str] | None = None) -> int:
    """Bucle de reconciliación: métricas -> detect_faults -> plan_remediation -> execute_plan.

    ``logic`` es el módulo con las funciones del ejercicio (la plantilla o la solución).
    """
    p = argparse.ArgumentParser(description="Mini Node Problem Detector / auto-remediation para GPUs (lab B5.4)")
    p.add_argument("--metrics-url", default="http://127.0.0.1:9400/metrics")
    p.add_argument("--interval", type=float, default=15.0)
    p.add_argument("--once", action="store_true", help="una sola reconciliación y salir")
    p.add_argument("--dry-run", action="store_true", help="calcula el plan pero no toca el clúster")
    p.add_argument("--max-nodes", type=int, default=Policy.max_remediated_nodes)
    p.add_argument("--context", default="kind-b5-gpu-lab", help="contexto de kubeconfig")
    p.add_argument("--in-cluster", action="store_true")
    args = p.parse_args(argv)
    policy = Policy(max_remediated_nodes=args.max_nodes)
    api = KubernetesAPI(context=args.context, in_cluster=args.in_cluster)
    while True:
        try:
            samples = parse_prometheus_text(fetch_metrics(args.metrics_url))
            findings = logic.detect_faults(samples, policy)
            nodes = api.list_nodes()
            plan = logic.plan_remediation(findings, nodes, policy, datetime.now(timezone.utc))
            print(json.dumps({"ts": utc_iso(datetime.now(timezone.utc)), "dry_run": args.dry_run,
                              "plan": plan.to_dict()}, ensure_ascii=False), flush=True)
            if plan.page_human:
                print("[PAGE] límite de nodos remediados alcanzado: hace falta un humano", file=sys.stderr, flush=True)
            if not args.dry_run:
                for line in logic.execute_plan(plan, api, nodes):
                    print(f"  -> {line}", flush=True)
        except NotImplementedError as e:
            print(f"[TODO] la lógica del controlador aún no está implementada: {e}", file=sys.stderr)
            return 3
        except Exception as e:  # noqa: BLE001 - un controlador no debe morir por un scrape fallido
            print(f"[WARN] reconciliación fallida: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
        if args.once:
            return 0
        time.sleep(args.interval)
