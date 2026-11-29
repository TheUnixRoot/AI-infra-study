#!/usr/bin/env python3
"""Validación offline (sin clúster) de los manifiestos y ficheros del laboratorio B5.4.

Comprueba: sintaxis YAML de todos los documentos (``yaml.safe_load_all``; si no hay PyYAML, un validador mínimo),
campos obligatorios (``apiVersion``, ``kind``, ``metadata.name``), namespace en recursos namespaced, versión de API
de Kueue, referencias cruzadas (LocalQueue -> ClusterQueue -> ResourceFlavor -> Topology, colas y prioridades de los
Jobs de los ejercicios), coherencia de los nodos KWOK con el inventario del simulador, imágenes = ``versions.env``,
que las métricas usadas en Grafana/Prometheus existan en el simulador y finales de línea LF.

Uso: ``python tools/check_manifests.py [--json]`` desde ``b5_4_k8s_gpu_lab/``.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / "gpu_fault_simulator"))

try:
    import yaml  # type: ignore
    HAVE_YAML = True
except ImportError:  # pragma: no cover - depende del entorno
    HAVE_YAML = False

NAMESPACED = {"Job", "Deployment", "Service", "ConfigMap", "LocalQueue", "ServiceAccount", "Event", "Secret"}
TEXT_SUFFIXES = {".sh", ".py", ".yaml", ".yml", ".json", ".md", ".env"}
SKIP_DIRS = {"artifacts", "__pycache__"}


def rel(p: Path) -> str:
    return p.relative_to(LAB).as_posix()


def lab_files(suffixes: set[str]) -> list[Path]:
    out = []
    for p in sorted(LAB.rglob("*")):
        if p.is_file() and p.suffix in suffixes and not (set(p.relative_to(LAB).parts) & SKIP_DIRS):
            out.append(p)
    return out


def read_versions() -> dict[str, str]:
    out = {}
    for line in (LAB / "versions.env").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            k, _, v = line.partition("=")
            out[k.strip()] = v.strip()
    return out


def _fallback_docs(text: str) -> list[dict]:
    """Validador mínimo sin PyYAML: separa documentos y extrae apiVersion/kind/metadata.name/namespace."""
    docs = []
    for chunk in re.split(r"(?m)^---\s*$", text):
        lines = [ln for ln in chunk.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
        if not lines:
            continue
        if any("\t" in ln[: len(ln) - len(ln.lstrip())] for ln in lines):
            raise ValueError("tabulador en la indentación")
        d: dict = {}
        in_meta = False
        for ln in lines:
            if not ln.startswith(" "):
                in_meta = ln.startswith("metadata:")
                m = re.match(r"^(apiVersion|kind|name):\s*(\S+)", ln)
                if m:
                    d[m.group(1)] = m.group(2).strip("\"'")
            elif in_meta:
                m = re.match(r"^  (name|namespace):\s*(\S+)", ln)
                if m:
                    d.setdefault("metadata", {})[m.group(1)] = m.group(2).strip("\"'")
        docs.append(d)
    return docs


def load_docs(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8")
    if HAVE_YAML:
        return [d for d in yaml.safe_load_all(text) if d is not None]
    return _fallback_docs(text)


def check_all() -> dict:
    errors: list[str] = []
    warnings: list[str] = []
    versions = read_versions()
    yaml_files = lab_files({".yaml", ".yml"})
    all_docs: list[tuple[str, dict]] = []
    n_docs = 0

    # 1) Sintaxis + campos obligatorios ------------------------------------------------------------------------
    for f in yaml_files:
        try:
            docs = load_docs(f)
        except Exception as e:  # noqa: BLE001
            errors.append(f"{rel(f)}: YAML inválido: {e}")
            continue
        for i, d in enumerate(docs):
            n_docs += 1
            where = f"{rel(f)}#{i}"
            if not isinstance(d, dict):
                errors.append(f"{where}: el documento no es un objeto")
                continue
            for key in ("apiVersion", "kind"):
                if not d.get(key):
                    errors.append(f"{where}: falta {key}")
            is_kind_cfg = str(d.get("apiVersion", "")).startswith("kind.x-k8s.io/")
            if is_kind_cfg:
                if not d.get("name"):
                    errors.append(f"{where}: la config de kind debe tener 'name'")
            elif not (d.get("metadata") or {}).get("name"):
                errors.append(f"{where}: falta metadata.name")
            if d.get("kind") in NAMESPACED and not (d.get("metadata") or {}).get("namespace"):
                errors.append(f"{where}: {d.get('kind')} sin metadata.namespace (acabaría en 'default')")
            av = str(d.get("apiVersion", ""))
            if av.startswith("kueue.x-k8s.io/") and av != versions["KUEUE_API"]:
                errors.append(f"{where}: Kueue {av} != {versions['KUEUE_API']} (v1beta1 no se sirve en {versions['KUEUE_VERSION']})")
            all_docs.append((where, d))

    if not HAVE_YAML:
        warnings.append("PyYAML no disponible: validación mínima (sin referencias cruzadas ni YAML embebido)")
        return _result(errors, warnings, yaml_files, n_docs, checks=["syntax-fallback", "required-fields"])

    by_kind: dict[str, list[dict]] = {}
    for _w, d in all_docs:
        by_kind.setdefault(d["kind"], []).append(d)
    names = {k: {(x.get("metadata") or {}).get("name") for x in v} for k, v in by_kind.items()}

    # 2) YAML embebido en ConfigMaps --------------------------------------------------------------------------
    for where, d in all_docs:
        if d["kind"] == "ConfigMap":
            for key, val in (d.get("data") or {}).items():
                if key.endswith((".yml", ".yaml")):
                    try:
                        yaml.safe_load(val)
                    except Exception as e:  # noqa: BLE001
                        errors.append(f"{where}: data[{key}] YAML inválido: {e}")

    # 3) Referencias cruzadas de Kueue -------------------------------------------------------------------------
    for d in by_kind.get("ClusterQueue", []):
        for rg in d["spec"].get("resourceGroups", []):
            covered = set(rg.get("coveredResources", []))
            for fl in rg.get("flavors", []):
                if fl["name"] not in names.get("ResourceFlavor", set()):
                    errors.append(f"ClusterQueue {d['metadata']['name']}: flavor desconocido {fl['name']}")
                got = {r["name"] for r in fl.get("resources", [])}
                if got != covered:
                    errors.append(f"ClusterQueue {d['metadata']['name']}/{fl['name']}: recursos {sorted(got)} != coveredResources {sorted(covered)}")
        coh = d["spec"].get("cohortName")
        if coh and coh not in names.get("Cohort", set()):
            warnings.append(f"ClusterQueue {d['metadata']['name']}: cohort {coh} sin objeto Cohort (sería implícita)")
    for d in by_kind.get("ResourceFlavor", []):
        t = d.get("spec", {}).get("topologyName")
        if t and t not in names.get("Topology", set()):
            errors.append(f"ResourceFlavor {d['metadata']['name']}: Topology desconocida {t}")
    lqs = {(d["metadata"]["namespace"], d["metadata"]["name"]): d["spec"]["clusterQueue"] for d in by_kind.get("LocalQueue", [])}
    for (ns, lq), cq in lqs.items():
        if cq not in names.get("ClusterQueue", set()):
            errors.append(f"LocalQueue {ns}/{lq}: ClusterQueue desconocida {cq}")
    n_jobs = 0
    for d in by_kind.get("Job", []):
        labels = d["metadata"].get("labels") or {}
        q = labels.get("kueue.x-k8s.io/queue-name")
        if q:
            n_jobs += 1
            if (d["metadata"]["namespace"], q) not in lqs:
                errors.append(f"Job {d['metadata']['namespace']}/{d['metadata']['name']}: LocalQueue {q} no existe en su namespace")
            pc = labels.get("kueue.x-k8s.io/priority-class")
            if pc and pc not in names.get("WorkloadPriorityClass", set()):
                errors.append(f"Job {d['metadata']['name']}: WorkloadPriorityClass {pc} no existe")
        for c in d["spec"]["template"]["spec"]["containers"]:
            res = c.get("resources", {})
            req, lim = res.get("requests", {}), res.get("limits", {})
            if "nvidia.com/gpu" in req and str(req["nvidia.com/gpu"]) != str(lim.get("nvidia.com/gpu")):
                errors.append(f"Job {d['metadata']['name']}: requests y limits de nvidia.com/gpu deben ser iguales")

    # 4) Nodos KWOK == inventario del simulador ----------------------------------------------------------------
    import inventory  # noqa: E402

    nodes = {d["metadata"]["name"]: d for d in by_kind.get("Node", [])}
    if set(nodes) != set(inventory.NODE_BY_NAME):
        errors.append(f"nodos KWOK {sorted(nodes)} != inventario {sorted(inventory.NODE_BY_NAME)}")
    for name, spec in inventory.NODE_BY_NAME.items():
        d = nodes.get(name)
        if not d:
            continue
        lab = d["metadata"].get("labels", {})
        if lab.get("nvidia.com/gpu.product") != spec.model.gfd_product:
            errors.append(f"{name}: nvidia.com/gpu.product != {spec.model.gfd_product}")
        if lab.get("topology.nebius.ai/nvlink-domain") != spec.nvlink_domain:
            errors.append(f"{name}: nvlink-domain != {spec.nvlink_domain}")
        if str(d["status"]["allocatable"].get("nvidia.com/gpu")) != str(spec.model.gpus_per_node):
            errors.append(f"{name}: allocatable nvidia.com/gpu != {spec.model.gpus_per_node}")
        if d["metadata"].get("annotations", {}).get("kwok.x-k8s.io/node") != "fake":
            errors.append(f"{name}: falta la anotación kwok.x-k8s.io/node=fake")
        taints = {(t["key"], t.get("value"), t["effect"]) for t in d["spec"].get("taints", [])}
        if ("nvidia.com/gpu", "present", "NoSchedule") not in taints:
            errors.append(f"{name}: falta el taint nvidia.com/gpu=present:NoSchedule")

    # 5) Imágenes fijadas == versions.env ----------------------------------------------------------------------
    images = set()
    for _w, d in all_docs:
        if d["kind"] == "Cluster":
            for n in d.get("nodes", []):
                if n.get("image") != versions["KIND_NODE_IMAGE"]:
                    errors.append(f"kind-config: imagen {n.get('image')} != KIND_NODE_IMAGE")
        if d["kind"] == "Deployment":
            for c in d["spec"]["template"]["spec"]["containers"]:
                images.add(c["image"])
    for key in ("PROMETHEUS_IMAGE", "GRAFANA_IMAGE", "SIMULATOR_IMAGE"):
        if versions[key] not in images:
            errors.append(f"{key}={versions[key]} no aparece en ningún Deployment")
    for img in images:
        if img.endswith(":latest") or ":" not in img.split("/")[-1]:
            errors.append(f"imagen sin versión fijada: {img}")

    # 6) Métricas usadas en Grafana / Prometheus existen en el simulador ---------------------------------------
    import exporter  # noqa: E402

    exp_names = {exporter.EXP_XID_TOTAL[0], exporter.EXP_CLOCK_EVENTS[0]}
    per_schema = {s: {v[s][0] for v in exporter.FAMILIES.values()} | exp_names for s in exporter.SCHEMAS}
    produced = set().union(*per_schema.values())

    def names_in(expr: str) -> set[str]:
        # Nombres literales y los que casan con regex sobre __name__ (p. ej. "DCGM_FI_DEV_XID_ERRORS?").
        out = set(re.findall(r"\b(DCGM_[A-Z0-9_]+)\b(?![?(])", expr))
        for rx in re.findall(r'__name__=~"([^"]+)"', expr):
            out |= {n for n in produced if re.fullmatch(rx, n)}
        return out

    exprs: list[tuple[str, str]] = []
    dash = json.loads((LAB / "monitoring" / "grafana-dashboard-gpu.json").read_text(encoding="utf-8"))
    for p in dash.get("panels", []):
        for t in p.get("targets", []):
            exprs.append((f"grafana:{p.get('title')}", t.get("expr", "")))
    for _w, d in all_docs:
        if d["kind"] == "ConfigMap" and "gpu-alerts.yml" in (d.get("data") or {}):
            rules = yaml.safe_load(d["data"]["gpu-alerts.yml"])
            for g in rules["groups"]:
                for r in g["rules"]:
                    exprs.append((f"alert:{r['alert']}", r["expr"]))
    used: set[str] = set()
    for where, expr in exprs:
        names = names_in(expr)
        used |= names
        for schema, available in per_schema.items():
            if not names & available:
                errors.append(f"{where}: la consulta no funciona con el esquema '{schema}' del simulador")
    literal = set()
    for _where, expr in exprs:
        literal |= set(re.findall(r"\b(DCGM_[A-Z0-9_]+)\b(?![?(])", expr))
    missing = sorted(literal - produced)
    if missing:
        errors.append(f"métricas usadas en Grafana/alertas que el simulador no publica: {missing}")

    # 7) Finales de línea LF -----------------------------------------------------------------------------------
    crlf = [rel(p) for p in lab_files(TEXT_SUFFIXES) if b"\r\n" in p.read_bytes()]
    if crlf:
        errors.append(f"ficheros con CRLF (deben ser LF): {crlf}")

    return _result(errors, warnings, yaml_files, n_docs,
                   checks=["syntax", "required-fields", "namespaces", "kueue-api", "configmap-embedded-yaml",
                           "kueue-references", "kwok-vs-inventory", "pinned-images", "dashboard-metrics", "lf"],
                   extra={"kueue_jobs": n_jobs, "metrics_in_dashboards_and_alerts": sorted(used)})


def _result(errors, warnings, files, n_docs, checks, extra=None) -> dict:
    out = {"ok": not errors, "pyyaml": HAVE_YAML, "yaml_files": len(files), "yaml_documents": n_docs,
           "checks": checks, "errors": errors, "warnings": warnings}
    out.update(extra or {})
    return out


def main() -> int:
    res = check_all()
    if "--json" in sys.argv:
        print(json.dumps(res, indent=2, ensure_ascii=False))
    else:
        print(f"[manifests] {res['yaml_files']} ficheros YAML, {res['yaml_documents']} documentos, PyYAML={res['pyyaml']}")
        for w in res["warnings"]:
            print(f"  [WARN] {w}")
        for e in res["errors"]:
            print(f"  [ERROR] {e}")
        print("  OK" if res["ok"] else "  FALLO")
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
