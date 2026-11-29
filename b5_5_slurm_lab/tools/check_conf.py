#!/usr/bin/env python3
"""Comprobación estática de slurm.conf + gres.conf del lab (sin Slurm instalado). Solo stdlib."""
import re
import sys
from pathlib import Path

ETC = Path(__file__).resolve().parents[1] / "etc"


def expand(spec: str) -> list[str]:
    """node[1-2] -> [node1, node2]; /dev/fakegpu[0-3] -> 4 rutas."""
    m = re.fullmatch(r"(.*)\[(\d+)-(\d+)\](.*)", spec)
    if not m:
        return [spec]
    return [f"{m[1]}{i}{m[4]}" for i in range(int(m[2]), int(m[3]) + 1)]


def parse(path: Path) -> tuple[dict, list[dict]]:
    """(claves globales, líneas con varias claves como NodeName=... / PartitionName=...)."""
    glob, multi = {}, []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        pairs = dict(tok.split("=", 1) for tok in line.split() if "=" in tok)
        if len(pairs) > 1 or line.split("=", 1)[0] in ("NodeName", "PartitionName"):
            multi.append(pairs)
        else:
            glob.update(pairs)
    return glob, multi


def main() -> int:
    errors = []
    conf, lines = parse(ETC / "slurm.conf")
    for key in ("ClusterName", "SlurmctldHost", "AuthType", "SelectType", "GresTypes", "PreemptType", "ProctrackType"):
        if key not in conf:
            errors.append(f"slurm.conf: falta {key}")
    if "gpu" not in conf.get("GresTypes", "").split(","):
        errors.append("slurm.conf: GresTypes debe incluir gpu")
    nodes = {}
    for l in (l for l in lines if "NodeName" in l):
        for n in expand(l["NodeName"]):
            nodes[n] = l
    parts = [l for l in lines if "PartitionName" in l]
    if not nodes or not parts:
        errors.append("slurm.conf: no hay NodeName o PartitionName")
    for p in parts:
        for n in expand(p.get("Nodes", "")):
            if n not in nodes:
                errors.append(f"partición {p['PartitionName']}: nodo desconocido {n}")
    tiers = {p["PartitionName"]: int(p.get("PriorityTier", 1)) for p in parts}
    if conf.get("PreemptType") == "preempt/partition_prio" and len(set(tiers.values())) < 2:
        errors.append("preempt/partition_prio necesita particiones con PriorityTier distinto")
    _, gres_lines = parse(ETC / "gres.conf")
    gres_count = {}
    for g in gres_lines:
        if g.get("Name") == "gpu":
            for n in expand(g["NodeName"]):
                gres_count[n] = gres_count.get(n, 0) + (len(expand(g["File"])) if "File" in g else int(g.get("Count", 0)))
    for n, l in nodes.items():
        m = re.search(r"gpu(?::\w+)?:(\d+)", l.get("Gres", ""))
        declared = int(m[1]) if m else 0
        if declared != gres_count.get(n, 0):
            errors.append(f"{n}: slurm.conf declara {declared} GPUs y gres.conf define {gres_count.get(n, 0)}")
    for e in errors:
        print("❌ " + e)
    if not errors:
        print(f"✅ slurm.conf/gres.conf coherentes: {len(nodes)} nodos, particiones {tiers}, GPUs por nodo {sorted(set(gres_count.values()))}")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
