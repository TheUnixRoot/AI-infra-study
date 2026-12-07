#!/usr/bin/env python3
"""Ensambla infra/scaleway-train/bundle_klqat/ (lo que sube terraform como input/bundle.zip) y lo verifica sin red ni GPU.

    python make_bundle_klqat.py            # reconstruye el bundle, escribe bundle_manifest.json y comprueba que importa en limpio
    python make_bundle_klqat.py --check    # solo comprueba bundle_manifest.json contra los ficheros del bundle
Ensamblado: paquete KL-QAT (b3_1/artifacts/qat_handoff_2b_4b, ya auditado) + los 3 modulos N3A-1 que importa (planos, como indica klqat_paths.py)
+ n3a1_dims.json + klqat/run_klqat.sh + klqat/requirements.txt. Se comprueba que no hay credenciales ni rutas locales.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SRC_PKG = ROOT / "b3_1_hadamard_bonsai" / "artifacts" / "qat_handoff_2b_4b"
SRC_B31 = ROOT / "b3_1_hadamard_bonsai"
OUT = HERE / "bundle_klqat"
EXTERNAL = ("n3a1_config.py", "gptq_ternary.py", "make_bonsai_ablation.py", "n3a1_dims.json")
PKG_SKIP = {"__pycache__", "verify_offline_report.json", "manifest.json", "A1_REPORT.md", "A2_REPORT.md", "ORCHESTRATOR_PASS_A1.md"}
LEAK = re.compile(r"[A-Za-z]:\\\\|[A-Za-z]:/(Users|APPS)|juanp|hf_[A-Za-z0-9]{20,}|SCW[A-Z0-9]{16}|BEGIN [A-Z ]*PRIVATE KEY")


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def files(root: Path) -> dict:
    return {p.relative_to(root).as_posix(): sha(p) for p in sorted(root.rglob("*"))
            if p.is_file() and "__pycache__" not in p.parts and p.name != "bundle_manifest.json"}


def check() -> int:
    m = json.loads((OUT / "bundle_manifest.json").read_text(encoding="utf-8"))
    cur = files(OUT)
    bad = sorted(set(m["files"]) ^ set(cur)) + [f for f in m["files"] if f in cur and cur[f] != m["files"][f]]
    print("bundle_klqat:", "OK" if not bad else f"MISMATCH {bad}", f"({len(cur)} ficheros)")
    return 0 if not bad else 1


def build() -> int:
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    for p in sorted(SRC_PKG.iterdir()):
        if p.is_file() and p.name not in PKG_SKIP:
            shutil.copy2(p, OUT / p.name)
    for n in EXTERNAL:
        shutil.copy2(SRC_B31 / n, OUT / n)
    shutil.copy2(HERE / "klqat" / "run_klqat.sh", OUT / "run_klqat.sh")
    shutil.copy2(HERE / "klqat" / "requirements.txt", OUT / "requirements.txt")
    for p in OUT.rglob("*"):  # LF en todo lo que ejecuta Linux
        if p.is_file() and p.suffix in {".py", ".sh", ".txt", ".md", ".json", ".jinja"}:
            p.write_bytes(p.read_bytes().replace(b"\r\n", b"\n"))
    leaks = []
    for p in OUT.rglob("*"):
        if p.is_file():
            m = LEAK.search(p.read_text(encoding="utf-8", errors="replace"))
            if m:
                leaks.append((p.name, m.group(0)))
    if leaks:
        print("FUGAS (rutas locales o credenciales):", leaks)
        return 1
    (OUT / "bundle_manifest.json").write_text(
        json.dumps({"files": files(OUT), "source": "qat_handoff_2b_4b + N3A-1 modules + klqat runner"}, indent=1) + "\n", encoding="utf-8", newline="\n")
    # importa en limpio (cwd = bundle, sin el repo en sys.path): detecta modulos que falten
    r = subprocess.run([sys.executable, "-c", "import klqat_train, klqat_data, klqat_eval, klqat_export; print('import limpio OK')"],
                       cwd=OUT, capture_output=True, text=True, env={**os.environ, "PYTHONPATH": "", "USE_HUB_KERNELS": "NO"})
    print(r.stdout.strip() or r.stderr[-800:])
    return check() if r.returncode == 0 else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    sys.exit(check() if ap.parse_args().check else build())
