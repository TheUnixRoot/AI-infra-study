#!/usr/bin/env python3
"""Ensambla infra/scaleway-train/bundle_exp002/ (input/bundle.zip de la familia `exp002`) y lo verifica sin red ni GPU.

    python make_bundle_exp002.py            # reconstruye, escribe bundle_manifest.json y comprueba que importa en limpio
    python make_bundle_exp002.py --check    # solo comprueba el manifest contra los ficheros
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_bundle_klqat as B  # noqa: E402

ROOT = HERE.parents[1]
OUT = HERE / "bundle_exp002"
SOURCES = [ROOT / "b3_10_prelude_merge" / n for n in ("heal4b.py", "lowmem_adamw.py", "lab.py", "materialize.py")]
SOURCES += [ROOT / "b3_6_prelude_prune_n3a1" / "scripts" / "heal_lib.py", HERE / "exp002" / "run_exp002.sh", HERE / "exp002" / "requirements_exp002.txt"]


def check() -> int:
    m = json.loads((OUT / "bundle_manifest.json").read_text(encoding="utf-8"))
    cur = B.files(OUT)
    bad = sorted(set(m["files"]) ^ set(cur)) + [f for f in m["files"] if f in cur and cur[f] != m["files"][f]]
    print("bundle_exp002:", "OK" if not bad else f"MISMATCH {bad}", f"({len(cur)} ficheros)")
    return 0 if not bad else 1


def build() -> int:
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    for p in SOURCES:
        (OUT / p.name).write_bytes(p.read_bytes().replace(b"\r\n", b"\n"))
    leaks = [(p.name, m.group(0)) for p in OUT.iterdir() if (m := B.LEAK.search(p.read_text(encoding="utf-8", errors="replace")))]
    if leaks:
        print("FUGAS (rutas locales o credenciales):", leaks)
        return 1
    (OUT / "bundle_manifest.json").write_text(json.dumps({"files": B.files(OUT), "source": "b3_10_prelude_merge + b3_6 heal_lib + run_exp002.sh"},
                                                         indent=1) + "\n", encoding="utf-8", newline="\n")
    code = "import heal4b, lab, materialize, lowmem_adamw, heal_lib; print('import limpio OK')"
    r = subprocess.run([sys.executable, "-c", code], cwd=OUT, capture_output=True, text=True,
                       env={**os.environ, "PYTHONPATH": "", "USE_HUB_KERNELS": "NO", "PYTHONDONTWRITEBYTECODE": "1"})
    print(r.stdout.strip() or r.stderr[-800:])
    return check() if r.returncode == 0 else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    sys.exit(check() if ap.parse_args().check else build())
