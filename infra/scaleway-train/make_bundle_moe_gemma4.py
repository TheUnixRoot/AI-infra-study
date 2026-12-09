#!/usr/bin/env python3
"""Ensambla infra/scaleway-train/bundle_moe_gemma4/ (lo que sube terraform como input/bundle.zip para la familia `moe_gemma4`) y lo verifica sin red ni GPU.

    python make_bundle_moe_gemma4.py            # reconstruye el bundle, escribe bundle_manifest.json y comprueba que importa en limpio
    python make_bundle_moe_gemma4.py --check    # solo comprueba bundle_manifest.json contra los ficheros del bundle
Reutiliza los helpers de `make_bundle_klqat.py` (hashes, deteccion de fugas) y NO lo modifica. Composicion: paquete KL-QAT de Qwen (el healing importa de el `make_optimizer` AdamW8bit, `startup_audit`,
`rebuild_optimizer_after_gate`, `clip_group_norms`, `lr_factor` y los codigos de salida) + los scripts de b3_8_gemma4_26b_moe_prune + run_moe_gemma4.sh + requirements_moe_gemma4.txt.
El import en limpio se hace con `fla` BLOQUEADO (no se instala en la VM) y con `transformers` real (el healing lo necesita).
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

ROOT = B.ROOT
SRC_B38 = ROOT / "b3_8_gemma4_26b_moe_prune"
OUT = HERE / "bundle_moe_gemma4"
MOE_FILES = ("moe_common.py", "calibrate_and_prune_gemma4_moe.py", "heal_gemma4_moe.py", "calib_tokens.py", "diag_26b_h100.py")


def check() -> int:
    m = json.loads((OUT / "bundle_manifest.json").read_text(encoding="utf-8"))
    cur = B.files(OUT)
    bad = sorted(set(m["files"]) ^ set(cur)) + [f for f in m["files"] if f in cur and cur[f] != m["files"][f]]
    print("bundle_moe_gemma4:", "OK" if not bad else f"MISMATCH {bad}", f"({len(cur)} ficheros)")
    return 0 if not bad else 1


def build() -> int:
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    for p in sorted(B.SRC_PKG.iterdir()):
        if p.is_file() and p.name not in B.PKG_SKIP:
            shutil.copy2(p, OUT / p.name)
    for n in B.EXTERNAL:
        shutil.copy2(B.SRC_B31 / n, OUT / n)
    for n in MOE_FILES:
        shutil.copy2(SRC_B38 / n, OUT / n)
    shutil.copy2(HERE / "klqat" / "run_moe_gemma4.sh", OUT / "run_moe_gemma4.sh")
    shutil.copy2(HERE / "klqat" / "run_moe_diag.sh", OUT / "run_moe_diag.sh")
    shutil.copy2(HERE / "klqat" / "requirements_moe_gemma4.txt", OUT / "requirements_moe_gemma4.txt")
    for p in OUT.rglob("*"):  # LF en todo lo que ejecuta Linux
        if p.is_file() and p.suffix in {".py", ".sh", ".txt", ".md", ".json", ".jinja"}:
            p.write_bytes(p.read_bytes().replace(bytes([13, 10]), bytes([10])))
    leaks = []
    for p in OUT.rglob("*"):
        if p.is_file():
            m = B.LEAK.search(p.read_text(encoding="utf-8", errors="replace"))
            if m:
                leaks.append((p.name, m.group(0)))
    if leaks:
        print("FUGAS (rutas locales o credenciales):", leaks)
        return 1
    (OUT / "bundle_manifest.json").write_text(
        json.dumps({"files": B.files(OUT), "source": "qat_handoff_2b_4b + N3A-1 modules + b3_8 moe scripts + run_moe_gemma4.sh"}, indent=1) + "\n", encoding="utf-8", newline="\n")
    code = ("import sys; sys.modules['fla'] = None\n"
            "import moe_common, calibrate_and_prune_gemma4_moe, heal_gemma4_moe, calib_tokens, klqat_train\n"
            "print('import limpio OK (sin fla)')")
    r = subprocess.run([sys.executable, "-c", code], cwd=OUT, capture_output=True, text=True, env={**os.environ, "PYTHONPATH": "", "USE_HUB_KERNELS": "NO", "PYTHONDONTWRITEBYTECODE": "1"})
    print(r.stdout.strip() or r.stderr[-800:])
    return check() if r.returncode == 0 else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    sys.exit(check() if ap.parse_args().check else build())
