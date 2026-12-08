#!/usr/bin/env python3
"""Ensambla infra/scaleway-train/bundle_gemma4/ (lo que sube terraform como input/bundle.zip para la familia `gemma4`) y lo verifica sin red ni GPU.

    python make_bundle_gemma4.py            # reconstruye el bundle, escribe bundle_manifest.json y comprueba que importa en limpio
    python make_bundle_gemma4.py --check    # solo comprueba bundle_manifest.json contra los ficheros del bundle
Reutiliza los helpers de `make_bundle_klqat.py` (hashes, deteccion de fugas) y NO lo modifica: `bundle_klqat/` (el del 4B) no se toca ni se reconstruye.
Composicion: paquete KL-QAT de Qwen (el entrenador de Gemma importa de el StopController, el calendario, el muestreo de filas y los modulos N3A-1 del STE) +
los 6 modulos de Gemma de b3_2_gemma4_edge + run_gemma4.sh + requirements_gemma4.txt. El import en limpio se hace con `fla` y `transformers` BLOQUEADOS
(sys.modules[..] = None): Gemma 4 no los necesita y no se instalan en la VM.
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
SRC_B32 = ROOT / "b3_2_gemma4_edge"
OUT = HERE / "bundle_gemma4"
GEMMA_FILES = ("gemma4_klqat_train.py", "gemma4_student.py", "gemma4_ref.py", "gemma4_export.py", "gemma4_tiny.py", "gguf_io.py")


def check() -> int:
    m = json.loads((OUT / "bundle_manifest.json").read_text(encoding="utf-8"))
    cur = B.files(OUT)
    bad = sorted(set(m["files"]) ^ set(cur)) + [f for f in m["files"] if f in cur and cur[f] != m["files"][f]]
    print("bundle_gemma4:", "OK" if not bad else f"MISMATCH {bad}", f"({len(cur)} ficheros)")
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
    for n in GEMMA_FILES:
        shutil.copy2(SRC_B32 / n, OUT / n)
    shutil.copy2(HERE / "klqat" / "run_gemma4.sh", OUT / "run_gemma4.sh")
    shutil.copy2(HERE / "klqat" / "requirements_gemma4.txt", OUT / "requirements_gemma4.txt")
    for p in OUT.rglob("*"):  # LF en todo lo que ejecuta Linux
        if p.is_file() and p.suffix in {".py", ".sh", ".txt", ".md", ".json", ".jinja"}:
            p.write_bytes(p.read_bytes().replace(b"\r\n", b"\n"))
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
        json.dumps({"files": B.files(OUT), "source": "qat_handoff_2b_4b + N3A-1 modules + b3_2 gemma4 modules + run_gemma4.sh"}, indent=1) + "\n", encoding="utf-8", newline="\n")
    code = ("import sys; sys.modules['fla'] = None; sys.modules['transformers'] = None\n"
            "import gemma4_klqat_train, gemma4_student, gemma4_ref, gemma4_tiny, gemma4_export, klqat_train\n"
            "print('import limpio OK (sin fla ni transformers)')")
    r = subprocess.run([sys.executable, "-c", code], cwd=OUT, capture_output=True, text=True, env={**os.environ, "PYTHONPATH": "", "USE_HUB_KERNELS": "NO", "PYTHONDONTWRITEBYTECODE": "1"})
    print(r.stdout.strip() or r.stderr[-800:])
    return check() if r.returncode == 0 else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    sys.exit(check() if ap.parse_args().check else build())
