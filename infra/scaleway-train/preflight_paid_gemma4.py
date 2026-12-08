#!/usr/bin/env python3
"""Preflight GRATUITO antes de pagar GPU (KL-QAT de Gemma 4 E2B, familia `gemma4`). Se detiene en el primer fallo y NO enciende nada en Scaleway.

    python infra/scaleway-train/preflight_paid_gemma4.py --tanda klqat_gemma4_t0 [--cap-eur 2.7]

Reutiliza los pasos de `preflight_paid_run.py` (que sigue siendo el de Qwen, intacto) y escribe `preflight_ok_gemma4.json` (NO pisa `preflight_ok.json` del 4B).
Orden (cada paso nace de un incidente de las tandas de Qwen, ver LECCIONES_GPU_DE_PAGO.md):
  1 py_compile de los modulos de Gemma     2 tests de CPU (entrenador + estudiante, sobre el GGUF sintetico)
  3 CUDA local disponible                  4 smoke en CUDA local: gate0 + entrenamiento corto + sonda (habria cazado los fallos de dispositivo de la Tanda 0 de Qwen)
  5 bundle_gemma4 reconstruido, sin fugas, importa en limpio SIN fla ni transformers      6 stage_report.json con pass=true y GGUF enlazados
  7 politica de parada y disco     8 VRAM estimada por sonda <= 76 GiB (80 GiB de la H100 menos margen)     9 peor caso en EUR <= tope
Escribe preflight_ok_gemma4.json con el hash del bundle; `run.ps1 -Job klqat -Up` (familia gemma4) se niega sin el o si el bundle cambio despues.
NO prueba rendimiento ni VRAM del E2B real: solo la H100 lo mide (la Tanda 0 existe para eso).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import preflight_paid_run as P  # noqa: E402

ROOT, TMP = P.ROOT, P.TMP
B32 = ROOT / "b3_2_gemma4_edge"
STAGE = B32 / "models" / "gemma4_e2b_klqat_stage"
FILES = ("gemma4_klqat_train.py", "gemma4_student.py", "gemma4_ref.py", "gemma4_export.py", "gemma4_tiny.py", "gguf_io.py", "preflight_smoke.py", "stage_gemma4.py")
VRAM_LIMIT_GIB = 76.0


def tfvars(tanda: str) -> str:
    return (HERE / "tandas" / f"{tanda}.tfvars").read_text(encoding="utf-8")


def stage_check(steps: list) -> None:
    rp = STAGE / "stage_report.json"
    ok = rp.exists()
    rep = json.loads(rp.read_text(encoding="utf-8")) if ok else {}
    ok = ok and rep.get("pass") is True and (STAGE / "T.gguf").exists() and (STAGE / "S_rot.gguf").exists()
    steps.append({"step": "stage_report pass", "ok": ok, "errors": rep.get("errors")})
    print(f"[{'OK ' if ok else 'FALLO'}] stage_report.json pass=true y GGUF enlazados", flush=True)
    if not ok:
        raise SystemExit("PREFLIGHT FALLIDO: ejecuta `python b3_2_gemma4_edge/stage_gemma4.py` (stage_report.json con pass=true).")


def vram_check(tanda: str, steps: list) -> None:
    """La Tanda 0 sonda varios micro_rows: una sonda cuya VRAM ANALITICA ya pase de la H100 solo gastaria minutos en un OOM seguro."""
    t = tfvars(tanda)
    m = re.search(r"MICRO_SWEEP='([\d ]+)'", t)
    sweep = [int(x) for x in m.group(1).split()] if m else [int(re.search(r"MICRO_ROWS=(\d+)", t).group(1))]
    sys.path.insert(0, str(B32))
    import gemma4_klqat_train as T
    rows = {}
    for mr in sweep:
        e = T.estimate(STAGE / "T.gguf", micro_rows=mr, seq=2048)
        rows[mr] = round(e["vram_gib"]["total_with_15pct_fragmentation"], 1)
    bad = {k: v for k, v in rows.items() if v > VRAM_LIMIT_GIB}
    steps.append({"step": "VRAM estimada por sonda", "ok": not bad, "estimate_gib": rows, "limit_gib": VRAM_LIMIT_GIB, "note": "ESTIMACION analitica, no medicion"})
    print(f"[{'OK ' if not bad else 'FALLO'}] VRAM estimada por sonda (GiB): {rows} (limite {VRAM_LIMIT_GIB})", flush=True)
    if bad:
        raise SystemExit(f"PREFLIGHT FALLIDO: micro_rows {sorted(bad)} superan {VRAM_LIMIT_GIB} GiB estimados: quitalos de MICRO_SWEEP (un OOM seguro gasta minutos de H100).")


def disk_check(tanda: str, steps: list) -> None:
    t = tfvars(tanda)
    disk = int(re.search(r"^\s*disk_gb\s*=\s*(\d+)", t, re.M).group(1))
    cmd = re.search(r'^\s*train_command\s*=\s*"(.*)"', t, re.M).group(1)
    state_gb = 0 if "PHASE=gate" in cmd or "KEEP_STATE=none" in cmd else (8 if "KEEP_STATE=lite" in cmd else 22)
    need = 10 + 17.7 + 4 + state_gb + 10          # imagen + T + S_rot + DATA/packs + estado + holgura
    ok = disk >= need
    steps.append({"step": "disco", "ok": ok, "disk_gb": disk, "needed_gb": round(need, 1)})
    print(f"[{'OK ' if ok else 'FALLO'}] disco {disk} GB >= {need:.0f} GB necesarios", flush=True)
    if not ok:
        raise SystemExit(f"PREFLIGHT FALLIDO: disk_gb={disk} < {need:.0f}")


def probe_policy(tanda: str, steps: list) -> None:
    """Una sonda debe llevar `--tok-s-floor` explicito (el defecto del entrenador, 1000 tok/s, podria abortar una sonda lenta de forma silenciosa) y --gate-seconds."""
    cmd = re.search(r'^\s*train_command\s*=\s*"(.*)"', tfvars(tanda), re.M).group(1)
    if "PHASE=gate" not in cmd:
        P.stop_policy(tanda, steps)
        return
    need = [f for f in ("--tok-s-floor", "--gate-seconds") if f not in cmd]
    steps.append({"step": "politica de la sonda", "ok": not need, "missing": need})
    print(f"[{'OK ' if not need else 'FALLO'}] politica de la sonda (tok-s-floor y gate-seconds explicitos)", flush=True)
    if need:
        raise SystemExit(f"PREFLIGHT FALLIDO: fija {need} en EXTRA_ARGS del train_command.")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tanda", default="klqat_gemma4_t0")
    ap.add_argument("--cap-eur", type=float, default=2.7)
    a = ap.parse_args()
    py = sys.executable
    steps: list = []
    P.run("py_compile de los modulos de Gemma", [py, "-m", "py_compile", *[str(B32 / f) for f in FILES]], B32, steps)
    P.run("tests de CPU (entrenador + estudiante)", [py, "-m", "unittest", "tests.test_gemma4_klqat_train", "tests.test_gemma4_student"], ROOT, steps, 1800)
    chk = subprocess.run([py, "-c", "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 3)"], env=P.env())
    steps.append({"step": "CUDA local disponible", "ok": chk.returncode == 0})
    print(f"[{'OK ' if chk.returncode == 0 else 'FALLO'}] CUDA local disponible", flush=True)
    if chk.returncode != 0:
        raise SystemExit("PREFLIGHT FALLIDO: sin CUDA local (la prueba de dispositivos necesita la GPU local)")
    P.run("smoke en CUDA local (gate0 + entrenamiento + sonda)", [py, str(B32 / "preflight_smoke.py"), "--device", "cuda", "--work", str(TMP / "pf_gemma4_smoke")], ROOT, steps, 900)
    P.run("bundle_gemma4 reconstruido", [py, str(HERE / "make_bundle_gemma4.py")], HERE, steps)
    P.run("bundle_gemma4 --check", [py, str(HERE / "make_bundle_gemma4.py"), "--check"], HERE, steps)
    import shutil
    for p in (HERE / "bundle_gemma4").rglob("__pycache__"):
        shutil.rmtree(p, ignore_errors=True)
    stage_check(steps)
    probe_policy(a.tanda, steps)
    disk_check(a.tanda, steps)
    vram_check(a.tanda, steps)
    wc = P.worst_case(a.tanda, a.cap_eur, steps)
    bm = (HERE / "bundle_gemma4" / "bundle_manifest.json").read_bytes()
    out = {"tanda": a.tanda, "family": "gemma4", "bundle_manifest_sha256": hashlib.sha256(bm).hexdigest(), "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "steps": steps, **wc,
           "note": "CPU + CUDA local (GTX 1050) sobre el modelo sintetico; NO prueba rendimiento ni VRAM del E2B real (solo la H100 puede)."}
    (HERE / "preflight_ok_gemma4.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print("\nPREFLIGHT OK -> preflight_ok_gemma4.json (bundle", out["bundle_manifest_sha256"][:12] + ")")
    return 0


if __name__ == "__main__":
    sys.exit(main())
