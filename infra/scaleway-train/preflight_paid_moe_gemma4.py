#!/usr/bin/env python3
"""Preflight GRATUITO antes de pagar GPU (poda + healing de Gemma 4 26B-A4B en una instancia, familia `moe_gemma4`). Se detiene en el primer fallo y NO enciende nada en Scaleway.

    python infra/scaleway-train/preflight_paid_moe_gemma4.py --tanda moe_gemma4_t0 [--cap-eur 12.0]

Reutiliza los pasos de `preflight_paid_run.py` (el de Qwen, intacto) y escribe `preflight_ok_moe_gemma4.json` (no pisa los de otras familias).
  1 py_compile de los scripts de b3_8          2 tests (subida multiparte de la instancia + infraestructura MoE: perfil, tfvars, runner, ventanas)
  3 CUDA local                                 4 verify_offline.py COMPLETO (dummy MoE en CUDA local con AdamW8bit, conversion a GGUF y paridad con llama.cpp en Docker)
  5 stage_moe.py: informe con commit y SHA-256 de los shards (pass=true)               6 bundle_moe_gemma4 reconstruido, sin fugas, importa en limpio
  7 politica del train_command (variantes >= top_k, ventana util, sonda con suelo explicito)    8 disco     9 peor caso en EUR <= tope
Escribe el hash del bundle: `run.ps1 -Job klqat -Up` (familia moe_gemma4) se niega sin el o si el bundle cambio despues.
NO prueba rendimiento, VRAM ni la descarga del 26B real: solo la H100 los mide.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import preflight_paid_run as P  # noqa: E402

ROOT = P.ROOT
B38 = ROOT / "b3_8_gemma4_26b_moe_prune"
FILES = ("dummy_moe.py", "moe_common.py", "calibrate_and_prune_gemma4_moe.py", "calib_tokens.py", "heal_gemma4_moe.py", "verify_offline.py", "stage_moe.py", "build_moe_corpus.py", "phase0_anatomy.py", "diag_26b_h100.py")
# GiB: imagen + 26B original + cache top-64 + dos podados (BF16) + dos fusionados + estados + holgura
DISK_PARTS = {  # por fase: la Tanda 0 (prune) baja el 26B y escribe los podados + la cache; la Tanda 1 (heal) lee los podados + la cache y escribe los fusionados + estados
    "prune": {"imagen": 10.0, "original_26b": 48.1, "cache": 3.1, "podados": 16.8 + 12.4, "holgura": 20.0},
    "heal": {"imagen": 10.0, "podados_entrada": 16.8 + 12.4, "cache": 3.1, "fusionados": 16.8 + 12.4, "estados": 3.0, "holgura": 20.0},
    "diag": {"imagen": 10.0, "original_26b": 48.1, "holgura": 20.0},
}


def tfvars(tanda: str) -> str:
    return (HERE / "tandas" / f"{tanda}.tfvars").read_text(encoding="utf-8")


def command(tanda: str) -> str:
    return re.search(r'^\s*train_command\s*=\s*"(.*)"', tfvars(tanda), re.M).group(1)


def phase_of(tanda: str) -> str:
    return re.search(r"PHASE=(prune|heal|diag)", command(tanda)).group(1)


def policy_check(tanda: str, steps: list) -> None:
    t, cmd = tfvars(tanda), command(tanda)
    phase = phase_of(tanda)
    problems = []
    max_min = int(re.search(r"^\s*max_minutes\s*=\s*(\d+)", t, re.M).group(1))
    if phase == "diag":
        if max_min > 30:
            problems.append(f"max_minutes={max_min} > 30 para un diagnostico")
        if "bash run_moe_diag.sh" not in cmd:
            problems.append("diagnostico debe ejecutar bash run_moe_diag.sh")
        steps.append({"step": "politica del train_command", "ok": not problems, "problems": problems, "phase": phase, "max_minutes": max_min})
        print(f"[{'OK ' if not problems else 'FALLO'}] politica del train_command (fase {phase}, max_minutes {max_min})", flush=True)
        if problems:
            raise SystemExit("PREFLIGHT FALLIDO: " + "; ".join(problems))
        return
    variants = [int(x) for x in re.search(r"VARIANTS='([\d ]+)'", cmd).group(1).split()]
    if any(v < 8 or v > 128 for v in variants):
        problems.append(f"VARIANTS {variants} fuera de [8, 128] (el minimo es top_k_experts = 8)")
    reserve = int(re.search(r"BUDGET_RESERVE=(\d+)", cmd).group(1))
    need_window = 45 if phase == "prune" else 120
    if max_min - reserve < need_window:
        problems.append(f"ventana interna {max_min - reserve} min < {need_window}: no cabe la fase {phase}")
    for flag in ("--tok-s-floor", "--gate-seconds"):
        if flag not in cmd:
            problems.append(f"falta {flag} en EXTRA_ARGS (una sonda sin suelo explicito puede abortar o aceptar velocidades absurdas)")
    for var in (("MICRO_SWEEP", "ROWS_PER_STEP") if phase == "prune" else ("STEPS_MAX", "MICRO_SWEEP", "ROWS_PER_STEP")):
        if f"{var}=" not in cmd:
            problems.append(f"falta {var}")
    sweep = [int(x) for x in re.search(r"MICRO_SWEEP='([\d ]+)'", cmd).group(1).split()]
    rps = int(re.search(r"ROWS_PER_STEP=(\d+)", cmd).group(1))
    if not any(rps % s == 0 for s in sweep):
        problems.append(f"ROWS_PER_STEP={rps} no es multiplo de ningun micro_rows de {sweep}")
    steps.append({"step": "politica del train_command", "ok": not problems, "problems": problems, "phase": phase, "variants": variants, "window_min": max_min - reserve})
    print(f"[{'OK ' if not problems else 'FALLO'}] politica del train_command (fase {phase}, variantes {variants}, ventana {max_min - reserve} min)", flush=True)
    if problems:
        raise SystemExit("PREFLIGHT FALLIDO: " + "; ".join(problems))


def disk_check(tanda: str, steps: list) -> None:
    disk = int(re.search(r"^\s*disk_gb\s*=\s*(\d+)", tfvars(tanda), re.M).group(1))
    parts = DISK_PARTS[phase_of(tanda)]
    need = sum(parts.values())
    ok = disk >= need
    steps.append({"step": "disco", "ok": ok, "disk_gb": disk, "needed_gib": round(need, 1), "phase": phase_of(tanda), "parts_gib": parts})
    print(f"[{'OK ' if ok else 'FALLO'}] disco {disk} GB >= {need:.0f} GiB necesarios (fase {phase_of(tanda)})", flush=True)
    if not ok:
        raise SystemExit(f"PREFLIGHT FALLIDO: disk_gb={disk} < {need:.0f}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tanda", default="moe_gemma4_t0")
    ap.add_argument("--cap-eur", type=float, default=None, help="por defecto, el max_eur del tfvars de la tanda")
    a = ap.parse_args()
    py = sys.executable
    steps: list = []
    P.run("py_compile de los scripts de b3_8", [py, "-m", "py_compile", *[str(B38 / f) for f in FILES]], B38, steps)
    P.run("tests (subida multiparte + infraestructura MoE)", [py, "-m", "unittest", "tests.test_user_data_multipart", "tests.test_moe_infra"], ROOT, steps, 900)
    import subprocess
    chk = subprocess.run([py, "-c", "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 3)"], env=P.env())
    steps.append({"step": "CUDA local disponible", "ok": chk.returncode == 0})
    print(f"[{'OK ' if chk.returncode == 0 else 'FALLO'}] CUDA local disponible", flush=True)
    if chk.returncode != 0:
        raise SystemExit("PREFLIGHT FALLIDO: sin CUDA local (verify_offline prueba AdamW8bit y los dispositivos en la GPU local)")
    P.run("verify_offline.py completo (dummy MoE, CUDA, GGUF y paridad con llama.cpp)", [py, str(B38 / "verify_offline.py")], B38, steps, 2400)
    P.run("stage_moe.py (informe de etapa del 26B)", [py, str(B38 / "stage_moe.py")], B38, steps, 600)
    P.run("bundle_moe_gemma4 reconstruido", [py, str(HERE / "make_bundle_moe_gemma4.py")], HERE, steps)
    P.run("bundle_moe_gemma4 --check", [py, str(HERE / "make_bundle_moe_gemma4.py"), "--check"], HERE, steps)
    for p in (HERE / "bundle_moe_gemma4").rglob("__pycache__"):
        shutil.rmtree(p, ignore_errors=True)
    policy_check(a.tanda, steps)
    disk_check(a.tanda, steps)
    cap = a.cap_eur if a.cap_eur is not None else float(re.search(r"^\s*max_eur\s*=\s*([\d.]+)", tfvars(a.tanda), re.M).group(1))
    wc = P.worst_case(a.tanda, cap, steps)
    bm = (HERE / "bundle_moe_gemma4" / "bundle_manifest.json").read_bytes()
    out = {"tanda": a.tanda, "family": "moe_gemma4", "bundle_manifest_sha256": hashlib.sha256(bm).hexdigest(), "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "steps": steps, **wc,
           "note": "CPU + CUDA local (GTX 1050) sobre el modelo dummy; NO prueba rendimiento, VRAM ni la descarga del 26B real (solo la H100 puede)."}
    (HERE / "preflight_ok_moe_gemma4.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print("\nPREFLIGHT OK -> preflight_ok_moe_gemma4.json (bundle", out["bundle_manifest_sha256"][:12] + ")")
    return 0


if __name__ == "__main__":
    sys.exit(main())
