#!/usr/bin/env python3
"""Preflight GRATUITO antes de pagar GPU (KL-QAT N3A-1 de Qwen3.5-2B). Se detiene en el primer fallo y NO enciende nada en Scaleway.

    python infra/scaleway-train/preflight_paid_run.py --tanda klqat2b_t0 [--cap-eur 1.6]

Orden (cada paso nacio de un incidente real, ver LECCIONES_GPU_DE_PAGO.md):
  1 py_compile del paquete            2 verify_offline.py (tests CPU, tensores diminutos)
  3 CUDA local disponible             4 la emulacion de Triton (fla_stub) RECHAZA tensores de CPU y acepta los de CUDA (prueba de que la prueba muerde)
  5 Gate 0 en CUDA local, backend torch        6 Gate 0 en CUDA local, backend fla_stub  (habria cazado los dos fallos de la Tanda 0 del 2026-12-07)
  7 manifiesto del paquete            8 bundle reconstruido, sin fugas, importa en limpio     9 peor caso en EUR <= tope
Escribe infra/scaleway-train/preflight_ok.json con el hash del bundle; `run.ps1 -Job klqat -Up` se niega sin el o si el bundle cambio despues.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PKG = ROOT / "b3_1_hadamard_bonsai" / "artifacts" / "qat_handoff_2b_4b"
TMP = ROOT / "b3_1_hadamard_bonsai" / ".tmp"
RATE_EUR_MIN = 0.047775


def env() -> dict:
    e = dict(os.environ)
    e.update(PYTHONUTF8="1", PYTHONIOENCODING="utf-8", TMP=str(TMP), TEMP=str(TMP), TMPDIR=str(TMP), USE_HUB_KERNELS="NO")
    return e


def run(name: str, cmd: list[str], cwd: Path, steps: list, timeout: int = 900) -> None:
    t0 = time.time()
    r = subprocess.run(cmd, cwd=cwd, env=env(), capture_output=True, text=True, timeout=timeout, encoding="utf-8", errors="replace")
    ok = r.returncode == 0
    steps.append({"step": name, "ok": ok, "seconds": round(time.time() - t0, 1), "rc": r.returncode})
    print(f"[{'OK ' if ok else 'FALLO'}] {name} ({time.time() - t0:.0f}s)", flush=True)
    if not ok:
        print((r.stdout + r.stderr)[-2500:], flush=True)
        raise SystemExit(f"PREFLIGHT FALLIDO en: {name}. No se enciende ninguna GPU de pago.")


def stub_self_test(steps: list) -> None:
    code = r'''
import os, sys
os.environ["USE_HUB_KERNELS"] = "NO"
sys.path.insert(0, r"%s")
import torch
from klqat_paths import ensure_paths; ensure_paths()
import klqat_model as M
assert torch.cuda.is_available(), "sin CUDA local"
M.set_gdn_backend("fla_stub")
B, T, H, D = 1, 8, 2, 16
mk = lambda dev: [torch.randn(B, T, H, D, device=dev) for _ in range(3)] + [torch.randn(B, T, H, device=dev), torch.rand(B, T, H, device=dev)]
try:
    M.delta_rule(*mk("cpu")); raise SystemExit("la emulacion NO rechazo tensores de CPU")
except ValueError as e:
    assert "Triton" in str(e)
o = M.delta_rule(*mk("cuda")); assert o.is_cuda and torch.isfinite(o).all()
print("fla_stub: rechaza CPU, acepta CUDA")
''' % str(PKG)
    run("emulacion Triton rechaza CPU y acepta CUDA", [sys.executable, "-c", code], PKG, steps, 300)


def worst_case(tanda: str, cap: float, steps: list) -> dict:
    t = (HERE / "tandas" / f"{tanda}.tfvars").read_text(encoding="utf-8")
    g = lambda k: float(re.search(rf"^\s*{k}\s*=\s*([\d.]+)", t, re.M).group(1))
    mm, bo, me = g("max_minutes"), g("boot_overhead_minutes"), g("max_eur")
    worst = RATE_EUR_MIN * math.ceil(mm + bo)
    ok = worst <= me + 1e-9 and worst <= cap + 1e-9
    steps.append({"step": "peor caso EUR", "ok": ok, "worst_case_eur": round(worst, 4), "max_eur_tfvars": me, "cap_eur": cap})
    print(f"[{'OK ' if ok else 'FALLO'}] peor caso {worst:.4f} EUR (max_eur tfvars {me}, tope {cap})", flush=True)
    if not ok:
        raise SystemExit("PREFLIGHT FALLIDO: el peor caso supera el tope")
    return {"max_minutes": mm, "worst_case_eur": round(worst, 4)}


def stop_policy(tanda: str, steps: list) -> None:
    """Leccion de la Tanda 1: una regla `success` por defecto corto la corrida en el paso 300/427. Toda corrida PHASE=train debe fijar de forma
    EXPLICITA las reglas que pueden pararla antes de completar el schedule (success y abort_step)."""
    t = (HERE / "tandas" / f"{tanda}.tfvars").read_text(encoding="utf-8")
    m = re.search(r'^\s*train_command\s*=\s*"(.*)"', t, re.M)
    cmd = m.group(1) if m else ""
    if "PHASE=train" not in cmd:
        steps.append({"step": "politica de parada", "ok": True, "note": "no es PHASE=train"})
        print("[OK ] politica de parada: no aplica (no es PHASE=train)", flush=True)
        return
    need = [f for f in ("--success-kl-ratio", "--abort-step") if f not in cmd]
    ok = not need
    steps.append({"step": "politica de parada explicita", "ok": ok, "missing": need})
    print(f"[{'OK ' if ok else 'FALLO'}] politica de parada explicita (success, abort_step)" + ("" if ok else f" -> falta {need}"), flush=True)
    if not ok:
        raise SystemExit("PREFLIGHT FALLIDO: la corrida puede pararse antes de completar el schedule por una regla por defecto. Fija " + ", ".join(need) + " en EXTRA_ARGS.")


def disk_check(tanda: str, steps: list) -> None:
    """El estado de entrenamiento (lite ~9 GiB, full ~27 GiB en 2B) + imagen + GGUF + packs debe caber en el disco de la instancia."""
    t = (HERE / "tandas" / f"{tanda}.tfvars").read_text(encoding="utf-8")
    m = re.search(r"^\s*disk_gb\s*=\s*(\d+)", t, re.M)
    disk = int(m.group(1)) if m else 0
    cmd = (re.search(r'^\s*train_command\s*=\s*"(.*)"', t, re.M) or [None, ""])[1]
    if "PHASE=train" not in cmd:
        steps.append({"step": "disco para el estado", "ok": True, "note": "no es PHASE=train"})
        return
    if "KEEP_STATE=none" in cmd or "KEEP_LATENT=0" in cmd:
        state_gb = 0
    elif "KEEP_STATE=lite" in cmd or "KEEP_LATENT=1" in cmd:
        state_gb = 9
    else:
        state_gb = 27                                           # defecto: full (con Adam)
    need = 60 + state_gb      # imagen ~10 + GGUF 7,2 + DATA + packs 3,7 + holgura + estado
    ok = disk >= need
    steps.append({"step": "disco para el estado", "ok": ok, "disk_gb": disk, "needed_gb": need})
    print(f"[{'OK ' if ok else 'FALLO'}] disco {disk} GB >= {need} GB necesarios (incluye el estado de entrenamiento)", flush=True)
    if not ok:
        raise SystemExit(f"PREFLIGHT FALLIDO: disk_gb={disk} < {need}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tanda", default="klqat2b_t0")
    ap.add_argument("--cap-eur", type=float, default=1.6)
    a = ap.parse_args()
    py = sys.executable
    steps: list = []
    pkg_files = sorted(str(p) for p in PKG.glob("*.py"))
    run("py_compile del paquete", [py, "-m", "py_compile", *pkg_files], PKG, steps)
    run("verify_offline.py (tests CPU)", [py, "verify_offline.py"], PKG, steps, 1200)
    chk = subprocess.run([py, "-c", "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 3)"], env=env())
    steps.append({"step": "CUDA local disponible", "ok": chk.returncode == 0})
    print(f"[{'OK ' if chk.returncode == 0 else 'FALLO'}] CUDA local disponible", flush=True)
    if chk.returncode != 0:
        raise SystemExit("PREFLIGHT FALLIDO: sin CUDA local (la prueba de dispositivos necesita la GPU local)")
    stub_self_test(steps)
    run("Gate 0 en CUDA local, backend torch", [py, "klqat_train.py", "gate0", "--out", str(TMP / "pf_g0_torch"), "--device", "cuda", "--gdn-backend", "torch"], PKG, steps)
    run("Gate 0 en CUDA local, backend fla_stub", [py, "klqat_train.py", "gate0", "--out", str(TMP / "pf_g0_stub"), "--device", "cuda", "--gdn-backend", "fla_stub"], PKG, steps)
    run("manifiesto del paquete", [py, "make_manifest.py"], PKG, steps)
    run("manifiesto del paquete --check", [py, "make_manifest.py", "--check"], PKG, steps)
    run("bundle reconstruido", [py, str(HERE / "make_bundle_klqat.py")], HERE, steps)
    run("bundle --check", [py, str(HERE / "make_bundle_klqat.py"), "--check"], HERE, steps)
    for p in (HERE / "bundle_klqat").rglob("__pycache__"):
        import shutil
        shutil.rmtree(p, ignore_errors=True)
    stop_policy(a.tanda, steps)
    disk_check(a.tanda, steps)
    wc = worst_case(a.tanda, a.cap_eur, steps)
    bm = (HERE / "bundle_klqat" / "bundle_manifest.json").read_bytes()
    out = {"tanda": a.tanda, "bundle_manifest_sha256": hashlib.sha256(bm).hexdigest(), "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "steps": steps, **wc,
           "note": "Gate 0 en CUDA local con backend torch y fla_stub; NO prueba el kernel Triton real (solo la H100 puede)."}
    (HERE / "preflight_ok.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print("\nPREFLIGHT OK -> preflight_ok.json (bundle", out["bundle_manifest_sha256"][:12] + ")")
    return 0


if __name__ == "__main__":
    sys.exit(main())
