#!/usr/bin/env python3
"""Preflight GRATUITO antes de pagar GPU (Exp002, familia `exp002`). Se detiene en el primer fallo y NO enciende nada en Scaleway.

    python infra/scaleway-train/preflight_paid_exp002.py --tanda exp002_t0 [--cap-eur 2.3]

Pasos: py_compile; pruebas offline (arnés, optimizador); CUDA local; bundle reconstruido, sin fugas e importable; gate0 en CUDA local
EJECUTADO DESDE EL BUNDLE (aprende y reanuda igual); alumno verificado y corpus sin solapes; política de parada; disco; peor caso en EUR.
Escribe preflight_ok_exp002.json con el hash del bundle. NO prueba rendimiento ni VRAM reales: eso lo mide la tanda 0 en la H100.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import preflight_paid_run as P  # noqa: E402

ROOT, TMP = P.ROOT, P.TMP
B310 = ROOT / "b3_10_prelude_merge"
STAGE = ROOT / ".tmp" / "exp002" / "student_B"
DATA = ROOT / ".tmp" / "exp002" / "heal_data"
BUNDLE = HERE / "bundle_exp002"


def note(steps: list, name: str, ok: bool, **extra):
    steps.append({"step": name, "ok": ok, **extra})
    print(f"[{'OK ' if ok else 'FALLO'}] {name} {extra if extra else ''}", flush=True)
    if not ok:
        raise SystemExit(f"PREFLIGHT FALLIDO en: {name}. No se enciende ninguna GPU de pago.")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tanda", default="exp002_t0")
    ap.add_argument("--cap-eur", type=float, default=None)
    a = ap.parse_args()
    cap = a.cap_eur if a.cap_eur is not None else (2.3 if a.tanda.endswith("t0") else 16.0)
    py, steps = sys.executable, []
    TMP.mkdir(parents=True, exist_ok=True)
    files = ["heal4b.py", "lowmem_adamw.py", "lab.py", "materialize.py", "build_data.py", "corpus.py", "vocab.py"]
    P.run("py_compile", [py, "-m", "py_compile", *[str(B310 / f) for f in files]], B310, steps)
    P.run("pruebas offline del arnés y del optimizador", [py, "-m", "unittest", "b3_10_prelude_merge/test_lab.py",
                                                            "b3_10_prelude_merge/test_lowmem.py"], ROOT, steps, 900)
    chk = subprocess.run([py, "-c", "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 3)"], env=P.env())
    note(steps, "CUDA local disponible", chk.returncode == 0)
    P.run("bundle_exp002 reconstruido", [py, str(HERE / "make_bundle_exp002.py")], HERE, steps)
    g0 = TMP / "pf_exp002_gate0"
    shutil.rmtree(g0, ignore_errors=True)
    P.run("gate0 en CUDA local desde el bundle", [py, "-B", str(BUNDLE / "heal4b.py"), "gate0", "--out", str(g0)], BUNDLE, steps, 900)
    rep = json.loads((g0 / "gate0.json").read_text(encoding="utf-8"))
    note(steps, "gate0 ejecutado en CUDA", rep.get("device") == "cuda" and rep.get("pass") is True, kl0=rep.get("kl0"), kl=rep.get("kl_final"))
    for p in BUNDLE.rglob("__pycache__"):
        shutil.rmtree(p, ignore_errors=True)
    P.run("bundle_exp002 --check", [py, str(HERE / "make_bundle_exp002.py"), "--check"], HERE, steps)
    ver = STAGE / "verify_student.json"
    note(steps, "alumno verificado contra la emulación", ver.exists() and json.loads(ver.read_text(encoding="utf-8")).get("pasa") is True
         and (STAGE / "keep_ids.json").exists())
    dv = DATA / "data_verification.json"
    d = json.loads(dv.read_text(encoding="utf-8")) if dv.exists() else {}
    note(steps, "corpus sin solapes con el heldout", d.get("coincidencias_en_train") == 0 and d.get("max_id", 1 << 30) < d.get("vocab", 0),
         tokens=d.get("tokens_train"))
    t = (HERE / "tandas" / f"{a.tanda}.tfvars").read_text(encoding="utf-8")
    cmd = re.search(r'^\s*train_command\s*=\s*"(.*)"', t, re.M).group(1)
    if "PHASE=train" in cmd:
        need = [f for f in ("--abort-step", "--abort-kl-ratio", "--min-tok-s", "TOTAL_STEPS=", "TRAIN_MAX_EUR=", "KEEP_STATE=full") if f not in cmd]
        note(steps, "política de parada explícita", not need, faltan=need)
    disk = int(re.search(r"^\s*disk_gb\s*=\s*(\d+)", t, re.M).group(1))
    need_gb = 15 + 17 + 9 + 1 + 2 * 26 + 15      # imagen + profesor + alumno + datos + estado (con su .part) + holgura
    note(steps, "disco", disk >= need_gb, disk_gb=disk, necesarios=need_gb)
    wc = P.worst_case(a.tanda, cap, steps)
    bm = (BUNDLE / "bundle_manifest.json").read_bytes()
    out = {"tanda": a.tanda, "family": "exp002", "bundle_manifest_sha256": hashlib.sha256(bm).hexdigest(),
           "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "steps": steps, "worst_case": wc,
           "note": "CPU + CUDA local (GTX 1050) con modelos diminutos; NO prueba rendimiento ni VRAM reales (la tanda 0 existe para eso)."}
    (HERE / "preflight_ok_exp002.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print("\nPREFLIGHT OK -> preflight_ok_exp002.json (bundle", out["bundle_manifest_sha256"][:12] + ")")
    return 0


if __name__ == "__main__":
    sys.exit(main())
