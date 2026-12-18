#!/usr/bin/env python3
"""M0: humo del Volume, checkpoint y reanudación tras una interrupción simulada (las GPU de Modal son interrumpibles).

Cuenta pasos y guarda el estado en $JOB_DIR/state.json en cada paso. En el primer intento sale con rc=17 en --kill-at
(simula una preemption); Modal reintenta (`retries`) y el segundo intento debe continuar desde el último paso guardado.
Escribe $JOB_DIR/m0_report.json con lo medido (GPU, VRAM, intentos, pasos)."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--steps", type=int, default=20)
ap.add_argument("--kill-at", type=int, default=7)
a = ap.parse_args()
jd = Path(os.environ.get("JOB_DIR", ".tmp/m0"))
jd.mkdir(parents=True, exist_ok=True)
state_p = jd / "state.json"
st = json.loads(state_p.read_text()) if state_p.exists() else {"step": 0, "attempts": 0, "resumed_from": []}
if st.get("step", 0) >= a.steps:
    st = {"step": 0, "attempts": 0, "resumed_from": []}
st["attempts"] += 1
if st["step"]:
    st["resumed_from"].append(st["step"])
import torch  # noqa: E402

assert torch.cuda.is_available(), "sin CUDA"
x = torch.randn(2048, 2048, device="cuda")
while st["step"] < a.steps:
    x = (x @ x.T).tanh()
    st["step"] += 1
    state_p.write_text(json.dumps(st))
    if st["attempts"] == 1 and st["step"] == a.kill_at:
        print(f"[m0] preemption simulada en el paso {st['step']}", flush=True)
        sys.exit(17)
rep = {"gpu": torch.cuda.get_device_name(0), "vram_total_gib": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2),
       "torch": torch.__version__, **st, "resume_ok": st["attempts"] >= 2 and st["resumed_from"] == [a.kill_at]}
(jd / "m0_report.json").write_text(json.dumps(rep, indent=1))
print(json.dumps(rep), flush=True)
sys.exit(0 if rep["resume_ok"] else 1)
