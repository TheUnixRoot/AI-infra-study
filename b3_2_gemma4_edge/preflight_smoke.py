#!/usr/bin/env python3
"""Smoke del entrenador de Gemma 4 en un dispositivo REAL (CUDA local antes de pagar una H100; CPU con --device cpu). 0 EUR.

    python b3_2_gemma4_edge/preflight_smoke.py --device cuda --work <dir>

Sobre el GGUF sintetico (el mismo que los tests) ejecuta lo que ejecutara la VM, en este orden: `gate0` (incluye equivalencia del checkpoint por capa, fwd+bwd, senal de
aprendizaje y STE exacto), una corrida corta de entrenamiento con gate del minuto 2 (con el estado de Adam alojado) y evaluaciones, y una SONDA (`--probe`) como la del
barrido de la Tanda 0. Es la prueba que habria cazado los fallos de dispositivo de la Tanda 0 de Qwen (tensores olvidados en CPU): aqui los tensores del estudiante y del
profesor se crean en el dispositivo pedido y cualquier mezcla CPU/CUDA revienta. NO prueba rendimiento ni VRAM del E2B real (eso solo lo mide la H100).
Codigo de salida 0 = todo OK.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import torch  # noqa: E402

import gemma4_klqat_train as T  # noqa: E402
from gemma4_tiny import make_tiny_workspace  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--work", type=Path, required=True)
    a = ap.parse_args()
    if a.device.startswith("cuda") and not torch.cuda.is_available():
        print("FALLO: CUDA pedida y no disponible")
        return 3
    if a.work.exists():
        shutil.rmtree(a.work, ignore_errors=True)
    ws = make_tiny_workspace(a.work / "ws")
    res: dict = {"device": a.device, "torch": torch.__version__, "checks": {}}
    rc = T.main(["gate0", "--out", str(a.work / "g0"), "--device", a.device])
    g0 = json.loads((a.work / "g0" / "gate0.json").read_text(encoding="utf-8"))
    res["checks"]["gate0"] = {"rc": rc, "status": {r["check"]: r["status"] for r in g0}}
    base = ["--teacher-gguf", str(ws["orig"]), "--student-gguf", str(ws["warm"]), "--data", str(ws["data"]), "--device", a.device, "--rows", "2", "--micro-rows", "1",
            "--ce-chunk", "16", "--eval-batch", "2", "--light-rows", "2", "--ood-score-from", "8", "--tok-s-floor", "1", "--gate-seconds", "600", "--warmup", "1",
            "--success-kl-ratio", "0.0"]
    rc2 = T.main(["train", *base, "--out", str(a.work / "run"), "--steps", "4", "--eval-every", "2", "--full-eval-every", "2", "--ckpt-every", "2"])
    f = json.loads((a.work / "run" / "final.json").read_text(encoding="utf-8")) if (a.work / "run" / "final.json").exists() else {}
    m2 = json.loads((a.work / "run" / "gate_minute2.json").read_text(encoding="utf-8")) if (a.work / "run" / "gate_minute2.json").exists() else {}
    res["checks"]["train"] = {"rc": rc2, "rule": f.get("rule"), "step": f.get("step"), "minute2": m2.get("status"), "adam_state_measured": m2.get("adam_state_measured"),
                              "pack_last": (a.work / "run" / "pack_last.safetensors").exists(), "resume": (a.work / "run" / "resume.pt").exists()}
    rc3 = T.main(["train", *base, "--out", str(a.work / "probe"), "--steps", "400", "--probe", "--max-steps-this-run", "2", "--eval-every", "1000000",
                  "--full-eval-every", "1000000", "--ckpt-every", "1000000", "--resume-lite"])
    pf = json.loads((a.work / "probe" / "final.json").read_text(encoding="utf-8")) if (a.work / "probe" / "final.json").exists() else {}
    res["checks"]["probe"] = {"rc": rc3, "rule": pf.get("rule"), "step": pf.get("step"), "no_state_saved": not (a.work / "probe" / "resume.pt").exists()}
    ok = (rc == 0 and all(v == "pass" for v in res["checks"]["gate0"]["status"].values()) and rc2 == 0 and f.get("rule") == "completed" and f.get("step") == 4
          and m2.get("status") == "pass" and m2.get("adam_state_measured") is True and res["checks"]["train"]["pack_last"]
          and rc3 == 0 and pf.get("rule") == "tanda_end" and res["checks"]["probe"]["no_state_saved"])
    res["ok"] = bool(ok)
    print(json.dumps(res, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
