#!/usr/bin/env python3
"""Calibra la Tanda 1 del KL-QAT (una sola pieza, cosine decay completo) con los numeros MEDIDOS en la Tanda 0.

    python calibrate_klqat_t1.py --tok-s 4200 --boot-min 11 --eval-light-s 25 --eval-full-s 70
    python calibrate_klqat_t1.py --from-t0 results\\klqat2b_t0   # lee tok/s, pico VRAM y tiempos de results\\<tanda>\\klqat\\{train_log.jsonl,gate_minute2.json,final.json}
    ... --write                                                 # reescribe tandas/klqat2b_t1.tfvars (quita el PLACEHOLDER) con la opcion elegida (--pick STEPS)

Modelo (todo lo que NO se mide en T0 se declara como supuesto y se puede sobreescribir):
  step_s   = rows * seq / tok_s                         (tokens por paso = rows*seq = 32*2048 = 65 536)
  eval_s   = floor(steps/25) * eval_light + floor(steps/100) * eval_full
  train_min= (steps * step_s + eval_s) / 60
  window   = ceil(train_min * (1 + safety))             minutos de ventana de entrenamiento (--max-minutes del entrenador)
  max_min  = window + boot_min + EXPORT_MARGIN_MIN      tope duro de la instancia (max_minutes del tfvars)
  worst_eur= RATE * (max_min + BOOT_OVERHEAD_BILLED)    igual que local.worst_case_eur de terraform (facturacion por minuto)
  train_eur= RATE * window                              regla --max-eur del entrenador
Nada de esto es una garantia: son los numeros de T0 extrapolados; el entrenador aborta por tiempo/EUR si se pasan.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

RATE_EUR_MIN = 0.047775          # H100-1-80G, catalogo de Scaleway (2.8665 EUR/h); VERIFICAR en la consola
EXPORT_MARGIN_MIN = 8            # = margen de run_klqat.sh (exportar + subir)
BOOT_OVERHEAD_BILLED = 10        # = boot_overhead_minutes del tfvars
ROWS, SEQ = 32, 2048
TOKENS_PER_STEP = ROWS * SEQ
DATA_TOKENS = 27_985_242         # train_ids.npy verificado
HERE = Path(__file__).resolve().parent


def plan(steps: int, tok_s: float, boot_min: float, eval_light_s: float, eval_full_s: float, safety: float) -> dict:
    step_s = TOKENS_PER_STEP / tok_s
    eval_s = (steps // 25) * eval_light_s + (steps // 100) * eval_full_s
    train_min = (steps * step_s + eval_s) / 60.0
    window = math.ceil(train_min * (1.0 + safety))
    max_min = math.ceil(window + boot_min + EXPORT_MARGIN_MIN)
    return {
        "steps": steps, "tokens": steps * TOKENS_PER_STEP, "epochs_of_DATA": round(steps * TOKENS_PER_STEP / DATA_TOKENS, 3),
        "step_s": round(step_s, 2), "train_min": round(train_min, 1), "window_min": window, "max_minutes": max_min,
        "worst_case_eur": round(RATE_EUR_MIN * (max_min + BOOT_OVERHEAD_BILLED), 2),
        "expected_eur": round(RATE_EUR_MIN * (train_min + boot_min + EXPORT_MARGIN_MIN), 2),
        "train_max_eur": round(RATE_EUR_MIN * window, 2),
    }


def from_t0(d: Path) -> dict:
    k = d / "klqat"
    out = {}
    g = k / "gate_minute2.json"
    if g.is_file():
        j = json.loads(g.read_text(encoding="utf-8"))
        out["tok_s_gate"], out["peak_vram_gib"] = j.get("tok_s"), j.get("peak_vram_gib")
    tl = k / "train_log.jsonl"
    if tl.is_file():
        rows = [json.loads(x) for x in tl.read_text(encoding="utf-8").splitlines() if x.strip()]
        ts = [r["tok_s"] for r in rows if "tok_s" in r][1:] or [r["tok_s"] for r in rows if "tok_s" in r]   # sin el 1er paso (calentamiento)
        if ts:
            out["tok_s_train"] = sorted(ts)[len(ts) // 2]
    tj = d / "timings.jsonl"
    if tj.is_file():
        st = {json.loads(x)["step"]: json.loads(x)["uptime_s"] for x in tj.read_text(encoding="utf-8").splitlines() if x.strip()}
        if "inputs_downloaded" in st:
            out["boot_min_to_inputs"] = round(st["inputs_downloaded"] / 60, 1)
    return out


def write_tfvars(p: dict, extra_args: str = "") -> None:
    f = HERE / "tandas" / "klqat2b_t1.tfvars"
    t = f.read_text(encoding="utf-8")
    t = re.sub(r"\n# \*\*\* PLACEHOLDER.*?\*\*\* ?\n(# \*\*\*.*\n)*", "\n# CALIBRADA con la Tanda 0 (calibrate_klqat_t1.py): ver cabecera de la tanda.\n", t, flags=re.S)
    t = re.sub(r"max_minutes\s*=\s*\d+", f"max_minutes                 = {p['max_minutes']}", t)
    t = re.sub(r"max_eur\s*=\s*[\d.]+", f"max_eur                     = {max(p['worst_case_eur'], 0.0) + 0.05:.2f}", t)
    extra = f" EXTRA_ARGS='{extra_args}'" if extra_args else ""
    cmd = f'train_command               = "PHASE=train STEPS={p["steps"]} ROWS={ROWS} MICRO_ROWS=4 TRAIN_MAX_EUR={p["train_max_eur"]:.2f}{extra} bash run_klqat.sh"'
    t = re.sub(r'train_command\s*=\s*".*"', lambda _m: cmd, t)
    f.write_text(t, encoding="utf-8", newline="\n")
    print("reescrito", f)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tok-s", type=float, default=None, help="tok/s de entrenamiento MEDIDO en la Tanda 0 (estado estacionario)")
    ap.add_argument("--from-t0", type=Path, default=None)
    ap.add_argument("--boot-min", type=float, default=12.0, help="min desde el arranque hasta empezar a entrenar (medido en T0: timings.jsonl); defecto = SUPUESTO")
    ap.add_argument("--eval-light-s", type=float, default=25.0, help="SUPUESTO: s por evaluacion ligera (cada 25 pasos)")
    ap.add_argument("--eval-full-s", type=float, default=70.0, help="SUPUESTO: s por evaluacion completa (cada 100 pasos)")
    ap.add_argument("--safety", type=float, default=0.15)
    ap.add_argument("--steps", type=int, nargs="*", default=[427, 340, 270, 200])
    ap.add_argument("--pick", type=int, default=None)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--extra-args", default="", help="se pasa a klqat_train.py via EXTRA_ARGS (p. ej. '--gate-seconds 240')")
    a = ap.parse_args()
    tok_s = a.tok_s
    if a.from_t0:
        m = from_t0(a.from_t0)
        print("medido en T0:", json.dumps(m))
        tok_s = tok_s or m.get("tok_s_train") or m.get("tok_s_gate")
        if "boot_min_to_inputs" in m:
            print("  (boot medido hasta tener entradas:", m["boot_min_to_inputs"], "min; suma pip+carga de GGUF antes de entrenar: ajusta --boot-min)")
    if not tok_s:
        print("falta --tok-s (o --from-t0 con train_log/gate_minute2)")
        return 2
    rows = [plan(s, tok_s, a.boot_min, a.eval_light_s, a.eval_full_s, a.safety) for s in a.steps]
    print(f"\ntok/s={tok_s:.0f} | boot={a.boot_min} min | tarifa {RATE_EUR_MIN} EUR/min | seguridad {a.safety:.0%} | tokens/paso {TOKENS_PER_STEP}")
    print(f"{'STEPS':>6} {'tokens(M)':>9} {'epocas':>7} {'train_min':>9} {'ventana':>8} {'max_min':>8} {'esperado EUR':>12} {'peor caso EUR':>13} {'TRAIN_MAX_EUR':>13}")
    for r in rows:
        print(f"{r['steps']:>6} {r['tokens'] / 1e6:>9.1f} {r['epochs_of_DATA']:>7} {r['train_min']:>9} {r['window_min']:>8} {r['max_minutes']:>8} {r['expected_eur']:>12} {r['worst_case_eur']:>13} {r['train_max_eur']:>13}")
    if a.write:
        pick = a.pick or rows[0]["steps"]
        write_tfvars(next(r for r in rows if r["steps"] == pick), a.extra_args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
