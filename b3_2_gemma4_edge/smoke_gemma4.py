#!/usr/bin/env python3
"""Velocidad (llama-bench pp512/tg128 + VRAM) y prueba cualitativa de 10 prompts (greedy) de UN GGUF de Gemma 4 con el build PrismML, DENTRO de Docker con GPU. 0 EUR.

  docker run --rm --gpus all -v "$PWD":/work ai-infra-study:llama-cuda12.6 python3 -u /work/b3_2_gemma4_edge/smoke_gemma4.py --gguf b3_2_gemma4_edge/models/<modelo>.gguf --out b3_2_gemma4_edge/artifacts/smoke_<tag>.json

Mismo protocolo que `b3_1_hadamard_bonsai/eval_pq2_model.py` (reutiliza `run_llama_bench`, `run_cli_sample` y los 10 prompts de `PROMPT_DUEL`) para que las cifras sean comparables con las de Qwen.
La plantilla de chat la aplica `llama-cli -st` desde el propio GGUF. La salida es CUALITATIVA: no es un benchmark.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
B31 = REPO / "b3_1_hadamard_bonsai"
sys.path.insert(0, str(B31))


def is_empty(out: str) -> bool:
    return len(re.sub(r"\[Start thinking\]", "", out or "").strip()) < 3


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", type=Path, required=True, help="ruta relativa al repo (/work en el contenedor)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ngl", type=int, default=99)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--skip-bench", action="store_true")
    ap.add_argument("--skip-duel", action="store_true")
    a = ap.parse_args()
    from bench_suite import run_llama_bench  # noqa: E402
    from run_ablation_ladder import PROMPT_DUEL, run_cli_sample  # noqa: E402
    bin_dir = B31 / ".build" / "bin-prism"
    gguf = a.gguf if a.gguf.is_absolute() else REPO / a.gguf
    if not gguf.is_file():
        print("FALTA", gguf)
        return 2
    work = a.out.parent / (a.out.stem + "_work")
    logs, tmp = work / "logs", work / "tmp"
    logs.mkdir(parents=True, exist_ok=True)
    tmp.mkdir(parents=True, exist_ok=True)
    res = {"gguf": gguf.name, "file_mib": round(gguf.stat().st_size / 2 ** 20, 1), "prism_rev": (bin_dir / "GIT_REV").read_text().strip() if (bin_dir / "GIT_REV").exists() else None,
           "ngl": a.ngl}
    if not a.skip_bench:
        print("=== [bench] ===", flush=True)
        res["bench"] = run_llama_bench(bin_dir, gguf, ngl=a.ngl, reps=a.reps, threads=a.threads, tmp_dir=tmp, raw_log=logs / "bench.log")
    if not a.skip_duel:
        prompts = {}
        for pid, cat, ptext in PROMPT_DUEL:
            print(f"  [duel] {pid}...", flush=True)
            prompts[pid] = run_cli_sample(bin_dir, gguf, ptext, threads=a.threads, raw_log=logs / f"duel_{pid}.log", n_gen=128, greedy=True, ngl=a.ngl)
        res["prompts"] = prompts
        res["empty_outputs"] = f"{sum(is_empty(o) for o in prompts.values())}/{len(prompts)}"
    a.out.write_text(json.dumps(res, indent=1, default=str) + "\n", encoding="utf-8")
    print("[ok]", a.out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
