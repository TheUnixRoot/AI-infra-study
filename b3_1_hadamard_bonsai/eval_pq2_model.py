#!/usr/bin/env python3
"""Mide UN GGUF PQ2_0 con el mismo protocolo que la paridad de N3A-1 (tamano, tg128/pp512, PPL/KLD/SameTop frente a los logits F16, duelo de 10 prompts).

Sirve para el cierre de la Fase 1: `N3A-1-trained` y la referencia `Ternary-Bonsai-2-2B` con el MISMO arnes, binario y estado de GPU.
Todo bajo b3_1_hadamard_bonsai/.tmp/eval/<tag>/ ; no toca artifacts/ ni .build/logs/.

  # 1) DENTRO de Docker con GPU (un solo contenedor CUDA a la vez):
  docker run --rm --gpus all -v "$PWD":/work ai-infra-study:llama-cuda12.6 python3 -u /work/b3_1_hadamard_bonsai/eval_pq2_model.py run --gguf <ruta relativa a /work> --tag trained
  # 2) EN EL HOST: tabla comparativa (cualquier numero de tags) + antes/despues de la Fase 1
  .venv/Scripts/python.exe b3_1_hadamard_bonsai/eval_pq2_model.py compare --tags n3a1_ptq bonsai2 trained
Los logits base (F16 de Qwen3.5-2B, ctx 512 x 8 chunks) se reutilizan de .tmp/parity/. Si la GPU esta en un P-state bajo, tg128 sale ~3x menor
(medido 21.7 vs 70.4 tok/s): anota `gpu_clocks` en la corrida y, para tok/s fiables, fija relojes o calienta la GPU antes.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TMP = HERE / ".tmp" / "eval"
PARITY = HERE / ".tmp" / "parity"


def logits_path(chunks: int, size: str = "2b") -> Path:
    return PARITY / f"qwen35_{size}_f16_ctx512_chunks{chunks}.logits"


LOGITS = logits_path(8)


def is_empty(out: str) -> bool:
    return len(re.sub(r"\[Start thinking\]", "", out or "").strip()) < 3


def gpu_clocks() -> dict:
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=clocks.gr,clocks.mem,pstate,temperature.gpu", "--format=csv,noheader"], capture_output=True, text=True, timeout=10)
        return {"nvidia_smi": r.stdout.strip()}
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)[:100]}


def cmd_run(a) -> int:
    sys.path.insert(0, str(HERE))
    from bench_suite import run_llama_bench, run_perplexity  # noqa: E402
    from run_ablation_ladder import PROMPT_DUEL, run_cli_sample  # noqa: E402
    bin_dir = HERE / ".build" / "bin-prism"
    gguf = Path("/work") / a.gguf if not Path(a.gguf).is_absolute() and Path("/work").exists() else Path(a.gguf)
    out_dir = TMP / a.tag
    logs, tmp = out_dir / "logs", out_dir / "tmp"
    logs.mkdir(parents=True, exist_ok=True)
    tmp.mkdir(parents=True, exist_ok=True)
    corpus = HERE / "data" / "wikitext-2-raw" / "wiki.test.raw"
    lg = logits_path(a.chunks, a.model_size)
    if not gguf.is_file() or not lg.is_file():
        print("FALTA", gguf if not gguf.is_file() else lg)
        return 2
    mf = out_dir / "measurements.json"
    res = json.loads(mf.read_text()) if mf.is_file() else {}
    res.update({"tag": a.tag, "gguf": gguf.name, "file_mib": round(gguf.stat().st_size / 2**20, 1), "prism_rev": (bin_dir / "GIT_REV").read_text().strip(),
                "gpu_clocks_start": gpu_clocks()})

    def save():
        mf.write_text(json.dumps(res, indent=1, default=str) + "\n", encoding="utf-8")

    save()
    if a.only_bench:
        # SOLO velocidad (misma sesion/estado de GPU para comparar): conserva el resto de mediciones; guarda la anterior como bench_previous
        if "bench" in res:
            res["bench_previous"] = res["bench"]
        print("=== [bench only] ===", flush=True)
        res["gpu_clocks_before_bench"] = gpu_clocks()
        res["bench"] = run_llama_bench(bin_dir, gguf, ngl=a.ngl, reps=a.reps, threads=a.threads, tmp_dir=tmp, raw_log=logs / "bench_again.log")
        res["gpu_clocks_after_bench"] = gpu_clocks()
        save()
        print("[ok]", mf, flush=True)
        return 0
    print("=== [ppl/kld] ===", flush=True)
    res["ppl"] = run_perplexity(bin_dir, gguf, corpus, ngl=a.ngl, ctx=512, batch=128, chunks=a.chunks, threads=a.threads, tmp_dir=tmp, raw_log=logs / "ppl.log", kld_base=lg)
    save()
    if not a.skip_bench:
        print("=== [bench] ===", flush=True)
        res["gpu_clocks_before_bench"] = gpu_clocks()
        res["bench"] = run_llama_bench(bin_dir, gguf, ngl=a.ngl, reps=a.reps, threads=a.threads, tmp_dir=tmp, raw_log=logs / "bench.log")
        res["gpu_clocks_after_bench"] = gpu_clocks()
        save()
    if a.skip_duel:
        print("[ok]", mf, flush=True)
        return 0
    duel = {}
    for pid, cat, ptext in PROMPT_DUEL:
        print(f"  [duel] {pid}...", flush=True)
        duel[pid] = run_cli_sample(bin_dir, gguf, ptext, threads=a.threads, raw_log=logs / f"duel_{pid}.log", n_gen=128, greedy=True)
    res["duel"] = duel
    res["empty_outputs"] = f"{sum(is_empty(o) for o in duel.values())}/10"
    save()
    print("[ok]", mf, flush=True)
    return 0


def cmd_baseline(a) -> int:
    """Logits base del Qwen3.5-2B F16 (CPU, ngl 0) para `a.chunks` chunks de WikiText-2: referencia del KLD/SameTop de todos los modelos."""
    sys.path.insert(0, str(HERE))
    from bench_suite import run_perplexity  # noqa: E402
    bin_dir = HERE / ".build" / "bin-prism"
    size = getattr(a, "model_size", "2b")
    # 4b_q8ref: el F16 del 4B (8,4 GiB) no cabe en los 7,7 GiB de RAM de Docker/WSL2; la referencia es su Q8_0 (4,2 GiB, desvio despreciable frente a F16) y se etiqueta como tal
    f16 = HERE / ".tmp" / "Qwen3.5-4B-Q8_0.gguf" if size == "4b_q8ref" else HERE / "models" / f"Qwen3.5-{size.upper()}-F16.gguf"
    out = logits_path(a.chunks, size)
    logs = TMP / (f"baseline_c{a.chunks}" if size == "2b" else f"baseline_{size}_c{a.chunks}")
    logs.mkdir(parents=True, exist_ok=True)
    if out.is_file():
        print("ya existe", out)
        return 0
    r = run_perplexity(bin_dir, f16, HERE / "data" / "wikitext-2-raw" / "wiki.test.raw", ngl=0, ctx=512, batch=128, chunks=a.chunks, threads=a.threads,
                       tmp_dir=logs, raw_log=logs / "baseline.log", save_logits=out)
    (logs / "baseline.json").write_text(json.dumps(r, indent=1, default=str) + "\n", encoding="utf-8")
    print("[ok]", out, r.get("ppl"), flush=True)
    return 0


def cmd_compare(a) -> int:
    rows = []
    for t in a.tags:
        f = TMP / t / "measurements.json"
        if not f.is_file():
            print("sin mediciones:", t)
            continue
        m = json.loads(f.read_text())
        p, b = m.get("ppl", {}), m.get("bench", {})
        rows.append((t, m.get("file_mib"), p.get("ppl"), p.get("kld_mean"), p.get("same_top_pct"), b.get("tg128_tok_s"), m.get("empty_outputs")))
    print(f"{'tag':14} {'MiB':>7} {'PPL':>8} {'KLD':>7} {'SameTop%':>8} {'tg128':>7} {'vacios':>7}")
    for r in rows:
        print(f"{r[0]:14} {r[1]!s:>7} {r[2]!s:>8} {r[3]!s:>7} {r[4]!s:>8} {r[5]!s:>7} {r[6]!s:>7}")
    print("archivado (P0, otra sesion): N3A-1 PTQ 493.3 MiB PPL 53.12 KLD 1.3776 | Ternary-Bonsai-2-2B PPL 25.48 KLD 0.5238 tg128 ~70 | duelo 0/10 vacios")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--gguf", required=True)
    r.add_argument("--tag", required=True)
    r.add_argument("--threads", type=int, default=4)
    r.add_argument("--reps", type=int, default=3)
    r.add_argument("--chunks", type=int, default=8, help="chunks de WikiText-2 (ctx 512); 32 reduce el error estadistico de la PPL ~2x frente a 8")
    r.add_argument("--skip-bench", action="store_true")
    r.add_argument("--skip-duel", action="store_true")
    r.add_argument("--only-bench", action="store_true", help="solo repite llama-bench (guarda el anterior como bench_previous)")
    r.add_argument("--ngl", type=int, default=99, help="99 = todo en GPU; 0 = CPU (modelos F16 que no caben en 2 GB)")
    r.add_argument("--model-size", choices=("2b", "4b", "4b_q8ref"), default="2b", help="logits base F16 contra los que se mide el KLD/SameTop")
    b = sub.add_parser("baseline")
    b.add_argument("--chunks", type=int, default=32)
    b.add_argument("--model-size", choices=("2b", "4b", "4b_q8ref"), default="2b")
    b.add_argument("--threads", type=int, default=4)
    c = sub.add_parser("compare")
    c.add_argument("--tags", nargs="+", required=True)
    a = ap.parse_args()
    return {"run": cmd_run, "baseline": cmd_baseline, "compare": cmd_compare}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
