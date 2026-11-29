#!/usr/bin/env python3
"""Fase 2 · Gate de Identidad F16: original F16 vs F16 con Hadamard (prism.hadamard.*) plegado.

Si la rotacion es matematicamente identidad, KLD ~ 0 y SameTop ~ 100 %. Umbral de aprobacion
(instrucciones de arranque): KLD medio < 0.001 y Same top p > 99.5 %.

Usa llama-perplexity del build `prism` dentro del contenedor (CPU, -ngl 0: un F16 de ~9 GiB no cabe en 2 GiB de VRAM).
Todo lo temporal va a D: (logits base en .build/logits).
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO = SCRIPT_DIR.parent
IMAGE = "ai-infra-study:llama-cuda12.6"
PRISM_BIN = "/work/b3_1_hadamard_bonsai/.build/bin-prism"
CORPUS = "/work/b3_1_hadamard_bonsai/data/wikitext-2-raw/wiki.test.raw"

KLD_MAX = 0.001
SAMETOP_MIN = 99.5


def c_path(p: Path) -> str:
    return "/work/" + p.resolve().relative_to(REPO).as_posix()


def run_ppl(model: Path, extra: list[str], log: Path, chunks: int, ctx: int, threads: int) -> str:
    inner = (
        f"{PRISM_BIN}/llama-perplexity -m {c_path(model)} -lm none -f {CORPUS} "
        f"-ngl 0 -c {ctx} -b {ctx} -ub {ctx} --chunks {chunks} -t {threads} " + " ".join(extra)
    )
    cmd = [
        "docker", "run", "--rm", "--gpus", "all",
        "-v", f"{REPO}:/work", "-e", f"LD_LIBRARY_PATH={PRISM_BIN}",
        # -ngl 0 no basta: ggml descarga ops de batch a la GPU y la GTX 1050 (2 GiB) hace OOM con pesos F16.
        "-e", "CUDA_VISIBLE_DEVICES=-1",
        IMAGE, "bash", "-lc", inner,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    text = res.stdout + "\n" + res.stderr
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(text, encoding="utf-8")
    if res.returncode != 0:
        raise RuntimeError(f"llama-perplexity rc={res.returncode}; see {log}\n{text[-1200:]}")
    return text


def grab(pattern: str, text: str) -> float | None:
    m = re.search(pattern, text)
    return float(m.group(1)) if m else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", type=Path, required=True, help="F16 original")
    ap.add_argument("--rotated", type=Path, required=True, help="F16 con Hadamard")
    ap.add_argument("--chunks", type=int, default=8)
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--out", type=Path, default=SCRIPT_DIR / "artifacts" / "identity_gate_gemma4_e2b_qat.json")
    ap.add_argument("--keep-logits", action="store_true")
    args = ap.parse_args()

    logits = SCRIPT_DIR / ".build" / "logits" / "base_f16.kld"
    logits.parent.mkdir(parents=True, exist_ok=True)
    logs = SCRIPT_DIR / ".build" / "logs"

    print("[gate] 1/2 guardando logits del F16 original ...", flush=True)
    t_base = run_ppl(args.base, [f"--save-all-logits {c_path(logits)}"], logs / "gate_base.log", args.chunks, args.ctx, args.threads)
    print("[gate] 2/2 KLD del F16 rotado frente al original ...", flush=True)
    t_rot = run_ppl(
        args.rotated,
        [f"--kl-divergence --kl-divergence-base {c_path(logits)}"],
        logs / "gate_rotated.log", args.chunks, args.ctx, args.threads,
    )

    res = {
        "base_file": args.base.name,
        "rotated_file": args.rotated.name,
        "chunks": args.chunks,
        "ctx": args.ctx,
        "ppl_base": grab(r"Mean PPL\(base\)\s*:\s*([-+0-9.]+)", t_rot),
        "ppl_rotated": grab(r"Mean PPL\(Q\)\s*:\s*([-+0-9.]+)", t_rot),
        "kld_mean": grab(r"Mean\s+KLD:\s*([-+0-9.eE]+)", t_rot),
        "kld_p99": grab(r"99\.0%\s+KLD:\s*([-+0-9.eE]+)", t_rot),
        "same_top_pct": grab(r"Same top p\s*:\s*([-+0-9.]+)", t_rot),
        "thresholds": {"kld_mean_max": KLD_MAX, "same_top_min_pct": SAMETOP_MIN},
    }
    ok = (
        res["kld_mean"] is not None and res["same_top_pct"] is not None
        and res["kld_mean"] < KLD_MAX and res["same_top_pct"] > SAMETOP_MIN
    )
    res["passed"] = bool(ok)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    if not args.keep_logits:
        logits.unlink(missing_ok=True)
    print(json.dumps(res, indent=2))
    print("[gate] " + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
