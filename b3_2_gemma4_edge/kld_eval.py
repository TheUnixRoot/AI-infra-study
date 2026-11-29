#!/usr/bin/env python3
"""KLD / SameTop / PPL de uno o varios GGUF candidatos frente al F16 original (llama-perplexity del build prism, en contenedor).

Los logits base se calculan UNA vez en CPU (el F16 no cabe en 2 GiB de VRAM) y se reutilizan. Cada candidato se evalua con
`--ngl` propio (99 = lo que quepa en la GTX 1050; 0 = CPU) y se muestrea la VRAM real con nvidia-smi durante la corrida.
Todo temporal va a D:. Las cifras salen de las salidas reales de llama-perplexity (nada simulado).
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import threading
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO = SCRIPT_DIR.parent
IMAGE = "ai-infra-study:llama-cuda12.6"
PRISM_BIN = "/work/b3_1_hadamard_bonsai/.build/bin-prism"
CORPUS = "/work/b3_1_hadamard_bonsai/data/wikitext-2-raw/wiki.test.raw"


def c_path(p: Path) -> str:
    return "/work/" + p.resolve().relative_to(REPO).as_posix()


def vram_mib() -> int | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        ).stdout.strip().splitlines()
        return int(out[0])
    except Exception:
        return None


def run_ppl(model: Path, extra: list[str], log: Path, chunks: int, ctx: int, threads: int, ngl: int) -> tuple[str, int | None]:
    inner = (
        f"{PRISM_BIN}/llama-perplexity -m {c_path(model)} -lm none -f {CORPUS} -ngl {ngl} "
        f"-c {ctx} -b {ctx} -ub {ctx} --chunks {chunks} -t {threads} " + " ".join(extra)
    )
    cmd = ["docker", "run", "--rm", "--gpus", "all", "-v", f"{REPO}:/work", "-e", f"LD_LIBRARY_PATH={PRISM_BIN}"]
    if ngl == 0:
        cmd += ["-e", "CUDA_VISIBLE_DEVICES=-1"]
    cmd += [IMAGE, "bash", "-lc", inner]

    base_v, peak = vram_mib(), [None]
    stop = threading.Event()

    def sampler() -> None:
        while not stop.is_set():
            v = vram_mib()
            if v is not None and (peak[0] is None or v > peak[0]):
                peak[0] = v
            time.sleep(1.0)

    th = threading.Thread(target=sampler, daemon=True)
    th.start()
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    stop.set()
    th.join(timeout=3)
    text = res.stdout + "\n" + res.stderr
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(text, encoding="utf-8")
    if res.returncode != 0:
        raise RuntimeError(f"llama-perplexity rc={res.returncode} for {model.name}; see {log}\n{text[-1500:]}")
    delta = None if (base_v is None or peak[0] is None) else max(0, peak[0] - base_v)
    return text, delta


def grab(pattern: str, text: str) -> float | None:
    m = re.search(pattern, text)
    return float(m.group(1)) if m else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--cand", action="append", required=True, help="label=path[:ngl]  (ngl por defecto 99)")
    ap.add_argument("--chunks", type=int, default=32)
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--keep-logits", action="store_true")
    args = ap.parse_args()

    logs = SCRIPT_DIR / ".build" / "logs"
    logits = SCRIPT_DIR / ".build" / "logits" / "kld_base.kld"
    logits.parent.mkdir(parents=True, exist_ok=True)

    print("[eval] logits base (F16 original, CPU) ...", flush=True)
    t_base, _ = run_ppl(args.base, [f"--save-all-logits {c_path(logits)}"], logs / "kld_base.log", args.chunks, args.ctx, args.threads, 0)
    ppl_base_run = grab(r"Final estimate: PPL\s*=\s*([0-9.]+)", t_base)

    results = {"base": args.base.name, "chunks": args.chunks, "ctx": args.ctx, "ppl_base_f16": ppl_base_run, "candidates": {}}
    for spec in args.cand:
        label, rest = spec.split("=", 1)
        path_s, _, ngl_s = rest.rpartition(":") if rest.rsplit(":", 1)[-1].isdigit() else (rest, "", "99")
        path = Path(path_s)
        ngl = int(ngl_s or 99)
        print(f"[eval] {label}: {path.name} (ngl={ngl}) ...", flush=True)
        t0 = time.monotonic()
        try:
            text, dv = run_ppl(
                path, [f"--kl-divergence --kl-divergence-base {c_path(logits)}"], logs / f"kld_{label}.log",
                args.chunks, args.ctx, args.threads, ngl,
            )
        except RuntimeError as e:
            results["candidates"][label] = {"file": path.name, "ngl": ngl, "error": str(e)[-700:]}
            print(f"[eval] {label} FAILED: {str(e)[-300:]}", flush=True)
            continue
        results["candidates"][label] = {
            "file": path.name,
            "file_mib": round(path.stat().st_size / (1024 ** 2), 1),
            "ngl": ngl,
            "ppl": grab(r"Mean PPL\(Q\)\s*:\s*([-+0-9.]+)", text),
            "ppl_base_in_run": grab(r"Mean PPL\(base\)\s*:\s*([-+0-9.]+)", text),
            "kld_mean": grab(r"Mean\s+KLD:\s*([-+0-9.eE]+)", text),
            "kld_median": grab(r"Median\s+KLD:\s*([-+0-9.eE]+)", text),
            "kld_p99": grab(r"99\.0%\s+KLD:\s*([-+0-9.eE]+)", text),
            "same_top_pct": grab(r"Same top p\s*:\s*([-+0-9.]+)", text),
            "delta_vram_mib_sampled": dv,
            "seconds": round(time.monotonic() - t0, 1),
        }
        print(json.dumps({label: results["candidates"][label]}, indent=2), flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    if not args.keep_logits:
        logits.unlink(missing_ok=True)
    print("[eval] done ->", args.out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
