#!/usr/bin/env python3
"""Fase 3 · mini-gate de paridad: forward PyTorch (gemma4_ref.py) vs llama.cpp (build prism), mismos tokens.

Aprobado si coseno medio y minimo por posicion > 0.999 (instrucciones de arranque). Corre `llama.cpp` en CPU
(CUDA_VISIBLE_DEVICES=-1) para no depender de los 2 GiB de la GTX 1050. Ejecutar antes de cualquier corrida GPTQ larga.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import torch

from gemma4_ref import Gemma4Ref

SCRIPT_DIR = Path(__file__).resolve().parent
REPO = SCRIPT_DIR.parent
IMAGE = "ai-infra-study:llama-cuda12.6"
PRISM_INC = "/work/b3_1_hadamard_bonsai/.build/tmp/prism-src/include"
PRISM_GGML_INC = "/work/b3_1_hadamard_bonsai/.build/tmp/prism-src/ggml/include"
PRISM_BIN = "/work/b3_1_hadamard_bonsai/.build/bin-prism"
COS_MIN = 0.999


def c_path(p: Path) -> str:
    return "/work/" + p.resolve().relative_to(REPO).as_posix()


def docker(inner: str, cpu_only: bool) -> None:
    cmd = ["docker", "run", "--rm", "--gpus", "all", "-v", f"{REPO}:/work", "-e", f"LD_LIBRARY_PATH={PRISM_BIN}"]
    if cpu_only:
        cmd += ["-e", "CUDA_VISIBLE_DEVICES=-1"]
    subprocess.run(cmd + [IMAGE, "bash", "-lc", inner], check=True)


def build_dump(binary: Path) -> None:
    src = SCRIPT_DIR / "dump_logits_gemma4.cpp"
    if binary.exists() and binary.stat().st_mtime >= src.stat().st_mtime:
        return
    binary.parent.mkdir(parents=True, exist_ok=True)
    docker(
        f"g++ -O2 -std=c++17 -I{PRISM_INC} -I{PRISM_GGML_INC} {c_path(src)} -L{PRISM_BIN} "
        f"-Wl,-rpath,{PRISM_BIN} -lllama -lggml -o {c_path(binary)}",
        cpu_only=False,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, required=True, help="GGUF F16 (original o rotado)")
    ap.add_argument("--tokens", type=Path, default=SCRIPT_DIR / ".build" / "calib_gemma4_e2b_qat_256c.i32")
    ap.add_argument("--n-tokens", type=int, default=96)
    ap.add_argument("--offset", type=int, default=0, help="token inicial dentro del .i32")
    ap.add_argument("--out", type=Path, default=SCRIPT_DIR / "artifacts" / "parity_gate_gemma4_e2b.json")
    args = ap.parse_args()

    toks = np.fromfile(args.tokens, dtype=np.int32)[args.offset : args.offset + args.n_tokens]
    assert toks.size == args.n_tokens
    work = SCRIPT_DIR / ".build" / "parity"
    work.mkdir(parents=True, exist_ok=True)
    tok_file, cpp_logits = work / "tokens.i32", work / "cpp_logits.f32"
    toks.tofile(tok_file)

    binary = SCRIPT_DIR / ".build" / "bin" / "dump_logits_gemma4"
    build_dump(binary)
    print("[parity] llama.cpp ...", flush=True)
    docker(f"{c_path(binary)} {c_path(args.model)} {c_path(tok_file)} {c_path(cpp_logits)}", cpu_only=True)

    print("[parity] PyTorch ...", flush=True)
    ref = Gemma4Ref(args.model)
    print(
        f"[cfg] layers={ref.n_layer} has_ple={ref.has_ple} n_kv_shared={ref.n_kv_shared} "
        f"k_eq_v_layers={[i for i, f in enumerate(ref.k_eq_v) if f]} softcap={ref.softcap} tied={ref.tied_output}",
        flush=True,
    )
    py = ref.forward(torch.from_numpy(toks.astype(np.int64))).numpy()
    cpp = np.fromfile(cpp_logits, dtype=np.float32).reshape(args.n_tokens, -1)
    assert py.shape == cpp.shape, (py.shape, cpp.shape)

    cos = (py * cpp).sum(-1) / (np.linalg.norm(py, axis=-1) * np.linalg.norm(cpp, axis=-1))
    top_py, top_cpp = py.argmax(-1), cpp.argmax(-1)
    res = {
        "model": args.model.name,
        "n_tokens": args.n_tokens,
        "cos_mean": float(cos.mean()),
        "cos_min": float(cos.min()),
        "top1_agree_pct": float((top_py == top_cpp).mean() * 100),
        "max_abs_logit_diff": float(np.abs(py - cpp).max()),
        "has_ple": ref.has_ple,
        "n_kv_shared": ref.n_kv_shared,
        "k_eq_v_layers": [i for i, f in enumerate(ref.k_eq_v) if f],
        "sliding_window": ref.n_swa,
        "note": "con n_tokens <= sliding_window la mascara SWA no se ejercita",
        "threshold_cos": COS_MIN,
    }
    res["passed"] = bool(res["cos_min"] > COS_MIN)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))
    print("[parity] " + ("PASS" if res["passed"] else "FAIL"))
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
