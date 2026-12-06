#!/usr/bin/env python
"""Tanda 0: sonda de GPU para decidir SKU por EUR/token con datos reales (no con la hoja de especificaciones).

Mide en la propia instancia: nombre, VRAM, TFLOPS BF16 densos (matmul), TFLOPS FP32/TF32 y ancho de banda de memoria
efectivo (copia). Escribe $OUT_DIR/probe_gpu.json. Solo depende de torch; con --device cpu hace un smoke test pequeno.

  python probe_gpu.py                 # en la instancia (OUT_DIR=/opt/train/out)
  python probe_gpu.py --device cpu --n 256 --seconds 1   # prueba local sin GPU
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch


def sync(dev: str) -> None:
    if dev == "cuda":
        torch.cuda.synchronize()


def timed(fn, dev: str, seconds: float) -> tuple[float, int]:
    fn(); sync(dev)  # warmup
    t0, n = time.perf_counter(), 0
    while time.perf_counter() - t0 < seconds:
        fn(); n += 1
    sync(dev)
    return time.perf_counter() - t0, n


def matmul_tflops(dev: str, dtype: torch.dtype, n: int, seconds: float) -> float:
    a = torch.randn(n, n, device=dev, dtype=dtype)
    b = torch.randn(n, n, device=dev, dtype=dtype)
    el, it = timed(lambda: a @ b, dev, seconds)
    return 2 * n**3 * it / el / 1e12


def bandwidth_gbs(dev: str, mib: int, seconds: float) -> float:
    x = torch.empty(mib * 2**20 // 4, device=dev, dtype=torch.float32).normal_()
    y = torch.empty_like(x)
    el, it = timed(lambda: y.copy_(x), dev, seconds)
    return 2 * x.numel() * 4 * it / el / 1e9  # leer + escribir


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--n", type=int, default=8192, help="lado de la matriz del matmul")
    ap.add_argument("--seconds", type=float, default=8.0, help="segundos medidos por prueba")
    ap.add_argument("--bw-mib", type=int, default=1024)
    args = ap.parse_args()
    dev = args.device
    out = {"device": dev, "torch": torch.__version__, "cuda": torch.version.cuda}
    if dev == "cuda":
        p = torch.cuda.get_device_properties(0)
        free, total = torch.cuda.mem_get_info()
        out.update(name=p.name, capability=f"{p.major}.{p.minor}", vram_total_gib=round(total / 2**30, 2),
                   vram_free_gib=round(free / 2**30, 2), sm_count=p.multi_processor_count)
        # el matmul necesita ~3 matrices bf16: no pasarse de VRAM
        while 3 * args.n * args.n * 2 > free * 0.6 and args.n > 1024:
            args.n //= 2
    out["matmul_n"] = args.n
    torch.backends.cuda.matmul.allow_tf32 = False
    out["tflops_bf16"] = round(matmul_tflops(dev, torch.bfloat16, args.n, args.seconds), 2)
    out["tflops_fp32"] = round(matmul_tflops(dev, torch.float32, args.n, args.seconds), 2)
    torch.backends.cuda.matmul.allow_tf32 = True
    out["tflops_tf32"] = round(matmul_tflops(dev, torch.float32, args.n, args.seconds), 2)
    out["mem_bandwidth_gbs"] = round(bandwidth_gbs(dev, args.bw_mib, args.seconds), 1)
    out["note"] = "Medicion real de esta instancia. EUR/TFLOP-h = tarifa / tflops_bf16 (ver README)."
    d = Path(os.environ.get("OUT_DIR", "."))
    d.mkdir(parents=True, exist_ok=True)
    (d / "probe_gpu.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
