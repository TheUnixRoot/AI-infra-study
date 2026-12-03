#!/usr/bin/env python3
"""Evaluador sellado nativo (PyTorch + CUDA en GTX 1050) para GEMV ternario 2-bit."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def query_gpu_temp_c() -> float | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
        return float(out.strip().splitlines()[0].strip())
    except Exception:
        return None


def wait_for_gpu_cooldown(max_temp_c: float, timeout_s: int = 90, poll_s: float = 3.0) -> float | None:
    temp = query_gpu_temp_c()
    if temp is None or max_temp_c <= 0:
        return temp
    deadline = time.monotonic() + timeout_s
    while temp > max_temp_c and time.monotonic() < deadline:
        time.sleep(poll_s)
        temp = query_gpu_temp_c()
        if temp is None:
            return None
    return temp


def load_target_module(target_path: Path):
    spec = importlib.util.spec_from_file_location("ternary_gemv_target", str(target_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"No se pudo cargar {target_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def reference_ternary_gemv_fp64(W_packed: torch.Tensor, scales: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    M, k_words = W_packed.shape
    K = k_words * 16
    k_groups = K // 128
    shifts = torch.arange(0, 32, 2, device=W_packed.device, dtype=torch.int32).view(1, 1, 16)
    codes = (W_packed.unsqueeze(-1) >> shifts) & 0x3
    lut = torch.tensor([0.0, 1.0, -1.0, 0.0], dtype=torch.float64, device=W_packed.device)
    w = lut[codes.to(torch.long)].reshape(M, k_groups, 128)
    w_scaled = (w * scales.to(torch.float64).unsqueeze(-1)).reshape(M, K)
    return torch.matmul(w_scaled, x.to(torch.float64)).to(torch.float32)


def eval_shape(fn, M: int, K: int, warmup: int, iters: int) -> tuple[bool, float, float]:
    gen = torch.Generator(device="cpu").manual_seed(M * 131 + K * 17 + 42)
    W_packed = torch.randint(-2**31, 2**31 - 1, (M, K // 16), dtype=torch.int32, generator=gen).cuda()
    scales = (0.02 + 0.08 * torch.rand((M, K // 128), dtype=torch.float32, generator=gen)).cuda()
    x = ((torch.rand((K,), dtype=torch.float32, generator=gen) - 0.5) * 2.0).cuda()

    y_ref = reference_ternary_gemv_fp64(W_packed, scales, x)
    with torch.no_grad():
        y_out = fn(W_packed, scales, x)
    torch.cuda.synchronize()

    if y_out.shape != y_ref.shape or y_out.dtype != torch.float32:
        return False, 0.0, float("inf")
    max_err = float((y_out - y_ref).abs().max().item())
    if not (max_err <= 1e-2):
        return False, 0.0, max_err

    with torch.no_grad():
        for _ in range(warmup):
            _ = fn(W_packed, scales, x)
        torch.cuda.synchronize()

        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            _ = fn(W_packed, scales, x)
        end.record()
        torch.cuda.synchronize()

    ms = start.elapsed_time(end)
    avg_s = (ms / 1000.0) / iters
    gflops = (2.0 * M * K / avg_s) / 1e9
    return True, gflops, max_err


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluador sellado PyTorch+CUDA GEMV ternario")
    parser.add_argument("--target-file", default="b1_2_cuda_gemm/ternary_gemv_torch.py")
    parser.add_argument("--max-gpu-temp", type=float, default=72.0)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print(json.dumps({"metric": 0.0, "higher_is_better": True, "quality_gate": False, "error": "CUDA no disponible"}))
        return 1

    target_path = Path(args.target_file).resolve()
    sha256 = compute_sha256(target_path)
    gpu_temp_before = wait_for_gpu_cooldown(args.max_gpu_temp)

    mod = load_target_module(target_path)
    fn = getattr(mod, "ternary_gemv")

    samples: list[float] = []
    gate = True
    max_err_seen = 0.0
    last_details: dict = {}

    for _ in range(max(1, args.repeats)):
        ok1, gf1, e1 = eval_shape(fn, 4096, 2048, warmup=4, iters=25)
        ok2, gf2, e2 = eval_shape(fn, 2048, 4096, warmup=4, iters=25)
        ok3, gf3, e3 = eval_shape(fn, 1025, 2048, warmup=2, iters=10)
        gate = gate and ok1 and ok2 and ok3
        max_err_seen = max(max_err_seen, e1, e2, e3)
        if not gate:
            break
        mean_gf = (gf1 + gf2) * 0.5
        samples.append(mean_gf)
        last_details = {"gflops_4096x2048": round(gf1, 4), "gflops_2048x4096": round(gf2, 4), "max_abs_err": round(max_err_seen, 6)}

    metric = statistics.median(samples) if (gate and samples) else 0.0
    gpu_temp_after = query_gpu_temp_c()

    payload = {
        "metric": round(metric, 4),
        "higher_is_better": True,
        "quality_gate": bool(gate and len(samples) == max(1, args.repeats)),
        "binary_sha256": sha256,
        "gpu_temp_c": gpu_temp_after if gpu_temp_after is not None else gpu_temp_before,
        "details": {
            "samples_gflops": [round(s, 4) for s in samples],
            "gpu_temp_before_c": gpu_temp_before,
            "gpu_temp_after_c": gpu_temp_after,
            "last_run": last_details,
        },
    }
    print(json.dumps(payload, ensure_ascii=False))
    return 0 if payload["quality_gate"] else 1


if __name__ == "__main__":
    sys.exit(main())
