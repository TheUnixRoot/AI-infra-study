#!/usr/bin/env python3
"""Evaluador sellado para el kernel CUDA sm_61 de GEMV ternario 2-bit."""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path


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


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluador sellado CUDA sm_61 GEMV ternario")
    parser.add_argument("--target-file", default="b1_2_cuda_gemm/ternary_gemv_kernel.cu")
    parser.add_argument("--max-gpu-temp", type=float, default=70.0)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()

    work_dir = Path.cwd().resolve()
    room_dir = Path(__file__).resolve().parent
    target_rel = Path(args.target_file).as_posix()

    gpu_temp_before = wait_for_gpu_cooldown(args.max_gpu_temp)

    inner_cmd = (
        f"nvcc -O3 -arch=sm_61 /eval/eval_ternary_harness.cu /work/{target_rel} -o /tmp/ternary_bench && "
        f"sha256sum /tmp/ternary_bench | awk '{{print \"SHA256:\" $1}}' && "
        + " && ".join(["/tmp/ternary_bench"] * max(1, args.repeats))
    )

    for attempt in range(2):
        proc = subprocess.run(
            [
                "docker",
                "run",
                "--rm",
                "--gpus",
                "all",
                "-v",
                f"{work_dir}:/work",
                "-v",
                f"{room_dir}:/eval:ro",
                "ai-infra-study:cuda12.6",
                "bash",
                "-c",
                inner_cmd,
            ],
            text=True,
            capture_output=True,
            timeout=180,
        )
        if proc.returncode in {125, 127} and "dockerDesktopLinuxEngine" in proc.stderr and attempt == 0:
            time.sleep(3)
            continue
        break

    binary_sha256 = ""
    samples: list[float] = []
    quality_gate = proc.returncode == 0
    last_details: dict = {}

    for line in proc.stdout.splitlines():
        s = line.strip()
        if s.startswith("SHA256:"):
            binary_sha256 = s.split(":", 1)[1].strip()
        elif s.startswith("{") and s.endswith("}"):
            data = json.loads(s)
            last_details = data
            quality_gate = quality_gate and bool(data.get("quality_gate", False))
            samples.append(float(data.get("metric", 0.0)))

    metric = statistics.median(samples) if (quality_gate and samples) else 0.0
    gpu_temp_after = query_gpu_temp_c()

    payload = {
        "metric": round(metric, 4),
        "higher_is_better": True,
        "quality_gate": bool(quality_gate and len(samples) == max(1, args.repeats)),
        "binary_sha256": binary_sha256,
        "gpu_temp_c": gpu_temp_after if gpu_temp_after is not None else gpu_temp_before,
        "details": {
            "samples_gflops": samples,
            "gpu_temp_before_c": gpu_temp_before,
            "gpu_temp_after_c": gpu_temp_after,
            "last_run": last_details,
            "returncode": proc.returncode,
            "stderr_tail": proc.stderr[-400:] if proc.returncode != 0 else "",
        },
    }
    print(json.dumps(payload, ensure_ascii=False))
    return 0 if payload["quality_gate"] else 1


if __name__ == "__main__":
    sys.exit(main())
