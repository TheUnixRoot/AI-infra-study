#!/usr/bin/env python3
"""Plantilla de evaluador sellado (anti-trampas + control térmico GPU).

Adapta las funciones `rebuild_clean`, `check_quality_gate` y `run_benchmark_once`
a tu experimento concreto y protege este archivo con:
    chmod 444 research_chatroom/eval_sealed_template.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


def compute_sha256(path: Path) -> str:
    """Calcula el SHA-256 de un archivo o binario."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def query_gpu_temp_c() -> float | None:
    """Consulta la temperatura actual de la GPU vía nvidia-smi (None si no hay GPU)."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
        first_line = out.strip().splitlines()[0].strip()
        return float(first_line)
    except Exception:
        return None


def wait_for_gpu_cooldown(max_temp_c: float, timeout_s: int = 120, poll_s: float = 3.0) -> float | None:
    """Espera hasta que la GPU baje de `max_temp_c` para evitar sesgos por thermal throttling."""
    temp = query_gpu_temp_c()
    if temp is None or max_temp_c <= 0:
        return temp
    deadline = time.monotonic() + timeout_s
    while temp > max_temp_c and time.monotonic() < deadline:
        time.sleep(poll_s)
        temp = query_gpu_temp_c()
        if temp is None:
            return None
    if temp > max_temp_c:
        raise RuntimeError(
            f"GPU demasiado caliente ({temp:.1f} C > {max_temp_c:.1f} C) tras esperar {timeout_s}s"
        )
    return temp


def rebuild_clean(target_path: Path) -> Path:
    """Hook de recompilación limpia.

    Sustituye este cuerpo por tu compilación real (p. ej. `nvcc -O3 -arch=sm_61 ...`)
    y devuelve la ruta del binario generado (o el propio `target_path` si es Python).
    """
    if not target_path.exists():
        raise FileNotFoundError(f"No existe el archivo objetivo: {target_path}")
    return target_path


def check_quality_gate(target_path: Path, artifact_path: Path) -> tuple[bool, dict[str, Any]]:
    """Hook de verificación de calidad/corrección.

    Ejemplos: tests unitarios, tolerancia numérica (rtol/atol), KLD o SameTop.
    """
    _ = (target_path, artifact_path)
    return True, {"checks": "ok"}


def run_benchmark_once(target_path: Path, artifact_path: Path) -> float:
    """Hook de medición única. Debe devolver la métrica escalar física."""
    _ = (target_path, artifact_path)
    raise NotImplementedError(
        "Adapta `run_benchmark_once` en una copia sellada (chmod 444) antes de lanzar el orquestador."
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluador sellado para research_chatroom")
    parser.add_argument("--target-file", required=True, help="Ruta al archivo objetivo mutable")
    parser.add_argument("--max-gpu-temp", type=float, default=65.0, help="Temperatura máxima GPU en °C")
    parser.add_argument("--warmup", type=int, default=1, help="Iteraciones de calentamiento")
    parser.add_argument("--repeats", type=int, default=3, help="Repeticiones medidas (mediana)")
    parser.add_argument("--higher-is-better", action="store_true", default=True)
    args = parser.parse_args()

    target_path = Path(args.target_file).resolve()
    artifact_path = rebuild_clean(target_path)
    binary_sha256 = compute_sha256(artifact_path)

    gpu_temp_before = wait_for_gpu_cooldown(args.max_gpu_temp)
    quality_ok, gate_details = check_quality_gate(target_path, artifact_path)

    samples: list[float] = []
    if quality_ok:
        for _ in range(max(0, args.warmup)):
            run_benchmark_once(target_path, artifact_path)
        for _ in range(max(1, args.repeats)):
            samples.append(float(run_benchmark_once(target_path, artifact_path)))
        metric = statistics.median(samples)
    else:
        metric = 0.0

    gpu_temp_after = query_gpu_temp_c()
    payload = {
        "metric": metric,
        "higher_is_better": bool(args.higher_is_better),
        "quality_gate": bool(quality_ok),
        "binary_sha256": binary_sha256,
        "gpu_temp_c": gpu_temp_after if gpu_temp_after is not None else gpu_temp_before,
        "details": {
            "samples": samples,
            "gpu_temp_before_c": gpu_temp_before,
            "gpu_temp_after_c": gpu_temp_after,
            "gate": gate_details,
        },
    }
    print(json.dumps(payload, ensure_ascii=False))
    return 0 if quality_ok else 1


if __name__ == "__main__":
    sys.exit(main())
