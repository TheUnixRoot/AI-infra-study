#!/usr/bin/env python3
"""Entrenamiento SIMULADO con checkpoint/restart (no entrena nada: duerme por "paso").

Cada rank avanza los mismos pasos; solo el rank 0 (SLURM_PROCID=0) escribe el checkpoint, de forma atómica
(fichero temporal + os.replace) cada --ckpt-every pasos. Al arrancar, si existe el checkpoint, reanuda desde él.
Así, si Slurm reencola el job (fallo de nodo, preemption), se pierde como mucho --ckpt-every pasos de trabajo.

  srun python3 /jobs/train_ckpt.py --steps 120 --ckpt-every 10 --ckpt /shared/ckpt/mi-job.json
"""
import argparse
import json
import os
import socket
import sys
import time


def load(path):
    try:
        with open(path) as f:
            return json.load(f)
    except FileNotFoundError:
        return None


def save(path, state):
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(state, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)  # atómico: nunca queda un checkpoint a medio escribir


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--ckpt-every", type=int, default=10)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--step-seconds", type=float, default=1.0)
    ap.add_argument("--stop-after", type=int, default=0, help="(tests) termina con error al llegar a este paso")
    a = ap.parse_args(argv)
    rank = int(os.environ.get("SLURM_PROCID", "0"))
    job = os.environ.get("SLURM_JOB_ID", "local")
    restarts = int(os.environ.get("SLURM_RESTART_COUNT", "0"))
    state = load(a.ckpt) or {"step": 0}
    start = state["step"]
    print(f"[job {job} rank {rank} @ {socket.gethostname()}] restart #{restarts}: "
          f"{'reanudo desde el paso ' + str(start) if start else 'empiezo de cero'} · "
          f"GPUs visibles: {os.environ.get('CUDA_VISIBLE_DEVICES', '-')}", flush=True)
    for step in range(start + 1, a.steps + 1):
        time.sleep(a.step_seconds)
        if a.stop_after and step == a.stop_after:
            print(f"[rank {rank}] fallo simulado en el paso {step}", flush=True)
            return 1
        if rank == 0 and step % a.ckpt_every == 0:
            save(a.ckpt, {"step": step, "job": job, "ts": time.time()})
            print(f"[rank 0] checkpoint en el paso {step}", flush=True)
    print(f"[rank {rank}] terminado ({a.steps} pasos)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
