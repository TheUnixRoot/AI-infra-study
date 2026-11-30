"""Entrenamiento DDP mínimo en CPU (gloo) con checkpoint atómico, reanudación e inyección de fallos.

Lo lanza el LocalExecutor de la plataforma (variables RANK/WORLD_SIZE/MASTER_ADDR/MASTER_PORT) o torchrun:

    python training/torchrun_win.py --standalone --nproc-per-node=2 --max-restarts=1 \\
        training/train_ddp.py --checkpoint-dir .runs/demo --crash-at-step 12 --crash-rank 1 --crash-kind infra

Contrato checkpoint + resume (guía 07, micro-lectura 4):
- Al arrancar, TODOS los ranks cargan ``latest.pt`` si existe (pesos, optimizador, paso, historial de pérdidas).
- Cada ``--ckpt-every`` pasos, SOLO el rank 0 guarda de forma atómica (``ckpt.save_checkpoint``) y luego ``barrier``.
- Los datos de cada paso dependen solo de (paso, rank, world_size): reanudar reproduce exactamente el mismo cálculo.
- No se fija RANK ni WORLD_SIZE en el código: se leen del entorno (torchrun puede cambiarlos al reiniciar).

Inyección de fallos (una sola vez: deja ``.crash_injected`` en el directorio de checkpoints; ``--crash-always`` repite):
    --crash-kind infra    exit 75 (EX_TEMPFAIL)  -> la plataforma lo clasifica como fallo de infraestructura (reintenta)
    --crash-kind user     excepción de Python     -> exit 1, fallo del usuario (no se reintenta)
    --crash-kind sigkill  SIGKILL (POSIX) o exit 137 (Windows), como un nodo/kubelet que mata el contenedor
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
from datetime import timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
if os.environ.get("MLP_TARGET") == "solutions":   # mismo selector que la plataforma (ver platform/mlp/__init__.py)
    _sol = Path(os.environ.get("MLP_SOLUTIONS_DIR")
                or HERE.parents[1] / "ai_infra_bootcamp" / "99_solutions_locked" / "platform") / "training"
    sys.path.insert(0, str(_sol))

import ckpt  # noqa: E402
import win_compat  # noqa: E402

win_compat.patch_tcpstore()

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
from torch import nn  # noqa: E402
from torch.nn.parallel import DistributedDataParallel as DDP  # noqa: E402

EX_TEMPFAIL = 75


def parse(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--ckpt-every", type=int, default=5)
    ap.add_argument("--batch", type=int, default=32, help="por rank")
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--checkpoint-dir", default=os.environ.get("CHECKPOINT_DIR", "ckpt"))
    ap.add_argument("--result-json", default=None, help="por defecto <checkpoint-dir>/result.json")
    ap.add_argument("--crash-at-step", type=int, default=0)
    ap.add_argument("--crash-rank", type=int, default=0)
    ap.add_argument("--crash-kind", choices=("infra", "user", "sigkill"), default="infra")
    ap.add_argument("--crash-always", action="store_true", help="falla en todos los intentos (agota reintentos)")
    ap.add_argument("--step-sleep", type=float, default=0.0, help="segundos extra por paso (para cancelar a mano)")
    ap.add_argument("--pg-timeout", type=float, default=30.0,
                    help="timeout (s) de las colectivas gloo: si un peer muere, el resto falla en vez de colgarse")
    return ap.parse_args(argv)


def log_event(ckpt_dir: Path, **ev) -> None:
    ev["ts"] = round(time.time(), 3)
    with open(ckpt_dir / "events.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(ev) + "\n")


def batch(step: int, rank: int, world: int, b: int, X: torch.Tensor, y: torch.Tensor):
    idx = (torch.arange(b) + (step * world + rank) * b) % X.shape[0]
    return X[idx], y[idx]


def crash(kind: str, step: int, rank: int, ckpt_dir: Path) -> None:
    log_event(ckpt_dir, event="crash", step=step, rank=rank, kind=kind)
    print(f"[rank {rank}] FALLO INYECTADO ({kind}) en el paso {step}", flush=True)
    if kind == "user":
        raise RuntimeError(f"bug simulado del usuario en el paso {step}")
    if kind == "sigkill":
        if hasattr(signal, "SIGKILL"):
            os.kill(os.getpid(), signal.SIGKILL)
        os._exit(128 + 9)
    os._exit(EX_TEMPFAIL)


def main(argv=None) -> int:
    a = parse(argv)
    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    ckpt_dir = Path(a.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path, marker = ckpt_dir / "latest.pt", ckpt_dir / ".crash_injected"
    dist.init_process_group("gloo", timeout=timedelta(seconds=a.pg_timeout))   # env://; en CPU no hay NCCL
    try:
        torch.manual_seed(0)
        g = torch.Generator().manual_seed(1234)
        X = torch.randn(1024, 16, generator=g)
        y = X @ torch.randn(16, 1, generator=g) + 0.01 * torch.randn(1024, 1, generator=g)
        model = nn.Sequential(nn.Linear(16, 32), nn.Tanh(), nn.Linear(32, 1))
        opt = torch.optim.SGD(model.parameters(), lr=a.lr, momentum=0.9)
        state = ckpt.load_checkpoint(ckpt_path)
        start, losses = 0, {}
        if state is not None:
            model.load_state_dict(state["model"])
            opt.load_state_dict(state["optim"])
            start, losses = state["step"], dict(state["losses"])
        ddp = DDP(model)
        meta = {"attempt": int(os.environ.get("MLP_ATTEMPT", 1)),
                "torchelastic_restart_count": int(os.environ.get("TORCHELASTIC_RESTART_COUNT", 0)),
                "world_size": world, "resumed_from_step": start}
        if rank == 0:
            log_event(ckpt_dir, event="start", **meta)
            print(f"[rank 0] world={world} {'reanudo desde el paso ' + str(start) if start else 'empiezo de cero'} "
                  f"(intento {meta['attempt']}, reinicio torchrun {meta['torchelastic_restart_count']})", flush=True)
        for step in range(start + 1, a.steps + 1):
            if step == a.crash_at_step and rank == a.crash_rank and (a.crash_always or not marker.exists()):
                marker.write_text(f"step={step}\n", encoding="utf-8")
                crash(a.crash_kind, step, rank, ckpt_dir)
            xb, yb = batch(step, rank, world, a.batch, X, y)
            loss = nn.functional.mse_loss(ddp(xb), yb)
            opt.zero_grad()
            loss.backward()                 # DDP hace el all-reduce de gradientes aquí
            opt.step()
            gl = loss.detach().clone()
            dist.all_reduce(gl)
            losses[step] = gl.item() / world
            if a.step_sleep:
                time.sleep(a.step_sleep)
            if step % a.ckpt_every == 0:
                if rank == 0:
                    ckpt.save_checkpoint({"step": step, "model": model.state_dict(), "optim": opt.state_dict(),
                                          "losses": losses, "world_size": world}, ckpt_path)
                dist.barrier()
        if rank == 0:
            result = {**meta, "final_step": a.steps, "final_loss": losses[a.steps], "first_loss": losses.get(1),
                      "losses": [round(losses[s], 6) for s in sorted(losses)]}
            Path(a.result_json or ckpt_dir / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
            log_event(ckpt_dir, event="done", final_step=a.steps, final_loss=losses[a.steps])
            print(f"[rank 0] terminado: paso {a.steps}, loss {losses[a.steps]:.6f}", flush=True)
    finally:
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    sys.exit(main())
