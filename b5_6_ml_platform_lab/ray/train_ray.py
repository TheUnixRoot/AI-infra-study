"""Ray Train (V2) con TorchTrainer en CPU: 2 workers, checkpoints reportados y tolerancia a fallos (FailureConfig).

    python ray/train_ray.py --storage .runs/ray --max-failures 1 --crash-epoch 3      # 1 fallo -> se recupera
    python ray/train_ray.py --storage .runs/ray --max-failures 0 --crash-epoch 3      # sin tolerancia -> falla

Qué demuestra (guía 07, micro-lectura 4; doc "Handling Failures and Node Preemption" de Ray Train):
- ``FailureConfig(max_failures=N)``: el defecto es 0 (sin tolerancia); ``-1`` = ilimitado.
- Ante un fallo de worker, Ray Train para TODOS los workers, rehace el grupo y ``ray.train.get_checkpoint()`` devuelve el
  último checkpoint reportado: si ``train_func`` no lo carga, empieza de cero.
- ``RunConfig(storage_path, name)``: donde viven los checkpoints; relanzar con el mismo par reanuda tras caer el driver.
En Ray 2.60.1 Train V2 está activado por defecto (``RAY_TRAIN_V2_ENABLED``; ver ray/train/v2/_internal/constants.py).
Nombres de la API comprobados con Ray 2.60.1 (pip); en un clúster lo ejecutarías dentro de un RayJob (k8s/).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path


def train_func(config: dict) -> None:
    import torch
    from torch import nn

    import ray.train
    from ray.train import Checkpoint
    from ray.train.torch import prepare_model

    ctx = ray.train.get_context()
    rank, world = ctx.get_world_rank(), ctx.get_world_size()
    torch.manual_seed(0)
    g = torch.Generator().manual_seed(1234)
    X = torch.randn(1024, 16, generator=g)
    y = X @ torch.randn(16, 1, generator=g)
    model = nn.Sequential(nn.Linear(16, 32), nn.Tanh(), nn.Linear(32, 1))
    opt = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)

    start_epoch = 0
    ckpt = ray.train.get_checkpoint()                 # None en el primer intento
    if ckpt:
        with ckpt.as_directory() as d:
            st = torch.load(Path(d) / "state.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["optim"])
        start_epoch = st["epoch"] + 1
    model = prepare_model(model)                      # DDP (gloo en CPU) + dispositivo correcto
    marker = Path(config["marker_dir"]) / ".crash_injected"
    if rank == 0:
        print(f"[ray-train] world={world} empieza en la época {start_epoch}", flush=True)

    for epoch in range(start_epoch, config["epochs"]):
        if epoch == config["crash_epoch"] and rank == 1 and not marker.exists():
            marker.write_text("1", encoding="utf-8")
            print(f"[ray-train] rank 1: fallo inyectado en la época {epoch}", flush=True)
            if config["crash_mode"] == "exit":
                os._exit(1)        # muere el proceso (ver README: en Windows con locale no inglés tumba el raylet)
            raise RuntimeError(f"fallo inyectado en la época {epoch}")
        for step in range(8):
            idx = (torch.arange(32) + ((epoch * 8 + step) * world + rank) * 32) % X.shape[0]
            loss = nn.functional.mse_loss(model(X[idx]), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        metrics = {"epoch": epoch, "loss": loss.item(), "start_epoch": start_epoch}
        if rank == 0:                                  # solo el rank 0 escribe; todos llaman a report (barrera)
            with tempfile.TemporaryDirectory() as d:
                torch.save({"epoch": epoch, "model": model.module.state_dict(), "optim": opt.state_dict()},
                           Path(d) / "state.pt")
                ray.train.report(metrics, checkpoint=Checkpoint.from_directory(d))
        else:
            ray.train.report(metrics)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--storage", default=".runs/ray", help="storage_path (se convierte en ruta absoluta)")
    ap.add_argument("--name", default=f"b56-ray-{int(time.time())}", help="nombre ÚNICO del run")
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--max-failures", type=int, default=1)
    ap.add_argument("--crash-epoch", type=int, default=3, help="-1 para no fallar")
    ap.add_argument("--crash-mode", choices=("raise", "exit"), default="raise",
                    help="raise: excepción en el worker; exit: os._exit (proceso muerto)")
    ap.add_argument("--out", default=None, help="JSON con el resultado")
    a = ap.parse_args(argv)
    try:
        import ray
        from ray.train import CheckpointConfig, FailureConfig, RunConfig, ScalingConfig
        from ray.train.torch import TorchTrainer
    except ImportError:
        print("[SKIP] Ray no está instalado: pip install --no-cache-dir 'ray[train]'. No se ejecuta nada.")
        return 0

    storage = Path(a.storage).resolve()
    run_dir = storage / a.name
    run_dir.mkdir(parents=True, exist_ok=True)
    ray.init(num_cpus=a.num_workers + 2, include_dashboard=False, log_to_driver=True)
    t0 = time.perf_counter()
    trainer = TorchTrainer(
        train_func,
        train_loop_config={"epochs": a.epochs, "crash_epoch": a.crash_epoch, "crash_mode": a.crash_mode,
                           "marker_dir": str(run_dir)},
        scaling_config=ScalingConfig(num_workers=a.num_workers, use_gpu=False),
        run_config=RunConfig(storage_path=str(storage), name=a.name,
                             failure_config=FailureConfig(max_failures=a.max_failures),
                             checkpoint_config=CheckpointConfig(num_to_keep=2)),
    )
    try:
        result = trainer.fit()
        summary = {"ok": result.error is None, "metrics": result.metrics,
                   "checkpoint": result.checkpoint is not None, "error": repr(result.error) if result.error else None}
    except Exception as e:  # noqa: BLE001 - con max_failures agotado, fit() lanza TrainingFailedError
        summary = {"ok": False, "error": f"{type(e).__name__}: {str(e).splitlines()[0][:300]}"}
    finally:
        ray.shutdown()
    summary.update({"ray_version": ray.__version__, "num_workers": a.num_workers, "max_failures": a.max_failures,
                    "crash_epoch": a.crash_epoch, "crash_mode": a.crash_mode, "crash_injected": (run_dir / ".crash_injected").exists(),
                    "seconds": round(time.perf_counter() - t0, 1)})
    print(json.dumps(summary, indent=2, default=str))
    if a.out:
        Path(a.out).write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
