"""Checkpoint atómico (solución de referencia del EJERCICIO 4).

Mismo patrón que ``b5_5_slurm_lab/jobs/train_ckpt.py``: escribir en un temporal del MISMO directorio, ``fsync`` y
``os.replace`` (la doc de Python: atómico en POSIX si tiene éxito; puede fallar entre sistemas de ficheros distintos,
de ahí el temporal junto al destino). Un proceso que muere a mitad de ``torch.save`` deja como mucho un
``*.tmp.<pid>`` huérfano; el checkpoint bueno sigue intacto.
"""
from __future__ import annotations

import os
from pathlib import Path

import torch


def save_checkpoint(state: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    with open(tmp, "wb") as f:
        torch.save(state, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def load_checkpoint(path: str | Path) -> dict | None:
    """``None`` si no hay checkpoint (primer intento). ``weights_only=True``: no ejecuta código arbitrario al cargar."""
    try:
        return torch.load(Path(path), map_location="cpu", weights_only=True)
    except FileNotFoundError:
        return None
