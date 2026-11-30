"""Checkpoint atómico.  >>> EJERCICIO 4 (LAB_EXERCISES.md) <<<

Patrón (igual que ``b5_5_slurm_lab/jobs/train_ckpt.py``): escribir en un temporal del MISMO directorio, ``fsync`` y
``os.replace``. Un proceso que muere a mitad de ``torch.save`` debe dejar intacto el último checkpoint bueno.
"""
from __future__ import annotations

import os  # noqa: F401  (lo necesitarás)
from pathlib import Path

import torch  # noqa: F401


def save_checkpoint(state: dict, path: str | Path) -> None:
    """Guarda ``state`` en ``path`` de forma atómica (crea el directorio si hace falta)."""
    # TODO(ejercicio 4): temporal junto a path -> torch.save -> flush + os.fsync -> os.replace
    raise NotImplementedError("save_checkpoint")


def load_checkpoint(path: str | Path) -> dict | None:
    """Devuelve el estado guardado, o ``None`` si aún no hay checkpoint. Carga en CPU y con ``weights_only=True``."""
    # TODO(ejercicio 4)
    raise NotImplementedError("load_checkpoint")
