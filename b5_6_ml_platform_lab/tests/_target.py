"""Utilidades comunes de los tests del laboratorio B5.6.

Objetivo de los tests (variable ``MLP_TARGET``, la misma que usa ``platform/mlp/__init__.py``):
- ``template`` (por defecto): tu código (los TODO de los ejercicios fallan con ``NotImplementedError``).
- ``solutions``: solución de referencia de ``ai_infra_bootcamp/99_solutions_locked/platform/`` (solo auditoría).

    python -m unittest discover -s tests -v                          # desde b5_6_ml_platform_lab/
    MLP_TARGET=solutions python -m unittest discover -s tests -v      # auditoría con la solución
"""
from __future__ import annotations

import contextlib
import importlib.util
import os
import sys
import unittest
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
LAB_DIR = TESTS_DIR.parent
REPO_ROOT = LAB_DIR.parent
for p in (LAB_DIR / "platform", LAB_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import mlp  # noqa: E402  (valida MLP_TARGET)

TARGET = mlp.target()


def has(module: str) -> bool:
    return importlib.util.find_spec(module) is not None


def skip_unless(*modules: str):
    missing = [m for m in modules if not has(m)]
    return unittest.skipIf(bool(missing), f"falta {', '.join(missing)}: pip install --no-cache-dir {' '.join(missing)}")


def load_training_module(name: str):
    """Carga ``training/<name>.py`` del objetivo (plantilla o solución) como módulo independiente."""
    sol = mlp.SOLUTIONS_ROOT / "training" / f"{name}.py"
    path = sol if TARGET == "solutions" and sol.exists() else LAB_DIR / "training" / f"{name}.py"
    mod_name = f"b56_{name}_{TARGET}"
    spec = importlib.util.spec_from_file_location(mod_name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


class LabTestCase(unittest.TestCase):
    """Convierte ``NotImplementedError`` (un TODO pendiente) en un fallo limpio con el nombre de la función."""

    def _callTestMethod(self, method):  # noqa: N802 (gancho interno de unittest, Python >= 3.8)
        try:
            return super()._callTestMethod(method)
        except NotImplementedError as e:
            self.fail(f"NotImplementedError: {e} sin implementar (MLP_TARGET={TARGET})")

    def _callSetUp(self):  # noqa: N802
        try:
            return super()._callSetUp()
        except NotImplementedError as e:
            self.fail(f"NotImplementedError: {e} sin implementar (MLP_TARGET={TARGET})")

    @contextlib.contextmanager
    def subTest(self, *args, **params):  # noqa: N802 (mismo nombre que unittest)
        with super().subTest(*args, **params):
            try:
                yield
            except NotImplementedError as e:
                self.fail(f"NotImplementedError: {e} sin implementar (MLP_TARGET={TARGET})")


def spec_dict(**over) -> dict:
    base = {"tenant": "team-a", "name": "demo", "image": "registry.example/demo:1.0",
            "entrypoint": ["python", "train.py"], "num_workers": 2, "cpu": 1, "gpus_per_worker": 0}
    base.update(over)
    return base


def tenants_cfg() -> dict:
    return {"tenants": {"team-a": {"nominal": {"cpu": 4, "gpu": 8}, "borrowing_limit": {"cpu": 2, "gpu": 8}},
                        "team-b": {"nominal": {"cpu": 2, "gpu": 8}, "borrowing_limit": {"cpu": 0, "gpu": 0}}}}


os.environ.setdefault("PYTHONIOENCODING", "utf-8")
