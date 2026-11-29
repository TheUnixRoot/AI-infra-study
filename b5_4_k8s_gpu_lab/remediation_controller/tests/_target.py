"""Selector de objetivo de los tests del controlador (mismo patrón que el Coding Gym).

Variable de entorno ``K8S_LAB_TARGET``:

- ``template`` (por defecto): tu código, ``b5_4_k8s_gpu_lab/remediation_controller/controller.py``.
- ``solutions``: solución de referencia en ``ai_infra_bootcamp/99_solutions_locked/k8s/`` (solo auditoría).
"""
from __future__ import annotations

import importlib.util
import os
import sys
import unittest
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
CONTROLLER_DIR = TESTS_DIR.parent
LAB_DIR = CONTROLLER_DIR.parent
REPO_ROOT = LAB_DIR.parent
SIMULATOR_DIR = LAB_DIR / "gpu_fault_simulator"
SOLUTION_FILE = REPO_ROOT / "ai_infra_bootcamp" / "99_solutions_locked" / "k8s" / "remediation_controller.py"
TEMPLATE_FILE = CONTROLLER_DIR / "controller.py"

for p in (CONTROLLER_DIR, SIMULATOR_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def target_name() -> str:
    t = os.environ.get("K8S_LAB_TARGET", "template")
    if t not in ("template", "solutions"):
        raise SystemExit(f"K8S_LAB_TARGET={t!r} no válido: usa 'template' o 'solutions'")
    return t


def load_logic():
    path = SOLUTION_FILE if target_name() == "solutions" else TEMPLATE_FILE
    name = f"b54_logic_{target_name()}"
    sys.modules.pop(name, None)
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"no encuentro {path.name}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class LabTestCase(unittest.TestCase):
    """Convierte ``NotImplementedError`` en un fallo limpio con el nombre de la función pendiente."""

    logic = None

    @classmethod
    def setUpClass(cls):
        cls.logic = load_logic()

    def call(self, fn_name: str, *args, **kwargs):
        fn = getattr(self.logic, fn_name)
        try:
            return fn(*args, **kwargs)
        except NotImplementedError as e:
            self.fail(f"NotImplementedError: {fn_name} sin implementar ({e})")
