"""Utilidades compartidas por los tests del Coding Gym.

Solo stdlib. Funciona igual en CPython (CLI local) y en Pyodide (campus web).

Variables de entorno:
  GYM_TARGET    "problems" (por defecto: tu código) o "solutions" (soluciones de referencia, solo para auditoría).
  GYM_SLOWDOWN  factor que multiplica los límites de tiempo (3 en Pyodide, 1 en local).
"""
from __future__ import annotations

import asyncio
import importlib.util
import inspect
import os
import sys
import time
import unittest
from contextlib import contextmanager
from pathlib import Path

GYM_ROOT = Path(__file__).resolve().parents[1]  # .../01_coding_gym
SOLUTIONS_DIR = GYM_ROOT.parent / "99_solutions_locked" / "coding"
IS_PYODIDE = sys.platform == "emscripten"
SLOWDOWN = float(os.environ.get("GYM_SLOWDOWN", "3" if IS_PYODIDE else "1"))

requires_threads = unittest.skipIf(
    IS_PYODIDE, "requiere hilos reales: este test solo se ejecuta en local (python3 run_gym.py --test ...)"
)


class GymLoadError(Exception):
    """El módulo del usuario no se pudo cargar (SyntaxError, NameError al importar, etc.)."""


def target_dir() -> Path:
    return SOLUTIONS_DIR if os.environ.get("GYM_TARGET", "problems") == "solutions" else GYM_ROOT / "problems"


def load(slug: str):
    """Carga `<target>/<slug>.py` como módulo nuevo (siempre fresco)."""
    path = target_dir() / f"{slug}.py"
    name = f"gym_{slug}"
    sys.modules.pop(name, None)
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise GymLoadError(f"No encuentro el fichero {path.name}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    except SyntaxError as e:
        raise GymLoadError(f"SyntaxError en tu código (línea {e.lineno}): {e.msg}") from e
    except Exception as e:  # noqa: BLE001 - queremos cualquier fallo al importar
        raise GymLoadError(f"Tu módulo falla al importarse: {type(e).__name__}: {e}") from e
    return mod


class FakeClock:
    """Reloj controlable para tests deterministas. Úsalo como `time_fn=clock` (se llama como `clock()`)."""

    def __init__(self, start: float = 0.0) -> None:
        self.t = float(start)

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt


def keep_shallow(test: unittest.TestCase, cls: type, *links: str) -> None:
    """Evita que el navegador se cuelgue al liberar estructuras enlazadas muy profundas.

    CPython libera una cadena de objetos (árbol degenerado, lista enlazada) de forma recursiva en C; en Pyodide la pila
    de WebAssembly es pequeña y con unos pocos miles de nodos el motor sufre un error fatal. Llamado en `setUp`, registra
    cada instancia de `cls` creada durante el test y, al terminar, corta sus enlaces (`links`) uno a uno.
    """
    made: list = []
    original = cls.__dict__.get("__init__")
    base_init = cls.__init__

    def __init__(self, *args, **kwargs):
        base_init(self, *args, **kwargs)
        made.append(self)

    cls.__init__ = __init__

    def cleanup() -> None:
        if original is None:
            del cls.__init__
        else:
            cls.__init__ = original
        for obj in made:
            for name in links:
                try:
                    setattr(obj, name, None)
                except AttributeError:
                    pass
        made.clear()

    test.addCleanup(cleanup)


def brief(value, limit: int = 160) -> str:
    """repr acortado para mensajes de fallo (no inunda la pantalla del móvil)."""
    text = repr(value)
    return text if len(text) <= limit else text[: limit - 1] + "…"


class GymTestCase(unittest.TestCase):
    """Base de todos los tests. Define `PROBLEM = "pXX_slug"`; el módulo cargado queda en `self.m`.

    - Los tests pueden ser `def` o `async def` (el motor `gym_runner` espera a los `async def`).
    - Nombra los tests `test_01_basico`, `test_02_bordes`, ..., `test_99_rendimiento` para que salgan en ese orden.
    - La primera línea del docstring de cada test es la descripción que ve el usuario (en español, sin spoilers).
    """

    PROBLEM: str = ""
    m = None

    @classmethod
    def setUpClass(cls) -> None:
        cls.m = load(cls.PROBLEM)

    def expect(self, actual, expected, **inputs) -> None:
        """assertEqual con mensaje legible: entradas, esperado y obtenido (acortados)."""
        if actual != expected:
            shown = ", ".join(f"{k}={brief(v)}" for k, v in inputs.items())
            self.fail(f"con {shown or 'la entrada dada'}\n  esperado: {brief(expected)}\n  obtenido: {brief(actual)}")

    @contextmanager
    def time_limit(self, seconds: float, what: str = "la operación"):
        """Falla si el bloque tarda más de `seconds` (escalado por GYM_SLOWDOWN)."""
        budget = seconds * SLOWDOWN
        t0 = time.perf_counter()
        yield
        elapsed = time.perf_counter() - t0
        if elapsed > budget:
            self.fail(
                f"Demasiado lento: {what} tardó {elapsed:.2f}s (límite {budget:.2f}s). "
                "Revisa la complejidad esperada del enunciado."
            )

    def _callTestMethod(self, method) -> None:  # unittest estándar: soporte para `async def`
        result = method()
        if inspect.iscoroutine(result):
            if IS_PYODIDE:
                result.close()
                raise RuntimeError("los tests async los ejecuta gym_runner (no unittest directo)")
            asyncio.run(result)
