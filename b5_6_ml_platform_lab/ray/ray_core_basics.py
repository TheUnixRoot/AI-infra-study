"""Ray Core en 1 minuto: task, actor, ObjectRef, placement group y reintentos (guía 07, micro-lectura 1).

    python ray/ray_core_basics.py

- task: función sin estado (``@ray.remote``); se reintenta 3 veces por defecto si MUERE el proceso, pero no ante una
  excepción del usuario salvo ``retry_exceptions=True`` (doc "Task Fault Tolerance").
- actor: proceso con estado. ObjectRef: referencia a un resultado en el object store.
- placement group: reserva atómica de bundles (gang). ``STRICT_PACK`` = todos en un nodo.
"""
from __future__ import annotations

import sys


def main() -> int:
    try:
        import ray
        from ray.util.placement_group import placement_group, remove_placement_group
        from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy
    except ImportError:
        print("[SKIP] Ray no está instalado: pip install --no-cache-dir 'ray[train]'. No se ejecuta nada.")
        return 0

    ray.init(num_cpus=4, include_dashboard=False)
    try:
        @ray.remote(num_cpus=1)
        def square(x: int) -> int:
            return x * x

        refs = [square.remote(i) for i in range(4)]          # devuelven ObjectRef al instante
        print("tasks  :", ray.get(refs))

        @ray.remote
        class Counter:
            def __init__(self):
                self.n = 0

            def inc(self) -> int:
                self.n += 1
                return self.n

        c = Counter.remote()
        print("actor  :", ray.get([c.inc.remote() for _ in range(3)]))   # el estado vive en el actor

        attempts = Counter.remote()

        @ray.remote(max_retries=2, retry_exceptions=True)
        def flaky(counter) -> str:
            n = ray.get(counter.inc.remote())
            if n < 3:
                raise RuntimeError(f"fallo transitorio (intento {n})")
            return f"ok en el intento {n}"
        print("retries:", ray.get(flaky.remote(attempts)))

        pg = placement_group([{"CPU": 1}, {"CPU": 1}], strategy="STRICT_PACK")
        ray.get(pg.ready(), timeout=30)                      # o se reservan los 2 bundles, o ninguno
        strat = PlacementGroupSchedulingStrategy(placement_group=pg, placement_group_bundle_index=0)
        print("pg     :", ray.get(square.options(scheduling_strategy=strat).remote(7)), pg.bundle_specs)
        remove_placement_group(pg)
    finally:
        ray.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
