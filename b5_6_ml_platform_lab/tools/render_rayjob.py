"""Renderiza un JobSpec (YAML/JSON) como RayJob ray.io/v1 para Kueue (solo imprime; no aplica nada).

    python tools/render_rayjob.py examples/job_ray.yaml --job-id job-1 > k8s/40-rayjob-sample.yaml
    python tools/render_rayjob.py examples/job_ray.yaml --job-id job-2 --kwok > k8s/41-rayjob-kwok.yaml
    MLP_TARGET=solutions python tools/render_rayjob.py ...        # con la solución de referencia

``--kwok`` añade un submitterPodTemplate que fija el pod submitter a un nodo KWOK del lab b5_4 (no se ejecuta ni
descarga nada): sirve para observar la admisión de Kueue en kind sin bajar la imagen de Ray a C:.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / "platform"), str(LAB)]

from mlp.kuberay import KubeRayRenderer  # noqa: E402
from mlp.spec import JobSpec  # noqa: E402
from sdk.client import load_spec  # noqa: E402

HEADER = """# GENERADO por tools/render_rayjob.py a partir de examples/job_ray.yaml (no editar a mano; lo comprueba
# tests/test_kuberay.py). RayJob ray.io/v1 (KubeRay v1.8.0) gestionado por Kueue: nace suspendido y Kueue lo
# libera al admitirlo en la LocalQueue del tenant. Aplicar: ver LAB_EXERCISES.md, ejercicio 6.
"""
KWOK_NOTE = """# Variante --kwok: el submitter va a un nodo KWOK (falso) del lab b5_4; nada se ejecuta ni se descarga.
"""


def render(spec_file: str | Path, job_id: str, kwok: bool = False) -> str:
    r = KubeRayRenderer(submitter_pod_template=KubeRayRenderer.kwok_submitter() if kwok else None)
    body = r.to_yaml(r.render_spec(JobSpec(**load_spec(spec_file)), job_id))
    return HEADER + (KWOK_NOTE if kwok else "") + body


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("spec")
    ap.add_argument("--job-id", default="job-1")
    ap.add_argument("--kwok", action="store_true")
    a = ap.parse_args()
    sys.stdout.write(render(a.spec, a.job_id, a.kwok))
