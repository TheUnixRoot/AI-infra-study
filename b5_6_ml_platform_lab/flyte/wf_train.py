"""Workflow de Flyte 1 (flytekit) para el pipeline de entrenamiento.  NO EJECUTADO EN LOCAL.

Por qué no se ejecuta: flytekit arrastra muchas dependencias y un despliegue de Flyte (flytectl demo / sandbox) necesita
Docker y varios GB en el disco del sistema, que en el portátil de referencia está lleno. El código se ha comprobado con
``py_compile`` y los nombres de la API con el código fuente de los wheels ``flytekit==1.16.32`` y
``flytekitplugins-ray==1.16.32`` (descargados con ``pip download --no-deps``, sin instalar):

- ``flytekit.task(cache=Cache(version=...), retries=..., requests=/limits=Resources(cpu, mem, gpu), accelerator=...)``
- ``flytekit.Cache(version, serialize)``; aceleradores en ``flytekit.extras.accelerators`` (``L4``, ``H100``, ``A100``...)
- ``flytekitplugins.ray``: ``RayJobConfig(worker_node_config=[WorkerNodeConfig(group_name, replicas, min_replicas,
  max_replicas, ...)], head_node_config=HeadNodeConfig(...), runtime_env, shutdown_after_job_finishes,
  ttl_seconds_after_finished)``, pasado como ``task_config``.

Para probarlo (en Linux/WSL2 con espacio): ``pip install flytekit flytekitplugins-ray`` y
``pyflyte run flyte/wf_train.py training_pipeline --epochs 3`` (ejecución local de las tasks Python; la task Ray necesita
un clúster con KubeRay y el plugin activado en el backend de Flyte).

Reparto de responsabilidades (guía 07): Flyte orquesta el DAG (datos -> entrenamiento -> evaluación -> registro); Ray o
torchrun hacen el cómputo distribuido DENTRO de un paso; Kueue decide CUÁNDO entra en el clúster.
"""
from __future__ import annotations

from flytekit import Cache, Resources, task, workflow
from flytekit.extras.accelerators import L4

# from flytekitplugins.ray import HeadNodeConfig, RayJobConfig, WorkerNodeConfig   # ver train_ray_task abajo


@task(cache=Cache(version="1.0"), retries=2, requests=Resources(cpu="2", mem="4Gi"))
def prepare_data(n_rows: int) -> int:
    """Paso CPU cacheable: misma (versión de caché, firma, entradas) -> Flyte reutiliza el resultado sin ejecutar.
    Si cambias la LÓGICA sin cambiar la firma, sube ``version`` o recibirás el resultado antiguo."""
    return n_rows


@task(retries=3, requests=Resources(cpu="4", mem="16Gi"), limits=Resources(gpu="1", mem="16Gi"), accelerator=L4)
def train(n_rows: int, epochs: int) -> float:
    """Paso GPU con ``retries=3`` (qué errores consumen ese presupuesto depende de la versión: compruébalo en su doc).
    El contrato de checkpoint + resume sigue siendo del código (como en training/train_ddp.py): Flyte reinicia, no
    reanuda."""
    return 1.0 / (1 + epochs)


@task(cache=Cache(version="1.0"))
def evaluate(loss: float) -> bool:
    return loss < 0.5


# Task distribuida con Ray: Flyte crea un RayJob efímero con KubeRay y lo borra al acabar.
# Se deja comentada para que este fichero importe sin el plugin instalado.
#
# @task(
#     task_config=RayJobConfig(
#         head_node_config=HeadNodeConfig(ray_start_params={"log-color": "True"}),
#         worker_node_config=[WorkerNodeConfig(group_name="gpu-workers", replicas=2, min_replicas=2, max_replicas=2,
#                                              limits=Resources(gpu="1", mem="16Gi"))],
#         runtime_env={"pip": ["torch"]},
#         shutdown_after_job_finishes=True,      # igual que exige Kueue en un RayJob
#         ttl_seconds_after_finished=300,
#     ),
#     retries=1,
# )
# def train_ray_task(epochs: int) -> float:
#     ...  # aquí iría el TorchTrainer de ray/train_ray.py


@workflow
def training_pipeline(n_rows: int = 1024, epochs: int = 3) -> bool:
    data = prepare_data(n_rows=n_rows)
    loss = train(n_rows=data, epochs=epochs)
    return evaluate(loss=loss)


# --- Flyte 2 (SDK ``flyte``, no ``flytekit``): mismo pipeline, esbozo NO verificado contra el SDK -----------------------
# Diferencias (guía 07 y doc de migración de Union/Flyte 2):
#   - No hay @workflow: un "workflow" es una task que llama a otras (Python normal / asyncio).
#   - La configuración (imagen, recursos, plugin Ray como ``plugin_config``) vive en un ``flyte.TaskEnvironment`` común.
#   - LaunchPlan/CronSchedule -> flyte.Trigger/flyte.Cron; map_task -> flyte.map(); ``pyflyte run`` -> ``flyte run``.
#   - retries=N cuenta fallos del USUARIO; la pérdida de nodo o la expropiación spot son reintentos de SISTEMA que no
#     gastan ese presupuesto (la misma clasificación que platform/mlp/failures.py).
