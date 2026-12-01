# B5.6 · Plataforma ML self-service: API, SDK, colas, reintentos y checkpoint/resume

<span class="campus-pill pill-loc">[LOC]</span> **0 €**, sin GPU, CPU y < 1 GB de RAM.
Estado: 🟡 — la parte local (API, SDK, cuota, `LocalExecutor`, DDP con fallo y reanudación, Ray Train) está **ejecutada y
medida** en el portátil de referencia (ver [Resultados](#resultados)); Flyte y los manifiestos de `k8s/` **no** se han
ejecutado (ver [Qué se ejecuta en local](#que-se-ejecuta-en-local)).

## Propósito

Práctica de la asignatura **A5 · Operación y fiabilidad de clústeres GPU** del Curso 1 y del *practicum* de preparación
para un puesto de **Senior AI Platform Engineer** ("entrenamiento e inferencia self-service sobre GPUs compartidas").
Construyes, en pequeño, el plano de control al que un data scientist envía un entrenamiento:

- una **API versionada** (`/v1/jobs`) y un **SDK** con reintentos seguros gracias a la **clave de idempotencia**;
- una **máquina de estados** con cancelación en dos fases, **cuotas por tenant** con préstamo en una cohorte y
  **reintentos según la clase de fallo** (usuario, infraestructura, expropiación);
- un **executor enchufable**: `LocalExecutor` ejecuta de verdad los workers (DDP en CPU) y `KubeRayRenderer` traduce el
  mismo job a un `RayJob` (`ray.io/v1`) encolado en **Kueue**;
- el **contrato checkpoint + resume** que hace que un reintento no tire el trabajo hecho (torchrun y Ray Train).

Teoría: [guía 07 · Ray, Flyte y plataformas ML](https://theunixroot.github.io/AI-infra-study/ai_infra_bootcamp/00_study_guides_mobile/07_ray_flyte_ml_platform/)
(sobre todo las micro-lecturas 4 y 5) y [guía 08 · multi-tenancy, aislamiento y coste](https://theunixroot.github.io/AI-infra-study/ai_infra_bootcamp/00_study_guides_mobile/08_multitenancy_isolation_cost/).
Ejercicios: **[LAB_EXERCISES.md](LAB_EXERCISES.md)**. Fuera de alcance a propósito: autoscaling *serverless* y coste
(OpenCost), que cubre la guía 08 solo como teoría.

## Arquitectura

```text
  data scientist                                 plataforma (este lab)
 +--------------------+   HTTP /v1    +--------------------------------------------------------------+
 | python -m sdk ...  |  Idempotency- | FastAPI (platform/mlp/app.py)                                |
 | MLPClient.submit() |-----Key------>|   POST /v1/jobs  GET /v1/jobs[/{id}]  POST /v1/jobs/{id}:cancel|
 |  reintento+backoff |<--------------|        |                                                      |
 +--------------------+               |        v                                                      |
                                      | Platform (controller.py)                                      |
                                      |   JobStore ---- máquina de estados, idempotencia [ej. 1, 2]   |
                                      |   QuotaManager - cuota nominal + préstamo por tenant          |
                                      |   classify_exit/retry_decision - clase de fallo [ej. 3]       |
                                      |        | launch / stop / on_exit(exit_code)                    |
                                      +--------+------------------------------------------------------+
                         +-----------------------+--------------------------+
                         v                                                  v
        LocalExecutor (se ejecuta en local)                    KubeRayRenderer (solo render) [ej. 6]
        N subprocesos: RANK, WORLD_SIZE, MASTER_*              RayJob ray.io/v1, suspend: true,
        training/train_ddp.py (gloo, CPU)                      kueue.x-k8s.io/queue-name -> LocalQueue
        checkpoint atómico + resume [ej. 4]                    -> Kueue (b5_4 kind) -> KubeRay -> RayCluster
```

Estados (los del gym p36): `PENDING → ADMITTED → RUNNING → SUCCEEDED | FAILED`, con `RUNNING → PENDING` por reintento o
expropiación y `RUNNING → CANCELLING → CANCELLED` al cancelar. La cuota se reserva al admitir (todo el *gang* de golpe) y
se libera cuando los procesos han terminado **de verdad**, no cuando el usuario cancela.

## Qué se ejecuta en local

| Pieza | Ficheros | En local | Notas |
| :--- | :--- | :---: | :--- |
| API + plataforma | `platform/mlp/`, `platform/serve.py` | ✅ | FastAPI + uvicorn; `LocalExecutor` con procesos reales |
| SDK + CLI | `sdk/` | ✅ | `python -m sdk submit job.yaml --wait` |
| DDP con fallo y reanudación | `training/train_ddp.py`, `training/ckpt.py` | ✅ | 2 procesos, gloo, CPU |
| torchrun `--max-restarts` | `training/torchrun_win.py` | ✅ | en Windows hace falta el parche de `win_compat.py` (abajo) |
| Ray Core y Ray Train | `ray/` | ✅ si Ray está instalado | Ray 2.60.1 (rueda `cp311-win_amd64`); solo en `./run.sh --full` |
| Flyte 1 (flytekit) | `flyte/wf_train.py` | ❌ no ejecutado | solo `py_compile`; API comprobada en el wheel 1.16.32 |
| KubeRay + Kueue | `k8s/` | ❌ no ejecutado | manifiestos validados (YAML + tests); requiere el clúster kind de [B5.4](../b5_4_k8s_gpu_lab/README.md) |

## Cómo ejecutar

```bash
cd b5_6_ml_platform_lab
pip install --no-cache-dir fastapi uvicorn httpx pyyaml    # torch ya está en la venv de la raíz
pip install --no-cache-dir "ray[train]"                     # opcional (ejercicio 5)

./run.sh --smoke-test     # < 30 s: tests (solución y plantilla) + e2e DDP real -> ../artifacts/b5_6_smoke.json
./run.sh                  # + torchrun con fallo/limpio + Ray Train (~2-3 min)  -> ../artifacts/b5_6_full.json

# Tests de tu plantilla / de la solución de referencia
python -m unittest discover -s tests -v
MLP_TARGET=solutions python -m unittest discover -s tests -v

# Servidor + SDK (dos terminales). MLP_TARGET=solutions para usar la solución mientras haces los ejercicios.
python platform/serve.py --port 8080                       # jobs en .runs/ (ignorado por git)
python -m sdk submit examples/job_torch_local.yaml --key run-42 --wait
python -m sdk submit examples/job_torch_local.yaml --key run-42      # mismo job (200, Idempotent-Replayed)
python -m sdk list --state RUNNING · python -m sdk cancel job-1 · python -m sdk --tenant team-b get job-1  # 404

# torchrun elástico (Linux/WSL2: torchrun ...; Windows: el envoltorio)
python training/torchrun_win.py --standalone --nproc-per-node=2 --max-restarts=1 \
    training/train_ddp.py --checkpoint-dir .runs/tr --crash-at-step 12 --crash-rank 1 --pg-timeout 5

# RayJob para Kueue (solo imprime)
python tools/render_rayjob.py examples/job_ray.yaml --job-id job-1
```

En Windows usa Git Bash; `run.sh` busca `.venv/Scripts/python.exe` en la raíz (o `PYTHON_BIN`) y, si existe `D:\tmp`,
manda allí los temporales.

### API `/v1`

| Método y ruta | Respuesta |
| :--- | :--- |
| `POST /v1/jobs` (+ `Idempotency-Key`) | `201` nuevo · `200` + `Idempotent-Replayed: true` si es una repetición · `409` misma clave con otro spec · `422` spec inválido o que nunca cabría en la cuota · `403` tenant ajeno |
| `GET /v1/jobs/{id}` · `GET /v1/jobs?tenant=&state=` | estado, intentos, expropiaciones, clase del último fallo, historial |
| `POST /v1/jobs/{id}:cancel` | `202`; idempotente (`RUNNING → CANCELLING → CANCELLED`). Método personalizado con `:` al estilo de [AIP-136](https://google.aip.dev/136) |
| `GET /v1/jobs/{id}/manifest` | el `RayJob` que se enviaría al clúster (solo `framework: ray`) |

El [borrador IETF `Idempotency-Key`](https://datatracker.ietf.org/doc/draft-ietf-httpapi-idempotency-key-header/) propone
**422** para "misma clave, otro cuerpo" y **409** para "la original sigue en curso"; aquí se usa **409** para el primer
caso (como el gym p36). Es una decisión de diseño: documéntala y haz que el SDK **no** reintente un 409/422. La cabecera
`X-Tenant` simula la identidad que pondría el gateway: con ella solo se ven y cancelan los jobs propios (404, no 403, para
no revelar que existen).

### Contrato de fallos (diseño propio)

| Señal | Clase | Acción |
| :--- | :--- | :--- |
| exit 0 | — | `SUCCEEDED` |
| exit 75 (`EX_TEMPFAIL` de [sysexits.h](https://man7.org/linux/man-pages/man3/sysexits.h.3head.html): "temp failure; user is invited to retry") | infraestructura | reintento (gasta 1 de `max_retries`) |
| SIGKILL/SIGBUS (`-9`/`137`, `-7`/`135`), proceso o nodo desaparecido | infraestructura | reintento |
| SIGTERM (`-15`/`143`), `PreemptionByScheduler`, `EvictionByEvictionAPI`, `Evicted`/`Preempted` de Kueue | expropiación | reencolar **sin** gastar reintento |
| `DeletionByTaintManager`, `DeletionByPodGC`, `TerminationByKubelet` | infraestructura | reintento |
| `OOMKilled`, cualquier otro exit ≠ 0 | usuario | `FAILED` sin reintento |

Los *reasons* de pod son los de la condición [`DisruptionTarget`](https://kubernetes.io/docs/concepts/workloads/pods/disruptions/)
(estable desde Kubernetes 1.31); la página avisa de que otras disrupciones (p. ej. superar los límites del contenedor) no
la reciben porque "se repetirían al reintentar". El de Kueue es la condición `Evicted` con reason `Preempted` del
Workload ([Preemption](https://kueue.sigs.k8s.io/docs/concepts/preemption/)). Mismo patrón que `podFailurePolicy` en un
Job de Kubernetes, que Flyte 2 (reintentos de usuario frente a sistema) y que Ray (las excepciones no se reintentan por
defecto).

## Notas de Windows (comprobadas en el portátil de referencia)

- **`TCPStore` sin libuv.** Desde PyTorch 2.4 el servidor de `TCPStore` usa libuv por defecto y la salida documentada es
  `USE_LIBUV=0` ([tutorial](https://docs.pytorch.org/tutorials/intermediate/TCPStore_libuv_backend.html)). Con torch
  2.14.1 en Windows: procesos lanzados a mano con `env://` (lo que hace el `LocalExecutor`) **funcionan** sin tocar nada;
  `torchrun` **falla aun con `USE_LIBUV=0`** (`DistStoreError: use_libuv was requested but PyTorch was built without
  libuv support`), porque los rendezvous `c10d`/`static` y el cliente del *agent store* crean `TCPStore` sin pasar
  `use_libuv`. `training/win_compat.py` fuerza `use_libuv=False` (solo en `win32`) y `training/torchrun_win.py` es
  `torchrun` con ese parche. En Linux/WSL2 usa `torchrun` sin más.
- **Reinicio lento de torchrun.** Cuando muere un rank, el agente manda `CTRL_C_EVENT` al superviviente, que está
  bloqueado dentro de una colectiva gloo y no lo atiende; el agente espera 30 s + 30 s antes de abandonarlo (≈ 98 s en
  total en la primera prueba). Con `--pg-timeout 5` (timeout de `init_process_group`) la colectiva falla en 5 s y el
  reinicio completo baja a ≈ 40 s. El `LocalExecutor` no tiene este problema: aplica semántica de *gang* y termina a los
  demás workers en cuanto uno falla.
- **Reinicio de torchrun colgado (intermitente).** En una de las ejecuciones de `./run.sh --full` el grupo reiniciado
  (`attempt_1`) no llegó a arrancar y torchrun se quedó esperando indefinidamente; repetido a mano con los mismos
  argumentos terminó bien en 40 s. No se ha aislado la causa. Por eso `tools/smoke.py` lanza torchrun con un plazo
  (150 s), mata el árbol de procesos si vence (`taskkill /T`; los workers huérfanos dejan colgado un
  `subprocess.run(capture_output=True)`), repite una vez y lo anota en el artefacto (`previous_timeouts`).
- **Temporales.** Git Bash ya define `TMP` con el temporal de Windows (en `C:`); `run.sh` lo redirige a `D:\tmp\bootcamp`
  si existe `D:\tmp` y `TMP` apunta a `C:`. Sin esto, `tempfile`, los logs de torchelastic y la sesión de Ray acaban en
  `C:\Users\<usuario>\AppData\Local\Temp`.
- **Ray en Windows.** Ray Train recupera bien un fallo lanzado como excepción en un worker. En cambio, matar el proceso
  del worker (`os._exit`, opción `--crash-mode exit`) tumbó el `raylet`: el detalle de salida del proceso no era UTF-8
  válido (probablemente el mensaje de Windows en español) y el raylet abortó al serializarlo. Ray crea además
  `~/.ray/auth_token` (64 bytes) en el perfil del usuario; la sesión de Ray (`<TMP>/ray`) sigue a `TMP`.

## Resultados

Medido el **2026-11-30** en el portátil de referencia (Windows 10, Python 3.11.0, torch 2.14.1+cu126 en CPU,
pydantic 2.14.4, fastapi 0.165.0, httpx 0.29.0, Ray 2.60.1). Artefactos: [`../artifacts/b5_6_smoke.json`](../artifacts/b5_6_smoke.json)
y [`../artifacts/b5_6_full.json`](../artifacts/b5_6_full.json).

| Prueba | Resultado |
| :--- | :--- |
| `./run.sh --smoke-test` | **OK en 22,3 s** (37 `.py` compilados, 9 YAML) |
| Tests contra la solución | **60/60** en 22,0 s (incluye el e2e real) |
| Tests contra la plantilla | 18 tests en verde (no son ejercicio) y **55 fallos, todos `NotImplementedError`** |
| e2e `LocalExecutor` (2 workers gloo, 30 pasos, checkpoint cada 5) | fallo `exit 75` del rank 1 en el paso 12 → clase *infra* → intento 2 reanuda desde el **paso 10** → `SUCCEEDED`, `attempt=2`; loss 6,716 → 0,547; 14,4 s |
| torchrun `--max-restarts=1` (mismo fallo) | reinicio `TORCHELASTIC_RESTART_COUNT=1`, reanuda desde el paso 10; 40,8 s |
| torchrun sin fallo (referencia) | 24,4 s; **pérdidas paso a paso idénticas** a la ejecución con fallo (`resume_reproduces_clean_run: true`) |
| Ray Train `TorchTrainer` (2 workers CPU, `FailureConfig(max_failures=1)`) | excepción en el rank 1 en la época 3 → nuevo grupo que **arranca en la época 3** desde el checkpoint → termina la época 5 (loss 0,126); 56,5 s |
| Ray Train, mismo fallo con `max_failures=0` (a mano, no en el artefacto) | `WorkerGroupError`, `ok: false`, código de salida 1; 32,6 s |
| Ray Core (`ray/ray_core_basics.py`, a mano) | tasks, actor, task con `retry_exceptions=True` que acierta en el intento 3, placement group `STRICT_PACK` de 2 bundles |
| API + SDK en vivo (uvicorn) | submit 201 → repetición 200 `Idempotent-Replayed: true` → otro spec con la misma clave 409 → `wait` `SUCCEEDED` en 2 intentos; cancelación `CANCELLING → CANCELLED`; `X-Tenant: team-b` → 404 |

La pérdida baja de forma ruidosa (es un MLP mínimo con datos sintéticos y *momentum*); lo que se mide es el ciclo de vida,
no la calidad del modelo.

## Cómo encaja con el puesto

| Lo que pide el puesto | Dónde se practica |
| :--- | :--- |
| APIs/SDKs para enviar cargas | `platform/mlp/app.py`, `sdk/`; ejercicios 1 y 2 |
| Orquestación con Flyte/Ray | `ray/` (ejercicio 5), `flyte/wf_train.py` (Flyte 1 + notas de Flyte 2) |
| Planificación, colas y cuotas en Kubernetes GPU | `quota.py`, `k8s/` (Kueue: ClusterQueue/LocalQueue por tenant), ejercicio 6, [B5.4](../b5_4_k8s_gpu_lab/README.md) |
| Ciclo de vida: checkpointing, reintentos, recuperación, cancelación | `store.py`, `failures.py`, `training/`; ejercicios 2, 3 y 4 |
| Monitorización | historial de estados y clase de fallo por job (API); métricas GPU en [B5.4](../b5_4_k8s_gpu_lab/README.md) |
| Aislamiento multi-tenant | cuota por tenant, `X-Tenant`, namespace + LocalQueue por equipo; [guía 08](https://theunixroot.github.io/AI-infra-study/ai_infra_bootcamp/00_study_guides_mobile/08_multitenancy_isolation_cost/) |

## Relación con el resto del bootcamp

- Coding Gym ([uso local](../ai_infra_bootcamp/01_coding_gym/README.md)): **p36** ciclo de vida de un job (misma máquina
  de estados), **p37** Dominant Resource Fairness, **p38** admisión por cohortes con préstamo y *reclaim* (versión
  completa de `quota.py`), **p34** DAG de jobs y **p35** retry con backoff (el del SDK).
- Labs: [B5.4 · Kubernetes GPU con Kueue y KWOK](../b5_4_k8s_gpu_lab/README.md) (el clúster del ejercicio 6) ·
  [B5.5 · Slurm](../b5_5_slurm_lab/README.md) (mismo patrón de checkpoint atómico con `--requeue`).
- System design: [SD-05 · plataforma self-service de entrenamiento](https://theunixroot.github.io/AI-infra-study/ai_infra_bootcamp/07_system_design_nebius/sd_05_self_service_training_platform/).
- Soluciones de referencia (🔒): `ai_infra_bootcamp/99_solutions_locked/platform/` (no se publica en la web).

## Fuentes

- PyTorch: [torchrun (2.15)](https://docs.pytorch.org/docs/2.15/elastic/run.html) · [Libuv TCPStore backend](https://docs.pytorch.org/tutorials/intermediate/TCPStore_libuv_backend.html)
- Ray: [Train fault tolerance](https://docs.ray.io/en/latest/train/user-guides/fault-tolerance.html) (`FailureConfig`, `get_checkpoint`, `storage_path` + `name`; Train V2 desde Ray 2.43) · [Ray Train con PyTorch](https://docs.ray.io/en/latest/train/getting-started-pytorch.html) · [Task fault tolerance](https://docs.ray.io/en/latest/ray-core/fault_tolerance/tasks.html) · [Placement groups](https://docs.ray.io/en/latest/ray-core/scheduling/placement-group.html) · [PyPI ray](https://pypi.org/project/ray/) (2.60.1, rueda `cp311-win_amd64`)
- KubeRay: [RayJob quickstart](https://docs.ray.io/en/latest/cluster/kubernetes/getting-started/rayjob-quick-start.html) · [instalación del operador](https://docs.ray.io/en/latest/cluster/kubernetes/getting-started/kuberay-operator-installation.html) · [releases](https://github.com/ray-project/kuberay/releases) (v1.8.0, *Latest*) · [`validation.go` v1.8.0](https://github.com/ray-project/kuberay/blob/v1.8.0/ray-operator/controllers/ray/utils/validation.go) y [`constant.go`](https://github.com/ray-project/kuberay/blob/v1.8.0/ray-operator/controllers/ray/utils/constant.go) (nombre ≤ 47, `suspend` ⇒ `shutdownAfterJobFinishes`)
- Kueue: [Run a RayJob](https://kueue.sigs.k8s.io/docs/tasks/run/rayjobs/) · [WorkloadPriorityClass](https://kueue.sigs.k8s.io/docs/concepts/workload_priority_class/) · [Preemption](https://kueue.sigs.k8s.io/docs/concepts/preemption/) · [ClusterQueue](https://kueue.sigs.k8s.io/docs/concepts/cluster_queue/) · [release v0.21.0](https://github.com/kubernetes-sigs/kueue/releases/tag/v0.21.0) (su `manifests.yaml` trae `ray.io/rayjob` activado)
- Flyte: [caching v1](https://www.union.ai/docs/v1/flyte/user-guide/core-concepts/caching/) · [task resources v1](https://www.union.ai/docs/v1/flyte/user-guide/core-concepts/tasks/task-hardware-environment/customizing-task-resources/) · [plugin Ray v1](https://www.union.ai/docs/v1/flyte/api-reference/plugins/ray/flytekitplugins.ray.task/) · [migración a Flyte 2](https://www.union.ai/docs/v2/flyte/user-guide/migration/flyte-2/overview.md) · [PyPI flytekit](https://pypi.org/project/flytekit/)
- Kubernetes: [Pod disruption conditions](https://kubernetes.io/docs/concepts/workloads/pods/disruptions/) · [Job y podFailurePolicy](https://kubernetes.io/docs/concepts/workloads/controllers/job/)
- API: [IETF Idempotency-Key (draft)](https://datatracker.ietf.org/doc/draft-ietf-httpapi-idempotency-key-header/) · [AIP-136 custom methods](https://google.aip.dev/136) · [sysexits.h](https://man7.org/linux/man-pages/man3/sysexits.h.3head.html)
