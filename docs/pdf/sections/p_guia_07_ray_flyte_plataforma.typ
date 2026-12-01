#import "../theme.typ": *

= 07 · Ray, Flyte y plataformas ML self-service

*Cómo usar esta guía.* 5 micro-lecturas de ≈15 min (≈75 min). Responde a la ronda típica de un puesto de *AI Platform
Engineer*: "diseña una plataforma self-service para que cualquier equipo lance entrenamiento distribuido e inferencia batch
sobre GPUs compartidas". Versiones consultadas el *2026-11-30*: *KubeRay v1.8.0* (26-11-2026; campos de `RayJob` según la doc
_latest_ de KubeRay), *Kueue v0.21.0*, *Ray 2.60.1*, *PyTorch 2.15*, *flytekit 1.16.32* (Flyte 1) y SDK *`flyte` 2.15.0*
(Flyte 2, GA). Los nombres de API cambian rápido: revísalos antes de una entrevista. Los ejemplos de _job spec_ y de estados son
diseño propio, _ilustrativos_. No se repite lo que ya cubre la #web-link("ai_infra_bootcamp/00_study_guides_mobile/04_k8s_and_slurm_for_ai.md")[guía 04] (MIG, cohortes de Kueue,
DRA, tamaño de checkpoints); autoscaling serverless (Knative/KEDA) queda fuera a propósito.

== Micro-lectura 1 · Ray: el modelo de programación (≈15 min)

=== Cuatro primitivas

```text
 @ray.remote def f()  -> task  (sin estado)
 @ray.remote class A  -> actor (con estado)
 f.remote() -> ObjectRef -> object store
 placement_group([...]) -> reserva atómica
```

- *Task*: función que Ray ejecuta de forma asíncrona en otro proceso _worker_; declara CPU, GPU o recursos propios
  (#link("https://docs.ray.io/en/latest/ray-core/key-concepts.html")[Key concepts]).
- *Actor*: "un worker con estado (o un servicio)": la clase vive en un proceso dedicado y sus métodos se invocan en remoto.
- *Objects*: los resultados viven en un *object store de memoria compartida, uno por nodo*; se referencian con `ObjectRef` y
  pueden estar en uno o varios nodos, con independencia de quién tenga la referencia (misma página).
- *Placement group*: reserva *atómica* de _bundles_ de recursos en varios nodos (gang scheduling); si un bundle no cabe, no se
  reserva nada. Estrategias: `PACK` (defecto, mejor esfuerzo en un nodo), `STRICT_PACK`, `SPREAD`, `STRICT_SPREAD`
  (#link("https://docs.ray.io/en/latest/ray-core/scheduling/placement-group.html")[Placement groups]).

=== Recursos lógicos y GPU fraccionaria

Ray planifica con *contadores lógicos*, no con el uso real. `@ray.remote(num_gpus=0.5)` permite meter dos tasks en una GPU, pero
*Ray no aísla la memoria*: "es responsabilidad del usuario" que cada task no use más de su parte; Ray solo fija
`CUDA_VISIBLE_DEVICES` (#link("https://docs.ray.io/en/latest/ray-core/scheduling/accelerators.html")[Accelerators]).

#admonicion("warning", [GPU fraccionaria de Ray ≠ aislamiento])[
  `num_gpus=0.5` es un acuerdo de caballeros. Si el tenant no es de confianza o hay SLA, la partición debe venir de abajo
  (MIG, #web-link("ai_infra_bootcamp/00_study_guides_mobile/04_k8s_and_slurm_for_ai.md")[guía 04]) o de MPS (#web-link("ai_infra_bootcamp/00_study_guides_mobile/08_multitenancy_isolation_cost.md")[guía 08]).
]
*Tolerancia a fallos básica.* Las tasks se reintentan *3 veces por defecto* si muere el proceso o el nodo, pero *no* ante excepciones del código de usuario
salvo `retry_exceptions=True` (#link("https://docs.ray.io/en/latest/ray-core/fault_tolerance/tasks.html")[Task fault tolerance]). Esa
distinción "fallo de infraestructura vs fallo de usuario" reaparece en la micro-lectura 5.

=== Librerías

#styled-table(
  columns: (0.6fr, 1.8fr),
  headers: ([Librería], [Para qué (#link("https://docs.ray.io/en/latest/ray-overview/index.html")[overview])]),
  rows: (
    ([Ray Data], [carga y transformación distribuida]),
    ([Ray Train], [entrenamiento multi-nodo con fault tolerance]),
    ([Ray Tune], [búsqueda de hiperparámetros]),
    ([Ray Serve], [serving programable]),
  ),
)

*Cuándo Ray:* pipelines Python heterogéneos (CPU para preprocesado + GPU para modelo), inferencia batch con Ray Data,
HPO con Tune y RL. *Cuándo no:* un `torchrun` puro de N nodos sin fases CPU no necesita Ray; un JobSet/TrainJob basta.

=== Autoevaluación

#pregunta([¿Qué diferencia hay entre una task y un actor, y cuándo usarías cada uno?])[
  La task es una función sin estado: ideal para _map_ de datos o pasos independientes, se reintenta sin problema. El actor
  mantiene estado en un proceso dedicado: un modelo cargado en GPU que sirve muchas peticiones, un _parameter server_ o un
  contador. Cargar el modelo una vez en un actor evita pagar la carga en cada task.
]
#pregunta([Un usuario pide `num_gpus=0.25` para 4 tareas y una hace OOM a las otras. ¿Bug de Ray?])[
  No. Ray reparte recursos lógicos y solo fija `CUDA_VISIBLE_DEVICES`; la doc deja al usuario limitar la memoria. Para
  aislamiento real: MIG o MPS con límites, o limitar la memoria en el framework (p. ej. la fracción de memoria de PyTorch).
]
#pregunta([¿Para qué sirve un placement group en entrenamiento distribuido?])[
  Para reservar de forma atómica los bundles de todos los workers (p. ej. 4 × {GPU: 8}) antes de arrancar: o caben todos o
  no se reserva nada. Evita el entrenamiento a medio arrancar. `STRICT_SPREAD` fuerza un worker por nodo; `PACK` prioriza
  localidad.
]

== Micro-lectura 2 · KubeRay y Kueue (≈15 min)

#styled-table(
  columns: (0.6fr, 1.8fr),
  headers: ([CRD], [Qué es (#link("https://docs.ray.io/en/latest/cluster/kubernetes/getting-started.html")[KubeRay])]),
  rows: (
    ([`RayCluster`], [clúster Ray gestionado (crear, escalar, borrar)]),
    ([`RayJob`], [crea un RayCluster, envía el job y puede borrarlo al acabar]),
    ([`RayService`], [RayCluster + Ray Serve, upgrades sin caída y HA]),
  ),
)

=== Campos clave de `RayJob`

Según el #link("https://docs.ray.io/en/latest/cluster/kubernetes/getting-started/rayjob-quick-start.html")[RayJob quickstart]:

#styled-table(
  columns: (0.9fr, 1.7fr, 0.6fr),
  headers: ([Campo], [Significado], [Defecto]),
  rows: (
    ([`entrypoint`], [comando que ejecuta `ray job submit`], [—]),
    ([`rayClusterSpec`], [clúster efímero a crear], [—]),
    ([`clusterSelector`], [usar un RayCluster existente], [—]),
    ([`submissionMode`], [cómo se envía el job], [`K8sJobMode`]),
    ([`shutdownAfterJobFinishes`], [borrar el clúster al terminar], [`false`]),
    ([`ttlSecondsAfterFinished`], [espera antes de borrarlo], [`0`]),
    ([`backoffLimit`], [reintentos del RayJob (cada uno, clúster nuevo)], [`0`]),
    ([`activeDeadlineSeconds`], [plazo; si vence, `DeadlineExceeded`], [—]),
    ([`suspend`], [`true` borra clúster y submitter], [—]),
  ),
)

- `submissionMode` admite `K8sJobMode` (un Job de Kubernetes ejecuta `ray job submit --submission-id ...`), `HTTPMode`,
  `InteractiveMode` y `SidecarMode`.
- `ttlSecondsAfterFinished` solo aplica con `shutdownAfterJobFinishes: true`. El submitter (Job de K8s) tiene su propio
  `backoffLimit` (2 por defecto), distinto del del RayJob.
- `runtimeEnvYAML` declara dependencias (pip, variables) del job. Hay una política de borrado (`deletionStrategy`) tras el feature
  gate `RayJobDeletionPolicy`, con estado alpha/beta según versión: compruébalo antes de usarla.

```yaml
apiVersion: ray.io/v1
kind: RayJob
metadata:
  name: train-llm-7b            # nombre ilustrativo
  labels:
    kueue.x-k8s.io/queue-name: team-a
spec:
  entrypoint: python train.py
  shutdownAfterJobFinishes: true
  ttlSecondsAfterFinished: 300
  backoffLimit: 1
  rayClusterSpec: { ... }       # head + workerGroupSpecs
```

=== Autoscaler de KubeRay

Con `enableInTreeAutoscaling: true` el operador añade un *sidecar autoscaler* al pod head; escala por *peticiones lógicas de
recursos*, no por utilización, entre `minReplicas` y `maxReplicas` de cada worker group, y elimina workers ociosos tras
`idleTimeoutSeconds` (60 s por defecto). Autoscaler v2 se activa con `autoscalerOptions.version: v2` (KubeRay ≥ 1.4)
(#link("https://docs.ray.io/en/latest/cluster/kubernetes/user-guides/configuring-autoscaling.html")[autoscaling]).

=== Kueue + RayJob / RayCluster

- La etiqueta `kueue.x-k8s.io/queue-name` elige la *LocalQueue*; Kueue gestiona `spec.suspend` y lo pone a `false` al admitir
  (#link("https://kueue.sigs.k8s.io/docs/tasks/run/rayjobs/")[RayJob en Kueue], #link("https://kueue.sigs.k8s.io/docs/tasks/run/rayclusters/")[RayCluster en Kueue]).
- Las peticiones del head y de los worker groups van en *un mismo Workload* de Kueue (máximo 18 PodSets → *17*
  `workerGroupSpecs`): la cuota se evalúa para el conjunto, no pod a pod.
- Un RayJob gestionado por Kueue *no puede usar un RayCluster existente* y necesita `shutdownAfterJobFinishes: true`.
- Un `RayCluster` encolado *retiene su cuota mientras exista*: bórralo cuando no se use.
- Autoscaling con Kueue: feature gate `ElasticJobsViaWorkloadSlices`, anotación `kueue.x-k8s.io/elastic-job: "true"` y
  `enableInTreeAutoscaling: true`; cada escalado es un _slice_ que se admite por separado (puede quedar parcialmente admitido).

```text
 usuario -> RayJob (suspend, queue-name)
 Kueue: ¿cuota en ClusterQueue?
   no -> Pending en cola
   sí -> suspend=false
 KubeRay -> RayCluster -> submitter
 fin -> borra clúster -> libera cuota
```

=== Autoevaluación

#pregunta([¿RayJob o RayCluster para una plataforma multi-tenant de entrenamiento?])[
  RayJob: clúster efímero por job, se borra al terminar (`shutdownAfterJobFinishes`) y la cuota vuelve a la cola. Un
  RayCluster de larga vida retiene cuota y GPUs aunque esté ocioso; tiene sentido para notebooks interactivos con un TTL o
  para RayService en serving.
]
#pregunta([¿Qué diferencia hay entre `backoffLimit` del RayJob y el del submitter?])[
  El del RayJob (defecto 0) reintenta el job completo creando un *RayCluster nuevo* cada vez. El del submitter (defecto 2) es
  el del Job de Kubernetes que ejecuta `ray job submit`: cubre fallos del propio envío, no del entrenamiento.
]
#pregunta([¿Por qué Kueue exige `shutdownAfterJobFinishes: true`?])[
  Porque la cuota se libera cuando desaparecen los pods. Si el RayCluster sobreviviera al job, la ClusterQueue contaría como
  ocupadas GPUs que nadie usa.
]
#pregunta([El autoscaler de Ray no escala aunque las GPUs están al 100 %. ¿Por qué?])[
  Escala por peticiones lógicas pendientes (tasks/actors/placement groups que no caben), no por utilización. Si no hay
  demanda lógica sin satisfacer, no añade nodos. Con Kueue, además, cada escalado necesita cuota admitida.
]

== Micro-lectura 3 · Flyte: workflows tipados para ML (≈15 min)

=== Flyte 1 (flytekit) en cuatro conceptos

- *Task*: unidad que corre en su propio contenedor; *workflow*: DAG de tasks; *launch plan*: punto de entrada
  parametrizado/programado de un workflow.
- *Tipado fuerte*: entradas y salidas tipadas; Flyte serializa y versiona los datos entre tasks.
- *Caché*: el resultado se reutiliza si coincide la clave = *project + domain + versión de caché + firma (nombre, tipos de
  entrada/salida) + valores de entrada*; cambiar la versión invalida la caché. `serialize` evita ejecutar dos veces en paralelo la
  misma task cacheable (#link("https://www.union.ai/docs/v1/flyte/user-guide/core-concepts/caching/")[caching]).
- *Recursos*: `requests=` y `limits=` con `Resources(cpu, mem, gpu, ephemeral_storage)` y `accelerator=` para el tipo de GPU.
  Las GPUs van en `limits` (si también en `requests`, iguales)
  (#link("https://www.union.ai/docs/v1/flyte/user-guide/core-concepts/tasks/task-hardware-environment/customizing-task-resources/")[task resources]).

```python
# flytekit (Flyte 1), ilustrativo
@task(cache=Cache(version="1.0"), retries=2,
      limits=Resources(gpu="1", mem="32Gi"),
      accelerator=A100)
def finetune(data: FlyteFile) -> FlyteFile: ...
```

#admonicion("warning", [Comprueba la firma de caché de tu versión])[
  La doc v1 actual usa `cache=True` o un objeto `Cache(version=..., serialize=...)`; en código antiguo verás `cache_version=` y
  `cache_serialize=`. Di en la entrevista qué forma usa tu versión de flytekit.
]
=== Flyte 2: qué cambia

La doc v1 está marcada como _deprecated_ y el SDK pasa de `flytekit` a *`flyte`*
(#link("https://www.union.ai/docs/v2/flyte/user-guide/migration/flyte-2/overview.md")[migración]):

#styled-table(
  columns: (0.7fr, 1.3fr),
  headers: ([Flyte 1], [Flyte 2]),
  rows: (
    ([`@workflow` + `@task`], [solo tasks; un "workflow" es una task que llama a otras]),
    ([config por decorador], [`flyte.TaskEnvironment` compartido]),
    ([`LaunchPlan`, `CronSchedule`], [`flyte.Trigger`, `flyte.Cron`]),
    ([`map_task()`, `@dynamic`], [`flyte.map()`, Python normal / `asyncio`]),
    ([`pyflyte`], [`flyte run`]),
  ),
)

*Reintentos en Flyte 2* (#link("https://www.union.ai/docs/v2/flyte/user-guide/tasks/task-configuration/retries-and-timeouts.md")[retries]):
`retries=N` cubre fallos *del usuario* (excepciones, salida ≠ 0, timeouts); la pérdida de nodo o la expropiación _spot_ son
*reintentos de sistema que no gastan* ese presupuesto; `flyte.errors.NonRecoverableError` falla sin reintentar. Timeouts:
`max_runtime` y `max_queued_time` por intento y `deadline` total (el backend open source *no aplica* `max_queued_time`).

=== Multi-tenancy en Flyte

*Project* (agrupa tasks, triggers y ejecuciones) × *domain* (`development`, `staging`, `production`, predefinidos). Datos, caché
y ejecuciones se aíslan *por par project-domain*
(#link("https://www.union.ai/docs/v2/flyte/user-guide/get-started/core-concepts/projects-and-domains.md")[projects and domains]). En
Kubernetes, la doc de despliegue de Union (superconjunto comercial de Flyte) mapea cada par a un namespace con la plantilla por
defecto `{{ project }}-{{ domain }}`
(#link("https://www.union.ai/docs/v2/union/deployment/selfmanaged/configuration/namespace-mapping/")[namespace mapping]); comprueba la
plantilla de tu instalación. En ese namespace cuelgas ResourceQuota, RBAC y la LocalQueue de Kueue
(#web-link("ai_infra_bootcamp/00_study_guides_mobile/08_multitenancy_isolation_cost.md")[guía 08]).

=== Flyte + Ray

Plugin Ray: la task se ejecuta en un *clúster Ray efímero que Flyte crea con KubeRay* y destruye al acabar
(#link("https://www.union.ai/docs/v2/flyte/integrations/ray/")[Ray en Flyte 2]). `RayJobConfig(worker_node_config=[WorkerNodeConfig( group_name, replicas, min_replicas, max_replicas)], head_node_config, enable_autoscaling, runtime_env, shutdown_after_job_finishes, ttl_seconds_after_finished)` en `flytekitplugins.ray` (Flyte 1,
#link("https://www.union.ai/docs/v1/flyte/api-reference/plugins/ray/flytekitplugins.ray.task/")[API]); en Flyte 2 se importa de
`flyteplugins.ray` y se pasa como `plugin_config` del `TaskEnvironment`.

=== ¿Flyte, Airflow, Kubeflow Pipelines o Ray?

#styled-table(
  columns: (0.7fr, 1.4fr, 0.9fr),
  headers: ([Herramienta], [Fuerte en], [Débil en]),
  rows: (
    ([Flyte], [DAG ML tipado, caché, K8s nativo], [otra pieza que operar]),
    ([Airflow], [ETL, cron, conectores], [datos tipados, GPUs]),
    ([Kubeflow Pipelines], [DAG en K8s, ecosistema Kubeflow], [ergonomía Python]),
    ([Ray], [cómputo distribuido dentro de un paso], [no es orquestador de DAGs]),
  ),
)

Respuesta Senior: *no son excluyentes*. Flyte (o equivalente) orquesta el pipeline (datos → entrenamiento → evaluación →
registro); Ray o `torchrun` hacen el cómputo distribuido *dentro* de un paso; Kueue decide *cuándo* entra en el clúster.

=== Autoevaluación

#pregunta([¿Qué forma la clave de caché de Flyte y qué riesgo tiene?])[
  Project, domain, versión de caché, firma de la task y valores de entrada. Riesgo: cambias el *código* sin cambiar la firma
  ni la versión y Flyte devuelve el resultado antiguo. Regla: subir la versión de caché en cada cambio de lógica.
]
#pregunta([En Flyte 2, un nodo spot desaparece a mitad de una task con `retries=2`. ¿Cuántos reintentos quedan?])[
  Siguen 2: la pérdida de nodo o la expropiación es un reintento de sistema y no gasta el presupuesto de usuario (sí cuenta
  contra `deadline`). Solo los fallos del código consumen `retries`.
]
#pregunta([¿Cómo darías aislamiento por equipo en Flyte sobre Kubernetes?])[
  Un project por equipo; cada par project-domain cae en su namespace (por defecto `{project}-{domain}`), donde aplicas ResourceQuota,
  RBAC, NetworkPolicy y una LocalQueue de Kueue apuntando a la ClusterQueue del equipo. Caché y datos ya están separados por
  project-domain.
]

== Micro-lectura 4 · Entrenamiento distribuido en la práctica (≈15 min)

=== `torchrun` y elasticidad

(#link("https://docs.pytorch.org/docs/2.15/elastic/run.html")[torchrun, PyTorch 2.15])

```text
torchrun --nnodes=2:4 --nproc-per-node=8 \
  --max-restarts=3 \
  --rdzv-backend=c10d \
  --rdzv-endpoint=$HOST:29400 \
  --rdzv-id=$JOB_ID train.py
```

- `--nnodes=MIN:MAX`: elástico; `1:4` "tolera hasta 3 cambios de membresía o fallos". Un valor fijo = tamaño fijo.
- `--rdzv-backend=c10d` es el recomendado; `--rdzv-endpoint` en `host:port` (puerto 29400 por defecto); `--rdzv-id` identifica el
  grupo de workers del job y debe ser el mismo en todos los nodos.
- Variables por worker: `LOCAL_RANK`, `RANK`, `WORLD_SIZE`, `TORCHELASTIC_RESTART_COUNT`.

*Qué pasa cuando muere un nodo:* si fallan $k <= n$ workers, *se paran y reinician todos* (hasta `max_restarts`); si entra o
sale un nodo, se forma un _WorkerGroup_ nuevo con *nuevos `RANK` y `WORLD_SIZE`*. La doc avisa: los supervivientes se matan de
inmediato, "asegúrate de hacer checkpoint", `RANK` *no es estable* y no hay que fijar `WORLD_SIZE` en el código. Secuencia:
muere un nodo → torchrun mata todos los workers → rendezvous c10d → nuevos ranks → `train.py` carga el último checkpoint.

=== DDP vs FSDP2

- *DDP*: réplica completa por GPU + AllReduce de gradientes; escala throughput, no memoria
  (#web-link("ai_infra_bootcamp/00_study_guides_mobile/02_distributed_and_nccl.md")[guía 02]).
- *FSDP2* (`fully_shard`): parámetros como `DTensor` partidos en la dimensión 0; se aplica *de abajo arriba* (capas y luego la
  raíz); `reshard_after_forward=None` → `True` en submódulos, `False` en la raíz. No soporta directamente _full state dicts_: se
  usa DTensor o *Distributed Checkpoint* (#link("https://docs.pytorch.org/docs/2.15/distributed.fsdp.fully_shard.html")[fully\_shard]).

=== El contrato checkpoint + resume (lo que la plataforma exige)

1. Al arrancar: si hay checkpoint, cargarlo (pesos, optimizador, _scheduler_, paso, estado del _dataloader_ y RNG).
2. Guardar cada $tau$ (intervalo de Young, #web-link("ai_infra_bootcamp/00_study_guides_mobile/04_k8s_and_slurm_for_ai.md")[guía 04]) en almacenamiento compartido, no en disco del
   pod.
3. Escritura *atómica*: escribir en `step_N.tmp` y renombrar/marcar "completo" al final; al reanudar, ignorar los incompletos.
4. No depender de `RANK` ni `WORLD_SIZE` fijos; con DCP se puede *re-particionar* a otra topología.
5. Ser *idempotente*: reanudar dos veces desde el mismo checkpoint da el mismo resultado.

=== Ray Train

(#link("https://docs.ray.io/en/latest/train/getting-started-pytorch.html")[PyTorch con Ray Train],
#link("https://docs.ray.io/en/latest/train/user-guides/fault-tolerance.html")[fault tolerance])

```python
trainer = TorchTrainer(
  train_func,
  scaling_config=ScalingConfig(num_workers=16, use_gpu=True),
  run_config=RunConfig(
    storage_path="s3://bucket/runs",  # ilustrativo
    name="llm-7b-run-42",
    failure_config=FailureConfig(max_failures=3)))
```

- `prepare_model` mueve el modelo al dispositivo y lo envuelve en DDP; `ray.train.report(metrics, checkpoint=Checkpoint.from_directory(dir))` registra métricas y checkpoint.
- `FailureConfig(max_failures=0)` es el *defecto* (sin tolerancia); `-1` = ilimitado. Ante un fallo se apagan *todos* los
  workers, se añaden nodos si hace falta y `ray.train.get_checkpoint()` devuelve el último checkpoint: si `train_func` no lo carga,
  *empieza de cero*.
- Si cae el _driver_, se relanza con el *mismo* `storage_path` + `name`; esas caídas no cuentan para `max_failures`. Usa nombres
  únicos por run. La guía actual aplica a Ray Train V2 (desde Ray 2.43).

=== Autoevaluación

#pregunta([Un job con `--nnodes=4:4` pierde un nodo. ¿Qué ocurre y qué cambiarías?])[
  Con tamaño fijo, torchrun para y reinicia el grupo (si quedan `max_restarts`), pero el rendezvous necesita de nuevo 4
  nodos: el job espera a que el scheduler reponga el pod o el nodo. Con `--nnodes=3:4` podría seguir con 3 (ajustando batch o
  _learning rate_), a cambio de que el código tolere `WORLD_SIZE` variable.
]
#pregunta([¿Por qué la plataforma no puede 'reanudar' un entrenamiento por sí sola?])[
  Porque solo el código del usuario sabe guardar y cargar su estado. La plataforma reinicia procesos y garantiza el
  almacenamiento; el contrato (cargar al arrancar, guardar de forma atómica, no fijar ranks) es responsabilidad compartida y
  debe estar en el SDK y en la documentación.
]
#pregunta([FSDP2 y checkpoints: ¿qué cambia respecto a DDP?])[
  Con DDP cada rank tiene el modelo completo y basta con que el rank 0 guarde. Con FSDP2 cada rank tiene un _shard_ (DTensor):
  se usa Distributed Checkpoint, que guarda por rank y permite cargar en otro número de GPUs.
]
#pregunta([Ray Train con `max_failures=3`: ¿qué fallos consumen ese presupuesto?])[
  Los fallos de workers (proceso o nodo). Las caídas del driver no cuentan: se recupera relanzando con el mismo
  `storage_path` y `name`.
]

== Micro-lectura 5 · Diseñar la API y el SDK de la plataforma (≈15 min)

*La pregunta de entrevista:* "Diseña el servicio al que un data scientist envía un entrenamiento de 64 GPUs y que gestiona cola, reintentos y cancelación."
Separa *qué pide el usuario* (job spec versionado) de *cómo se ejecuta* (CRDs de K8s + Kueue).

```yaml
# Job spec de la plataforma (ilustrativo)
apiVersion: platform/v1
kind: TrainingJob
metadata: { team: risk-ml, name: fraud-v7 }
spec:
  image: registry/fraud:1.4.2
  entrypoint: python train.py
  framework: pytorch      # pytorch | ray
  resources: { gpus: 64, gpuType: h100 }
  priority: batch          # -> WorkloadPriorityClass
  maxRetries: 3
  checkpointDir: s3://.../fraud-v7/
  timeout: 48h
```

=== De la petición al CRD

#styled-table(
  columns: (0.8fr, 1.8fr, 0.6fr),
  headers: ([Petición], [Recurso K8s], [Encolado]),
  rows: (
    ([PyTorch multi-nodo], [`TrainJob` (Kubeflow Trainer) o `JobSet`], [Kueue]),
    ([PyTorch legacy], [`PyTorchJob` (Training Operator v1)], [Kueue]),
    ([Ray / batch Python], [`RayJob`], [Kueue]),
    ([Notebook Ray], [`RayCluster` con TTL], [Kueue]),
  ),
)

Kueue admite todos ellos (Job, JobSet, TrainJob, Kubeflow v1, RayJob, RayCluster, RayService…;
#link("https://kueue.sigs.k8s.io/docs/tasks/run/")[Run workloads]). Kubeflow Trainer se apoya en JobSet
(#link("https://www.kubeflow.org/docs/components/trainer/overview/")[Trainer]); JobSet recrea *todos* los Jobs hijos si uno falla
(#link("https://jobset.sigs.k8s.io/docs/overview/")[JobSet]). La plataforma añade dos etiquetas: `kueue.x-k8s.io/queue-name` (LocalQueue
del equipo) y `kueue.x-k8s.io/priority-class` (WorkloadPriorityClass, que ordena la cola *sin* cambiar la prioridad de los pods,
#link("https://kueue.sigs.k8s.io/docs/concepts/workload_priority_class/")[WorkloadPriorityClass]).

=== Submit idempotente

- El cliente manda una *clave de idempotencia*. Borrador IETF `Idempotency-Key` (rev. 09, no es RFC): misma clave con otro
  cuerpo → *422*; reintento mientras la original sigue en curso → *409*
  (#link("https://datatracker.ietf.org/doc/draft-ietf-httpapi-idempotency-key-header/")[draft]). Google AIP-155: un `request_id` (UUID)
  "debe garantizar idempotencia" y el duplicado devuelve la respuesta anterior (#link("https://google.aip.dev/155")[AIP-155]).
- Implementación: guardar `clave → (hash del spec, job_id)` en una transacción; derivar el `metadata.name` del CRD de la clave,
  así un doble `create` en K8s falla por nombre duplicado en vez de lanzar dos jobs
  (#link("https://kubernetes.io/docs/concepts/overview/working-with-objects/names/")[object names]). Ray hace lo mismo con
  `--submission-id`: repetir el ID en el mismo clúster da error
  (#link("https://docs.ray.io/en/latest/cluster/running-applications/job-submission/sdk.html")[Ray Jobs SDK]).

=== Máquina de estados

```text
 SUBMITTED -> QUEUED -> ADMITTED -> RUNNING
     |          \_________|_________/
     v                    v
  REJECTED     CANCELLING -> CANCELLED
 RUNNING -> SUCCEEDED | FAILED
 RUNNING -(preemption/infra)-> QUEUED
```

- `QUEUED` = Workload pendiente en Kueue; `ADMITTED` = cuota reservada (`suspend=false`); `RUNNING` = todos los pods listos.
- *Terminales*: `SUCCEEDED`, `FAILED`, `CANCELLED`, `REJECTED`. Nunca se sale de un terminal.
- `CANCELLING` existe porque cancelar es *asíncrono*: hay que borrar pods, esperar a que terminen y liberar cuota.

=== Reintentos según la clase de fallo

#styled-table(
  columns: (0.6fr, 1.1fr, 1.2fr),
  headers: ([Clase], [Ejemplo], [Acción]),
  rows: (
    ([Usuario], [excepción, exit ≠ 0], [reintento limitado o ninguno]),
    ([No recuperable], [spec inválido, OOM repetido], [fallar ya]),
    ([Infraestructura], [XID, nodo perdido], [reintento gratis + drenar nodo]),
    ([Expropiación], [preemption de Kueue], [reencolar, sin gastar intentos]),
  ),
)

Herramientas: en un `Job` de K8s, `podFailurePolicy` con `Ignore` para la condición `DisruptionTarget` (preemption, desalojo) no
cuenta para `backoffLimit` (6 por defecto) y `FailJob` con `onExitCodes` corta los no recuperables
(#link("https://kubernetes.io/docs/concepts/workloads/controllers/job/")[Job]). Mismo patrón que Flyte 2 (usuario vs sistema) y Ray
(excepciones no se reintentan). Las clases XID salen de la #web-link("ai_infra_bootcamp/00_study_guides_mobile/03_gpu_reliability_xid_dcgm.md")[guía 03]\.

=== Cancelación y cuotas

- `DELETE /jobs/{id}` → `CANCELLING`; la plataforma pone `suspend: true` o borra el CRD (en RayJob, `suspend` borra clúster y
  submitter), espera la terminación ordenada (SIGTERM, ventana para un último checkpoint) y pasa a `CANCELLED`. Cancelar dos veces
  devuelve el mismo estado (idempotente).
- Cuotas: la API rechaza pronto (`REJECTED`) lo que nunca cabría (más GPUs que el máximo de la cola) y deja a Kueue la cuota
  dinámica (préstamo entre equipos: #web-link("ai_infra_bootcamp/00_study_guides_mobile/04_k8s_and_slurm_for_ai.md")[guía 04] y #web-link("ai_infra_bootcamp/00_study_guides_mobile/08_multitenancy_isolation_cost.md")[guía 08]).

*SDK y versionado.* API versionada (`/v1/`) con campos nuevos opcionales; el SDK envuelve `submit`, `wait`, `logs` y `cancel` y
genera la clave de idempotencia por defecto. El usuario no escribe YAML de Kueue ni de KubeRay: la plataforma traduce y valida, y
ese desacople permite migrar de PyTorchJob a TrainJob sin romper a nadie.

=== Autoevaluación

#pregunta([El cliente hace `submit` y se corta la red antes de recibir el `job_id`. ¿Qué pasa al reintentar?])[
  Con clave de idempotencia, el servidor encuentra la clave, compara el hash del spec y devuelve el mismo `job_id` sin crear
  otro job. Si el cuerpo cambió, 422; si la primera petición aún se está procesando, 409. Sin clave, se lanzarían dos
  entrenamientos de 64 GPUs.
]
#pregunta([¿Por qué hace falta un estado `CANCELLING` y no pasar directo a `CANCELLED`?])[
  Porque liberar GPUs lleva tiempo: pods en terminación, _grace period_ para checkpoint, borrado del RayCluster. Si marcas
  `CANCELLED` antes, la cuenta de cuota y el estado real divergen y el usuario puede relanzar creyendo que las GPUs están libres.
]
#pregunta([Un job falla 3 veces por XID 79 en nodos distintos. ¿Le quedan reintentos?])[
  Si la plataforma clasifica bien, sí: son fallos de infraestructura, no gastan el presupuesto del usuario; además se drena el
  nodo. Pero conviene un límite global (p. ej. de reintentos de sistema o un `deadline`) para no ciclar indefinidamente.
]
#pregunta([¿Cómo traduces 'prioridad: batch' sin dejar que un equipo se cuele?])[
  La plataforma, no el usuario, pone la etiqueta `kueue.x-k8s.io/priority-class` según una política por equipo y tipo de job,
  y valida con admisión (p. ej. ValidatingAdmissionPolicy) que nadie la fije a mano en su namespace.
]

== Dónde se profundiza

- Laboratorio práctico *B5.6 · plataforma ML self-service* (en preparación): #web-link("b5_6_ml_platform_lab/README.md")[`b5_6_ml_platform_lab`]\.
- #web-link("b5_4_k8s_gpu_lab/README.md")[B5.4 · Kubernetes GPU con Kueue y KWOK] (colas, cuotas y admisión sin GPU real) ·
  #web-link("b5_5_slurm_lab/README.md")[B5.5 · Slurm]\.
- Coding Gym (#web-link("ai_infra_bootcamp/01_coding_gym/README.md")[uso local], #web-link("docs/campus/bootcamp/gym.md")[web]): *p36* ciclo de vida de un job
  con idempotencia y cancelación, *p37* Dominant Resource Fairness, *p38* admisión de cuota por cohortes (tipo Kueue) con
  préstamo y _reclaim_; además *p34* (DAG de jobs) y *p35* (retry con backoff).
- #web-link("ai_infra_bootcamp/07_system_design_nebius/README.md")[System design (cuadernos y rúbrica)]\.
- Guías: #web-link("ai_infra_bootcamp/00_study_guides_mobile/04_k8s_and_slurm_for_ai.md")[04 · K8s y Slurm] · #web-link("ai_infra_bootcamp/00_study_guides_mobile/02_distributed_and_nccl.md")[02 · distribuido y NCCL] ·
  #web-link("ai_infra_bootcamp/00_study_guides_mobile/03_gpu_reliability_xid_dcgm.md")[03 · XID y DCGM] · #web-link("ai_infra_bootcamp/00_study_guides_mobile/08_multitenancy_isolation_cost.md")[08 · multi-tenancy y coste]\.
- Curso 2: #link("https://theunixroot.github.io/AI-infra-study/docs/campus/curso2/b3-serving-gitops-crossplane/")[B3 · Serving, GitOps y Crossplane]\.

== Fuentes

- Ray: #link("https://docs.ray.io/en/latest/ray-core/key-concepts.html")[Key concepts], #link("https://docs.ray.io/en/latest/ray-core/scheduling/placement-group.html")[Placement groups], #link("https://docs.ray.io/en/latest/ray-core/scheduling/accelerators.html")[Accelerators], #link("https://docs.ray.io/en/latest/ray-core/fault_tolerance/tasks.html")[Task fault tolerance], #link("https://docs.ray.io/en/latest/ray-overview/index.html")[Overview], #link("https://docs.ray.io/en/latest/cluster/running-applications/job-submission/sdk.html")[Jobs SDK], #link("https://docs.ray.io/en/latest/train/getting-started-pytorch.html")[Ray Train PyTorch], #link("https://docs.ray.io/en/latest/train/user-guides/fault-tolerance.html")[Train fault tolerance], #link("https://pypi.org/project/ray/")[PyPI ray]
- KubeRay: #link("https://docs.ray.io/en/latest/cluster/kubernetes/getting-started.html")[Getting started], #link("https://docs.ray.io/en/latest/cluster/kubernetes/getting-started/rayjob-quick-start.html")[RayJob quickstart], #link("https://docs.ray.io/en/latest/cluster/kubernetes/user-guides/configuring-autoscaling.html")[Autoscaling], #link("https://github.com/ray-project/kuberay/releases")[releases]
- Kueue: #link("https://kueue.sigs.k8s.io/docs/tasks/run/rayjobs/")[RayJob], #link("https://kueue.sigs.k8s.io/docs/tasks/run/rayclusters/")[RayCluster], #link("https://kueue.sigs.k8s.io/docs/tasks/run/")[Run workloads], #link("https://kueue.sigs.k8s.io/docs/concepts/workload_priority_class/")[WorkloadPriorityClass], #link("https://github.com/kubernetes-sigs/kueue/releases")[releases]
- Flyte: #link("https://www.union.ai/docs/v1/flyte/user-guide/core-concepts/caching/")[caching v1], #link("https://www.union.ai/docs/v1/flyte/user-guide/core-concepts/tasks/task-hardware-environment/customizing-task-resources/")[task resources v1], #link("https://www.union.ai/docs/v1/flyte/api-reference/plugins/ray/flytekitplugins.ray.task/")[Ray plugin v1], #link("https://www.union.ai/docs/v2/flyte/user-guide/migration/flyte-2/overview.md")[migración a Flyte 2], #link("https://www.union.ai/docs/v2/flyte/user-guide/tasks/task-configuration/retries-and-timeouts.md")[retries v2], #link("https://www.union.ai/docs/v2/flyte/user-guide/get-started/core-concepts/projects-and-domains.md")[projects y domains], #link("https://www.union.ai/docs/v2/flyte/integrations/ray/")[Ray v2], #link("https://www.union.ai/docs/v2/union/deployment/selfmanaged/configuration/namespace-mapping/")[namespace mapping (Union)], #link("https://pypi.org/project/flytekit/")[PyPI flytekit], #link("https://pypi.org/project/flyte/")[PyPI flyte]
- PyTorch 2.15: #link("https://docs.pytorch.org/docs/2.15/elastic/run.html")[torchrun], #link("https://docs.pytorch.org/docs/2.15/distributed.fsdp.fully_shard.html")[fully\_shard], #link("https://pypi.org/project/torch/")[PyPI torch]
- Kubernetes: #link("https://kubernetes.io/docs/concepts/workloads/controllers/job/")[Job y podFailurePolicy], #link("https://kubernetes.io/docs/concepts/overview/working-with-objects/names/")[Object names] · Kubeflow, #link("https://www.kubeflow.org/docs/components/trainer/overview/")[Trainer] · #link("https://jobset.sigs.k8s.io/docs/overview/")[JobSet]
- IETF, #link("https://datatracker.ietf.org/doc/draft-ietf-httpapi-idempotency-key-header/")[Idempotency-Key HTTP Header (draft 09)] · Google, #link("https://google.aip.dev/155")[AIP-155 Request identification]
