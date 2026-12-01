# 04 · Kubernetes y Slurm para IA

**Cómo usar esta guía.** 5 micro-lecturas de ≈15 min (≈75 min). Cubre la pregunta de diseño más frecuente en un AI Cloud:
"¿cómo entregas GPUs a entrenamiento e inferencia, con colas, cuotas, topología y checkpoints?". Las versiones se consultaron
el **2026-11-29** (Kubernetes docs con feature gates hasta 1.37, Kueue API `v1beta2`, GPU Operator 26.7.x): revisa siempre la
versión vigente antes de una entrevista. Las cuentas de checkpoints son *ilustrativas*. Antes conviene haber leído la
[guía 02](02_distributed_and_nccl.md) (topología) y la [guía 03](03_gpu_reliability_xid_dcgm.md) (salud de nodos).

---

## Micro-lectura 1 · K8s vs Slurm: dos modelos mentales (≈15 min)

```text
 Slurm (HPC, batch)        Kubernetes (cloud-native)
 job = nodos x tiempo      pod = contenedor declarativo
 cola, prioridad, backfill scheduler por pod (+Kueue)
 --gpus-per-node=8         limits: nvidia.com/gpu: 8
 sbatch / srun             Job, JobSet, Deployment
 HealthCheckProgram,DRAIN  taints, cordon/drain
 topología: --switches     Kueue TAS, labels de nodo
```

| Criterio | Slurm | Kubernetes |
| :--- | :--- | :--- |
| Unidad | job multi-nodo | pod |
| Multi-nodo atómico | nativo | Kueue/Volcano/PodGroup |
| Servicios (inferencia) | incómodo | nativo |
| Ecosistema | MPI, HPC | operadores, GitOps |

- **Slurm** asigna recursos a un job completo (todos sus nodos a la vez) y los GPUs son **GRES**: `--gpus`, `--gpus-per-node`
  o `--gres=gpu:<tipo>:<n>` ([sbatch](https://slurm.schedmd.com/sbatch.html)); `gres.conf` admite `AutoDetect=nvml` para
  descubrir las GPUs con NVML ([gres.conf](https://slurm.schedmd.com/gres.conf.html)). Soporta también MPS y *Sharding* de GPUs
  ([GRES](https://slurm.schedmd.com/gres.html)).
- **Kubernetes** solo ve GPUs a través de un **device plugin** que expone un recurso como `nvidia.com/gpu`; las GPUs se
  declaran en `limits` (si pones `requests`, deben ser iguales) ([Schedule GPUs](https://kubernetes.io/docs/tasks/manage-gpus/scheduling-gpus/)).
  El scheduler por defecto planifica **pod a pod**: sin una capa de colas, un job de 64 pods puede quedar medio arrancado.

!!! warning "Trampa de vocabulario"
    En Slurm, `PreemptMode=GANG` significa **time-slicing** de jobs (suspender y reanudar por turnos en nodos
    sobre-suscritos), no "todo o nada" ([slurm.conf](https://slurm.schedmd.com/slurm.conf.html)). En Kubernetes, *gang scheduling*
    significa admitir todos los pods de un grupo a la vez o ninguno.

**Respuesta Senior a "¿K8s o Slurm?":** depende del cliente. Investigadores con flujos MPI/`srun` y reservas largas piden Slurm;
plataformas de inferencia, pipelines y equipos de producto piden K8s. Muchos AI Clouds ofrecen ambos sobre el mismo hardware; lo
importante es que el **plano de salud** (XID, DCGM, drenado) y la **topología** sean comunes.

**Dónde se profundiza:** [B5.4 · Kubernetes GPU, MIG, time-slicing y cold starts](https://theunixroot.github.io/AI-infra-study/docs/campus/curso1/b5-cluster-benchmarking/)
(Curso 1) · [B3 · Serving en K8s (Seldon, Knative, Istio, ArgoCD)](https://theunixroot.github.io/AI-infra-study/docs/campus/curso2/b3-serving-gitops-crossplane/) (Curso 2).

### Autoevaluación

??? question "¿Cómo pide 16 GPUs en 2 nodos un usuario de Slurm y uno de Kubernetes?"
    Slurm: `sbatch -N 2 --gpus-per-node=8 job.sh` (o `--gres=gpu:8`) y `srun` lanza los ranks. Kubernetes: 2 pods con
    `limits: nvidia.com/gpu: 8` (p. ej. un JobSet o PyTorchJob) y una capa de colas (Kueue/Volcano) para que se admitan
    juntos; si no, el scheduler los coloca de uno en uno.

??? question "¿Qué significa 'gang scheduling' en Slurm y en Kubernetes?"
    En Slurm, `PreemptMode=GANG` es time-slicing: jobs que comparten nodos se suspenden y reanudan por turnos. En K8s es
    admisión todo-o-nada de un grupo de pods. Confundirlos en una entrevista es una señal roja.

??? question "Un cliente quiere entrenamiento y serving en el mismo clúster. ¿Qué propones?"
    K8s como base (serving nativo, autoscaling, GitOps) con Kueue para colas, cuotas y gang scheduling de entrenamiento, y
    prioridades para que inferencia pueda desalojar batch. Si el equipo de investigación vive en Slurm, ofrecer Slurm en una
    partición del mismo hardware, con health checks y drenado comunes.

---

## Micro-lectura 2 · GPU Operator, Device Plugin y DRA (≈15 min)

### NVIDIA GPU Operator

Automatiza el *stack* de GPU en cada nodo. Una instalación por defecto despliega como pods el **driver**, el **Container
Toolkit**, el **Device Plugin**, **DCGM Exporter** y **MIG Manager**; depende de **Node Feature Discovery** (NFD) y añade
**GPU Feature Discovery** (etiquetas de modelo, memoria, MIG) y validadores
([GPU Operator, instalación](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/getting-started.html)). Versión
vigente en la consulta: **v26.7.3**. Desde 26.7.0 puede gestionar el **DRA Driver for NVIDIA GPUs** (v0.5.x) y se instala también
como chart OCI ([release notes](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/release-notes.html)).

```text
 nodo GPU
 +--------------------------------------+
 | NFD + GFD  -> labels (modelo, MIG)   |
 | driver (contenedor) + toolkit (CDI)  |
 | device plugin -> nvidia.com/gpu: 8   |
 |   o DRA driver -> ResourceSlices     |
 | MIG Manager   DCGM Exporter ->:metrics|
 +--------------------------------------+
```

### Device plugin: simple pero rígido

Expone un contador entero por nodo (`nvidia.com/gpu: 8`). Limitaciones que cita la doc de DRA: peticiones por contenedor,
**sin compartir** dispositivos y **sin filtrado por expresiones** de atributos
([DRA](https://kubernetes.io/docs/concepts/resource-management/dynamic-resource-allocation/)). Para distinguir H100 de L40S
dependes de *node labels* y `nodeSelector`/afinidad (NFD lo automatiza).

### DRA (Dynamic Resource Allocation)

Modelo parecido a los volúmenes dinámicos (PVC/StorageClass) aplicado a dispositivos
([DRA](https://kubernetes.io/docs/concepts/resource-management/dynamic-resource-allocation/)):

- **ResourceSlice**: el driver publica qué dispositivos y atributos hay en cada nodo.
- **DeviceClass**: categorías definidas por el admin o el fabricante (p. ej. "GPU de alto rendimiento").
- **ResourceClaim / ResourceClaimTemplate**: lo que pide la carga, con filtros **CEL** sobre atributos; varios pods o
  contenedores pueden **compartir** un claim; la configuración específica del fabricante va en el claim (por carga, no por nodo).
- El driver prepara el dispositivo y lo inyecta vía **CDI**.

Estado: la página de DRA lo marca **estable** (feature gate bloqueado desde v1.35; la tabla de feature gates lo da Stable desde
1.34) ([feature gates](https://kubernetes.io/docs/reference/command-line-tools-reference/feature-gates/)). Extensiones con su
propio estado: `DRAPrioritizedList` y `DRAAdminAccess` Stable en 1.36, `DRAPartitionableDevices` y `DRAConsumableCapacity` Beta
en 1.36, `DRADeviceTaints` Stable en 1.37.

!!! warning "Limitación que conviene citar"
    El scheduler **no soporta preemption para recursos DRA**: un pod de alta prioridad que necesita un dispositivo DRA ocupado
    se queda *Pending* hasta que el otro termine ([DRA](https://kubernetes.io/docs/concepts/resource-management/dynamic-resource-allocation/)).

**Dónde se profundiza:** [B5.4 · GPU Operator, MIG y time-slicing](https://theunixroot.github.io/AI-infra-study/docs/temario/00-master-playbook/) (Playbook Maestro,
sección 6).

### Autoevaluación

??? question "¿Qué componentes despliega el GPU Operator y para qué sirve cada uno?"
    Driver (en contenedor), Container Toolkit (runtime/CDI), Device Plugin (anuncia `nvidia.com/gpu`), DCGM Exporter
    (métricas), MIG Manager (particiones), GPU Feature Discovery + NFD (etiquetas de nodo) y validadores. Evita mantener a
    mano driver y runtime en cada imagen de nodo.

??? question "¿Qué aporta DRA frente al device plugin?"
    Peticiones declarativas con filtros CEL sobre atributos (modelo, memoria, interconexión), compartición de un dispositivo
    entre pods mediante claims, configuración por carga y clases de dispositivo definidas por el admin. El device plugin solo
    ofrece un contador entero por nodo.

??? question "¿Qué limitación de DRA afecta a una plataforma con prioridades?"
    El scheduler no hace preemption de recursos DRA: un pod de alta prioridad espera hasta que se libere el dispositivo.
    Hay que resolverlo en la capa de colas (p. ej. Kueue) o con desalojo explícito.

---

## Micro-lectura 3 · MIG vs Time-Slicing (≈15 min)

### MIG (Multi-Instance GPU)

Particiona la GPU en "mini-GPUs" con **aislamiento de memoria y de fallos a nivel de hardware**
([GPU Operator, time-slicing vs MIG](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/gpu-sharing.html)).
H100 SXM: **hasta 7 instancias de 10 GB**; H200: hasta 7 de 18 GB ([H100](https://www.nvidia.com/en-us/data-center/h100/),
[H200](https://www.nvidia.com/en-us/data-center/h200/)).

Con el GPU Operator ([MIG](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/gpu-operator-mig.html)):

- `mig.strategy=single`: cada instancia MIG se anuncia como `nvidia.com/gpu`; todas las GPUs del nodo con MIG y **el mismo
  perfil** (si no, GFD marca el producto como `<modelo>-MIG-INVALID`).
- `mig.strategy=mixed`: un recurso por perfil, p. ej. `nvidia.com/mig-1g.10gb`; para nodos con perfiles distintos.
- Se cambia el perfil etiquetando el nodo: `nvidia.com/mig.config=all-1g.10gb` (MIG Manager lo aplica; por defecto
  `all-disabled`). La estrategia **no** activa MIG por sí sola.

### Time-slicing

El device plugin **sobre-suscribe** la GPU: anuncia $N$ réplicas por GPU y los pods se turnan en el tiempo. **Sin aislamiento de
memoria ni de fallos** entre réplicas (GPU Operator, time-slicing). Configuración con un ConfigMap:

```yaml
sharing:
  timeSlicing:
    resources:
    - name: nvidia.com/gpu
      replicas: 4
```

Efectos: el nodo anuncia 4× GPUs, la etiqueta pasa a `nvidia.com/gpu.product=<modelo>-SHARED` y **DCGM Exporter no puede
asociar métricas a contenedores** con time-slicing (misma doc).

| Aspecto | MIG | Time-slicing |
| :--- | :--- | :--- |
| Aislamiento memoria | sí (HW) | no |
| Aislamiento fallos | sí | no |
| Granularidad | perfiles fijos | réplicas N |
| Uso típico | inferencia multi-tenant | dev, notebooks |

Se pueden **combinar** (time-slicing sobre instancias MIG). Regla de entrevista: **multi-tenant con SLA → MIG**; desarrollo y
cargas pequeñas confiables → time-slicing; modelo grande → GPU completa.

**Dónde se profundiza:** [B5.4 · tabla GPU completa / MIG / time-slicing](https://theunixroot.github.io/AI-infra-study/docs/campus/curso1/b5-cluster-benchmarking/).

### Autoevaluación

??? question "¿Cuándo MIG y cuándo time-slicing?"
    MIG cuando necesitas aislamiento real (memoria y fallos, en hardware) entre tenants o SLAs de latencia. Time-slicing cuando quieres densidad para cargas pequeñas y de confianza (notebooks, CI), asumiendo que un
    proceso puede agotar la memoria o afectar a los demás.

??? question "Diferencia entre `mig.strategy=single` y `mixed`."
    `single`: todas las instancias se anuncian como `nvidia.com/gpu`, exige el mismo perfil en todas las GPUs del nodo.
    `mixed`: un recurso por perfil (`nvidia.com/mig-1g.10gb`…), permite perfiles distintos; el usuario pide el perfil
    explícitamente.

??? question "Has activado time-slicing y el equipo de observabilidad se queja. ¿Por qué?"
    Con time-slicing, DCGM Exporter no asocia métricas a contenedores: no hay atribución por pod. Además, la utilización
    de una réplica no es independiente de las otras. Si necesitas atribución por tenant, MIG.

??? question "¿Cuántos modelos de 7B en BF16 meterías en una H100 con MIG?"
    Pesos ≈14 GB (7×10⁹ × 2 B, *ilustrativo*): no caben en una instancia de 10 GB; necesitas un perfil mayor (`nvidia-smi mig -lgip`
    lista los perfiles de la GPU) o cuantizar a INT4/FP8. Además, deja hueco para la KV-cache ([guía 01](01_llm_serving_internals.md)).

---

## Micro-lectura 4 · Gang scheduling, colas y topología (≈15 min)

### El problema

Un entrenamiento de 64 pods solo progresa si **todos** arrancan. El scheduler pod a pod puede dejar 40 pods corriendo y 24
pendientes, reteniendo GPUs sin trabajo útil, y dos jobs así pueden bloquearse mutuamente.

### Kueue

Gestiona **admisión por cuotas**, no sustituye al scheduler ([ClusterQueue](https://kueue.sigs.k8s.io/docs/concepts/cluster_queue/)):

- **ClusterQueue** con `nominalQuota` por recurso y *ResourceFlavor* (p. ej. `nvidia.com/gpu` en flavor H100); las
  **cohortes** (`.spec.cohort`) permiten **prestar** cuota ociosa entre equipos, con `borrowingLimit` y `lendingLimit`.
- **LocalQueue** por namespace; los jobs la indican con la etiqueta `kueue.x-k8s.io/queue-name`.
- **Preemption** por ClusterQueue: `withinClusterQueue`, `reclaimWithinCohort` (recuperar cuota prestada) y
  `borrowWithinCohort`; valores `Never` (defecto), `LowerPriority` o `Any` ([Preemption](https://kueue.sigs.k8s.io/docs/concepts/preemption/)).
- **All-or-nothing** con `waitForPodsReady`: si no todos los pods están listos en `timeout` (por defecto **30 min**), la admisión
  se cancela, el job se suspende y se reencola con *backoff* ([waitForPodsReady](https://kueue.sigs.k8s.io/docs/tasks/manage/setup_wait_for_pods_ready/)).

```text
 equipo A          equipo B
 LocalQueue        LocalQueue
     |                 |
 ClusterQueue A    ClusterQueue B
 (32 GPU nominal)  (32 GPU nominal)
      \_____ cohorte ____/
   B ocioso -> A toma prestado
   B vuelve -> reclaimWithinCohort
```

### Alternativas

- **Volcano**: `PodGroup` con `minMember`: si no hay recursos para ese mínimo, **no se planifica ningún pod** del grupo
  ([Volcano PodGroup](https://volcano.sh/en/docs/podgroup/)).
- **Kubernetes nativo**: Workload API y PodGroup tras el feature gate `GenericWorkload` (Alpha 1.35, Beta 1.37, desactivado por
  defecto); desde 1.37 abarca gang scheduling y preemption consciente del workload
  ([feature gates](https://kubernetes.io/docs/reference/command-line-tools-reference/feature-gates/)).

### Topología

Recuerda la [guía 02](02_distributed_and_nccl.md): dentro del rack o del bloque hay más ancho de banda.

- **Kueue TAS** (Beta desde v0.14, activo por defecto): el admin define un objeto `Topology` (niveles, p. ej. bloque → rack →
  host) y lo referencia desde un ResourceFlavor (`topologyName`); el usuario anota el PodTemplate con
  `kueue.x-k8s.io/podset-required-topology` (todo en el mismo dominio) o `podset-preferred-topology` (si no cabe, sube de
  nivel) ([TAS](https://kueue.sigs.k8s.io/docs/concepts/topology_aware_scheduling/)).
- **Slurm**: plugins de topología (`tree`, `block`…) y `sbatch --switches=<n>[@max-time]` para limitar el número de switches
  *leaf* del job ([sbatch](https://slurm.schedmd.com/sbatch.html), [topology](https://slurm.schedmd.com/topology.html)).

**Dónde se profundiza:** [B5.4 · Kubernetes GPU](https://theunixroot.github.io/AI-infra-study/docs/campus/curso1/b5-cluster-benchmarking/) · topología de red en
[B4.4](https://theunixroot.github.io/AI-infra-study/docs/campus/curso1/b4-paralelismo-moe-nccl/).

### Autoevaluación

??? question "¿Por qué el scheduler de Kubernetes por sí solo no sirve para entrenamiento distribuido?"
    Planifica pod a pod: un job puede quedar parcialmente arrancado reteniendo GPUs ociosas, y varios jobs parciales pueden
    bloquearse mutuamente (deadlock de recursos). Hace falta admisión todo-o-nada (Kueue `waitForPodsReady`, Volcano
    `minMember` o la Workload API nativa).

??? question "Explica cohortes, borrowing y `reclaimWithinCohort` en Kueue."
    Las ClusterQueues de una cohorte se prestan cuota nominal ociosa (limitada por `borrowingLimit`/`lendingLimit`). Cuando el
    dueño vuelve a necesitarla, `reclaimWithinCohort` le permite desalojar cargas de otras colas que exceden su cuota nominal
    (`LowerPriority` o `Any`). Maximiza utilización sin perder garantías.

??? question "¿Qué hace Kueue si un job admitido no tiene todos sus pods listos?"
    Con `waitForPodsReady`, si vence el `timeout` (30 min por defecto) cancela la admisión, suspende el job y lo reencola con
    backoff exponencial configurable, liberando las GPUs para otros.

??? question "¿Cómo garantizas que los 32 pods de un job caigan en el mismo bloque de red?"
    Kueue TAS: Topology con niveles (bloque, rack, host) referenciada por el ResourceFlavor, y el PodTemplate anotado con
    `kueue.x-k8s.io/podset-required-topology` al nivel de bloque. En Slurm, plugin de topología y `--switches`.

---

## Micro-lectura 5 · Checkpoints: almacenamiento y async checkpointing (≈15 min)

### Cuánto pesa un checkpoint

Un checkpoint completo de entrenamiento guarda pesos **y** estado del optimizador: con Adam en precisión mixta ≈16 B/parámetro
([ZeRO](https://arxiv.org/abs/1910.02054), ver [guía 02](02_distributed_and_nccl.md)). Para 70×10⁹ parámetros (*ilustrativo*):

$$
16 \times 70\times10^{9} = 1{,}12\ \text{TB} \qquad (\text{solo pesos BF16: } 140\ \text{GB})
$$

A 10 GB/s agregados tarda ≈112 s; a 100 GB/s, ≈11 s. Repartido en 1.024 GPUs son ≈1,1 GB por GPU, cada rank escribe su parte.
Meta reporta checkpoints de **1 MB a 4 GB por GPU** y un almacenamiento (Tectonic) de 2 TB/s sostenidos y 7 TB/s de pico, con
el problema de las **ráfagas** de escritura que saturan el fabric ([Llama 3, §3.3.1](https://arxiv.org/abs/2407.21783)).

### Dónde guardarlo

| Opción | Fuerte en | Ojo con |
| :--- | :--- | :--- |
| FS paralelo (Lustre…) | POSIX, ancho de banda | metadatos, coste |
| Object storage (S3) | escala, precio | límites por prefijo |
| NVMe local | latencia | se pierde con el nodo |

- **Lustre**: sistema de ficheros paralelo **POSIX** con servidores de metadatos (MDS/MDT) y de objetos (OSS/OST); los clientes
  hacen la E/S de datos **directamente contra los OSS** ([Lustre](https://wiki.lustre.org/Introduction_to_Lustre)). WEKA, VAST y
  similares son alternativas comerciales en la misma categoría.
- **Object storage**: S3 soporta al menos **3.500 PUT** y **11.000 GET por segundo por prefijo particionado**; repartir las claves
  entre muchos prefijos escala, y un pico repentino sobre un prefijo frío puede devolver 503 *Slow Down* mientras S3 particiona
  ([S3 performance](https://docs.aws.amazon.com/AmazonS3/latest/userguide/optimizing-performance.html)). Diseño típico: un prefijo
  por rank o por shard.
- **Patrón por niveles**: escribir rápido a NVMe local o memoria del host y subir en segundo plano al FS paralelo u object storage.

### Async checkpointing

PyTorch DCP `async_save` primero copia el `state_dict` a un almacenamiento de *staging* (por defecto **memoria de CPU**) y luego
llama a `save` en un **hilo aparte**, devolviendo un *future*; cada rank guarda solo sus *shards* (al menos un fichero por rank) y al
cargar se puede **re-particionar** a otra topología ([PyTorch DCP](https://docs.pytorch.org/docs/stable/distributed.checkpoint.html)).
La GPU solo se para durante la copia a CPU.

```text
 síncrono:  [train][===== write 60 s =====][train]
 asíncrono: [train][copy 5s][train][train][train]
                        \__ write en 2º plano __/
```

### ¿Cada cuánto?

Aproximación de primer orden de Young: intervalo óptimo $\tau \approx \sqrt{2\,C\,M}$, con $C$ el coste de checkpoint (tiempo
que la GPU está parada) y $M$ el MTBF del job ([Young, CACM 1974](https://doi.org/10.1145/361147.361115)). Ejemplo
*ilustrativo* con el MTBF de Llama 3 (≈3,1 h a 16K GPUs, [guía 03](03_gpu_reliability_xid_dcgm.md)):

- Síncrono, $C = 60$ s → $\tau \approx \sqrt{2 \cdot 60 \cdot 11.135} \approx 19$ min.
- Asíncrono, $C = 5$ s → $\tau \approx 5{,}6$ min: checkpoints más frecuentes y menos trabajo perdido por fallo.

**Dónde se profundiza:** [B5.4 · cold starts, NVMe local y Lustre pre-hidratado](https://theunixroot.github.io/AI-infra-study/docs/campus/curso1/b5-cluster-benchmarking/)
(carga de pesos en inferencia).

### Autoevaluación

??? question "¿Cuánto pesa el checkpoint completo de un modelo de 70B entrenado con Adam y por qué?"
    ≈1,12 TB: 16 B/parámetro (2 de pesos BF16, 2 de gradientes y 12 del estado FP32 del optimizador; en la práctica los
    gradientes no siempre se guardan, pero el orden de magnitud es 1 TB). Solo los pesos BF16 son 140 GB.

??? question "Lustre o S3 para checkpoints de un entrenamiento de 1.000 GPUs."
    Lustre/FS paralelo: POSIX y gran ancho de banda agregado con E/S directa a los OSS, bueno para escrituras paralelas por
    rank, pero caro y sensible a la carga de metadatos. S3: barato y elástico, pero con límites por prefijo (3.500 PUT/s) y
    mayor latencia. Patrón habitual: NVMe/RAM local + subida asíncrona, con un prefijo por rank.

??? question "¿Qué es async checkpointing y qué parte sigue siendo bloqueante?"
    Copiar el estado a memoria de CPU y escribirlo en un hilo de fondo mientras el entrenamiento sigue (`async_save` de
    PyTorch DCP). La copia GPU→CPU sigue bloqueando, y necesitas RAM de host suficiente y no lanzar otro guardado hasta que
    el anterior termine.

??? question "¿Cada cuánto harías checkpoint si el job falla de media cada 3 h y guardar cuesta 1 min?"
    Young: $\sqrt{2 \cdot 60 \cdot 10.800} \approx 1.140$ s ≈ 19 min. Con async (coste bloqueante de ~5 s) bajaría a ~5–6
    min, reduciendo el trabajo perdido por fallo.

---

## Fuentes

- Kubernetes: [Schedule GPUs](https://kubernetes.io/docs/tasks/manage-gpus/scheduling-gpus/), [Dynamic Resource Allocation](https://kubernetes.io/docs/concepts/resource-management/dynamic-resource-allocation/), [Feature Gates](https://kubernetes.io/docs/reference/command-line-tools-reference/feature-gates/)
- NVIDIA GPU Operator: [instalación](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/getting-started.html), [time-slicing](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/gpu-sharing.html), [MIG](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/gpu-operator-mig.html), [release notes](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/release-notes.html)
- NVIDIA: [H100](https://www.nvidia.com/en-us/data-center/h100/), [H200](https://www.nvidia.com/en-us/data-center/h200/)
- Kueue: [ClusterQueue](https://kueue.sigs.k8s.io/docs/concepts/cluster_queue/), [Preemption](https://kueue.sigs.k8s.io/docs/concepts/preemption/), [Topology-Aware Scheduling](https://kueue.sigs.k8s.io/docs/concepts/topology_aware_scheduling/), [waitForPodsReady](https://kueue.sigs.k8s.io/docs/tasks/manage/setup_wait_for_pods_ready/)
- Volcano, [PodGroup](https://volcano.sh/en/docs/podgroup/)
- SchedMD Slurm: [sbatch](https://slurm.schedmd.com/sbatch.html), [GRES](https://slurm.schedmd.com/gres.html), [gres.conf](https://slurm.schedmd.com/gres.conf.html), [slurm.conf](https://slurm.schedmd.com/slurm.conf.html), [topology](https://slurm.schedmd.com/topology.html), [preempt](https://slurm.schedmd.com/preempt.html)
- PyTorch, [Distributed Checkpoint](https://docs.pytorch.org/docs/stable/distributed.checkpoint.html)
- Lustre, [Introduction to Lustre](https://wiki.lustre.org/Introduction_to_Lustre) · AWS, [S3 performance](https://docs.aws.amazon.com/AmazonS3/latest/userguide/optimizing-performance.html)
- Rajbhandari et al., *ZeRO*: <https://arxiv.org/abs/1910.02054> · Llama Team, *Llama 3*: <https://arxiv.org/abs/2407.21783> · Young, *A first order approximation to the optimum checkpoint interval* (CACM 1974): <https://doi.org/10.1145/361147.361115>
