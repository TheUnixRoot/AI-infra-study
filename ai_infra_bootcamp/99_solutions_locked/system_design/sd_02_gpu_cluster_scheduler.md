# SD-02 · Referencia: planificador multi-tenant de 1.000+ GPUs

🔒 Ábrela solo después de tu sesión de 60 min con el [cuaderno](https://theunixroot.github.io/AI-infra-study/ai_infra_bootcamp/07_system_design_nebius/sd_02_gpu_cluster_scheduler/).
Datos del enunciado: *ilustrativos*. Conceptos y API: [guía 04](https://theunixroot.github.io/AI-infra-study/ai_infra_bootcamp/00_study_guides_mobile/04_k8s_and_slurm_for_ai/)
(Kueue `v1beta2`, Slurm) y [guía 02](https://theunixroot.github.io/AI-infra-study/ai_infra_bootcamp/00_study_guides_mobile/02_distributed_and_nccl/) (topología); cifras:
[guía 06](https://theunixroot.github.io/AI-infra-study/ai_infra_bootcamp/00_study_guides_mobile/06_interview_cheat_numbers/).

---

## 1. Requisitos y SLOs

**Funcionales**: colas y cuotas por tenant con préstamo de capacidad ociosa; admisión **todo o nada** de jobs distribuidos;
colocación por topología (nodo NVLink → bloque IB → resto); prioridades inferencia > fine-tuning > pre-entrenamiento >
notebooks/batch; preemption con checkpoint y reencolado automático; entrada por Kubernetes y por Slurm. **Fuera**: almacenamiento
(SD-04), remediación (SD-03), facturación.

| SLI | Objetivo (*ilustrativo*) | Ventana |
| :--- | :--- | :--- |
| GPUs sanas asignadas | ≥ 90 % | 7 días |
| Espera p95 hasta admisión, prioridad alta | < 15 min | 7 días |
| Inanición máxima de un job grande | < 24 h | — |
| GPU-h perdidas por preemption | < 1 % de las asignadas | 30 días |
| Cuota garantizada recuperable | < 5 min (+ gracia) | por evento |

**Qué domina el diseño**: la **fragmentación topológica** y el **coste de preemptar** gangs grandes. El número de decisiones
de scheduling es trivial; lo difícil es que un job de 512 GPUs necesita 64 nodos libres **en el mismo bloque** a la vez.

---

## 2. Cuentas de servilleta

```text
 flota   128 nodos H100 (1.024 GPU) + 64 B200 (512 GPU)
 bloques 32 nodos = 256 GPU -> 4 bloques H100 + 2 bloques B200
 un job de 1.024 H100 = los 4 bloques H100 = TODA la partición
 decisiones: ~2.000 jobs/día (*ilustr.*) ~ 1,4/min -> trivial
```

**Fallos** (tasa de Llama 3, guía 06: 419 interrupciones en 54 días con 16.384 GPUs; extrapolación lineal *ilustrativa*):

$$
\lambda_{GPU} = \frac{419}{16.384 \times 54 \times 24} \approx 1{,}97\times10^{-5}\ \text{por GPU-h}
$$

```text
 job de 1.024 GPU: 0,020 fallos/h -> MTBF ~ 49 h
 job de   256 GPU:                   MTBF ~ 198 h
 flota (1.536 GPU): ~0,7 interrupciones/día
 Young tau = sqrt(2 C M), M = 49 h = 178.200 s
   C = 5 s (DCP async)  -> ~1.335 s ~ 22 min
   C = 60 s (síncrono)  -> ~4.624 s ~ 77 min
```

**Coste de preemptar** un job de 512 H100 (*ilustrativo*, 4,50 USD/GPU-h de lista, guía 06):

```text
 con checkpoint al recibir la señal:
   gracia 2 min + rearranque 5 min = 7 min x 512 = 60 GPU-h
   ~ 270 USD
 sin él (pierde de media tau/2 ~ 11 min más):
   18 min x 512 = 154 GPU-h ~ 690 USD
```

**Coste de la ociosidad**: flota a precio de lista ≈ 1.024 × 4,50 + 512 × 8,50 = 8.960 USD/h ≈ 6,5 M USD/mes; **cada 1 % de
GPUs ociosas ≈ 65.000 USD/mes**. Justifica el préstamo entre colas y la preemption.

---

## 3. API

Kubernetes es la API principal; el usuario no ve Kueue salvo dos etiquetas. Objetos reales de Kueue `v1beta2`
([ClusterQueue](https://kueue.sigs.k8s.io/docs/concepts/cluster_queue/), [TAS](https://kueue.sigs.k8s.io/docs/concepts/topology_aware_scheduling/),
[WorkloadPriorityClass](https://kueue.sigs.k8s.io/docs/concepts/workload_priority_class/)):

```text
 Job / JobSet / PyTorchJob (usuario)
   labels:  kueue.x-k8s.io/queue-name: team-a
            kueue.x-k8s.io/priority-class: training-standard
   podTemplate annotations:
     kueue.x-k8s.io/podset-required-topology: <label bloque>
   resources.limits: nvidia.com/gpu: 8   (x N pods)
   terminationGracePeriodSeconds: 180     (checkpoint)
 ClusterQueue (admin, por tenant)
   cohortName, namespaceSelector, queueingStrategy
   resourceGroups[].flavors[]: name, nominalQuota,
     borrowingLimit, lendingLimit
   preemption: withinClusterQueue, reclaimWithinCohort,
     borrowWithinCohort
   admissionChecksStrategy: [preflight-health]
 ResourceFlavor  nodeLabels, topologyName, tolerations
 Topology        levels[]: nodeLabel (bloque, rack, host)
```

Contrato con el job (*ilustrativo*, lo define la plataforma): el contenedor atrapa `SIGTERM`, lanza un checkpoint asíncrono
y sale; publica en una anotación el `step` y la hora del último checkpoint válido. En Slurm, el mismo contrato con
`--requeue` y `--signal`.

---

## 4. Arquitectura

```text
 investigación: sbatch/srun     producto: kubectl, SDK
        |                              |
        v                              v
 +---------------+      +--------------------------------+
 | Slurm         |      | Kueue                          |
 | particiones   |      | LocalQueue -> ClusterQueue     |
 | train / infer |      | (cuota, cohorte, prioridad)    |
 | backfill,     |      | -> AdmissionCheck (salud)      |
 | --switches    |      | -> TAS (bloque > rack > host)  |
 +-------+-------+      +---------------+----------------+
         |                              v
         |                     kube-scheduler (bind)
         v                              v
 +------------------------------------------------------+
 | inventario y topología: labels por nodo y bloque     |
 | salud (SD-03): taints / Slurm DRAIN / pre-flight     |
 +------------------------------------------------------+
         ^                              ^
 gestor de pools: mueve nodos COMPLETOS entre Slurm y
 K8s (drenar en uno, alta en otro; horas, no segundos)
 preemption: víctima -> SIGTERM -> DCP async -> salida
             -> reencolar (mismo bloque si hay hueco)
```

| Componente | Responsabilidad | Tecnología |
| :--- | :--- | :--- |
| Admisión y cuotas | cuota, préstamo, prioridad, gang | Kueue (ClusterQueue, cohortes, `waitForPodsReady`) |
| Colocación | dominio de red mínimo que cabe | Kueue TAS / Slurm topology + `--switches` |
| Binding | pod → nodo | kube-scheduler / `slurmctld` |
| Pre-flight | no entregar nodos dudosos | AdmissionCheck de Kueue / Prolog de Slurm (SD-03) |
| Gestor de pools | reparto de nodos entre K8s y Slurm | controlador propio con drain |
| Preemption | víctimas, señal, reencolado | Kueue + `terminationGracePeriodSeconds`; Slurm `PreemptMode=REQUEUE` + `GraceTime` |
| Inventario | topología y salud por nodo | labels de nodo (NFD/GFD + bloque), taints |

**Estado**: cuotas, préstamos y Workloads en la API de Kubernetes (etcd); en Slurm, `slurmctld` y su `StateSaveLocation`.
Los jobs en marcha **no dependen** del planificador: si cae el plano de control, se deja de admitir, no de entrenar.

---

## 5. Deep dives

### 5.1 Gang + topología

- **Todo o nada**: Kueue admite un Workload solo si cabe entero; con `waitForPodsReady`, si no todos los pods están listos en
  `timeout` (30 min por defecto), cancela la admisión, suspende y reencola con *backoff* (guía 04). Evita el *deadlock* de
  dos jobs medio arrancados.
- **Dominio mínimo**: jobs ≤ 256 GPUs con `podset-required-topology` al nivel de bloque (bisección completa); jobs mayores con
  `podset-preferred-topology` (cruzan bloques solo si no hay otra opción). En Slurm, `--switches=<n>[@max-time]`: el job espera
  hasta `max-time` a tener como mucho `n` switches *leaf* ([sbatch](https://slurm.schedmd.com/sbatch.html)).
- **Por qué importa**: entre bloques la red está sobre-suscrita 1:4. Con NDR (50 GB/s por GPU, guía 06), el AllReduce de DP que
  cruza bloques puede ver del orden de un cuarto de ese ancho de banda en el peor caso (*ilustrativo*). Dentro del nodo, TP
  por NVLink (450 GB/s por sentido): **TP nunca cruza nodo**, y PP/DP son los que cruzan bloques (guía 02).
- **Anti-fragmentación** (*ilustrativo*, heurística de diseño): *best-fit* por nivel: los jobs pequeños se colocan en el bloque
  **más lleno** donde quepan, para dejar bloques enteros libres para los grandes; nunca se reparte un job de 8 GPUs entre
  dos nodos.

### 5.2 Prioridades, cuotas y equidad

- **ClusterQueue por tenant** con `nominalQuota` = contrato. Tenants *best effort*: cuota nominal 0 y solo préstamo. Todas en una
  `Cohort` por tipo de GPU, con `borrowingLimit`/`lendingLimit` para no regalar toda la reserva.
- **Contrato de 512 H100**: su ClusterQueue con `reclaimWithinCohort: Any`; cuando vuelve, Kueue desaloja a quien la tenía
  prestada (guía 04 y [preemption](https://kueue.sigs.k8s.io/docs/concepts/preemption/)). Ese es el giro del enunciado.
- **WorkloadPriorityClass** (`kueue.x-k8s.io/priority-class`): la prioridad del Workload es independiente de la del Pod y
  decide orden de cola y preemption. Valores *ilustrativos*: inferencia 10.000, fine-tuning 2.000, pre-entrenamiento 1.000,
  batch 100.
- **Inferencia +64 GPUs en 5 min**: cola de inferencia con prioridad máxima y `borrowWithinCohort` sobre lo de menor prioridad;
  el tiempo real es gracia de la víctima + arranque de réplica (SD-01). Para no depender de desalojar entrenamiento, una franja
  de capacidad se ocupa **solo** con batch preemptible (*buffer* que se vacía en segundos).

### 5.3 Inanición de jobs grandes

Un job de 1.024 H100 necesita la partición H100 **entera**. Con jobs pequeños entrando sin parar, nunca se libera.

- **Slurm**: el *backfill* (`SchedulerType=sched/backfill`, [slurm.conf](https://slurm.schedmd.com/slurm.conf.html)) reserva
  recursos para el job de mayor prioridad y solo arranca jobs menores que **terminan antes** de esa reserva; exige límites de
  tiempo honestos.
- **Kueue** admite por cuota, no por reservas futuras con duración. Opciones: `queueingStrategy: StrictFIFO` en la cola del
  tenant (bloquea detrás de la cabeza), **ventanas programadas** para runs gigantes (drenar la partición con antelación) o
  limitar el tamaño máximo por job (p. ej. 512) salvo reserva acordada.
- Respuesta Senior: los runs de toda-la-partición son **eventos planificados**, no jobs de cola.

### 5.4 Preemption con checkpoint

1. **Selección de víctimas**: menor prioridad; a igualdad, la que libera el dominio que necesita el preemptor (liberar 8 nodos
   en bloques distintos no ayuda a un job `required` de bloque); evitar las que arrancaron hace menos de un mínimo (anti-thrash,
   *ilustrativo* 30 min).
2. **Señal**: en Kubernetes, el desalojo borra los pods: `SIGTERM` y, tras `terminationGracePeriodSeconds`, `SIGKILL`
   ([pod termination](https://kubernetes.io/docs/concepts/workloads/pods/pod-lifecycle/#pod-termination); 30 s por defecto,
   insuficiente para entrenar: súbelo). En Slurm, `PreemptMode=REQUEUE` y `GraceTime`: envía `SIGCONT` y `SIGTERM` al momento
   y `SIGKILL` al agotar la gracia ([preempt](https://slurm.schedmd.com/preempt.html)); `--signal=B:USR1@120` avisa antes del
   límite de tiempo y `--requeue` relanza con el mismo job ID ([sbatch](https://slurm.schedmd.com/sbatch.html)).
3. **Checkpoint**: DCP `async_save` copia a memoria de CPU (lo único bloqueante) y escribe en segundo plano; el job sale cuando
   el *staging* local está a salvo; la subida remota la termina el agente del nodo (SD-04). Con esto, el trabajo perdido ≈
   la gracia, **no** $\tau/2$: elegir víctima por "último checkpoint" pasa a ser secundario.
4. **Reencolado** con la misma prioridad y antigüedad; al reanudar, DCP re-particiona si cambia el número de GPUs (guía 04).

Trampa a evitar: DRA **no** soporta preemption en el scheduler (guía 04). Para GPUs de entrenamiento preemptible, device plugin
+ Kueue; DRA donde no haga falta desalojar.

---

## 6. Fallos

| Fallo | Detección | Mitigación |
| :--- | :--- | :--- |
| Gangs parciales que se bloquean | pods `Pending` con admisión hecha | `waitForPodsReady` (timeout, reencola con backoff) |
| Nodo cae dentro de un job de 512 | XID/health (SD-03), pod falla | taint/DRAIN; reinicio del gang completo desde checkpoint con **nodo de repuesto** en el mismo bloque |
| Straggler (lento, sin XID) | tiempo de paso por rank (p32) | drenar y reanudar con repuesto (guía 03) |
| Inanición de jobs grandes | edad del job en cola | backfill con reserva / StrictFIFO / ventanas |
| Tormenta de preemptions | preemptions/h, GPU-h perdidas | mínimo de ejecución, presupuesto de desalojos por tenant |
| Labels de topología erróneos | auditoría inventario vs red | fuente de verdad única; nodo sin label = no admisible para TAS |
| Plano de control caído | API/Kueue no responden | HA del control plane; los jobs siguen; se pausa la admisión |
| Nodos ociosos por préstamo mal configurado | asignadas/sanas < 90 % | revisar `lendingLimit`, cola batch de relleno |

Repuestos (*ilustrativo*): 1 nodo libre por bloque (≈3 %) cuesta ~3 % de capacidad y convierte "esperar a que haya 64 nodos
en el bloque" en un reinicio en minutos.

---

## 7. Trade-offs

| Decisión | Alternativa descartada | Por qué |
| :--- | :--- | :--- |
| Kueue sobre kube-scheduler | Volcano | ambos dan gang (`minMember` en Volcano); Kueue añade cohortes, préstamo y TAS (API `v1beta2`) |
| K8s + partición Slurm por nodos completos | solo uno de los dos | investigación vive en `srun`; producto e inferencia en K8s; salud y topología comunes (guía 04) |
| TAS `required` ≤ bloque | colocación libre | 1:4 entre bloques; el AllReduce cruzado domina el paso |
| Checkpoint al recibir la señal | elegir víctima por último checkpoint | pierde ≈ gracia en vez de $\tau/2$ y simplifica la selección |
| Repuestos por bloque | 100 % asignable | MTBF de 2 días en jobs de 1.024: los reinicios son rutina |
| Device plugin para entrenamiento | DRA en todo | DRA sin preemption en el scheduler |

---

## 8. Métricas y alertas

- **Utilización**: GPUs asignadas / GPUs sanas; **efectiva**: `DCGM_FI_PROF_GR_ENGINE_ACTIVE` (o `..._UTIL_RATIO` con
  dcgm-exporter ≥ 4.9, guía 03) ponderada por job. Asignada alta + efectiva baja = jobs esperando datos o red.
- **Colas**: espera hasta admisión p50/p95 por prioridad y tenant; edad del job más antiguo; préstamo actual por cohorte.
- **Fragmentación** (*ilustrativo*): GPUs libres que no sirven al gang pendiente más grande en su dominio requerido.
- **Preemption**: desalojos/h, GPU-h perdidas, duración de la gracia real frente a la configurada.
- **Goodput del clúster**: GPU-h productivas (pasos completados) / GPU-h asignadas.
- **Alertas**: espera p95 de prioridad alta > 15 min sostenida; job grande > 24 h en cola; asignadas/sanas < 85 % con cola no
  vacía (préstamo roto); preemptions > presupuesto.

---

## 9. Coste

- Flota a precio de lista ≈ 6,5 M USD/mes (sección 2). La palanca no es el scheduler en sí (barato) sino la **utilización**:
  cada punto porcentual son ~65.000 USD/mes; la preemption con checkpoint de un job de 512 cuesta ~270 USD (*ilustrativo*).
- El buffer de repuestos (~3 %) y la capacidad de inferencia en espera son coste explícito que se defiende con números de MTBF
  y SLO.

---

## 10. Evolución

- **×10 GPUs**: varios clústeres; colas federadas por encima (MultiKueue de Kueue es la pieza a evaluar) y un catálogo de
  capacidad por región.
- **NVL72** (dominio NVLink de 72 GPUs, guía 06): la topología gana un nivel; TP/EP pueden crecer dentro del rack y el nivel
  `required` pasa a ser el dominio NVLink.
- **Workload API nativa** de Kubernetes (`GenericWorkload`, Beta en 1.37 y desactivada por defecto, guía 04): seguirla, no
  depender aún.

---

## 11. Qué diferencia a un candidato Senior aquí

- Ve que un job de 1.024 H100 es **toda la partición** y lo trata como evento planificado, no como problema de cola.
- Explica el coste de preemptar en GPU-h y por qué **checkpoint-on-signal** cambia la selección de víctimas.
- Usa los nombres reales (`reclaimWithinCohort`, `waitForPodsReady`, `podset-required-topology`, `GraceTime`, `--switches`) y
  no confunde gang de K8s con `PreemptMode=GANG` de Slurm.
- Sabe la limitación de DRA con preemption y dónde no usarlo.
- Dimensiona repuestos a partir del MTBF y pone métricas de **fragmentación** y goodput, no solo de "utilización".

**Conexión con lo practicado**: [lab K8s GPU](../../../b5_4_k8s_gpu_lab/LAB_EXERCISES.md) (ejercicios 1–3: gang, preemption,
topología), [lab Slurm](../../../b5_5_slurm_lab/LAB_SLURM.md) (particiones con `PriorityTier`, `PreemptMode=REQUEUE`,
checkpoint/restart), p32 (stragglers), p34 (DAG de jobs con dependencias), p35 (reencolado con backoff).
