# 08 · Multi-tenancy, aislamiento y visibilidad de coste

**Cómo usar esta guía.** 5 micro-lecturas de ≈15 min (≈75 min). Responde a "varios equipos comparten un clúster de GPUs: ¿cómo
los aíslas, cómo repartes con justicia y cómo sabe cada uno lo que gasta?". Versiones consultadas el **2026-11-30**: docs de
Kubernetes con feature gates hasta **1.37**, **Kueue v0.21.0** (config `v1beta2`), **NVIDIA device plugin v0.20.2**, **OpenCost
v1.121.5** (proyecto CNCF **Incubating**). El bloque de coste es **solo teoría** (sin laboratorio). Precios, umbrales y PromQL
son *ilustrativos*. MIG, time-slicing, cohortes y préstamo de Kueue están en la [guía 04](04_k8s_and_slurm_for_ai.md); las
métricas DCGM en la [guía 03](03_gpu_reliability_xid_dcgm.md). Aquí no se repiten.

---

## Micro-lectura 1 · Modelos de tenancy y control de recursos (≈15 min)

### Tres modelos

```text
 namespace/equipo   vcluster/equipo   clúster/equipo
 [ns-a][ns-b]       [cp-a][cp-b]      [K8s A] [K8s B]
 1 control plane    CP virtual        todo separado
 barato, blando  -> intermedio ->     caro, duro
```

([Multi-tenancy](https://kubernetes.io/docs/concepts/security/multi-tenancy/))

- **Soft vs hard**: "hard" implica aislamiento fuerte entre tenants que **no se fían** entre sí; "soft", más débil. La doc
  insiste en que es un **espectro**, no dos casillas.
- **Namespace por tenant**: coste despreciable y bien soportado, pero difícil de configurar bien y **no cubre recursos no
  namespaced** (CRDs, StorageClasses, webhooks).
- **Control plane virtual por tenant**: API server, controller manager y etcd propios; útil "cuando el namespace no basta pero
  los clústeres dedicados no son deseables".
- **Clúster por tenant**: aislamiento máximo; hay que pesar su coste y complejidad de gestión.

En una plataforma interna de ML (equipos de la misma empresa) lo habitual es **soft multi-tenancy por namespace** + nodos GPU
compartidos, endurecido donde haga falta (datos sensibles → pool o clúster propio).

### Las cuatro piezas por namespace

| Objeto | Para qué |
| :--- | :--- |
| RBAC (Role/RoleBinding) | quién puede hacer qué en el ns |
| ResourceQuota | tope agregado del ns |
| LimitRange | defaults y min/max por pod/contenedor |
| PriorityClass | orden y preemption de pods |

- **ResourceQuota** limita el consumo **agregado por namespace**. Para recursos extendidos (GPUs) no hay sobre-suscripción, así que
  **solo se admite el prefijo `requests.`**: `requests.nvidia.com/gpu: 4`
  ([Resource quotas](https://kubernetes.io/docs/concepts/policy/resource-quotas/)).
- Con **`scopeSelector`** de tipo `PriorityClass` una cuota solo cuenta los pods de esa prioridad (p. ej. limitar cuántos pods
  `high` crea cada equipo).
- **LimitRange** restringe `requests`/`limits` por objeto en un namespace y pone valores por defecto
  ([LimitRange](https://kubernetes.io/docs/concepts/policy/limit-range/)).
- **PriorityClass**: valores de usuario hasta **1.000.000.000**; por encima, reservado a `system-cluster-critical` y
  `system-node-critical`. `preemptionPolicy: Never` adelanta en la cola pero no desaloja
  ([Pod priority](https://kubernetes.io/docs/concepts/scheduling-eviction/pod-priority-preemption/)).

!!! warning "Prioridades y tenants no confiables"
    La doc avisa: un usuario malicioso puede crear pods con la máxima prioridad y desalojar a los demás. Limítalo con
    ResourceQuota por PriorityClass. Con Kueue, la prioridad de cola va en una **WorkloadPriorityClass** que pone la
    plataforma ([guía 07](07_ray_flyte_ml_platform.md)).

```yaml
apiVersion: v1
kind: ResourceQuota
metadata: { name: gpu-quota, namespace: team-a }
spec:
  hard:
    requests.nvidia.com/gpu: "16"   # ilustrativo
    requests.cpu: "256"
    requests.memory: 2Ti
```

**ResourceQuota vs Kueue:** la cuota de K8s es un **muro** (el pod se rechaza en admisión); Kueue es una **cola** (el job espera,
puede tomar prestado y se le puede reclamar). En una plataforma GPU se usan ambos: ResourceQuota como límite duro de seguridad y
Kueue para el reparto dinámico ([guía 04](04_k8s_and_slurm_for_ai.md)).

### Autoevaluación

??? question "¿Por qué `limits.nvidia.com/gpu` no vale en una ResourceQuota?"
    Porque los recursos extendidos no admiten sobre-suscripción (request = limit), así que la doc solo permite el prefijo
    `requests.` para ellos: `requests.nvidia.com/gpu`.

??? question "¿Namespace, vcluster o clúster por tenant para tres equipos internos y uno externo?"
    Internos: namespace por equipo (barato, RBAC + cuotas + NetworkPolicy). Externo o con datos regulados: como mínimo nodos
    dedicados; si necesita instalar CRDs o webhooks propios, control plane virtual; si no se confía en él o lo exige el
    regulador, clúster (y hardware) dedicado.

??? question "Un equipo con ResourceQuota de 16 GPUs lanza un job de 32. ¿Qué pasa con y sin Kueue?"
    Sin Kueue: los pods que superan la cuota se rechazan en admisión y el job queda a medias o fallando. Con Kueue: el Workload
    se queda en cola (o toma prestado de la cohorte si se permite), sin crear pods hasta ser admitido entero.

---

## Micro-lectura 2 · Aislamiento de red, seguridad y nodos (≈15 min)

### Red: default-deny

Empieza con una política que **deniega todo** y permite DNS; evita `namespaceSelector: {}` vacío
([Multi-tenancy](https://kubernetes.io/docs/concepts/security/multi-tenancy/)).

```yaml
apiVersion: networking.k8s.io/v1
kind: NetworkPolicy
metadata: { name: default-deny-all, namespace: team-a }
spec:
  podSelector: {}
  policyTypes: [Ingress, Egress]
```

!!! warning "Sin CNI compatible, no hace nada"
    Crear una NetworkPolicy sin un plugin de red que la implemente **no tiene efecto**
    ([NetworkPolicy](https://kubernetes.io/docs/concepts/services-networking/network-policies/)). Verifícalo en el clúster.

En entrenamiento distribuido, recuerda permitir el tráfico **entre los pods del mismo job** (rendezvous c10d, NCCL); el tráfico
RDMA por NICs secundarias no siempre pasa por la CNI principal.

### Seguridad de pods y credenciales

- **Pod Security Admission** (estable desde 1.25): niveles `privileged`, `baseline`, `restricted`; modos `enforce`, `audit`,
  `warn`; etiqueta `pod-security.kubernetes.io/<MODE>: <LEVEL>` en el namespace
  ([PSA](https://kubernetes.io/docs/concepts/security/pod-security-admission/)).
- **Secrets**: por defecto se guardan **sin cifrar en etcd**, y quien puede crear pods en un namespace puede leer sus Secrets.
  Pasos: cifrado en reposo, RBAC mínimo, restringir a contenedores concretos y valorar un *secret store* externo
  ([Secrets](https://kubernetes.io/docs/concepts/configuration/secret/)).
- **Identidad**: una ServiceAccount por tenant/job y federación con el IAM del cloud (*workload identity*) en vez de claves
  estáticas ([Service accounts](https://kubernetes.io/docs/concepts/security/service-accounts/)).
- **Imágenes**: registros permitidos, firmas y prohibir `:latest`, aplicado con **ValidatingAdmissionPolicy** (CEL, estable desde
  1.30) ([VAP](https://kubernetes.io/docs/reference/access-authn-authz/validating-admission-policy/)).

### Nodos: taints, pools y sandboxes

- **Node isolation**: un conjunto de nodos dedicado a un tenant con **taints** que solo toleran sus pods; un webhook mutante puede
  añadir tolerations y afinidad automáticamente. Tiene menos problemas de compatibilidad y rendimiento que el sandboxing
  ([Multi-tenancy](https://kubernetes.io/docs/concepts/security/multi-tenancy/)).
- Las cuotas **no protegen** de todo lo compartido (p. ej. tráfico de red): ahí, nodos dedicados (misma doc).
- **Sandboxing** (VM ligera o kernel en espacio de usuario) con GPUs:

| Runtime | GPU | Ojo con |
| :--- | :--- | :--- |
| gVisor | `nvproxy` (`--nvproxy`) | lista de GPUs/drivers, sin MIG |
| Kata | passthrough VFIO a la VM | IOMMU, GPU entera por VM |

- **gVisor**: reenvía ioctls al driver del host con impacto "despreciable" en cargas GPU; soporte oficial T4, A100, A10G, L4,
  H100; versión de driver **exacta**; **MIG no soportado**; y protege mucho menos frente a fallos del **propio driver NVIDIA**
  ([gVisor GPU](https://gvisor.dev/docs/user_guide/gpu/)).
- **Kata**: cada pod en una VM; el GPU Operator despliega VFIO Manager y un Sandbox Device Plugin para pasar GPUs completas a la
  VM; requiere IOMMU ([GPU Operator + Kata](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/26.7/deploy-kata-containers.html)).

### Autoevaluación

??? question "Aplicas default-deny y el entrenamiento multi-nodo se cuelga en el arranque. ¿Qué falta?"
    Permitir el tráfico entre pods del mismo job (rendezvous, puertos de NCCL) y DNS. Una política que permita ingress/egress
    entre pods con la etiqueta del job dentro del namespace lo resuelve.

??? question "¿Por qué un Secret no está 'protegido' solo con RBAC sobre `secrets`?"
    Porque quien puede crear un pod (o un Deployment) en el namespace puede montar el Secret y leerlo. Hace falta separar
    namespaces por nivel de confianza, cifrado en reposo y, mejor, identidades federadas en vez de claves.

??? question "¿gVisor o Kata para inferencia multi-tenant con GPUs?"
    gVisor: menos sobrecarga y más denso, pero con lista cerrada de GPUs/drivers, sin MIG y poca protección ante bugs del
    driver. Kata: frontera de VM más fuerte, pero GPU completa por VM (adiós a compartir) y más operación (IOMMU, VFIO).
    A menudo la respuesta pragmática es nodos dedicados por tenant sensible.

---

## Micro-lectura 3 · Compartir GPU con justicia: MPS, ruido y DRF (≈15 min)

### CUDA MPS (lo que no está en la guía 04)

MPS es un servidor que hace de **conexión compartida a la GPU** para varios procesos cliente: mejora la utilización y reduce
cambios de contexto, con particionado de memoria y de SMs ([MPS](https://docs.nvidia.com/deploy/mps/index.html)).

- Desde Volta, los clientes MPS tienen **espacios de direcciones aislados**, pero un **fallo fatal** de un cliente afecta a los
  clientes de esa GPU (sin decir quién lo causó); los de otras GPUs no se ven afectados. Hasta 60 contextos cliente por
  dispositivo ([When to use MPS](https://docs.nvidia.com/deploy/mps/when-to-use-mps.html)).
- **Device plugin**: soporte MPS **experimental** desde v0.15.0; con `sharing.mps.resources[].replicas: N` cada réplica recibe
  **1/N de memoria y cómputo**, limitados por el daemon MPS; solo `nvidia.com/gpu` sobre **GPUs completas** y **no** con MIG
  ([k8s-device-plugin](https://github.com/NVIDIA/k8s-device-plugin)).

| | Time-slicing | MPS | MIG |
| :--- | :---: | :---: | :---: |
| Memoria aislada | no | límite por cliente | sí (HW) |
| Cómputo repartido | por turnos | % de SMs | sí (HW) |
| Fallos aislados | no | no (misma GPU) | sí |

### Vecinos ruidosos (más allá de la GPU)

```text
 recurso         síntoma
 PCIe / host     dataloader lento
 NVLink/switch   AllReduce lento
 red (RDMA)      stragglers entre jobs
 storage         checkpoints que tardan
 CPU / RAM       GPU esperando datos
```

Ni MIG ni las cuotas aíslan red ni almacenamiento compartidos. Mitigación: colocar por topología (Kueue TAS,
[guía 04](04_k8s_and_slurm_for_ai.md)), nodos completos para jobs grandes, QoS de red/almacenamiento y detección de stragglers
([guía 03](03_gpu_reliability_xid_dcgm.md)).

### Dominant Resource Fairness (DRF)

Ghodsi et al., **NSDI 2011** ([paper](https://www.usenix.org/conference/nsdi11/dominant-resource-fairness-fair-allocation-multiple-resource-types)):
la **dominant share** de un usuario es la mayor de sus cuotas sobre cada recurso; DRF aplica **max-min fairness sobre las dominant
shares** (maximiza la menor, luego la siguiente…). Cumple *sharing incentive*, *strategy-proofness*, *envy-freeness* y
eficiencia de Pareto; se implementó en Mesos.

Ejemplo del paper: 9 CPU y 18 GB; A pide ⟨1 CPU, 4 GB⟩ por tarea, B ⟨3 CPU, 1 GB⟩.

$$
s_A = \max\left(\tfrac{1}{9},\tfrac{4}{18}\right)=\tfrac{2}{9}\ (\text{mem}),\quad
s_B = \max\left(\tfrac{3}{9},\tfrac{1}{18}\right)=\tfrac{1}{3}\ (\text{CPU})
$$

DRF da 3 tareas a A (3 CPU, 12 GB) y 2 a B (6 CPU, 2 GB): ambos con dominant share **2/3**. En un clúster GPU, los recursos son
GPU, CPU, RAM (y a veces red): un equipo de preprocesado es "dominante en CPU" y uno de entrenamiento "dominante en GPU".

### Fair sharing en Kueue

([Preemption · Fair Sharing](https://kueue.sigs.k8s.io/docs/concepts/preemption/), estable desde v0.7)

```yaml
apiVersion: config.kueue.x-k8s.io/v1beta2
kind: Configuration
fairSharing:
  preemptionStrategies:
  - LessThanOrEqualToFinalShare
  - LessThanInitialShare
```

- Cada ClusterQueue (y cada Cohort) tiene un **share value** que resume lo que toma prestado frente a las demás, ponderado por
  `.spec.fairSharing.weight`; quien no supera su cuota tiene share **0**. Kueue ordena admisiones y elige víctimas de preemption
  por ese valor. Funciona con `withinClusterQueue` y `reclaimWithinCohort`, **no** con `borrowWithinCohort`.
- `LessThanOrEqualToFinalShare`: se puede desalojar si el share del que entra, ya admitido, queda ≤ al de la víctima sin la carga
  desalojada; `LessThanInitialShare`: si queda estrictamente < al de la víctima con la carga aún admitida.
- **Admission Fair Sharing** (beta desde v0.15, activo por defecto): dentro de una ClusterQueue ordena por el **uso histórico** de
  cada LocalQueue (`usageHalfLifeTime`, `usageSamplingInterval`, `resourceWeights`), con
  `spec.admissionScope.admissionMode: UsageBasedAdmissionFairSharing` en la ClusterQueue y `spec.fairSharing.weight` en la
  LocalQueue ([Admission Fair Sharing](https://kueue.sigs.k8s.io/docs/concepts/admission_fair_sharing/)).

### Autoevaluación

??? question "MPS con 4 réplicas por GPU: un cliente hace un acceso ilegal a memoria. ¿Qué pasa con los otros 3?"
    Su memoria está aislada (espacios de direcciones separados desde Volta), pero el fallo fatal se propaga a los clientes de
    esa GPU: los 4 lo ven. Por eso MPS sirve para cargas de confianza (inferencia del mismo equipo), no para tenants hostiles.

??? question "Explica DRF en 30 segundos con GPUs."
    Para cada equipo, calcula su fracción de cada recurso (GPU, CPU, RAM); su dominant share es la mayor. DRF da el siguiente
    recurso a quien tenga menor dominant share. Así un equipo intensivo en CPU no se queda las CPUs que necesitan los jobs de
    GPU, y nadie gana mintiendo sobre lo que pide.

??? question "¿Qué diferencia hay entre fair sharing por preemption y Admission Fair Sharing en Kueue?"
    El primero reparte entre **ClusterQueues/cohortes** lo que se presta, usando el share value para ordenar y elegir víctimas.
    El segundo ordena, **dentro** de una ClusterQueue, las cargas de distintas LocalQueues según su uso reciente (con
    semivida), para que un equipo que acaba de consumir mucho no vuelva a colarse.

??? question "¿Por qué una cuota de GPUs no evita que un job degrade a otro?"
    Porque comparten PCIe, NVLink/switches, red y almacenamiento, que ni la cuota ni MIG reparten. Se mitiga con colocación
    por topología, nodos completos y QoS, y se detecta con métricas de stragglers.

---

## Micro-lectura 4 · Visibilidad de coste: modelo OpenCost (teoría) (≈15 min)

OpenCost es un proyecto **CNCF Incubating** (aceptado el 17-06-2022, Incubating desde el 25-10-2024,
[CNCF](https://www.cncf.io/projects/opencost/)). Su especificación define cómo repartir el coste de un clúster
([OpenCost spec](https://opencost.io/docs/specification)).

### El modelo

```text
 Coste total = activos + overhead
 activos = asignado a cargas + idle
 asignado = max(request, uso) x horas x precio
 idle = activos - asignado a cargas
```

- **Overhead**: lo necesario para operar el clúster (p. ej. la tarifa de gestión del proveedor, coste del equipo operador).
- **Allocation cost**: crece con el tiempo **provisionado**, se use o no. Para recursos con coste de asignación, la cantidad es
  **max(request, uso)**: pedir 8 GPUs y usar 1 cuesta 8; pasarse del request (CPU) cuesta lo usado.
- **Usage cost**: por unidad consumida (bytes de egress, balanceador).
- **Idle**: parte de los activos que no está asignada a ninguna carga; `idle % = idle / costes de asignación`.
- **Costes compartidos** (idle, overhead, `kube-system`, monitorización): se pueden repartir **uniformemente**, **en proporción**
  al consumo de cada tenant o por una **métrica propia** (p. ej. egress).
- **GPU**: misma regla (el mayor de pedido y usado); si el proveedor factura el nodo entero, la spec propone repartir su precio
  entre CPU, RAM y GPU con **ratios**.

### La Allocation API (concepto)

`GET /allocation` (puerto 9003 por defecto) con `window` (obligatorio: `today`, `7d`…), `aggregate` (`namespace`, `controller`,
`pod`, `label:<k>`, `annotation:<k>`…), `step`, `resolution`, `includeIdle` (devuelve `__idle__`), `shareIdle` e `idleByNode`
([API](https://opencost.io/docs/integrations/api)).

```text
/allocation?window=7d&aggregate=label:team
  &includeIdle=true&shareIdle=false
```

La calidad del reparto depende de las **etiquetas**: `team`, `project`, `cost-center`, `job-id` obligatorias en todo pod (la
plataforma las inyecta y una ValidatingAdmissionPolicy rechaza lo que no las lleve). Sin etiquetas, todo cae en "sin asignar".

### Showback vs chargeback

FinOps Foundation: **showback** informa del consumo a los equipos sin cargarlo a su P&L; **chargeback** lo imputa a sus
presupuestos en el sistema financiero. Ninguno es "más maduro"; showback siempre hace falta y chargeback depende de la política
contable ([Invoicing & Chargeback](https://www.finops.org/framework/capabilities/invoicing-chargeback/)).

### Métricas unitarias

| Métrica | Fórmula |
| :--- | :--- |
| GPU-h asignadas | Σ GPUs pedidas × horas |
| GPU-h útiles | Σ GPU-h × utilización DCGM |
| Eficiencia | útiles / asignadas |
| Coste por run | GPU-h del run × precio + storage |
| Coste por 1M tokens | coste/h ÷ (tokens/h ÷ 10⁶) |

Ejemplo *ilustrativo*: GPU a 2,50 $/h que sirve 2.000 tok/s → 7,2 M tok/h → **0,35 $/M tokens** a plena carga; si la carga media
es del 40 % de esa capacidad, **0,87 $/M tokens**. Moraleja: el coste unitario lo decide la **utilización**, no el precio de lista.

### GPUs "asignadas pero ociosas"

Cruza lo asignado (requests de `nvidia.com/gpu` por pod) con DCGM por pod (el exporter añade `pod`, `namespace` y `container`
con `--kubernetes`, [guía 03](03_gpu_reliability_xid_dcgm.md)):

```text
# PromQL ilustrativo (exporter >= 4.9)
avg_over_time(
  DCGM_FI_PROF_GR_ENGINE_UTIL_RATIO[2h]) < 0.05
# -> pods con GPU reservada y casi sin uso
```

Con time-slicing DCGM no atribuye por contenedor ([guía 04](04_k8s_and_slurm_for_ai.md)): la atribución de coste por tenant
pide GPU completa o MIG.

### Autoevaluación

??? question "Un equipo pide 8 GPUs y usa de media 2. ¿Cuánto le imputa OpenCost y por qué?"
    8: la asignación es max(request, uso) y las GPUs se cobran por tiempo provisionado. Es intencionado: las otras 6 no estaban
    disponibles para nadie más. Lo útil es enseñarle la eficiencia (2/8) junto al coste.

??? question "¿Qué es el coste idle y qué haces con él?"
    Lo que cuesta la capacidad del clúster que no está asignada a ninguna carga. Opciones: mostrarlo aparte (para que la
    plataforma lo reduzca con autoscaling o mejor *bin packing*) o repartirlo (`shareIdle`) entre tenants, de forma uniforme
    o proporcional. Repartirlo esconde el problema; mostrarlo aparte crea el incentivo correcto para la plataforma.

??? question "¿Showback o chargeback para empezar?"
    Showback: no exige integración contable y ya cambia comportamientos. Chargeback llega cuando el etiquetado es fiable y
    finanzas acepta el modelo de reparto (idle, compartidos). Según FinOps, uno no es más maduro que el otro.

??? question "¿Por qué 'coste por GPU-hora' no basta para un equipo de inferencia?"
    Porque no dice nada del valor producido. Coste por millón de tokens o por petición incorpora la utilización y el
    throughput: dos equipos con el mismo gasto en GPU-h pueden diferir varias veces en coste por token.

---

## Micro-lectura 5 · Monitorizar una plataforma GPU multi-tenant (≈15 min)

### Qué mide cada capa

```text
 usuario   : ¿cuánto espero? ¿acaba bien?
 cola      : pending, admisión, desalojos
 GPU       : asignada vs usada, XID
 coste     : GPU-h, idle, €/run
```

### Métricas de Kueue que importan

([Kueue metrics](https://kueue.sigs.k8s.io/docs/reference/metrics/))

| Métrica | Uso |
| :--- | :--- |
| `kueue_pending_workloads` | cola por ClusterQueue (`active`/`inadmissible`) |
| `kueue_admission_wait_time_seconds` | espera hasta admisión (histograma) |
| `kueue_admission_attempt_duration_seconds` | latencia del ciclo de admisión |
| `kueue_evicted_workloads_total` | desalojos por `reason` |
| `kueue_preempted_workloads_total` | preemptions por `reason` |
| `kueue_cluster_queue_resource_usage` | uso vs cuota (opcional) |

- Las métricas de recursos por ClusterQueue (`..._resource_usage`, `..._nominal_quota`, `..._borrowing_limit`) exigen
  `metrics.enableClusterQueueResources`.
- Por LocalQueue (por equipo) existen `kueue_local_queue_*` tras el feature gate **alpha** `LocalQueueMetrics`.
- `reason` de desalojo: `Preempted`, `PodsReadyTimeout`, `NodeFailures`…; de preemption: `InClusterQueue`,
  `InCohortReclamation`, `InCohortFairSharing`, `InCohortReclaimWhileBorrowing`.

### SLOs por tenant (*ilustrativos*)

| SLI | Objetivo ejemplo |
| :--- | :--- |
| p95 espera en cola (prioridad alta) | < 15 min |
| jobs que terminan sin fallo de plataforma | > 99 % |
| latencia del API de submit | p99 < 1 s |
| GPUs asignadas con uso > 5 % | > 90 % |

```text
# PromQL ilustrativo: p95 de espera por ClusterQueue
histogram_quantile(0.95, sum by (le, cluster_queue)
  (rate(kueue_admission_wait_time_seconds_bucket[1h])))
```

**Tasa de éxito por clase de fallo:** la plataforma etiqueta cada fin de job con su clase (usuario, infraestructura/XID,
expropiación, cancelado; ver [guía 07](07_ray_flyte_ml_platform.md)). El SLO de la plataforma solo cuenta los fallos que **son
suyos**: si un equipo sube su tasa de fallos por bugs propios, no debe consumir el *error budget* de la plataforma.

### Dashboards y alertas

- **Por tenant**: GPUs asignadas vs usadas, cola y espera, coste de la semana, jobs por estado.
- **Plataforma**: desalojos por `PodsReadyTimeout` (señal de nodos rotos o imágenes lentas), XID por nodo, nodos drenados,
  préstamo entre cohortes.
- Alertas sobre **síntomas** (espera p95 fuera de SLO, éxito bajo por fallos de plataforma), no sobre cada métrica; el detalle
  de SLOs y burn rate está en Curso 2 · B4.

### Ángulo de sector regulado (genérico)

- **Trazabilidad**: auditoría del API server de Kubernetes ([Auditing](https://kubernetes.io/docs/tasks/debug/debug-cluster/audit/))
  más el log propio de la plataforma (quién lanzó qué job, con qué imagen, datos y aprobación).
- **Residencia de datos**: pools o clústeres por región y políticas que impiden programar cargas con datos de una región en otra.
- **Mínimo privilegio**: RBAC por namespace, identidades federadas por job, nada de credenciales de larga duración en imágenes.
- **Gestión de cambios**: configuración de colas, cuotas y políticas en Git, revisada y desplegada por GitOps (Curso 2 · B3).

### Autoevaluación

??? question "La espera p95 del equipo A se dispara pero el clúster está al 60 %. ¿Qué miras?"
    `kueue_pending_workloads{status="inadmissible"}` (¿piden un flavor o tamaño que no cabe?), la cuota y el préstamo de su
    ClusterQueue (¿agotó nominal y la cohorte no presta?), fragmentación (GPUs libres repartidas en nodos sin hueco para un
    job de 8) y desalojos por `PodsReadyTimeout`.

??? question "¿Cómo defines la tasa de éxito de la plataforma sin culpar a los usuarios ni esconder fallos?"
    Clasificando cada fallo: usuario (excepción, OOM por config), infraestructura (XID, nodo perdido), expropiación y
    cancelación. El SLO de plataforma cuenta infraestructura y errores propios; los de usuario se muestran al equipo como
    calidad de sus jobs.

??? question "¿Qué señal te indica nodos GPU defectuosos en la cola?"
    Aumento de `kueue_evicted_workloads_total{reason="PodsReadyTimeout"}` o `NodeFailures`, correlado con XID en DCGM sobre los
    mismos nodos: los pods no llegan a estar listos o mueren en arranque.

??? question "Te piden demostrar a un auditor quién entrenó un modelo y con qué datos."
    Log de la plataforma (usuario, spec, imagen por *digest*, versión de datos, aprobación) enlazado con la auditoría del API
    server y el registro de modelos; todo con retención definida e inmutable.

---

## Dónde se profundiza

- [B5.4 · Kubernetes GPU con Kueue y KWOK](../../b5_4_k8s_gpu_lab/README.md): ClusterQueues, cohortes y admisión sin GPU real ·
  [B5.5 · Slurm](../../b5_5_slurm_lab/README.md) (fair-share y QoS en el mundo HPC).
- Coding Gym ([uso local](../01_coding_gym/README.md), [web](../../docs/campus/bootcamp/gym.md)): **p37** Dominant Resource
  Fairness y **p38** admisión de cuota por cohortes con préstamo y *reclaim*; **p36** ciclo de vida de jobs.
- [System design (cuadernos y rúbrica)](../07_system_design_nebius/README.md).
- Guías: [04 · K8s y Slurm](04_k8s_and_slurm_for_ai.md) (MIG, time-slicing, Kueue) · [03 · XID y DCGM](03_gpu_reliability_xid_dcgm.md) ·
  [07 · Ray, Flyte y plataformas](07_ray_flyte_ml_platform.md).
- Curso 2: [B3 · Serving, GitOps y Crossplane](https://theunixroot.github.io/AI-infra-study/docs/campus/curso2/b3-serving-gitops-crossplane/) ·
  [B4 · SRE, SLOs y multi-región](https://theunixroot.github.io/AI-infra-study/docs/campus/curso2/b4-sre-slos-multiregion/).

## Fuentes

- Kubernetes: [Multi-tenancy](https://kubernetes.io/docs/concepts/security/multi-tenancy/), [Resource quotas](https://kubernetes.io/docs/concepts/policy/resource-quotas/), [LimitRange](https://kubernetes.io/docs/concepts/policy/limit-range/), [Pod priority](https://kubernetes.io/docs/concepts/scheduling-eviction/pod-priority-preemption/), [NetworkPolicy](https://kubernetes.io/docs/concepts/services-networking/network-policies/), [Pod Security Admission](https://kubernetes.io/docs/concepts/security/pod-security-admission/), [Secrets](https://kubernetes.io/docs/concepts/configuration/secret/), [Service accounts](https://kubernetes.io/docs/concepts/security/service-accounts/), [ValidatingAdmissionPolicy](https://kubernetes.io/docs/reference/access-authn-authz/validating-admission-policy/), [Auditing](https://kubernetes.io/docs/tasks/debug/debug-cluster/audit/)
- gVisor, [GPU support](https://gvisor.dev/docs/user_guide/gpu/) · NVIDIA GPU Operator, [Kata Containers](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/26.7/deploy-kata-containers.html)
- NVIDIA: [MPS](https://docs.nvidia.com/deploy/mps/index.html), [When to use MPS](https://docs.nvidia.com/deploy/mps/when-to-use-mps.html), [k8s-device-plugin](https://github.com/NVIDIA/k8s-device-plugin) ([releases](https://github.com/NVIDIA/k8s-device-plugin/releases))
- Ghodsi, Zaharia, Hindman, Konwinski, Shenker, Stoica, *Dominant Resource Fairness: Fair Allocation of Multiple Resource Types*, NSDI 2011: <https://www.usenix.org/conference/nsdi11/dominant-resource-fairness-fair-allocation-multiple-resource-types>
- Kueue: [Preemption y Fair Sharing](https://kueue.sigs.k8s.io/docs/concepts/preemption/), [Admission Fair Sharing](https://kueue.sigs.k8s.io/docs/concepts/admission_fair_sharing/), [Fair sharing](https://kueue.sigs.k8s.io/docs/concepts/fair_sharing/), [Metrics](https://kueue.sigs.k8s.io/docs/reference/metrics/), [releases](https://github.com/kubernetes-sigs/kueue/releases)
- OpenCost: [CNCF](https://www.cncf.io/projects/opencost/), [Specification](https://opencost.io/docs/specification), [API](https://opencost.io/docs/integrations/api), [releases](https://github.com/opencost/opencost/releases)
- FinOps Foundation: [Invoicing & Chargeback](https://www.finops.org/framework/capabilities/invoicing-chargeback/)
