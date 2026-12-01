# B5.4 · Ejercicios guiados del laboratorio Kubernetes GPU

Seis ejercicios sobre el clúster local de [`setup_cluster.sh`](setup_cluster.sh) (kind + KWOK + Kueue + simulador DCGM +
Prometheus/Grafana). Contexto teórico: [guía 04 (K8s y Slurm para IA)](https://theunixroot.github.io/AI-infra-study/ai_infra_bootcamp/00_study_guides_mobile/04_k8s_and_slurm_for_ai/)
y [guía 03 (XID, DCGM y stragglers)](https://theunixroot.github.io/AI-infra-study/ai_infra_bootcamp/00_study_guides_mobile/03_gpu_reliability_xid_dcgm/). Visión
general y versiones en el [README](README.md).

!!! warning "Antes de empezar"
    - Todos los comandos se lanzan desde `b5_4_k8s_gpu_lab/`. `kind create cluster` deja activo el contexto
      `kind-b5-gpu-lab`; si trabajas con varios clústeres, añade `--context kind-b5-gpu-lab` a cada `kubectl`.
    - Los nodos GPU son **falsos** (KWOK): los pods pasan a `Running` sin ejecutar nada y no hay GPUs reales. Lo que se
      ejercita es la **planificación, las colas y la operación**, no el rendimiento.
    - Los valores de las métricas son **sintéticos** (deterministas con semilla). Los nombres de métricas, etiquetas,
      campos de API y flags sí salen de la documentación oficial enlazada.
    - Un ejercicio por vez: al acabar cada uno, ejecuta su bloque de **Limpieza**. Las cuotas son compartidas.

Comprobación rápida del punto de partida:

```bash
kubectl get nodes -L nvidia.com/gpu.product,topology.nebius.ai/nvlink-domain   # 8 nodos kwok-* Ready + 2 de kind
kubectl get clusterqueues                     # training-team, inference-team (cohort gpu-pool)
kubectl get localqueues -A                    # training/training-lq, inference/inference-lq
kubectl get workloadpriorityclasses           # inference-critical 10000, training-standard 1000, batch-low 100
```

En los comandos, `workloads` es el recurso `workloads.kueue.x-k8s.io` (nombre corto `kwl`).

---

## Ejercicio 1 · Gang scheduling de un entrenamiento multinodo con Kueue

**Objetivo.** Ver por qué el scheduler por defecto (pod a pod) no sirve para un entrenamiento de 4 nodos y cómo Kueue
admite **todo o nada**: o las 32 GPUs del job, o ningún pod.

**Ficheros.** [`inference-blocker.yaml`](exercises/ex1-gang/inference-blocker.yaml) ·
[`plain-job-no-kueue.yaml`](exercises/ex1-gang/plain-job-no-kueue.yaml) ·
[`training-gang-4x8.yaml`](exercises/ex1-gang/training-gang-4x8.yaml)

**Pasos.**

1. Ocupa 8 H100 con una carga de inferencia (cuota nominal de `inference-team`):

    ```bash
    kubectl apply -f exercises/ex1-gang/inference-blocker.yaml
    kubectl -n inference get workloads,pods -o wide        # Admitted=True, 1 pod Running en un kwok-h100-*
    ```

2. Contraejemplo **sin Kueue**: el mismo entrenamiento 4×8 en el namespace `no-kueue`:

    ```bash
    kubectl apply -f exercises/ex1-gang/plain-job-no-kueue.yaml
    kubectl -n no-kueue get pods -o wide
    kubectl -n no-kueue describe pod -l job-name=train-4x8-plain | grep -A3 Events
    kubectl delete -f exercises/ex1-gang/plain-job-no-kueue.yaml
    ```

3. El mismo entrenamiento **con Kueue**:

    ```bash
    kubectl apply -f exercises/ex1-gang/training-gang-4x8.yaml
    kubectl -n training get jobs,workloads,pods
    kubectl -n training describe workloads | sed -n '/Conditions/,/Events/p'
    kubectl get clusterqueue training-team -o jsonpath='{.status.pendingWorkloads}{"\n"}'
    ```

4. Libera la inferencia y observa la admisión:

    ```bash
    kubectl delete -f exercises/ex1-gang/inference-blocker.yaml
    kubectl -n training get pods -o wide -w             # Ctrl-C cuando estén los 4 Running
    kubectl get clusterqueue training-team -o jsonpath='{range .status.flavorsUsage[*].resources[*]}{.name}{" total="}{.total}{" borrowed="}{.borrowed}{"\n"}{end}'
    ```

5. Mira la configuración de `waitForPodsReady` que activó el setup (timeout de 5 min y reencolado con *backoff*):

    ```bash
    kubectl -n kueue-system get configmap kueue-manager-config -o yaml | grep -A10 'waitForPodsReady:'
    ```

**Qué observar.** En el paso 2, el kube-scheduler arranca 3 pods y deja 1 `Pending` con `FailedScheduling`
(`Insufficient nvidia.com/gpu`): 24 GPUs retenidas sin poder entrenar. En el paso 3, el Job queda **suspendido**, el
Workload sin admitir (mensaje de cuota insuficiente en sus condiciones) y **no se crea ningún pod**. En el paso 4, los 4
pods arrancan juntos, cada uno en un nodo H100 distinto, y `training-team` toma prestadas 16 GPUs de la cohorte.

**Criterio de éxito.**

- [ ] Paso 2: exactamente 3 pods `Running` y 1 `Pending` en `no-kueue`.
- [ ] Paso 3: `kubectl -n training get pods --no-headers | wc -l` devuelve `0` mientras existe el bloqueador.
- [ ] Paso 4: 4 pods `Running` en 4 nodos `kwok-h100-*` distintos; `nvidia.com/gpu total=32 borrowed=16`.
- [ ] Sabes explicar qué añade `waitForPodsReady` a la admisión por cuota (pods admitidos que nunca llegan a `Ready`).

**Limpieza.** `kubectl delete -f exercises/ex1-gang/training-gang-4x8.yaml`

**Documentación.** [Kueue: Run a Job](https://kueue.sigs.k8s.io/docs/tasks/run/jobs/) ·
[ClusterQueue](https://kueue.sigs.k8s.io/docs/concepts/cluster_queue/) ·
[waitForPodsReady](https://kueue.sigs.k8s.io/docs/tasks/manage/setup_wait_for_pods_ready/) ·
[Kubernetes: Schedule GPUs](https://kubernetes.io/docs/tasks/manage-gpus/scheduling-gpus/)

---

## Ejercicio 2 · Preemption: la inferencia recupera su cuota desalojando entrenamiento

**Objetivo.** Ver *borrowing* y `reclaimWithinCohort` en acción: training toma prestada la cuota H100 ociosa de
inference y la devuelve (por desalojo) cuando inference la necesita.

**Ficheros.** [`training-a.yaml`](exercises/ex2-preemption/training-a.yaml) ·
[`training-b.yaml`](exercises/ex2-preemption/training-b.yaml) ·
[`inference-h100.yaml`](exercises/ex2-preemption/inference-h100.yaml) · colas en
[`30-cluster-queues.yaml`](kueue/30-cluster-queues.yaml)

**Pasos.**

1. Dos entrenamientos de 2×8 H100 (16 nominales + 16 prestadas):

    ```bash
    kubectl apply -f exercises/ex2-preemption/training-a.yaml -f exercises/ex2-preemption/training-b.yaml
    kubectl -n training get workloads
    kubectl get clusterqueue training-team -o jsonpath='{range .status.flavorsUsage[*].resources[*]}{.name}{" total="}{.total}{" borrowed="}{.borrowed}{"\n"}{end}'
    ```

2. Llega la inferencia crítica pidiendo 8 H100 de su cuota nominal:

    ```bash
    kubectl apply -f exercises/ex2-preemption/inference-h100.yaml
    kubectl -n inference get workloads,pods -o wide
    kubectl -n training get workloads
    kubectl -n training get events --field-selector reason=Preempted
    kubectl -n training describe workloads | grep -B2 -A6 'Type:.*Evicted\|Type:.*Preempted'
    ```

3. Retira la inferencia y mira qué pasa con el entrenamiento desalojado:

    ```bash
    kubectl delete -f exercises/ex2-preemption/inference-h100.yaml
    kubectl -n training get workloads -w      # Ctrl-C cuando ambos vuelvan a Admitted=True
    ```

**Qué observar.** Con 32 H100 ocupadas por training, la inferencia no cabe; como esa cuota es **suya** y está prestada,
Kueue desaloja **un** Workload de training (condición `Evicted` con razón `Preempted`, más una condición `Preempted`
con el motivo concreto) y lo **reencola**: el Job se suspende y sus pods se borran. El otro entrenamiento sigue
intacto. Al retirar la inferencia, el desalojado vuelve a ser admitido tomando prestado otra vez.

**Criterio de éxito.**

- [ ] La inferencia pasa a `Admitted=True` y su pod a `Running` en un `kwok-h100-*` en menos de 1 min.
- [ ] Exactamente **un** Workload de training queda sin admitir con condición `Evicted` / razón `Preempted`; el otro sigue `Admitted=True`.
- [ ] Uso de H100 durante el paso 2: 16 (training) + 8 (inference) = 24.
- [ ] Sabes responder: ¿por qué `reclaimWithinCohort: Any` desaloja aunque training e inference tuvieran la misma
      prioridad? ¿Qué cambiaría con `LowerPriority`? ¿Para qué sirve `borrowWithinCohort` en `inference-team`?

**Limpieza.** `kubectl delete -f exercises/ex2-preemption/training-a.yaml -f exercises/ex2-preemption/training-b.yaml`

**Documentación.** [Kueue: Preemption](https://kueue.sigs.k8s.io/docs/concepts/preemption/) ·
[Cohort](https://kueue.sigs.k8s.io/docs/concepts/cohort/) ·
[WorkloadPriorityClass](https://kueue.sigs.k8s.io/docs/concepts/workload_priority_class/) ·
[Workload](https://kueue.sigs.k8s.io/docs/concepts/workload/)

---

## Ejercicio 3 · Topología: empaquetar en un dominio NVLink frente a repartir réplicas

**Objetivo.** Usar **Topology-Aware Scheduling (TAS)** de Kueue para que los pods de un entrenamiento caigan en el mismo
dominio de alto ancho de banda, y contrastarlo con `topologySpreadConstraints` para repartir réplicas de inferencia.

!!! note "Etiqueta ilustrativa"
    `topology.nebius.ai/nvlink-domain=rail-0|rail-1` es una etiqueta **de laboratorio**: no es una API ni una etiqueta
    de Nebius. En un HGX/DGX H100 el dominio NVLink es el propio nodo (8 GPUs vía NVSwitch); los dominios NVLink
    multinodo son propios de sistemas como GB200 NVL72, donde GPU Feature Discovery publica `nvidia.com/gpu.clique`.

**Ficheros.** [`nvlink-tas.yaml`](kueue/tas/nvlink-tas.yaml) ·
[`tas-2x8-required.yaml`](exercises/ex3-topology/tas-2x8-required.yaml) ·
[`tas-3x8-required.yaml`](exercises/ex3-topology/tas-3x8-required.yaml) ·
[`tas-3x8-preferred.yaml`](exercises/ex3-topology/tas-3x8-preferred.yaml) ·
[`inference-spread.yaml`](exercises/ex3-topology/inference-spread.yaml)

**Pasos.** Empieza con las colas de los ejercicios 1 y 2 vacías.

1. Crea la topología, el flavor TAS y su cola (`research-tas`, aparte de las colas base):

    ```bash
    kubectl apply -f kueue/tas/nvlink-tas.yaml
    kubectl get topologies,resourceflavors,clusterqueues
    ```

2. Dos pods que **deben** compartir dominio:

    ```bash
    kubectl apply -f exercises/ex3-topology/tas-2x8-required.yaml
    kubectl -n research get pods -o wide
    for n in $(kubectl -n research get pods -o jsonpath='{.items[*].spec.nodeName}'); do
      kubectl get node "$n" -o jsonpath='{.metadata.labels.topology\.nebius\.ai/nvlink-domain}{"\n"}'; done | sort | uniq -c
    kubectl -n research get workloads -o yaml | grep -A12 topologyAssignment
    ```

3. Tres pods que deben compartir dominio (imposible: cada dominio tiene 2 nodos H100):

    ```bash
    kubectl -n research delete job tas-2x8-required
    kubectl apply -f exercises/ex3-topology/tas-3x8-required.yaml
    kubectl -n research get workloads
    kubectl -n research describe workloads | sed -n '/Conditions/,/Events/p'
    ```

4. Lo mismo como **preferencia**:

    ```bash
    kubectl -n research delete job tas-3x8-required
    kubectl apply -f exercises/ex3-topology/tas-3x8-preferred.yaml
    kubectl -n research get pods -o wide            # repite el bucle del paso 2 para contar por dominio
    ```

5. Kubernetes nativo, sin Kueue: 4 réplicas de 1 GPU **repartidas** entre dominios:

    ```bash
    kubectl apply -f exercises/ex3-topology/inference-spread.yaml
    for n in $(kubectl -n no-kueue get pods -l app=llm-replicas -o jsonpath='{.items[*].spec.nodeName}'); do
      kubectl get node "$n" -o jsonpath='{.metadata.labels.topology\.nebius\.ai/nvlink-domain}{"\n"}'; done | sort | uniq -c
    ```

**Qué observar.** Con `podset-required-topology` Kueue asigna los dos pods a nodos del mismo valor de
`nvlink-domain` y deja la asignación en `status.admission...topologyAssignment` del Workload. Con 3 pods hay cuota (32)
pero no topología: el Workload queda pendiente con un mensaje de TAS. Con `preferred`, TAS sube de nivel y lo reparte
(2 + 1). La Deployment hace lo contrario a propósito: `maxSkew: 1` reparte 2 + 2 para que caer un dominio no tumbe el
servicio.

**Criterio de éxito.**

- [ ] Paso 2: el recuento por dominio es `2 rail-0` **o** `2 rail-1` (nunca 1 + 1).
- [ ] Paso 3: 0 pods en `research` y el Workload sin admitir, con un mensaje que menciona la topología.
- [ ] Paso 4: 3 pods `Running` repartidos 2 + 1 entre `rail-0` y `rail-1`.
- [ ] Paso 5: recuento `2 rail-0` y `2 rail-1`.
- [ ] Sabes explicar cuándo quieres **empaquetar** (TP/collectives intensivos) y cuándo **repartir** (réplicas de serving).

**Limpieza.**

```bash
kubectl -n research delete jobs --all
kubectl delete -f exercises/ex3-topology/inference-spread.yaml
kubectl delete -f kueue/tas/nvlink-tas.yaml
```

**Documentación.** [Kueue: Topology-Aware Scheduling](https://kueue.sigs.k8s.io/docs/concepts/topology_aware_scheduling/) ·
[Kubernetes: Pod Topology Spread Constraints](https://kubernetes.io/docs/concepts/scheduling-eviction/topology-spread-constraints/) ·
[GPU Feature Discovery: etiquetas](https://github.com/NVIDIA/k8s-device-plugin/blob/main/docs/gpu-feature-discovery/README.md)

---

## Ejercicio 4 · XID 79 a las 3:00: detectar, cordon, taint, drain (y tu controlador)

**Objetivo.** Recorrer el ciclo *detectar → clasificar → contener* de la guía 03 con un XID 79 (*GPU has fallen off
the bus*, acción `CONTACT_SUPPORT` en el catálogo de NVIDIA) y automatizar la contención con el mini Node Problem
Detector de [`remediation_controller/controller.py`](remediation_controller/controller.py).

**Ficheros.** [`training-long.yaml`](exercises/ex4-xid/training-long.yaml) ·
[`inject_fault.py`](gpu_fault_simulator/inject_fault.py) ·
[`controller.py`](remediation_controller/controller.py) · tests en
[`remediation_controller/tests/`](remediation_controller/tests/test_controller.py)

**Pasos.**

1. Implementa el controlador **sin clúster** hasta que sus tests pasen (protocolo del Coding Gym: 3 intentos fallidos →
   Hint 1, 4 → Hint 2, 5 → solución; las pistas están en `ai_infra_bootcamp/99_solutions_locked/k8s/`):

    ```bash
    python -m unittest discover -s remediation_controller/tests -v
    ```

2. Lanza un entrenamiento largo y elige uno de sus nodos:

    ```bash
    kubectl apply -f exercises/ex4-xid/training-long.yaml
    kubectl -n training get pods -o wide
    NODE=$(kubectl -n training get pods -l job-name=train-long-2x8 -o jsonpath='{.items[0].spec.nodeName}'); echo "$NODE"
    ```

3. En otra terminal, `kubectl -n gpu-sim port-forward svc/gpu-fault-simulator 9400:9400`. Inyecta el fallo y míralo:

    ```bash
    python gpu_fault_simulator/inject_fault.py --url http://127.0.0.1:9400 --node "$NODE" --xid 79
    curl -s http://127.0.0.1:9400/metrics | grep "hostname=\"$NODE\"" | grep -E 'XID|GPU_TEMP' | head
    ```

4. Controlador en seco y después de verdad (necesita `pip install --no-cache-dir kubernetes` en tu venv):

    ```bash
    python remediation_controller/controller.py --metrics-url http://127.0.0.1:9400/metrics --once --dry-run
    python remediation_controller/controller.py --metrics-url http://127.0.0.1:9400/metrics --once
    kubectl get node "$NODE" -o jsonpath='{.spec.unschedulable}{"  "}{.spec.taints}{"\n"}'
    kubectl get events -n default --field-selector involvedObject.name="$NODE",reason=GpuHardwareFault
    python remediation_controller/controller.py --metrics-url http://127.0.0.1:9400/metrics --once   # 2ª vez: sin acciones
    ```

5. Drena el nodo (el controlador **no** drena: es una decisión con más radio de impacto) y sigue al pod:

    ```bash
    kubectl drain "$NODE" --ignore-daemonsets --delete-emptydir-data --timeout=120s
    kubectl -n training get pods -o wide -w     # el Job crea un pod de reemplazo en otro kwok-h100-*
    ```

6. Salvaguarda de *rate limit*: con `--max-nodes 1`, inyecta XID 79 en otros dos nodos H100 y relanza el controlador:

    ```bash
    python gpu_fault_simulator/inject_fault.py --url http://127.0.0.1:9400 --node kwok-h100-03 --xid 79
    python gpu_fault_simulator/inject_fault.py --url http://127.0.0.1:9400 --node kwok-h100-04 --xid 79
    python remediation_controller/controller.py --metrics-url http://127.0.0.1:9400/metrics --once --dry-run --max-nodes 1
    ```

**Qué observar.** Con XID 79 el simulador publica `DCGM_FI_DEV_XID_ERROR=79` (`DCGM_FI_DEV_XID_ERRORS` con
`--legacy-names`; etiquetas `err_code`, `err_msg`) y deja
de publicar las lecturas de esa GPU (el driver ya no la alcanza). El controlador hace `cordon`, añade el taint
`gpu-health=xid79:NoSchedule` y crea un Event `Warning` `GpuHardwareFault`; la segunda pasada no repite nada. En el
paso 6 el nodo de los pasos 4–5 ya cuenta como remediado, así que el plan marca los nuevos como `rate-limited` y pide un
humano (`[PAGE]`).

**Criterio de éxito.**

- [ ] `python -m unittest discover -s remediation_controller/tests` en verde contra **tu** plantilla.
- [ ] Tras el paso 4: `unschedulable` = `true`, el taint `gpu-health=xid79:NoSchedule` presente junto a los
      originales, y **un** Event `GpuHardwareFault`; la segunda ejecución imprime un plan sin acciones.
- [ ] Tras el paso 5: ningún pod de `training` en `$NODE` y el Job de nuevo con 2 pods `Running`.
- [ ] Paso 6: `"page_human": true` y los nodos nuevos en `skipped` con `rate-limited`.

**Limpieza (y vuelta al pool).** En producción, antes del `uncordon`: reset/reboot y `dcgmi diag -r 3` (guía 03).

```bash
python gpu_fault_simulator/inject_fault.py --url http://127.0.0.1:9400 --clear-all
kubectl taint nodes "$NODE" gpu-health-
kubectl uncordon "$NODE"
kubectl delete -f exercises/ex4-xid/training-long.yaml
```

**Documentación.** [NVIDIA Xid Catalog](https://docs.nvidia.com/deploy/xid-errors/analyzing-xid-catalog.html) ·
[Safely Drain a Node](https://kubernetes.io/docs/tasks/administer-cluster/safely-drain-node/) ·
[Taints and Tolerations](https://kubernetes.io/docs/concepts/scheduling-eviction/taint-and-toleration/) ·
[Event v1](https://kubernetes.io/docs/reference/kubernetes-api/cluster-resources/event-v1/) ·
[Node Problem Detector](https://github.com/kubernetes/node-problem-detector) ·
[RBAC](https://kubernetes.io/docs/reference/access-authn-authz/rbac/) (ver [`rbac.yaml`](remediation_controller/k8s/rbac.yaml))

---

## Ejercicio 5 · PromQL en Prometheus y Grafana

**Objetivo.** Leer la flota con las métricas de dcgm-exporter: utilización, temperatura, XID, ECC y *throttling*, y
detectar un *straggler* comparando cada GPU con su grupo.

**Ficheros.** [`prometheus.yaml`](monitoring/prometheus.yaml) (scrape + reglas de alerta) ·
[`grafana-dashboard-gpu.json`](monitoring/grafana-dashboard-gpu.json)

**Pasos.**

1. Port-forwards (cada uno en su terminal): `kubectl -n monitoring port-forward svc/prometheus 9090:9090` y
   `kubectl -n monitoring port-forward svc/grafana 3000:3000`. Abre Grafana en `http://127.0.0.1:3000` (dashboard
   *B5.4 · Flota GPU simulada (DCGM)*) y la pestaña *Query* de Prometheus en `http://127.0.0.1:9090`.
!!! info "dcgm-exporter 4.9.0 renombró las métricas por defecto"
    La [release 4.9.0](https://github.com/NVIDIA/dcgm-exporter/releases/tag/4.9.0) (06-11-2026) *"renames default
    metrics and labels, changes some units"*: los campos que DCGM 4.7 depreca pasan a su nombre nuevo y algunos cambian
    de unidad. El simulador publica por defecto los nombres **nuevos**; con `SIM_SCHEMA=legacy` (o `--legacy-names`)
    publica los de ≤ 4.8.4. Las consultas de este ejercicio, el dashboard y las alertas funcionan con ambos.

    | ≤ 4.8.4 (legacy) | 4.9.0 (por defecto en el lab) | Cambio de unidad |
    | :--- | :--- | :--- |
    | `DCGM_FI_DEV_GPU_UTIL` | `DCGM_FI_DEV_GPU_UTIL_RATIO` | % → ratio 0–1 |
    | `DCGM_FI_DEV_MEM_COPY_UTIL` | `DCGM_FI_DEV_MEMORY_UTIL_RATIO` | % → ratio 0–1 |
    | `DCGM_FI_DEV_GPU_TEMP` | `DCGM_FI_DEV_GPU_TEMP_CELSIUS` | — |
    | `DCGM_FI_DEV_SM_CLOCK` | `DCGM_FI_DEV_SM_CLOCK_HERTZ` | MHz → Hz |
    | `DCGM_FI_DEV_POWER_USAGE` | `DCGM_FI_DEV_BOARD_POWER_WATTS` | — |
    | `DCGM_FI_DEV_XID_ERRORS` | `DCGM_FI_DEV_XID_ERROR` | — (sigue llevando `err_code` y `err_msg`) |
    | `DCGM_FI_DEV_THERMAL_VIOLATION` (opcional) | `DCGM_FI_DEV_GPU_THERMAL_THROTTLE_SECONDS_TOTAL` (opcional) | ns → s |
    | `DCGM_FI_DEV_ECC_DBE_VOL_TOTAL`, `DCGM_EXP_*` | sin cambios | — |

    Truco para que una consulta sirva con los dos esquemas: `(NUEVO * factor) or ANTIGUO`, o un regex sobre el nombre,
    `{__name__=~"DCGM_FI_DEV_XID_ERRORS?"}`.

2. Con la flota sana, ejecuta en Prometheus:

    | # | Consulta | Qué esperas |
    | :--- | :--- | :--- |
    | 1 | `count by (modelName) (DCGM_FI_DEV_GPU_TEMP_CELSIUS or DCGM_FI_DEV_GPU_TEMP)` | `32` para H100 y `16` para L40S |
    | 2 | `avg by (hostname) ((DCGM_FI_DEV_GPU_UTIL_RATIO * 100) or DCGM_FI_DEV_GPU_UTIL)` | una serie por nodo, en % |
    | 3 | `max by (hostname) (DCGM_FI_DEV_GPU_TEMP_CELSIUS or DCGM_FI_DEV_GPU_TEMP)` | una serie por nodo |

3. Con el port-forward del simulador activo, inyecta fallos y repite:

    ```bash
    python gpu_fault_simulator/inject_fault.py --url http://127.0.0.1:9400 --node kwok-h100-02 --xid 79
    python gpu_fault_simulator/inject_fault.py --url http://127.0.0.1:9400 --node kwok-h100-03 --gpu 5 --thermal-throttle
    ```

    | # | Consulta | Qué esperas |
    | :--- | :--- | :--- |
    | 4 | `{__name__=~"DCGM_FI_DEV_XID_ERRORS?"} > 0` | 1 serie: `kwok-h100-02`, gpu `0`, valor `79` |
    | 5 | `increase(DCGM_EXP_XID_ERRORS_TOTAL{xid=~"79\|48\|95"}[10m]) > 0` | la misma GPU |
    | 6 | `count by (hostname) ({__name__=~"DCGM_FI_DEV_XID_ERRORS?"}) - count by (hostname) (DCGM_FI_DEV_GPU_TEMP_CELSIUS or DCGM_FI_DEV_GPU_TEMP)` | `1` en `kwok-h100-02`, `0` en el resto |
    | 7 | `DCGM_FI_DEV_SM_CLOCK_HERTZ < 0.6 * scalar(quantile(0.5, DCGM_FI_DEV_SM_CLOCK_HERTZ{modelName="NVIDIA H100 80GB HBM3"}))` | solo `kwok-h100-03` gpu `5` |
    | 8 | `rate(DCGM_FI_DEV_GPU_THERMAL_THROTTLE_SECONDS_TOTAL[5m])` | ≈ `1` en esa GPU (fracción del tiempo con *throttling*) |
    | 9 | `ALERTS{alertstate="firing"}` | `GpuCriticalXid`, `GpuTelemetryMissing`, `GpuThermalSlowdown` |

    (En la tabla, `\|` es el carácter `|` escapado para Markdown: escribe `79|48|95`.)

4. Bonus · migración de dashboards y alertas: pasa el simulador a los nombres antiguos (≤ 4.8.4) y comprueba qué
   consultas siguen funcionando.

    ```bash
    kubectl -n gpu-sim set env deploy/gpu-fault-simulator SIM_SCHEMA=legacy
    ```

    Las consultas 1–6, el dashboard y las alertas siguen funcionando (aceptan ambos nombres); la 7 y la 8 se quedan
    vacías. Reescríbelas con `DCGM_FI_DEV_SM_CLOCK` (MHz) y `rate(DCGM_FI_DEV_THERMAL_VIOLATION[5m]) / 1e9` (en el
    simulador ese contador va en ns, como dice el *field reference* de DCGM 4.7 para el campo 241). Vuelve con
    `kubectl -n gpu-sim set env deploy/gpu-fault-simulator SIM_SCHEMA-`.

**Qué observar.** `GPU_UTIL` no distingue una GPU saturada de una con un kernel pequeño (guía 03); una GPU caída del bus
no "marca 0", **desaparece** (de ahí la consulta 6 y la alerta por ausencia); el *straggler* no tiene XID: solo se ve
comparándolo con la mediana del grupo.

**Criterio de éxito.**

- [ ] Las consultas 1, 4, 6 y 7 devuelven exactamente lo indicado en la tabla.
- [ ] Las tres alertas de la consulta 9 aparecen en *firing* (la de thermal tras su `for: 1m`).
- [ ] En el bonus, identificas qué consultas dependen de un solo esquema y sabes explicar qué revisarías en tus
      dashboards y alertas antes de actualizar dcgm-exporter de 4.8.x a 4.9.0 (nombres, unidades % → ratio, MHz → Hz).

**Limpieza.** `python gpu_fault_simulator/inject_fault.py --url http://127.0.0.1:9400 --clear-all`

**Documentación.** [PromQL basics](https://prometheus.io/docs/prometheus/latest/querying/basics/) ·
[Alerting rules](https://prometheus.io/docs/prometheus/latest/configuration/alerting_rules/) ·
[DCGM Exporter Metrics](https://docs.nvidia.com/datacenter/dcgm/latest/reference/dcgm-exporter-metrics.html) ·
[DCGM Field Identifiers](https://docs.nvidia.com/datacenter/dcgm/latest/reference/field-identifiers.html) ·
[Grafana provisioning](https://grafana.com/docs/grafana/latest/administration/provisioning/)

---

## Ejercicio 6 · Post-mortem del XID 79

**Objetivo.** Convertir el ejercicio 4 en un post-mortem *blameless* con datos medidos en el laboratorio, como se espera
de un GPU SRE senior tras un incidente.

**Ficheros.** [`postmortem_template.md`](exercises/postmortem_template.md)

**Pasos.**

1. Repite el ejercicio 4 apuntando la hora de cada paso, o recupéralas de las fuentes:

    ```bash
    curl -s http://127.0.0.1:9400/api/state                       # updated_at (epoch) de la inyección
    curl -s http://127.0.0.1:9090/api/v1/alerts                   # activeAt de cada alerta
    kubectl get events -A --sort-by=.lastTimestamp | grep -E 'GpuHardwareFault|Preempted|Evict|Scheduled'
    kubectl -n training get pods -o custom-columns=NAME:.metadata.name,NODE:.spec.nodeName,START:.status.startTime
    ```

2. Copia la plantilla fuera del repositorio (o en una rama tuya) y rellénala: impacto, línea temporal, MTTD, MTTR,
   causa raíz con el catálogo de XID y acciones correctivas.
3. Propón al menos una mejora medible del laboratorio (p. ej. bajar `for:` de una alerta, ejecutar el controlador en
   bucle, añadir un nodo de repuesto) y explica su coste.

**Qué observar.** Cuánto del MTTD sale de la configuración (`scrape_interval: 15s`, `evaluation_interval: 15s`, `for:`)
y cuánto del MTTR de pasos manuales (drain, decisión humana).

**Criterio de éxito.**

- [ ] Todas las secciones de la plantilla rellenas; la línea temporal tiene al menos 5 eventos con hora y fuente.
- [ ] MTTD y MTTR calculados a partir de esos timestamps (no estimados).
- [ ] Al menos 3 acciones correctivas con tipo, responsable y fecha; ninguna culpa a una persona.

**Documentación.** [Google SRE Book: Postmortem Culture](https://sre.google/sre-book/postmortem-culture/) ·
[Kubernetes: Disruptions y PodDisruptionBudget](https://kubernetes.io/docs/concepts/workloads/pods/disruptions/) ·
[guía 03 · micro-lectura 4](https://theunixroot.github.io/AI-infra-study/ai_infra_bootcamp/00_study_guides_mobile/03_gpu_reliability_xid_dcgm/)
