# B5.4 · Laboratorio local de Kubernetes GPU (kind + KWOK + Kueue + simulador DCGM)

<span class="campus-pill pill-loc">[LOC]</span> **0 €**, sin GPU, < 4 GB de RAM.
Estado: 🟡 — smoke test offline en verde (ver [Resultados](#resultados)); el clúster completo **no** se ha creado todavía en
el portátil de referencia por falta de espacio en `C:` (ver [Aviso de disco](#aviso-de-disco)).

## Propósito

Es la práctica local de la unidad **B5.4 · Kubernetes GPU** del Curso 1 y de la asignatura **A5 · Operación y fiabilidad
de clústeres GPU** del [plan de estudios](https://theunixroot.github.io/AI-infra-study/docs/temario/04-plan-de-estudios-master/). Reproduce, en un portátil y sin
GPUs, el día a día de un **GPU SRE** en un AI Cloud:

- repartir GPUs entre equipos con **Kueue** (cuotas, cohortes, *borrowing*, *preemption* por prioridad, *gang scheduling*
  y topología);
- observar la flota con métricas de **dcgm-exporter** en **Prometheus/Grafana**;
- reaccionar a fallos de hardware (**XID 79**, ECC DBE, *thermal throttling*) con *cordon*, *taint*, *drain* y un
  **controlador de auto-remediación** escrito por ti.

Teoría: [B5 en el campus](https://theunixroot.github.io/AI-infra-study/docs/campus/curso1/b5-cluster-benchmarking/), guías de repaso
[03 · XID, DCGM y stragglers](https://theunixroot.github.io/AI-infra-study/ai_infra_bootcamp/00_study_guides_mobile/03_gpu_reliability_xid_dcgm/) y
[04 · Kubernetes y Slurm para IA](https://theunixroot.github.io/AI-infra-study/ai_infra_bootcamp/00_study_guides_mobile/04_k8s_and_slurm_for_ai/).
Ejercicios: **[LAB_EXERCISES.md](LAB_EXERCISES.md)**.

## Arquitectura

```text
 kind (Docker)                                                tu máquina
 +-------------------------------+  +------------------------+  +-----------------------------+
 | control-plane (kube-scheduler)|  | worker real            |  | inject_fault.py --url ...   |
 |                               |  |  kueue-controller      |  | controller.py (tu código)   |
 |  8 nodos FALSOS (KWOK):       |  |  kwok-controller       |  |   métricas -> plan ->       |
 |   kwok-h100-01..04 (8x H100)  |  |  gpu-fault-simulator --+--+-> cordon/taint/Event        |
 |     rail-0: 01,02 rail-1: 03,04|  |   (:9400 /metrics)     |  +-----------------------------+
 |   kwok-l40s-01..04 (4x L40S)  |  |  prometheus -> grafana |
 +-------------------------------+  +------------------------+
```

- **KWOK** simula los nodos y el ciclo de vida de sus pods: no ejecuta contenedores, así que 48 "GPUs" no cuestan RAM.
- El **simulador** publica las métricas de las 48 GPUs desde un único pod (el dcgm-exporter real es un DaemonSet: un pod
  por nodo GPU). La etiqueta `hostname` indica a qué nodo pertenece cada serie.
- Los **valores** de las métricas son sintéticos y deterministas (semilla); los **nombres** de métricas, etiquetas,
  campos de API y flags salen de la documentación oficial enlazada abajo.

## Requisitos

| Herramienta | Versión | Para qué |
| :--- | :--- | :--- |
| Python | ≥ 3.10 (PyYAML opcional) | smoke test, simulador, inyector, tests |
| Docker (Desktop en Windows/macOS) | con ≥ 4 GB de RAM asignados | nodos de kind |
| [kind](https://kind.sigs.k8s.io/docs/user/quick-start/) | v0.33.0 | clúster local |
| [kubectl](https://kubernetes.io/docs/tasks/tools/) | 1.36–1.38 (±1 minor de 1.37) | todo lo demás |
| `pip install --no-cache-dir kubernetes` | — | solo para ejecutar el controlador contra el clúster (ejercicio 4) |

El smoke test **no** necesita Docker, kind ni kubectl.

## Aviso de disco

`setup_cluster.sh` descarga ≈ 2–3 GB de imágenes (nodo de kind ≈ 1 GB, Grafana ≈ 0,5 GB, Prometheus ≈ 0,1 GB, Python
slim, Kueue, KWOK). **Docker Desktop guarda sus datos en el disco del sistema** (`C:` en Windows, dentro del disco
virtual de WSL2), no en el directorio del repositorio. El script mide el espacio libre donde Docker guarda los datos
(`C:` con Docker Desktop en Git Bash, `/mnt/c` en WSL2, `DockerRootDir` en Linux; se puede forzar con
`DOCKER_DATA_PATH=...`) y **aborta si hay menos de 3 GB**, salvo `--force-low-disk`. Llenar ese disco puede dejar Docker
inservible. `teardown_cluster.sh` borra el clúster pero no las imágenes ni hace `docker system prune` (AGENTS.md §5).

## Cómo ejecutar

```bash
cd b5_4_k8s_gpu_lab

# 1) Validación offline (< 30 s, 0 €, sin Docker): escribe artifacts/b5_4_smoke.json
./run.sh --smoke-test

# 2) Clúster local (idempotente; relánzalo si algo falla a mitad)
./setup_cluster.sh                     # o --skip-monitoring para ahorrar Prometheus/Grafana
./run.sh                               # smoke + comprobación del clúster -> artifacts/b5_4_cluster_check.json

# 3) Ejercicios: LAB_EXERCISES.md

# 4) Borrar el clúster
./teardown_cluster.sh
```

En Windows usa Git Bash; si `python3` no apunta a un Python real, `run.sh` busca `.venv/Scripts/python.exe` en la raíz
(o define `PYTHON_BIN`). Variables útiles del simulador: `SIM_SCHEMA` (`current` | `legacy`), `SIM_SEED`,
`SIM_TICK_SECONDS`, `SIM_STATE_FILE`.

## Qué monta `setup_cluster.sh`

| Paso | Objetos | Fichero |
| :--- | :--- | :--- |
| kind | 1 control-plane + 1 worker (etiqueta `lab.ai-infra-study/role=system`) | [`kind/kind-config.yaml`](kind/kind-config.yaml) |
| KWOK | controlador + Stages oficiales `stage-fast` (sin `pod-complete`) + Stage propio | [`kwok/stage-pod-complete-after-duration.yaml`](kwok/stage-pod-complete-after-duration.yaml) |
| Nodos GPU | 4 × `8x H100` (`rail-0`/`rail-1`) + 4 × `4x L40S`, `nvidia.com/gpu`, etiquetas GFD, taint `nvidia.com/gpu=present:NoSchedule` | [`kwok/nodes-gpu.yaml`](kwok/nodes-gpu.yaml) |
| Kueue | instalación + `waitForPodsReady` | [`kueue/kueue-manager-config.yaml`](kueue/kueue-manager-config.yaml) |
| Colas | flavors `h100`/`l40s`, prioridades, cohorte `gpu-pool`, ClusterQueues `training-team`/`inference-team`, LocalQueues | [`kueue/`](kueue/30-cluster-queues.yaml) |
| TAS (ejercicio 3) | `Topology` + flavor `h100-nvlink` + cola `research-tas` (se aplica a mano) | [`kueue/tas/nvlink-tas.yaml`](kueue/tas/nvlink-tas.yaml) |
| Simulador | Deployment + Service `gpu-sim/gpu-fault-simulator:9400` (código en ConfigMap) | [`gpu_fault_simulator/k8s/simulator.yaml`](gpu_fault_simulator/k8s/simulator.yaml) |
| Observabilidad | Prometheus (scrape + alertas) y Grafana (datasource + dashboard provisionados) | [`monitoring/`](monitoring/prometheus.yaml) |

**Cuotas** (ilustrativas): `training-team` 16 H100 nominales + hasta 16 prestadas; `inference-team` 16 L40S + 16 H100,
`reclaimWithinCohort: Any` y `borrowWithinCohort: LowerPriority`. Prioridades: `inference-critical` 10000,
`training-standard` 1000, `batch-low` 100. Los pods de Job en nodos KWOK siguen `Running` hasta que se borran, salvo que
lleven la anotación `lab.ai-infra-study/run-duration` (p. ej. `"20m"`).

!!! warning "Etiquetas ilustrativas"
    `topology.nebius.ai/nvlink-domain` es una etiqueta **de laboratorio**: no es una API ni una etiqueta documentada de
    Nebius. En un HGX/DGX H100 el dominio NVLink es el propio nodo (8 GPUs vía NVSwitch); los dominios NVLink multinodo
    aparecen en sistemas como GB200 NVL72, donde GPU Feature Discovery publica `nvidia.com/gpu.clique`. Las cifras de
    CPU/memoria de los nodos y los rangos de los valores sintéticos también son ilustrativos.

## Simulador de dcgm-exporter (`gpu_fault_simulator/`)

Solo biblioteca estándar. [`exporter.py`](gpu_fault_simulator/exporter.py) sirve `/metrics` (formato de exposición de
texto de Prometheus), `/healthz`, `/api/state` y `POST /api/faults`; [`inject_fault.py`](gpu_fault_simulator/inject_fault.py)
inyecta fallos por fichero de estado compartido (`--state-file`, local) o por HTTP (`--url`, clúster):

```bash
python gpu_fault_simulator/inject_fault.py --url http://127.0.0.1:9400 --node kwok-h100-02 --xid 79
python gpu_fault_simulator/inject_fault.py --url http://127.0.0.1:9400 --node kwok-h100-03 --gpu 5 --ecc-dbe
python gpu_fault_simulator/inject_fault.py --url http://127.0.0.1:9400 --node kwok-l40s-01 --gpu 2 --thermal-throttle
python gpu_fault_simulator/inject_fault.py --url http://127.0.0.1:9400 --node kwok-h100-02 --clear     # o --clear-all
```

| Fallo | Efecto en las métricas |
| :--- | :--- |
| `--xid N` | último XID = `N` (con `err_code`, `err_msg` = mnemónico del Xid Catalog) y `DCGM_EXP_XID_ERRORS_TOTAL{xid="N"}` +1. Con **XID 79** desaparecen las demás lecturas de esa GPU (el driver ya no la alcanza por PCIe). |
| `--ecc-dbe` | `DCGM_FI_DEV_ECC_DBE_VOL_TOTAL` +1 y XID 48 (DBE). |
| `--thermal-throttle` | temperatura 92 °C (ilustrativa), reloj de SM a la mitad (HW slowdown), `DCGM_EXP_CLOCK_EVENTS_COUNT{clock_event="hw_thermal"}` > 0 y contador de *throttling* térmico creciendo. |
| `--clear` / `--clear-all` | vuelve a sano (los contadores ECC volátiles se ponen a 0, como tras un reset); los totales `DCGM_EXP_*` se conservan. |

### Nombres de métricas: dcgm-exporter 4.9.0 frente a ≤ 4.8.4

La [release 4.9.0 de dcgm-exporter](https://github.com/NVIDIA/dcgm-exporter/releases/tag/4.9.0) (06-11-2026, "Latest")
*"renames default metrics and labels, changes some units"*: renombra a sus nombres de DCGM 4.7 los campos por defecto
que DCGM 4.7 depreca. El simulador publica por defecto (`--schema current`) los nombres de su
`etc/default-counters.csv`; con `--legacy-names` (o `SIM_SCHEMA=legacy`) publica los de ≤ 4.8.4, que son los que
documenta la página [DCGM Exporter Metrics](https://docs.nvidia.com/datacenter/dcgm/latest/reference/dcgm-exporter-metrics.html)
y los que siguen usando muchos dashboards (y la [guía 03](https://theunixroot.github.io/AI-infra-study/ai_infra_bootcamp/00_study_guides_mobile/03_gpu_reliability_xid_dcgm/)).

| Señal | ≤ 4.8.4 (`--legacy-names`) | 4.9.0 (por defecto) |
| :--- | :--- | :--- |
| Utilización | `DCGM_FI_DEV_GPU_UTIL` (%) | `DCGM_FI_DEV_GPU_UTIL_RATIO` (0–1) |
| Memoria | `DCGM_FI_DEV_MEM_COPY_UTIL` (%) | `DCGM_FI_DEV_MEMORY_UTIL_RATIO` (0–1) |
| Temperatura | `DCGM_FI_DEV_GPU_TEMP` | `DCGM_FI_DEV_GPU_TEMP_CELSIUS` |
| Reloj SM | `DCGM_FI_DEV_SM_CLOCK` (MHz) | `DCGM_FI_DEV_SM_CLOCK_HERTZ` (Hz) |
| Potencia | `DCGM_FI_DEV_POWER_USAGE` | `DCGM_FI_DEV_BOARD_POWER_WATTS` |
| XID (campo 230) | `DCGM_FI_DEV_XID_ERRORS` | `DCGM_FI_DEV_XID_ERROR` |
| ECC DBE (campo 311, opcional) | `DCGM_FI_DEV_ECC_DBE_VOL_TOTAL` | igual |
| *Throttling* térmico (opcional) | `DCGM_FI_DEV_THERMAL_VIOLATION` (ns, campo 241) | `DCGM_FI_DEV_GPU_THERMAL_THROTTLE_SECONDS_TOTAL` (s, campo 1618) |
| Exporter (opt-in) | `DCGM_EXP_XID_ERRORS_TOTAL{xid}`, `DCGM_EXP_CLOCK_EVENTS_COUNT{clock_event}` | igual |

Etiquetas por GPU, verificadas en el código de la etiqueta `4.9.0` (`internal/pkg/rendermetrics/render_metrics.go`):
`gpu`, `UUID`, `pci_bus_id`, `device`, `modelName` y `hostname` (`Hostname` pasó a `hostname` en 4.6.0-4.8.3). El XID
lleva además `err_code` y `err_msg`: `internal/pkg/collector/gpu_collector.go` los añade por **ID de campo**, así que
se mantienen con el nombre nuevo. El otro cambio de etiquetas de 4.9.0 es la del driver (`DCGM_FI_DRIVER_VERSION` →
`DCGM_FI_SYSTEM_DRIVER_VERSION`), que el simulador no publica. El texto exacto de `err_msg` lo genera dcgm-exporter; el
simulador pone el mnemónico del [Xid Catalog](https://docs.nvidia.com/deploy/xid-errors/analyzing-xid-catalog.html)
(**no verificado** que coincida). El dashboard de Grafana y las alertas de Prometheus del lab aceptan **ambos**
esquemas (`(NUEVO * 100) or ANTIGUO`, o `{__name__=~"DCGM_FI_DEV_XID_ERRORS?"}`); el smoke test lo comprueba.

## Ejercicio anti-spoiler: controlador de remediación

[`remediation_controller/controller.py`](remediation_controller/controller.py) es una **plantilla**: un mini Node Problem
Detector con las funciones de decisión como `raise NotImplementedError` (`detect_faults`, `choose_taint`, `build_event`,
`merge_taints`, `plan_remediation`, `execute_plan`). Son funciones puras o hablan con una interfaz `KubeAPI`, así que se
testean **sin clúster** con un cliente falso ([`tests/`](remediation_controller/tests/test_controller.py)). La
fontanería (parser de Prometheus, adaptador del cliente oficial `kubernetes`, bucle de reconciliación) está hecha en
[`remediation_common.py`](remediation_controller/remediation_common.py).

```bash
python -m unittest discover -s remediation_controller/tests -v                          # tu código (falla hasta implementarlo)
K8S_LAB_TARGET=solutions python -m unittest discover -s remediation_controller/tests -v  # auditoría con la solución
```

La solución de referencia y las pistas escalonadas viven **solo** en `ai_infra_bootcamp/99_solutions_locked/k8s/`
(`remediation_controller.py` y `remediation_controller.md` con Hint 1 / Hint 2 / Solución). Mismo protocolo que el Coding
Gym: 3 intentos fallidos → Hint 1, 4 → Hint 2, 5 → solución. Esa carpeta no se publica en el sitio web.

## Resultados

`./run.sh --smoke-test` escribe [`artifacts/b5_4_smoke.json`](artifacts/b5_4_smoke.json) (sin rutas absolutas). Comprueba:

1. `py_compile` de todo el Python del lab y de la solución;
2. `bash -n` de los scripts;
3. YAML (`yaml.safe_load_all`, o un validador mínimo sin PyYAML): `apiVersion`/`kind`/`metadata.name`, namespaces,
   Kueue `v1beta2`, referencias LocalQueue → ClusterQueue → ResourceFlavor → Topology, colas y prioridades de los Jobs
   de los ejercicios, nodos KWOK = inventario del simulador, imágenes = `versions.env`, consultas de Grafana/alertas
   válidas para los dos esquemas de nombres, finales de línea LF;
4. el exporter real en un puerto libre: 48 GPUs con las etiquetas de dcgm-exporter, XID 79 por fichero de estado, ECC
   DBE y *thermal* por HTTP, petición inválida rechazada, `--clear-all`, y el esquema `legacy`;
5. los tests del controlador: **100 % verdes contra la solución** y **todos los de lógica fallando con
   `NotImplementedError` contra la plantilla** (los de fontanería común pasan en ambos casos).

**No probado todavía** (sin espacio en `C:` para las imágenes de Docker): `setup_cluster.sh` de principio a fin, el
comportamiento real de Kueue/KWOK en los 6 ejercicios, el Stage de KWOK con `delay.durationFrom` y el despliegue de
Prometheus/Grafana. Los "Qué observar" de [LAB_EXERCISES.md](LAB_EXERCISES.md) describen el comportamiento esperado
según la documentación, no una ejecución medida. Cuando se ejecute, añade el `b5_4_cluster_check.json` y actualiza
este estado.

## Versiones fijadas (comprobadas el 2026-11-29)

| Componente | Versión | Fuente |
| :--- | :--- | :--- |
| kind | v0.33.0 (26-08-2026) | [release](https://github.com/kubernetes-sigs/kind/releases/tag/v0.33.0) |
| Imagen de nodo | `kindest/node:v1.37.0@sha256:a1ed56cf…` (digest completo en [`versions.env`](versions.env)) | misma release: imagen por defecto de v0.33.0; las notas exigen fijar el digest |
| KWOK | v0.8.0 (23-06-2026) | [release](https://github.com/kubernetes-sigs/kwok/releases/tag/v0.8.0) (`kwok.yaml`, `stage-fast.yaml`) |
| Kueue | v0.20.8 (26-11-2026) | [release](https://github.com/kubernetes-sigs/kueue/releases/tag/v0.20.8); v0.21.0 solo en `rc` |
| API de Kueue | `kueue.x-k8s.io/v1beta2` | CRDs de `manifests.yaml` v0.20.8: `v1beta2` *served/storage*, `v1beta1` no servida; en `v1beta2` la cohorte es `.spec.cohortName` |
| Prometheus | v3.16.0 (05-11-2026), `quay.io/prometheus/prometheus:v3.16.0` | [release](https://github.com/prometheus/prometheus/releases/tag/v3.16.0) |
| Grafana | v13.3.2 (24-11-2026), `docker.io/grafana/grafana:13.3.2` | [release](https://github.com/grafana/grafana/releases/tag/v13.3.2) |
| Imagen del simulador | `docker.io/library/python:3.14-slim` | Docker Hub (etiqueta oficial) |
| dcgm-exporter (referencia de nombres) | 4.9.0 (06-11-2026) | [release](https://github.com/NVIDIA/dcgm-exporter/releases/tag/4.9.0) |
| GPU Feature Discovery / device plugin (referencia de etiquetas) | v0.20.2 | [etiquetas GFD](https://github.com/NVIDIA/k8s-device-plugin/blob/main/docs/gpu-feature-discovery/README.md) |

Para actualizar: cambia [`versions.env`](versions.env) y las imágenes de los manifiestos (el smoke test detecta
discrepancias); si cambias Kueue, regenera [`kueue/kueue-manager-config.yaml`](kueue/kueue-manager-config.yaml) desde el
`manifests.yaml` de esa versión.

## Estructura

```text
b5_4_k8s_gpu_lab/
├── README.md · LAB_EXERCISES.md · run.sh · setup_cluster.sh · teardown_cluster.sh · versions.env
├── kind/kind-config.yaml
├── kwok/nodes-gpu.yaml · stage-pod-complete-after-duration.yaml
├── kueue/00..40-*.yaml · kueue-manager-config.yaml · tas/nvlink-tas.yaml
├── gpu_fault_simulator/exporter.py · faultstate.py · inventory.py · inject_fault.py · k8s/simulator.yaml
├── monitoring/prometheus.yaml · grafana.yaml · grafana-dashboard-gpu.json
├── remediation_controller/controller.py (plantilla) · remediation_common.py · tests/ · k8s/rbac.yaml
├── exercises/ex1-gang · ex2-preemption · ex3-topology · ex4-xid · postmortem_template.md
├── tools/check_manifests.py · smoke.py
└── artifacts/b5_4_smoke.json
```

## Fuentes

- kind: [Quick Start](https://kind.sigs.k8s.io/docs/user/quick-start/), [Configuration](https://kind.sigs.k8s.io/docs/user/configuration/)
- KWOK: [kwok in cluster](https://kwok.sigs.k8s.io/docs/user/kwok-in-cluster/), [Manage nodes and pods](https://kwok.sigs.k8s.io/docs/user/kwok-manage-nodes-and-pods/), [Stages configuration](https://kwok.sigs.k8s.io/docs/user/stages-configuration/)
- Kueue: [Installation](https://kueue.sigs.k8s.io/docs/installation/), [ResourceFlavor](https://kueue.sigs.k8s.io/docs/concepts/resource_flavor/), [ClusterQueue](https://kueue.sigs.k8s.io/docs/concepts/cluster_queue/), [Cohort](https://kueue.sigs.k8s.io/docs/concepts/cohort/), [LocalQueue](https://kueue.sigs.k8s.io/docs/concepts/local_queue/), [Preemption](https://kueue.sigs.k8s.io/docs/concepts/preemption/), [WorkloadPriorityClass](https://kueue.sigs.k8s.io/docs/concepts/workload_priority_class/), [Topology-Aware Scheduling](https://kueue.sigs.k8s.io/docs/concepts/topology_aware_scheduling/), [waitForPodsReady](https://kueue.sigs.k8s.io/docs/tasks/manage/setup_wait_for_pods_ready/)
- Kubernetes: [Schedule GPUs](https://kubernetes.io/docs/tasks/manage-gpus/scheduling-gpus/), [Taints and Tolerations](https://kubernetes.io/docs/concepts/scheduling-eviction/taint-and-toleration/), [Topology Spread Constraints](https://kubernetes.io/docs/concepts/scheduling-eviction/topology-spread-constraints/), [Safely Drain a Node](https://kubernetes.io/docs/tasks/administer-cluster/safely-drain-node/), [Event v1](https://kubernetes.io/docs/reference/kubernetes-api/cluster-resources/event-v1/)
- GKE, taint `nvidia.com/gpu=present:NoSchedule` y `ExtendedResourceToleration`: [Run GPUs in GKE](https://docs.cloud.google.com/kubernetes-engine/docs/how-to/gpus)
- NVIDIA: [DCGM Exporter Metrics](https://docs.nvidia.com/datacenter/dcgm/latest/reference/dcgm-exporter-metrics.html), [DCGM Field Identifiers](https://docs.nvidia.com/datacenter/dcgm/latest/reference/field-identifiers.html), [dcgm-exporter 4.9.0](https://github.com/NVIDIA/dcgm-exporter/releases/tag/4.9.0), [Xid Catalog](https://docs.nvidia.com/deploy/xid-errors/analyzing-xid-catalog.html), [nvidia-smi](https://docs.nvidia.com/deploy/nvidia-smi/index.html), [GPU Feature Discovery](https://github.com/NVIDIA/k8s-device-plugin/blob/main/docs/gpu-feature-discovery/README.md)
- Prometheus: [Exposition formats](https://prometheus.io/docs/instrumenting/exposition_formats/), [Configuration](https://prometheus.io/docs/prometheus/latest/configuration/configuration/), [Alerting rules](https://prometheus.io/docs/prometheus/latest/configuration/alerting_rules/) · Grafana: [Provisioning](https://grafana.com/docs/grafana/latest/administration/provisioning/)
