# 03 · Fiabilidad de flotas GPU: XID, DCGM y stragglers

**Cómo usar esta guía.** 5 micro-lecturas de ≈15 min (≈75 min). Es la ronda típica de **GPU SRE**: "llega un XID 79 a las
3:00, ¿qué haces?". Todas las acciones recomendadas salen del **catálogo oficial de XID** de NVIDIA y de la documentación de
**DCGM** (consultados el 2026-11-29); los umbrales de alertas y los ejemplos de PromQL son *ilustrativos*. Práctica asociada:
**p30** (parser de logs con percentiles, adaptable a líneas `NVRM: Xid`) y **p32** (detector de stragglers) del
[Coding Gym](../../docs/campus/bootcamp/gym.md) ([uso local](../01_coding_gym/README.md)).

---

## Micro-lectura 1 · Ciclo de vida de un fallo y anatomía de un XID (≈15 min)

### El ciclo que te van a pedir dibujar

```text
 detectar -> clasificar -> contener -> reparar
    |           |            |           |
  XID, DCGM   catálogo    cordon/drain  reset GPU,
  health,     XID +       taint, Slurm  reboot, RMA
  métricas    acción      DRAIN         + burn-in
    ^                                    |
    +------- validar (dcgmi diag) <------+
             y devolver al pool (uncordon)
```

La pieza clave es **clasificar**: no es lo mismo un bug de la aplicación (reiniciar el job) que una HBM degradada (reset o RMA).
Meta lo cuantificó en el pre-entrenamiento de Llama 3 405B (16K H100, 54 días): **419 interrupciones inesperadas**, ≈78 %
atribuidas a hardware confirmado o sospechado; GPU defectuosa 30,1 % y HBM3 17,2 %; con todo, >90 % de tiempo efectivo de
entrenamiento gracias a la automatización ([Llama 3, Tabla 5 y §3.3.4](https://arxiv.org/abs/2407.21783)). Cuenta derivada: 419/54
≈ **7,8 interrupciones al día**, una cada ≈3 h: a esa escala el fallo es el estado normal.

### Dónde aparece un XID y cómo se lee

Los XID son mensajes del driver en el **log del kernel** (`journal`, `/var/log/messages` o `/var/log/syslog`); se buscan con
`grep "NVRM: Xid"` ([Working with Xid Errors](https://docs.nvidia.com/deploy/xid-errors/working-with-xid-errors.html)). Ejemplo
oficial: `NVRM: Xid (0000:03:00): 14, Channel 00000001`, donde `0000:03:00` es bus/device/function PCI, `14` el código y el resto
datos específicos del XID. El formato reciente antepone `PCI:`: `NVRM: Xid (PCI:0000:5a:00): 79, GPU has fallen off the bus.`
(mismo sitio de documentación). La primera línea de un GPU en el log trae su **GUID** (`GPU-b850f46d-...`), el identificador
inmutable para trazar la tarjeta en un RMA.

```python
import re
XID = re.compile(
    r"NVRM: Xid \((?:PCI:)?([0-9a-fA-F:.]+)\): "
    r"(\d+),\s*(.*)")
m = XID.search(line)
# m.group(1)=bus PCI, 2=código, 3=detalle
```

### El catálogo oficial y el XID 154

Para Ampere y posteriores, NVIDIA publica un **Xid Catalog** (hoja de cálculo) con, por código: mnemónico, productos a los que
aplica (A100, H-x00, B-x00, GB-x00, Rubin), **acción inmediata del tenant**, **acción de investigación**, condiciones de disparo y
si genera **XID 154** ([Analyzing Xid Errors with the Xid Catalog](https://docs.nvidia.com/deploy/xid-errors/analyzing-xid-catalog.html)).
El **XID 154** resume la acción de recuperación requerida: "GPU recovery action changed from 0x0 (None) to 0x2 (Node Reboot
Required)", con valores None, Drain P2P, Drain and Reset, GPU Reset Required y Node Reboot Required (catálogo). `nvidia-smi -q`
expone el mismo campo como **GPU Recovery Action** ([nvidia-smi](https://docs.nvidia.com/deploy/nvidia-smi/index.html)).

Herramientas que cita NVIDIA para investigar: `nvidia-smi` (p. ej. contadores ECC del XID 48), **DCGM** y
`sudo nvidia-bug-report.sh` (genera `nvidia-bug-report.log.gz` para el ticket; puede tardar hasta una hora; con cuelgues,
`--safe-mode --extra-system-data`) ([Working with Xid Errors](https://docs.nvidia.com/deploy/xid-errors/working-with-xid-errors.html)).

**Dónde se profundiza:** [B5.2 · Cluster Acceptance Testing (`dcgmi`, Xid, burn-in)](https://theunixroot.github.io/AI-infra-study/docs/campus/curso1/b5-cluster-benchmarking/)
(Curso 1) · práctica **p30** en el [Coding Gym](../../docs/campus/bootcamp/gym.md).

### Autoevaluación

??? question "Describe el ciclo de vida de un fallo de GPU en una flota."
    Detectar (XID en el log del kernel, health checks de DCGM, métricas), clasificar (catálogo XID: aplicación, memoria,
    interconexión, bus), contener (cordon/drain o DRAIN en Slurm para que no entren jobs), reparar (reset de GPU, reboot, RMA),
    validar con diagnóstico activo (`dcgmi diag`) y solo entonces devolver el nodo al pool.

??? question "¿Dónde y cómo buscas XID en un nodo?"
    En el log del kernel: `dmesg` o `journalctl -k` y `/var/log/messages|syslog`, filtrando `NVRM: Xid`. De cada línea
    extraes el bus PCI (qué GPU), el código y el detalle; la línea previa con el GUID identifica la tarjeta física.

??? question "¿Qué es el XID 154 y por qué simplifica la automatización?"
    Es un XID resumen que acompaña a otros e indica la acción de recuperación requerida (None, Drain P2P, Drain and Reset,
    GPU Reset Required, Node Reboot Required). En vez de mantener tu propia tabla código → acción, el automatismo puede
    reaccionar a ese campo (también visible como *GPU Recovery Action* en `nvidia-smi -q`).

??? question "Con 16K GPUs, ¿cada cuánto esperas una interrupción? ¿Qué implica para el diseño?"
    Con los datos de Llama 3: 419 interrupciones inesperadas en 54 días ≈ una cada 3 h. Implica checkpoints frecuentes y
    rápidos, reinicio automático del job, nodos de repuesto y detección/aislamiento automáticos: la intervención manual no
    escala (Meta la necesitó solo 3 veces en ese periodo).

---

## Micro-lectura 2 · Catálogo práctico de XID frecuentes en producción (≈15 min)

Columna "acción" = *Tenant In-Operation Action* del [Xid Catalog](https://docs.nvidia.com/deploy/xid-errors/analyzing-xid-catalog.html).

| XID | Qué es | Acción (catálogo) |
| :--- | :--- | :--- |
| 13 | Graphics Engine Exception | RESTART_APP |
| 31 | MMU fault (page fault GPU) | RESTART_APP |
| 43 | GPU stopped processing | IGNORE |
| 45 | Preemptive cleanup | según workflow |
| 48 | ECC DBE (no corregible) | workflow DBE |
| 63 | Row remapping (evento) | RESET_GPU_DEFERRED |
| 64 | Row remapping fallido | RESET_GPU |
| 74 | Error de NVLink | workflow NVLink |
| 79 | GPU fallen off the bus | CONTACT_SUPPORT |
| 92 | Tasa alta de SBE | IGNORE |
| 94 | Error contenido | RESTART_APP |
| 95 | Error no contenido | RESET_GPU |
| 119/120 | GSP timeout / error | RESET_GPU |

### Los de "la culpa es (casi siempre) del código"

- **13 y 31**: fallo de aplicación típico (acceso fuera de rango, dirección ilegal en la MMU). Recomendación: `cuda-gdb` o
  Compute Sanitizer `memcheck`, o `CUDA_DEVICE_WAITS_ON_EXCEPTION=1`; raramente hardware o driver.
- **43**: la app provocó un fallo y debe terminar; **la GPU queda sana**. **45**: el driver limpia el contexto tras Ctrl-C,
  SIGKILL o reset; normalmente consecuencia de otra cosa (aparece junto a 94/95).

### Memoria: ECC, row remapping y contención

- **48 (DBE)**: error no corregible; también se notifica a la aplicación. Si persiste o se repite: soporte.
- **63 / 64**: eventos del **row remapper** (Ampere+). 63 = remapeo registrado (acción diferida: resetear cuando convenga);
  64 = fallo al remapear (resetear y abrir caso). El remapeo **requiere reset de GPU para aplicarse**; hay filas de repuesto por
  banco y hasta **512** remapeos en el framebuffer ([Row Remapping](https://docs.nvidia.com/deploy/a100-gpu-mem-error-mgmt/row-remapping.html)).
  Criterio RMA: flag **Row-Remap Failure** activo y validado por el diagnóstico de campo; se activa, p. ej., al intentar remapear
  un error no corregible en un banco que ya tiene 8 filas remapeadas por errores no corregibles, o tras 512 remapeos
  ([RMA policy](https://docs.nvidia.com/deploy/a100-gpu-mem-error-mgmt/rma-policy-thresholds-for-row-remapping.html)).
- **94 / 95**: *error containment* (A100+). 94: el error afecta a **una** aplicación; se reinicia esa app y el resto sigue
  (resetea la GPU cuando convenga). 95: afecta a **varias**; hay que **resetear la GPU** antes de relanzar.

### Interconexión y bus

- **74 (NVLink)**: problema en un enlace hacia otra GPU o NVSwitch. Ojo: puede ser **simpático**: si una GPU muere, sus vecinas
  reportan 74 porque el enlace cae. Investiga con `nvidia-smi nvlink`. Aplica a A100 y H-x00 (Blackwell usa otros códigos de NVLink).
- **79 (fallen off the bus)**: el driver no puede acceder a la GPU por PCIe; suele ser fallo del enlace PCIe o de la GPU. Revisa
  logs de eventos del sistema y del kernel (AER/PCIe). Acción: soporte; en la práctica, nodo fuera de servicio.

```text
 XID 79 a las 3:00
 1. cordon + drain (o scontrol ... State=drain)
 2. guardar evidencias: dmesg, nvidia-bug-report
 3. ¿una GPU o varias? (¿74 en vecinas?)
 4. reboot -> ¿vuelve la GPU? -> dcgmi diag -r 3
 5. si reaparece: RMA con GUID y logs
```

**Dónde se profundiza:** [B5.2 · Cluster Acceptance Testing](https://theunixroot.github.io/AI-infra-study/docs/campus/curso1/b5-cluster-benchmarking/) (vigilancia de
DBE, páginas retiradas y XID críticos en la recepción de un clúster).

### Autoevaluación

??? question "XID 31 en un job de un cliente. ¿Hardware o software?"
    Casi siempre software: fallo de MMU por acceso a dirección ilegal. El catálogo recomienda reiniciar la app y depurar con
    Compute Sanitizer `memcheck` o `cuda-gdb`. Solo si se repite en distintos jobs sobre la misma GPU, o el depurador no
    encuentra nada, sospechas de driver o hardware.

??? question "Diferencia entre XID 63 y 64."
    Ambos son del row remapper. 63: se registró un remapeo de fila (acción diferida: resetear la GPU cuando convenga para que
    se aplique). 64: el remapeo falló (sin recursos o fila ya remapeada): reset y caso con soporte; si el flag Row-Remap
    Failure se valida, es criterio de RMA.

??? question "Ves XID 74 en las 8 GPUs de un nodo y un XID 79 en una de ellas. ¿Por dónde empiezas?"
    Por el 79: una GPU se cayó del bus y sus enlaces NVLink cayeron con ella, así que los 74 de las demás son probablemente
    simpáticos (el catálogo lo advierte). Drenar el nodo, recoger evidencias, reboot y diagnóstico; atacar los 74 solo si
    persisten tras recuperar la GPU.

??? question "¿Qué diferencia hay entre XID 94 y 95?"
    Contención de errores de memoria. 94: contenido a una aplicación; se reinicia solo esa y las demás siguen. 95: no
    contenido, afecta a varias; hay que resetear la GPU antes de relanzar nada. Ambos suelen ir con XID 45.

??? question "¿Por qué no basta con 'reiniciar el pod' ante un XID 48?"
    Un DBE es una corrupción de memoria no corregible: el resultado del job es sospechoso y la GPU puede necesitar reset para
    remapear la fila. Hay que seguir el workflow DBE (contadores ECC con `nvidia-smi`, estado del row remapper), drenar si se
    repite y abrir caso con soporte.

---

## Micro-lectura 3 · DCGM: las métricas que importan (≈15 min)

### Por qué no basta `GPU_UTIL`

`DCGM_FI_DEV_GPU_UTIL` (campo 203) es un porcentaje de tiempo con *algo* ejecutándose; no dice cuánto de la GPU se usa. Las
métricas de **profiling** (`DCGM_FI_PROF_*`) miden actividad real de unidades
([DCGM Field Identifiers](https://docs.nvidia.com/datacenter/dcgm/latest/dcgm-api/dcgm-api-field-ids.html)).

!!! warning "Renombrados: DCGM 4.6 y dcgm-exporter 4.9"
    DCGM 4.6.0 renombró los campos de profiling (`..._ACTIVE` → `..._UTIL_RATIO`) manteniendo los IDs numéricos y el nombre antiguo como alias *deprecated*
    ([DCGM Release Notes](https://docs.nvidia.com/datacenter/dcgm/latest/release-notes/changelog.html)). Hasta la serie 4.8,
    dcgm-exporter publicaba en Prometheus los nombres antiguos. **dcgm-exporter 4.9.0 (noviembre de 2026) pasa a los nombres
    nuevos y cambia unidades**: p. ej. `DCGM_FI_DEV_GPU_UTIL` → `DCGM_FI_DEV_GPU_UTIL_RATIO` (de % a ratio 0–1),
    `DCGM_FI_DEV_FB_USED` → `DCGM_FI_DEV_FB_USED_BYTES` (de MiB a bytes), `DCGM_FI_DEV_GPU_TEMP` → `DCGM_FI_DEV_GPU_TEMP_CELSIUS`,
    `DCGM_FI_PROF_GR_ENGINE_ACTIVE` → `DCGM_FI_PROF_GR_ENGINE_UTIL_RATIO`
    ([release 4.9.0](https://github.com/NVIDIA/dcgm-exporter/releases),
    [`default-counters.csv`](https://github.com/NVIDIA/dcgm-exporter/blob/main/etc/default-counters.csv)).
    Dashboards y alertas escritos con los nombres viejos **dejan de mostrar datos** al actualizar: en una entrevista, menciona
    el ID del campo y la versión del exporter.

| Métrica (nombre clásico) | ID | Qué mide |
| :--- | :---: | :--- |
| `PROF_GR_ENGINE_ACTIVE` | 1001 | tiempo con contexto activo |
| `PROF_SM_ACTIVE` | 1002 | ciclos con ≥1 warp en el SM |
| `PROF_SM_OCCUPANCY` | 1003 | warps residentes / máximo |
| `PROF_PIPE_TENSOR_ACTIVE` | 1004 | ciclos con tensor pipe activo |
| `PROF_DRAM_ACTIVE` | 1005 | ciclos con interfaz HBM activa |
| `PROF_NVLINK_TX/RX_BYTES` | 1011/12 | bytes/s por NVLink |

(Prefijo `DCGM_FI_` omitido por espacio; definiciones literales del field reference.) De serie, el exporter activa
`GR_ENGINE_ACTIVE`, `PIPE_TENSOR_ACTIVE` y `DRAM_ACTIVE`; `SM_ACTIVE` y `SM_OCCUPANCY` vienen como filas opcionales (comentadas)
del CSV por defecto.

### Cómo leerlas (perfiles típicos)

```text
 GR alto, TENSOR bajo, DRAM alto -> decode LLM,
   memory-bound (normal)
 GR alto, TENSOR alto           -> GEMMs grandes
   (prefill/entrenamiento sano)
 GR bajo con job "corriendo"    -> GPU esperando:
   data loader, red, CPU, straggler
 NVLINK bytes ~0 en job TP      -> ruta equivocada
```

### Salud, memoria, térmica y energía

- **XID**: `DCGM_FI_DEV_XID_ERRORS` (canónico `DCGM_FI_DEV_XID_ERROR`, campo 230; el valor es el código del XID); el exporter añade
  las etiquetas `err_code` y `err_msg`, y opcionalmente `DCGM_EXP_XID_ERRORS_TOTAL` (contador por `xid`).
- **Row remapping**: `DCGM_FI_DEV_UNCORRECTABLE_REMAPPED_ROWS`, `..._CORRECTABLE_REMAPPED_ROWS`, `DCGM_FI_DEV_ROW_REMAP_FAILURE`
  (activos por defecto); `DCGM_FI_DEV_ROW_REMAP_PENDING` (396) indica remapeo pendiente de reset.
- **ECC**: `DCGM_FI_DEV_ECC_SBE_VOL_TOTAL` (310) y `..._DBE_VOL_TOTAL` (311). **PCIe**: `DCGM_FI_DEV_PCIE_REPLAY_COUNTER`.
- **NVLink**: `DCGM_FI_DEV_NVLINK_BANDWIDTH_TOTAL` (activo por defecto) y contadores CRC/replay/recovery (opcionales).
- **Throttling**: `DCGM_FI_DEV_CLOCKS_EVENT_REASONS` (112, bitmask; sustituye a `CLOCK_THROTTLE_REASONS`) y los contadores de
  tiempo `DCGM_FI_DEV_POWER_VIOLATION` (240) y `DCGM_FI_DEV_THERMAL_VIOLATION` (241). En `nvidia-smi`, *Clocks Event Reasons*
  distingue **SW Power Cap**, **SW Thermal Slowdown**, **HW Thermal Slowdown** (reloj /2 o más) y **HW Power Brake** (aserción
  externa, p. ej. la fuente) ([nvidia-smi](https://docs.nvidia.com/deploy/nvidia-smi/index.html)).

Etiquetas por GPU en el exporter: `gpu`, `UUID`, `pci_bus_id`, `device`, `modelName`, y `hostname` si está habilitado; con
`--kubernetes` añade `pod`, `namespace`, `container`
([DCGM Exporter Metrics](https://docs.nvidia.com/datacenter/dcgm/latest/reference/dcgm-exporter-metrics.html)).

```text
# PromQL ilustrativo
# GPUs con XID 79/48/95 en 10 min
increase(DCGM_EXP_XID_ERRORS_TOTAL
  {xid=~"79|48|95"}[10m]) > 0
# GPU por debajo del 50 % de la mediana del job
# (exporter >= 4.9: ..._UTIL_RATIO; antes: ..._ACTIVE)
DCGM_FI_PROF_GR_ENGINE_UTIL_RATIO
  < 0.5 * scalar(quantile(0.5,
    DCGM_FI_PROF_GR_ENGINE_UTIL_RATIO))
```

**Dónde se profundiza:** [B5.4 · Orquestación K8s y observabilidad DCGM](https://theunixroot.github.io/AI-infra-study/docs/temario/00-master-playbook/) (Playbook
Maestro, sección 6) · [B5.2 · contadores DBE y retired pages](https://theunixroot.github.io/AI-infra-study/docs/campus/curso1/b5-cluster-benchmarking/).

### Autoevaluación

??? question "¿Por qué `GPU_UTIL` al 100 % no significa que la GPU esté bien aprovechada?"
    Mide la fracción de tiempo con algún kernel en ejecución, no cuántos SMs ni qué unidades trabajan. Un kernel pequeño o un
    decode memory-bound marcan 100 %. Mejor `PROF_SM_ACTIVE`/`SM_OCCUPANCY`, `PIPE_TENSOR_ACTIVE` y `DRAM_ACTIVE`.

??? question "Un servicio de LLM muestra `DRAM_ACTIVE` alto y `PIPE_TENSOR_ACTIVE` bajo. ¿Problema?"
    No necesariamente: es la firma del decode, limitado por ancho de banda de HBM (ver [guía 01](01_llm_serving_internals.md)).
    Sería preocupante en un entrenamiento con GEMMs grandes, donde esperas tensor cores ocupados.

??? question "¿Cómo detectas throttling térmico o de energía con DCGM?"
    `DCGM_FI_DEV_CLOCKS_EVENT_REASONS` (bitmask: SW power cap, HW thermal slowdown, HW power brake…) y los contadores
    `POWER_VIOLATION`/`THERMAL_VIOLATION`, junto a reloj de SM, temperatura y potencia. Una GPU con HW slowdown baja el reloj
    a la mitad o menos y se convierte en straggler.

??? question "Te preguntan por `DCGM_FI_PROF_GR_ENGINE_ACTIVE` y en la doc de DCGM no aparece. ¿Qué ha pasado?"
    DCGM 4.6.0 lo renombró a `DCGM_FI_PROF_GR_ENGINE_UTIL_RATIO` (mismo ID 1001). dcgm-exporter mantuvo el nombre antiguo en
    Prometheus hasta la serie 4.8; desde la 4.9.0 publica el nuevo, así que dashboards y alertas con el nombre viejo se quedan sin
    datos tras actualizar. Solución: consultas que acepten ambos (`nuevo or viejo`) durante la migración y revisar unidades
    (`GPU_UTIL` pasó de % a ratio 0–1).

---

## Micro-lectura 4 · Health checks, cordon/drain y automatización (≈15 min)

### Pasivo vs activo

- **Pasivo** (`dcgmi health`): monitorización **no invasiva** en segundo plano mientras corren los jobs. Se activan *watches* por
  grupo y subsistema (`p` PCIe, `m` memoria, `i` InfoROM, `t` térmica/energía, `n` NVLink, `d` driver, `x` ConnectX, `a` todo) y se
  consulta con `-c`: `dcgmi health -g 1 -s mpi` y `dcgmi health -g 1 -c`
  ([DCGM Feature Overview](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/feature-overview.html)).
- **Activo** (`dcgmi diag`): **invasivo**, requiere acceso exclusivo a las GPUs. Niveles (duraciones medidas en Hopper):
  `-r 1` <2,5 s (software); `-r 2` <10,5 min en 8 GPUs (+ PCIe/NVLink, memoria, ancho de banda); `-r 3` <35 min en 8 GPUs
  (+ stress dirigido, potencia, NVBandwidth, NCCL tests); `-r 4` <2,25 h en 8 GPUs (+ memtest y pulsos de potencia)
  ([DCGM Diagnostics](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/dcgm-diagnostics.html)). NVIDIA advierte que la
  validación completa del hardware exige además diagnósticos *offline* con otra herramienta (Feature Overview).
- **Policy** (`dcgmi policy`): condiciones (DBE, PCIe/NVLink, XID, excursiones de potencia y térmicas, límite de páginas
  retiradas) con notificación o acción automática (p. ej. reset + validación corta) (Feature Overview).

| Cuándo | Qué |
| :--- | :--- |
| siempre | `dcgmi health` + exporter + XID |
| entre jobs / prolog | `dcgmi diag -r 1` o `-r 2` |
| tras reparar / recepción | `dcgmi diag -r 3` o `-r 4` |
| sospecha de red | nccl-tests por pares |

### Contener: Kubernetes y Slurm

- **K8s**: `kubectl drain --ignore-daemonsets <nodo>` desaloja pods respetando los **PodDisruptionBudgets** y deja el nodo no
  planificable; tras la reparación, `kubectl uncordon <nodo>`
  ([Safely Drain a Node](https://kubernetes.io/docs/tasks/administer-cluster/safely-drain-node/)). Un *taint* `NoSchedule`
  con una clave propia (p. ej. `gpu-health=xid79`) documenta la causa en el propio nodo.
- **Slurm**: `HealthCheckProgram` se ejecuta como root cada `HealthCheckInterval` segundos (0 = desactivado) y debe actuar por sí
  mismo, p. ej. `scontrol update NodeName=foo State=drain Reason=...`; `HealthCheckNodeState` limita en qué estados corre
  (`IDLE`, `ANY`, `CYCLE`…) ([slurm.conf](https://slurm.schedmd.com/slurm.conf.html)). El estado DRAIN deja terminar los jobs
  en curso pero no admite nuevos.

```text
 controlador de remediación (esquema)
 evento (XID/health/alerta)
   -> dedup + clasificación (catálogo / XID 154)
   -> ¿límite de nodos drenados? --sí--> paginar humano
   -> cordon/taint + drain   (o Slurm DRAIN)
   -> acción: reset GPU | reboot | ticket RMA
   -> dcgmi diag -r 3 -> OK? uncordon : cuarentena
```

Dos salvaguardas que distinguen a un Senior: **rate limit** de drenados (un bug del detector o un fallo de red no debe vaciar la
flota) y **idempotencia** (el mismo XID repetido no lanza diez reboots). Es el mismo patrón de *retry con backoff y circuit
breaker* del ejercicio **p35**.

**Dónde se profundiza:** [B5.2 · `dcgmi diag -r 3` y burn-in](https://theunixroot.github.io/AI-infra-study/docs/campus/curso1/b5-cluster-benchmarking/) · el lado
del scheduler en la [guía 04](04_k8s_and_slurm_for_ai.md).

### Autoevaluación

??? question "Diferencia entre health check pasivo y activo en DCGM. ¿Cuándo usas cada uno?"
    Pasivo (`dcgmi health`): watches en segundo plano, no invasivos, siempre activos durante los jobs. Activo (`dcgmi diag`):
    tests invasivos que necesitan las GPUs en exclusiva; niveles cortos entre jobs o en el prolog, niveles 3–4 tras una
    reparación o en la recepción del clúster.

??? question "¿Qué hace `kubectl drain` y qué puede impedirlo?"
    Marca el nodo como no planificable y desaloja sus pods con evicciones que respetan los PodDisruptionBudgets. Fallará o
    esperará si un PDB no permite más disrupciones; hace falta `--ignore-daemonsets` si hay pods de DaemonSets.
    `kubectl uncordon` lo devuelve al pool.

??? question "Diseña la automatización de remediación de XID para 2.000 nodos."
    Ingesta de XID (exporter/log) → clasificación por catálogo y XID 154 → contención (taint/cordon + drain o Slurm DRAIN)
    → acción (reset, reboot, RMA) → validación `dcgmi diag -r 3` → uncordon. Con rate limit de drenados, idempotencia,
    auditoría, cuarentena para reincidentes y escalado a humano cuando se supera un umbral.

??? question "¿Por qué un `dcgmi diag -r 3` no se lanza en un nodo en producción?"
    Es invasivo: necesita acceso exclusivo y estresa la GPU (potencia, memoria, NVLink, NCCL) durante decenas de minutos en
    un nodo de 8 GPUs. Se lanza con el nodo drenado o en una ventana de mantenimiento.

---

## Micro-lectura 5 · Stragglers: el fallo que no da error (≈15 min)

### Por qué importan

En entrenamiento síncrono (AllReduce de DP, TP, PP) **el paso dura lo que tarda el rank más lento**. Meta: "incluso un solo
straggler puede frenar a miles de GPUs", y suele parecer comunicación lenta pero funcional
([Llama 3, §3.3.4](https://arxiv.org/abs/2407.21783)). También observaron una variación diurna de throughput del 1–2 % por la
temperatura (DVFS).

```text
 paso síncrono, 4 ranks (ms)
 r0 ######## 80
 r1 ######## 80
 r2 ######## 82
 r3 ############## 140  <- straggler
 AllReduce espera a r3: paso = 140 ms
 pérdida = 1 - 80/140 = 43 % en TODOS los ranks
```

### Causas típicas

- GPU con **throttling** térmico/energético (HW slowdown: reloj /2 o más).
- **PCIe degradado** (enlace entrenado a menor generación/anchura, replays) o **NVLink** con errores CRC/replay.
- **NIC o cable** con errores, puerto de switch congestionado, rail mal cableado.
- Vecino ruidoso de CPU/memoria, *data loader* lento en un nodo, disco local lleno.

### Detección

1. **Telemetría por rank**: tiempo de paso, tiempo de cada colectiva y throughput por GPU.
2. **Comparar con el grupo, no con un umbral fijo**: mediana y MAD del grupo, z-score robusto
   $z = 0{,}6745\,(x - \tilde{x}) / \text{MAD}$; marcar ranks con $z$ alto durante $k$ ventanas seguidas (*ilustrativo*: $k=3$)
   para no reaccionar al ruido. Es exactamente el ejercicio **p32**.
3. **Cruzar con DCGM**: reloj de SM, `CLOCKS_EVENT_REASONS`, `THERMAL_VIOLATION`, `PCIE_REPLAY_COUNTER`, errores NVLink.
4. **Herramientas de colectivas**: Meta usó el **NCCL flight recorder** de PyTorch (metadatos de colectivas y trazas en un *ring
   buffer*, volcado automático en *watchdog timeout*) para diagnosticar cuelgues y lentitud a escala (Llama 3, §3.3.4).
5. **Bisección**: nccl-tests sobre mitades del conjunto de nodos hasta aislar el nodo o el enlace (ver
   [guía 02](02_distributed_and_nccl.md)).

### Mitigación

Drenar el nodo y reanudar desde checkpoint con un **nodo de repuesto** (más barato que sufrir un 40 % de pérdida durante horas);
en inferencia, sacar la réplica del balanceador. Distinguir "lento" de "muerto": un straggler no genera XID, solo métricas.

**Dónde se profundiza:** [B5.2 · Stragglers en cluster acceptance](https://theunixroot.github.io/AI-infra-study/docs/campus/curso1/b5-cluster-benchmarking/) ·
[B5.3 · MFU y cuellos de red](https://theunixroot.github.io/AI-infra-study/docs/campus/curso1/b5-cluster-benchmarking/) · práctica **p32** en el
[Coding Gym](../../docs/campus/bootcamp/gym.md).

### Autoevaluación

??? question "¿Por qué una sola GPU lenta afecta a todo un entrenamiento de miles de GPUs?"
    Las colectivas síncronas (AllReduce, AllGather) no terminan hasta que llega el último rank. Si un rank tarda 140 ms y el
    resto 80 ms, todos esperan: el clúster entero rinde al ritmo del más lento (43 % de pérdida en el ejemplo).

??? question "¿Cómo detectarías stragglers sin falsos positivos?"
    Comparando cada rank con su grupo en la misma ventana (mediana y MAD, z-score robusto), exigiendo persistencia durante
    varias ventanas y correlacionando con señales de hardware (relojes, razones de clock events, replays PCIe, errores
    NVLink) antes de drenar.

??? question "Un straggler no aparece en ningún XID. ¿Qué señales DCGM miras?"
    Reloj de SM y `DCGM_FI_DEV_CLOCKS_EVENT_REASONS` (HW thermal slowdown, power brake), `THERMAL_VIOLATION` y
    `POWER_VIOLATION`, temperatura, `PCIE_REPLAY_COUNTER`, contadores CRC/replay de NVLink, y la actividad
    (`GR_ENGINE_ACTIVE`) frente a la mediana del job.

??? question "¿Drenar el nodo lento o tolerarlo?"
    Cuantificar: si el paso pierde un 40 % en N GPUs, el coste de reiniciar desde checkpoint con un nodo de repuesto suele ser
    mucho menor que seguir. Con checkpoints rápidos y repuestos calientes, drenar es casi siempre la respuesta en
    entrenamiento; en inferencia, sacar la réplica del balanceador.

---

## Fuentes

- NVIDIA, *XID Errors*: [Working with Xid Errors](https://docs.nvidia.com/deploy/xid-errors/working-with-xid-errors.html), [Analyzing Xid Errors with the Xid Catalog](https://docs.nvidia.com/deploy/xid-errors/analyzing-xid-catalog.html) (catálogo XLSX descargable desde esa página)
- NVIDIA, *GPU Memory Error Management*: [Row Remapping](https://docs.nvidia.com/deploy/a100-gpu-mem-error-mgmt/row-remapping.html), [RMA policy thresholds](https://docs.nvidia.com/deploy/a100-gpu-mem-error-mgmt/rma-policy-thresholds-for-row-remapping.html)
- NVIDIA, *nvidia-smi*: <https://docs.nvidia.com/deploy/nvidia-smi/index.html>
- NVIDIA DCGM: [Field Identifiers](https://docs.nvidia.com/datacenter/dcgm/latest/dcgm-api/dcgm-api-field-ids.html), [Feature Overview (health, policy)](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/feature-overview.html), [Diagnostics](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/dcgm-diagnostics.html), [DCGM Exporter Metrics](https://docs.nvidia.com/datacenter/dcgm/latest/reference/dcgm-exporter-metrics.html), [Release Notes](https://docs.nvidia.com/datacenter/dcgm/latest/release-notes/changelog.html)
- Kubernetes, *Safely Drain a Node*: <https://kubernetes.io/docs/tasks/administer-cluster/safely-drain-node/>
- SchedMD, *slurm.conf* (`HealthCheckProgram`): <https://slurm.schedmd.com/slurm.conf.html>
- Llama Team, *The Llama 3 Herd of Models* (§3.3.4, Tabla 5): <https://arxiv.org/abs/2407.21783>
