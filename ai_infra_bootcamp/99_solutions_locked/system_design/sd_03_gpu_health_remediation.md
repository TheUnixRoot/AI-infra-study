# SD-03 · Referencia: monitorización predictiva y auto-remediación de una flota GPU

🔒 Ábrela solo después de tu sesión de 60 min con el [cuaderno](https://theunixroot.github.io/AI-infra-study/ai_infra_bootcamp/07_system_design_nebius/sd_03_gpu_health_remediation/).
Datos del enunciado: *ilustrativos*. XID, DCGM y contención: [guía 03](https://theunixroot.github.io/AI-infra-study/ai_infra_bootcamp/00_study_guides_mobile/03_gpu_reliability_xid_dcgm/);
cifras de fallos y diagnósticos: [guía 06](https://theunixroot.github.io/AI-infra-study/ai_infra_bootcamp/00_study_guides_mobile/06_interview_cheat_numbers/). La versión de
laboratorio de la pieza central es tu controlador de [`b5_4_k8s_gpu_lab`](../../../b5_4_k8s_gpu_lab/README.md) (solución en
[`k8s/remediation_controller.md`](../k8s/remediation_controller.md)).

---

## 1. Requisitos y SLOs

**Funcionales**: recoger señales de GPU (DCGM, XID), nodo (PCIe, térmica) y red (contadores InfiniBand); clasificar y decidir
acción; contener (cordon/taint/drain en K8s, DRAIN en Slurm, retirar del inventario en bare metal); remediar (reset, reboot,
RMA); **validar antes de entregar** cualquier nodo; avisar al tenant; trazabilidad por GUID de GPU. **Fuera**: scheduler
(SD-02), créditos.

| SLI | Objetivo (*ilustrativo*) | Ventana |
| :--- | :--- | :--- |
| Fallos de HW detectados antes que el cliente | ≥ 90 % | 30 días |
| MTTR mediano (reset/reboot) | < 4 h | 30 días |
| Nodos que fallan < 24 h tras volver al pool | < 1 % (hoy 5 %) | 30 días |
| Nodos entregados sin pre-flight | 0 | siempre |
| Flota retirada por la automatización sin humano | ≤ 2 % | instantáneo |

**Qué domina el diseño**: la **seguridad de la propia automatización** (que un bug, una métrica renombrada o un corte de red
no vacíen la flota) y sacar la **validación del camino crítico** de la asignación.

---

## 2. Cuentas de servilleta

Tasas de Llama 3 (guía 06): 419 interrupciones inesperadas en 54 días con 16.384 GPUs, ≈78 % hardware, 30,1 % GPU defectuosa,
17,2 % HBM3. Extrapolación lineal a esta flota (*ilustrativa*):

```text
 16.000 GPU x 1,97e-5 fallos/GPU-h x 24 h ~ 7,6 interrupc./día
   hardware (~78 %)            ~ 5,9/día
   GPU defectuosa (~30 %)      ~ 2,3/día ; HBM3 (~17 %) ~ 1,3/día
 telemetría (*ilustr.*): 16.000 GPU x 40 series / 15 s
   ~ 43.000 muestras/s ; IB: 2.000 x 8 puertos x 9 / 30 s
   ~ 4.800/s  -> ~50.000 muestras/s, ~800k series activas
 nodo-hora = 8 x 4,50 USD (lista, guía 06) = 36 USD
 nodo-día fuera                            = 864 USD
```

**Nodos fuera de servicio** (Little, $L=\lambda W$, *ilustrativo* con ~6 eventos de HW/día):

```text
 hoy: W = 3 días           -> L = 6 x 3 = 18 nodos (0,9 %)
      18 x 864 ~ 15.500 USD/día
 objetivo: 60 % se arregla con reset/reboot en 4 h,
           40 % va a RMA y tarda 3 días
      L = 6x0,6x(4/24) + 6x0,4x3 = 0,6 + 7,2 ~ 8 nodos
      ~ 6.900 USD/día -> ahorro ~ 260.000 USD/mes
```

Lectura Senior: con automatización perfecta, **el RMA domina** el MTTR medio (7,2 de los 8 nodos). La segunda palanca no es
software: repuestos en sitio y logística de RMA.

**Diagnósticos** (DCGM en 8 GPUs Hopper, guía 03): `dcgmi diag -r 1` < 2,5 s; `-r 2` < 10,5 min; `-r 3` < 35 min; `-r 4` < 2,25 h.
Pasar `-r 2` a cada nodo al liberarse, si cada nodo se libera una vez al día (*ilustrativo*): 2.000 × 10,5 min = 350 nodo-h/día
= 0,73 % de la flota ≈ 12.600 USD/día. **La validación también tiene coste**: se gradúa por riesgo (sección 5.2).

---

## 3. API

```text
 NodeHealth (CRD o tabla; uno por nodo)
   spec:   desiredState Available|Drain|Quarantine
           reason, owner auto|human, maintenanceWindow
   status: state, since, recoveryAction (XID 154)
           signals[]: source (xid|dcgm|ib|npd), code,
             gpu, guid, value, firstSeen, lastSeen
           lastValidation: level (r1|r2|r3), result, at
           incidents7d
 RemediationAction
   node, action resetGPU|reboot|validate|rma
   gpuGUIDs[], idempotencyKey (node+causa+ventana)
   requestedBy, approvedBy (si supera el presupuesto)
   status: pending|running|done|failed, attempts
```

La API para el tenant es el **aviso** (evento de mantenimiento con nodo, causa y hora) y el estado del nodo en su consola; la
API interna la consumen el scheduler (SD-02: no admitir nodos que no estén `Available`) y soporte.

---

## 4. Arquitectura

```text
 nodo GPU (x2.000)
 +------------------------------------------------------+
 | dcgm-exporter (+hostengine)  log kernel (NVRM: Xid)  |
 | contadores IB (sysfs)        Node Problem Detector   |
 +-----------+------------------+-----------------------+
             | métricas         | eventos
             v                  v
 +--------------------+   +--------------------------+
 | TSDB (Prometheus   |   | bus de eventos           |
 | shardeado)         |   | (XID, condiciones NPD)   |
 +---------+----------+   +------------+-------------+
           | reglas/alertas            |
           v                           v
 +------------------------------------------------------+
 | clasificador: catálogo XID + XID 154 + reglas de     |
 | tendencia (remaps, SBE, replays, IB) -> severidad    |
 +--------------------------+---------------------------+
                            v
 +------------------------------------------------------+
 | controlador de remediación (máquina de estados)      |
 | idempotente, presupuesto de radio, circuit breaker   |
 +---+--------------+---------------+---------------+---+
     v              v               v               v
 K8s cordon/    Slurm DRAIN    validador         RMA/ticket
 taint/drain    (scontrol)     (dcgmi diag,      (GUID +
                               NCCL 1 nodo)      bug-report)
```

| Componente | Responsabilidad | Tecnología |
| :--- | :--- | :--- |
| Agente de nodo | exportar señales | dcgm-exporter, `dcgmi health` (pasivo), NPD, lector de sysfs IB |
| TSDB + reglas | tendencias, umbrales, staleness | Prometheus shardeado + almacenamiento largo |
| Clasificador | evento → severidad → acción | catálogo XID de NVIDIA, XID 154, reglas versionadas |
| Controlador | estado del nodo y acciones | controlador propio (K8s) con adaptador Slurm |
| Validador | pre-flight y post-reparación | `dcgmi diag -r 1/2/3`, prueba NCCL de un nodo |
| Integraciones | tenant, soporte, RMA | ticketing, `nvidia-bug-report.sh` |

[Node Problem Detector](https://kubernetes.io/docs/tasks/debug/debug-cluster/monitor-node-health/) informa problemas como
*NodeConditions* o *Events* a partir de, entre otros, el log del kernel; **no remedia**: por eso existe el controlador.

---

## 5. Deep dives

### 5.1 Clasificación y política de acción

Tabla de la [guía 03](https://theunixroot.github.io/AI-infra-study/ai_infra_bootcamp/00_study_guides_mobile/03_gpu_reliability_xid_dcgm/) (acción = *Tenant In-Operation Action* del
Xid Catalog de NVIDIA):

| Clase | Ejemplos | Acción de la plataforma |
| :--- | :--- | :--- |
| Aplicación | XID 13, 31, 43, 94 | avisar al tenant; nodo sigue; vigilar repetición por GPU |
| Reset diferido | XID 63, `ROW_REMAP_PENDING` | marcar *Suspect*; reset al quedar libre |
| Reset | XID 64, 95, 119/120 | drenar + reset GPU + validar |
| Crítico | XID 79, 48 repetido, `ROW_REMAP_FAILURE` | drenar ya + reboot + validar; si reaparece, RMA |
| Interconexión | XID 74 | correlacionar en el nodo: ¿hay un 79? (74 simpático) |

En drivers que lo emiten, el **XID 154** (*GPU Recovery Action*: None, Drain P2P, Drain and Reset, GPU Reset Required, Node
Reboot Required) sustituye a la tabla propia: el clasificador **prefiere** ese campo y usa la tabla solo como respaldo.

### 5.2 Pre-flight fuera del camino crítico

```text
 al LIBERARSE un nodo (sin tenant):        coste, no latencia
   dcgmi diag -r 2 (< 10,5 min) si: job largo, señales
   de tendencia o > 7 días desde el último (*ilustr.*)
   -> pool "validado"
 al ASIGNARLO (camino crítico, segundos):  latencia
   dcgmi diag -r 1 (< 2,5 s) + checks de inventario:
   nº GPUs, remap pendiente, ancho/gen PCIe, NVLink up,
   puertos IB Active a la velocidad esperada, sin
   razones HW de clock events
 tras REPARAR: dcgmi diag -r 3 (< 35 min) + NCCL de nodo
```

- **Kubernetes**: el pre-flight es un **AdmissionCheck** de Kueue en la ClusterQueue; el Workload solo se admite cuando todos
  sus checks están `Ready`; `Retry` lo desaloja y reintenta, `Rejected` lo desactiva
  ([AdmissionCheck](https://kueue.sigs.k8s.io/docs/concepts/admission_check/)).
- **Slurm**: Prolog con los checks rápidos y `HealthCheckProgram` periódico que pone `State=drain` con `Reason`
  ([slurm.conf](https://slurm.schedmd.com/slurm.conf.html), guía 03).
- `dcgmi diag` es **invasivo** (acceso exclusivo): nunca en un nodo con tenant.

### 5.3 Señales predictivas (reglas primero, ML después)

| Señal | Fuente | Qué anticipa |
| :--- | :--- | :--- |
| Filas remapeadas al alza, remap pendiente | `DCGM_FI_DEV_*_REMAPPED_ROWS`, `ROW_REMAP_PENDING` | HBM degradada (RMA si `ROW_REMAP_FAILURE`) |
| Tasa de SBE / DBE | `ECC_SBE_VOL_TOTAL`, `ECC_DBE_VOL_TOTAL`, XID 92 | fallo de memoria |
| Replays PCIe, enlace degradado | `PCIE_REPLAY_COUNTER`, ancho/gen | XID 79 futuro, straggler |
| Throttling | `CLOCKS_EVENT_REASONS`, `THERMAL_VIOLATION` | straggler, refrigeración |
| Errores físicos IB | `symbol_error`, `link_error_recovery`, `link_downed` | cable/transceptor; *flaps* |
| Congestión IB | `port_xmit_wait`, `port_xmit_discards` | red, no GPU |

Contadores IB del ABI de Linux en `/sys/class/infiniband/<dev>/ports/<n>/counters`
([sysfs-class-infiniband](https://www.kernel.org/doc/Documentation/ABI/stable/sysfs-class-infiniband)): `symbol_error` = errores
menores en carriles físicos; `link_downed` = veces que el enlace cayó tras fallar la recuperación; `port_xmit_wait` = ticks con
datos y sin poder enviar. Se alerta por **tasa** (`increase` en una ventana) y **comparada con la flota** (z-score robusto con
mediana y MAD, como en p32), no por valor absoluto. El modelo de ML llega cuando hay etiquetas: los resultados de RMA y
validación de 6–12 meses (*ilustrativo*).

### 5.4 Salvaguardas de la automatización

1. **Presupuesto de radio de impacto**: nunca más del 2 % de la flota retirada por la automatización (contando la ya
   retirada); por encima, se pagina a un humano y se congelan acciones nuevas (patrón de tu controlador del lab).
2. **Fallos correlacionados ≠ fallos de GPU**: si caen muchos nodos del mismo rack, switch o PDU a la vez, sospecha de
   infraestructura: no drenar, paginar.
3. **Ausencia de datos ≠ fallo**: telemetría obsoleta lleva a `Unknown`, no a `Drain` (giro de los 300 nodos).
4. **Idempotencia**: el taint `gpu-health=<causa>:NoSchedule` es acción, documentación y marca de "ya hecho"; la clave de
   idempotencia evita diez reboots por el mismo XID.
5. **Histéresis**: *k* de *n* ventanas para señales de tendencia; acción inmediata solo para la clase crítica.
6. **Reintentos con backoff + jitter y circuit breaker** por tipo de acción (p35): si los reboots fallan en cadena, se abre el
   circuito y se pagina.
7. **Reincidentes**: 3 incidentes en 7 días (*ilustrativo*) → cuarentena y RMA aunque `-r 3` pase (los fallos intermitentes se
   escapan al diagnóstico).
8. **Cambios de reglas como código**: tests de reglas (`promtool test rules`), modo *dry-run* y canario por región.

### 5.5 Máquina de estados del nodo

```text
              pre-flight OK
 NUEVO/REPARADO -------> DISPONIBLE <------------+
                           | asignar             |
                           v                     |
                        ASIGNADO                 |
       warning /           | crítico             |
              v            v                     |
         SOSPECHOSO --> DRENANDO (aviso tenant)  |
         (reset al         |                     |
          liberarse)       v                     |
                       REMEDIANDO (reset/reboot) |
                           v                     |
                       VALIDANDO (-r 3) ---OK----+
                           | falla o reincidente
                           v
                       CUARENTENA --> RMA (GUID + logs)
```

Contrato con el tenant: clase crítica → drenar ya y avisar; warning → avisar y actuar al terminar el job (en Slurm, `DRAIN`
deja terminar lo que corre; en K8s, cordon sin drain).

---

## 6. Fallos (del hardware y del propio sistema)

| Fallo | Detección | Mitigación |
| :--- | :--- | :--- |
| XID 79 a las 3:00 | XID en log/exporter | flujo crítico de la guía 03: cordon, evidencias, reboot, `-r 3`, RMA si reaparece |
| XID 74 en las 8 GPUs | correlación por nodo | buscar el 79 de origen; 74 simpáticos (catálogo) |
| Job 40 % más lento sin XID | tiempo de paso por rank (p32) + clocks/replays | straggler: drenar y reanudar con repuesto |
| dcgm-exporter 4.9 renombra métricas | alertas sin datos (`absent()`), tests de reglas | consultas `nuevo or viejo` durante la migración (guía 03) |
| 300 nodos sin telemetría | staleness masiva, misma red de gestión | `Unknown`, no drenar; paginar a red |
| Bug del clasificador drena en cadena | presupuesto de radio agotado | congelar, paginar, revertir regla |
| Nodo devuelto que vuelve a fallar | fallo < 24 h tras validar | subir nivel de validación; reincidente → RMA |
| Acción de remediación que falla | estado `failed`, intentos | backoff + circuit breaker; humano |

---

## 7. Trade-offs

| Decisión | Alternativa descartada | Por qué |
| :--- | :--- | :--- |
| Validación graduada por riesgo | `-r 3` en cada asignación | 35 min en el camino crítico; `-r 2` a todos cuesta ~0,7 % de la flota |
| XID 154 + catálogo oficial | tabla propia de códigos | NVIDIA mantiene la acción; menos deuda |
| Reglas explicables primero | ML desde el día 1 | sin etiquetas no hay modelo; las reglas se auditan |
| Controlador no drena en masa | remediación totalmente autónoma | el radio de impacto es el mayor riesgo del sistema |
| Comparación con la flota (MAD) | umbrales fijos | las cargas cambian; el grupo es la referencia |
| Señales IB en el mismo sistema | equipo de red aparte | stragglers y XID 74 se diagnostican cruzando GPU y red |

---

## 8. Métricas y alertas del sistema de salud

- **MTTD** (evento → detección) y **MTTR** por clase (reset, reboot, RMA), en mediana y p90.
- **% detectado antes que el cliente** (cruzando tickets con eventos).
- **Falsos positivos**: drenados cuyo `-r 3` pasa y no reinciden en 7 días.
- **Calidad de la vuelta**: nodos que fallan < 24 h tras volver al pool.
- **Capacidad**: nodos por estado, % de flota asignable, % retirado por la automatización.
- **Alertas**: retirado por automatización > 2 %; staleness por rack/red; reincidentes; acciones `failed`; regla sin datos.

---

## 9. Coste (*ilustrativo*)

- Nodos fuera: de ~15.500 a ~6.900 USD/día (sección 2) ≈ **260.000 USD/mes** de capacidad recuperada a precio de lista.
- Validación: `-r 2` indiscriminado ≈ 12.600 USD/día; graduada por riesgo, una fracción.
- Telemetría: ~50.000 muestras/s es una TSDB mediana; su coste es pequeño frente a un solo nodo-día (864 USD).

---

## 10. Evolución

- **×10 nodos**: clasificador y controlador shardeados por región/rack; presupuestos de radio por dominio de fallo.
- **Nuevas generaciones**: el catálogo XID marca a qué productos aplica cada código (Blackwell usa otros códigos de NVLink,
  guía 03): reglas versionadas por producto.
- **Predictivo con ML**: etiquetas de RMA y validación; evaluar por precisión (drenados innecesarios) y antelación ganada.

---

## 11. Qué diferencia a un candidato Senior aquí

- Pone la **seguridad de la automatización** al mismo nivel que la detección (presupuesto, correlación, staleness).
- Saca la validación del camino crítico y **le pone precio** (nodo-hora, % de flota).
- Usa Little para ver que el **RMA domina** el MTTR medio y propone repuestos, no solo software.
- Conoce el catálogo XID, el XID 154 y los 74 simpáticos; separa "lento" (straggler) de "muerto" (XID).
- Cruza GPU y red (contadores IB) y sabe que dcgm-exporter 4.9 cambió nombres y unidades.

**Conexión con lo practicado**: [lab K8s GPU](../../../b5_4_k8s_gpu_lab/LAB_EXERCISES.md) (ejercicio 4: XID 79 y tu
controlador; 5: PromQL; 6: post-mortem), [lab Slurm](../../../b5_5_slurm_lab/LAB_SLURM.md) (ejercicio 4: drenar un nodo),
p30 (percentiles y parseo de logs `NVRM: Xid`), p32 (stragglers con mediana/MAD), p35 (retry y circuit breaker),
[fire drills](../../02_linux_fire_drills/README.md) (lo que haces cuando entras al nodo).
