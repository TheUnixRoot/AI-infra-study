# SD-05 · Referencia: plataforma *self-service* de entrenamiento e inferencia batch

🔒 Ábrela solo después de tu sesión de 60 min con el [cuaderno](https://theunixroot.github.io/AI-infra-study/ai_infra_bootcamp/07_system_design_nebius/sd_05_self_service_training_platform/).
Datos del enunciado: *ilustrativos*. Conceptos y API: [guía 07](https://theunixroot.github.io/AI-infra-study/ai_infra_bootcamp/00_study_guides_mobile/07_ray_flyte_ml_platform/)
(API/SDK, KubeRay, torchrun, Flyte), [guía 08](https://theunixroot.github.io/AI-infra-study/ai_infra_bootcamp/00_study_guides_mobile/08_multitenancy_isolation_cost/) (aislamiento,
métricas de Kueue, OpenCost) y [guía 04](https://theunixroot.github.io/AI-infra-study/ai_infra_bootcamp/00_study_guides_mobile/04_k8s_and_slurm_for_ai/) (Kueue, checkpoints);
cifras: [guía 06](https://theunixroot.github.io/AI-infra-study/ai_infra_bootcamp/00_study_guides_mobile/06_interview_cheat_numbers/).

---

## 1. Requisitos y SLOs

**Funcionales**: enviar con SDK/CLI/API un job (1 GPU, distribuido con PyTorch o Ray, barrido, inferencia batch) a partir de
una especificación declarativa; consultar estado, logs y métricas; cancelar; reintentos automáticos según la clase de fallo;
checkpoints y reanudación; colas y cuotas por equipo con capacidad garantizada para 4 equipos y préstamo del resto; plazos para
la inferencia nocturna; aislamiento de datos con PII; auditoría y linaje (quién, qué imagen, qué commit, qué datos, qué
artefacto); *showback* por equipo. **Fuera**: servicio online, *feature store*, otros clouds.

| SLI | Objetivo (*ilustrativo*) | Ventana |
| :--- | :--- | :--- |
| Disponibilidad de la API de envío (2xx/5xx) | 99,9 % | 30 días |
| Espera p95 hasta admisión, job **dentro de cuota** | < 10 min | 7 días |
| Inferencia batch terminada antes de las 07:00 | 99 % de las noches | 30 días |
| Trabajo perdido por fallo de infraestructura | < 30 min por incidente | por job |
| Utilización real de las GPUs asignadas (DCGM) | > 70 % de media | 7 días |
| Jobs duplicados por reintentos del cliente | 0 | — |

**Qué domina el diseño**: no es la escala de envíos (unos pocos por minuto), sino **el ciclo de vida fiable** de jobs caros
(idempotencia, reintentos con sentido, checkpoints) y **la equidad entre 25 equipos** con 512 GPUs que no alcanzan para todos
en las horas punta, todo **sin que el data scientist toque Kubernetes**.

---

## 2. Cuentas de servilleta

```text
 capacidad: 512 GPU x 24 h          = 12.288 GPU-h/día
 demanda (supuestos):
   1.600 jobs de 1 GPU x ~2 h         =  3.200 GPU-h
   ~10 fine-tunings x 48 GPU x ~20 h  =  9.600 GPU-h
   40 batch x ~8 GPU x ~2 h           =    640 GPU-h
                                       ~ 13.400 GPU-h/día  > capacidad
 -> la cola es estructural: hace falta prioridad, cuotas y spot
 envíos: 2.000/día ~ 0,02/s; pico x10 y ráfagas de 3.000 jobs -> trivial
   para la API, NO para la cola (3.000 pendientes de golpe)
```

**Fallos** (tasa de Llama 3, guía 06, extrapolación lineal *ilustrativa*: λ ≈ 1,97·10⁻⁵ por GPU-h):

```text
 job de 64 GPU: 64 x 1,97e-5 = 1,26e-3 fallos/h -> MTBF ~ 790 h
 P(fallo en 30 h) = 1 - e^(-30/790) ~ 3,7 %
 Young tau = sqrt(2 C M) con C = 60 s, M = 790 h -> ~5,1 h
 pero el SLO "perder < 30 min" manda: checkpoint cada <= 30 min
   (con guardado asíncrono el coste es de segundos por checkpoint)
 con spot/preemption la tasa real de interrupciones es MUCHO mayor
   que la de hardware -> checkpoint-on-signal (SIGTERM + gracia)
```

**Coste** (*ilustrativo*, 4,50 USD/GPU-h de lista de H100, guía 06; ~730 h/mes):

```text
 flota: 512 x 4,50 = 2.304 USD/h ~ 1,68 M USD/mes
 1 % de GPUs ociosas      ~ 16.800 USD/mes
 subir utilización real 50 % -> 70 % = recuperar ~205 GPUs "efectivas"
 auditoría: 2.000 jobs x ~10 eventos x ~1 KB ~ 20 MB/día ~ 7 GB/año -> trivial
```

---

## 3. API y SDK

```python
# SDK (lo único que ve el data scientist)
job = client.submit(
    JobSpec(team="risk-models", name="ft-llm-v7", image="registry/risk/ft:7f3c2a1",
            entrypoint="python train.py --cfg cfg.yaml", framework="torch",
            workers=8, gpus_per_worker=8, priority="research", max_retries=3,
            checkpoint="s3://risk-ckpt/ft-llm-v7/", datasets=["s3://risk-data/loans-2026q3/"]),
    idempotency_key="ft-llm-v7-2026-11-30")      # el SDK la genera si no se da, y la reutiliza al reintentar
job.wait(); job.logs(); job.cancel()
```

```text
 POST /v1/jobs            Idempotency-Key: <clave>  -> 201 {id, state}; 200 si ya existía; 409 si otro spec
 GET  /v1/jobs/{id}       -> {state, attempt, preemptions, last_checkpoint, queue_position, links}
 GET  /v1/jobs?team=&state=
 POST /v1/jobs/{id}:cancel   -> 202 (CANCELLING) o 200 (ya terminal): idempotente
 estados: PENDING -> QUEUED -> ADMITTED -> RUNNING -> SUCCEEDED | FAILED | CANCELLED (+ CANCELLING)
 errores: 400 spec inválido · 403 sin acceso a ese dataset/equipo · 409 conflicto de idempotencia
          · 422 pide más de lo que su cola podrá admitir nunca · 429 demasiados pendientes del equipo
```

Decisiones: la **especificación es declarativa y estable** (`/v1`); el mapeo a objetos de Kubernetes es un detalle interno
que puede cambiar (PyTorchJob → TrainJob) sin romper a nadie. El 422 temprano evita jobs "imposibles" pudriéndose en la cola.

---

## 4. Arquitectura

```text
 SDK / CLI / orquestador de pipelines (Flyte o el existente)
        |  OIDC (SSO) -> identidad + equipo
        v
 [API de plataforma] -- valida, cuota de pendientes, idempotencia --> [Postgres: jobs, claves, outbox]
        |                                                                    |
        v                                                                    v
 [Reconciliador] -- JobSpec -> RayJob | TrainJob/JobSet | Job ----> [Kubernetes]   [Auditoría append-only]
   (estado deseado en BD, observado en K8s)       labels: queue-name, priority, team
        ^                                                |
        |  eventos / condiciones                         v
        +---------------------------------------- [Kueue: ClusterQueue por equipo, cohorte,
                                                    flavors on-demand / spot, preemption]
                                                         |
                                                         v
                                           [Nodos GPU: GPU Operator, DCGM exporter]
                                           [Almacenamiento: buckets por equipo, checkpoints]
 Observabilidad: Prometheus (Kueue + DCGM + API), logs, OpenCost -> showback por equipo
```

| Componente | Responsabilidad | Tecnología |
| :--- | :--- | :--- |
| SDK/CLI | ergonomía, reintentos con la misma clave, helpers de checkpoint | Python, `httpx` |
| API | authN/authZ, validación, idempotencia, límites de pendientes, versión `/v1` | FastAPI + Postgres |
| Reconciliador | crea/borra objetos K8s, traduce condiciones a estados, aplica la política de reintentos | controlador (bucle de reconciliación) |
| Colas | cuotas, préstamo, prioridad, preemption, admisión todo-o-nada | Kueue (`v1beta2`) |
| Ejecución distribuida | Ray (barridos, batch, Ray Train) y PyTorch multi-nodo | KubeRay `RayJob`; Kubeflow Trainer `TrainJob` / `JobSet` |
| Pipelines | pasos con caché y linaje (datos → entrenamiento → evaluación → registro) | Flyte o el orquestador existente, llamando a la API |
| Datos | datasets y checkpoints por equipo, en la región | object storage con IAM por equipo |
| Observabilidad | SLIs, alertas, *showback* | Prometheus, DCGM exporter, OpenCost |

**Fuente de verdad**: Postgres guarda la intención (el job que el usuario pidió, su clave, su historial). Kubernetes es el
estado observado. El reconciliador compara ambos en bucle; si se cae, al volver recalcula sin perder nada. Guardar solo en
CRDs también es defendible (menos piezas), pero complica consultas por equipo, la retención de años y la auditoría.

---

## 5. Deep dives

### 5.1 Ciclo de vida: idempotencia, reintentos y cancelación

- **Idempotencia**: restricción única `(team, idempotency_key)` + hash del spec en la misma transacción que crea el job.
  Mismo spec → devuelve el job; otro spec → 409. Las claves caducan a los 7 días (*ilustrativo*). El SDK genera la clave
  antes del primer intento y la reutiliza en cada reintento: así el corte de red del giro 1 no duplica 64 GPUs.
- **Clases de fallo** (política del reconciliador):

| Clase | Señal | Acción |
| :--- | :--- | :--- |
| Error del usuario | exit code ≠ 0 de la aplicación, OOM de memoria del contenedor, *traceback* | `FAILED` sin reintento; logs y causa en el SDK |
| Infraestructura | nodo `NotReady`, XID crítico (taint del remediador, SD-03), fallo de NCCL/red, imagen no descargable | reintento desde el último checkpoint, con backoff y **excluyendo el nodo** |
| Preemption | expulsión de Kueue o reclamación de spot | reencolar **sin gastar** intento |
| Plataforma | error del propio reconciliador | reintento interno, invisible para el usuario |

  En Kubernetes, `podFailurePolicy` del Job distingue exit codes y la condición `DisruptionTarget`; Ray Train tiene
  `FailureConfig(max_failures)`. La plataforma los configura por el usuario.
- **Contrato de checkpoint**: la plataforma inyecta `CHECKPOINT_DIR` y `RESUME_FROM`; el SDK ofrece un helper que guarda de
  forma atómica (temporal + renombrado) y asíncrona cada ≤ 30 min y al recibir **SIGTERM** (`terminationGracePeriodSeconds`
  suficiente para un guardado). La plataforma no puede reanudar un entrenamiento por sí sola: necesita este contrato.
- **Cancelación en dos fases**: `CANCELLING` hasta que los pods han terminado y la cuota ha vuelto a la cola; entonces
  `CANCELLED`. Cancelar es idempotente.

### 5.2 Colas, cuotas, préstamo y plazos

- **Una ClusterQueue por equipo** en una cohorte; LocalQueue en su namespace. Los 4 equipos con garantía tienen cuota nominal
  (p. ej. 64 GPUs cada uno); el resto comparte una cuota nominal menor y vive del **préstamo** (`borrowingLimit`) de lo que nadie
  usa. Los dueños recuperan su cuota con `reclaimWithinCohort`; dentro de la cola manda la prioridad.
- **Prioridades** (WorkloadPriorityClass): `batch-deadline` > `production` > `research` > `sweep`. Los barridos van al
  *flavor* **spot**: baratos, expulsables y con checkpoints frecuentes.
- **Plazo de la inferencia nocturna**: una ClusterQueue propia con cuota nominal reservada de 00:00 a 07:00 (un controlador
  sencillo ajusta la cuota por horario) y la prioridad más alta. Se vigila el "tiempo hasta el plazo": si a las 05:00 faltan
  GPU-horas, se alerta y se piden las 128 GPUs extra (30–60 min de aprovisionamiento: decidirlo a las 05:00, no a las 06:45).
- **Ráfagas** (giro 2: 3.000 jobs a las 18:00): la API limita **pendientes por equipo** (429) y Kueue limita lo que un equipo
  puede tener admitido; *fair sharing* con pesos reparte el préstamo entre equipos según su cuota dominante (DRF, Gym p37).
  Un equipo puede inundar **su** cola, no la de los demás.
- **Admisión todo-o-nada** para jobs distribuidos (un RayJob o TrainJob es un único Workload) y `waitForPodsReady` para
  devolver la cuota si los pods no arrancan.

### 5.3 Aislamiento de datos con PII

- Namespace por equipo con RBAC, `ResourceQuota`, `NetworkPolicy` *default-deny* (abriendo solo el tráfico entre pods del
  propio job, DNS y el almacenamiento) y Pod Security Admission `restricted`.
- **Identidad de carga por equipo** (cuenta de servicio federada con el IAM del cloud): solo los equipos autorizados leen los
  buckets con PII; los buckets viven en la región y bloquean la replicación fuera.
- Giro 4 (no compartir nodo): un *pool* de nodos con taint `data-class=pii` y un *flavor* de Kueue asociado; solo las colas
  de esos equipos pueden usarlo. Coste: fragmentación; se mitiga dimensionando ese pool con su propia cola y préstamo interno.
- **Auditoría**: cada transición y cada acceso a datos queda en un registro *append-only* (almacenamiento con retención
  bloqueada) con quién, cuándo, imagen (digest), commit, datasets y artefacto resultante. Es el linaje que pide el regulador.

---

## 6. Fallos

| Fallo | Detección | Mitigación |
| :--- | :--- | :--- |
| Corte de red en `submit` (giro 1) | el cliente no recibe respuesta | reintento con la misma clave → mismo job; nunca duplica |
| XID 79 en un fine-tuning de 30 h (giro 3) | DCGM + remediador (SD-03) pone taint al nodo | Kueue/controlador marca el job como fallo de infraestructura → reintento desde el último checkpoint (≤ 30 min perdidos) en otro nodo |
| Expulsión por reclamación o spot | condición de desalojo/`DisruptionTarget` | SIGTERM → checkpoint → reencolar sin gastar intento |
| Pods que nunca arrancan (imagen, nodo) | `waitForPodsReady` vence | devolver cuota, reintentar con backoff, alertar si es la imagen |
| Reconciliador caído | latido, cola de eventos creciendo | estado en BD; al volver reconcilia; la ejecución sigue sin él |
| Postgres caído | sondas, errores 5xx | réplica con failover; la API devuelve 503 y el SDK reintenta (idempotente) |
| Ráfaga de 3.000 jobs (giro 2) | pendientes por equipo | 429 por equipo, cuotas, fair sharing; la cola de batch tiene cuota propia |
| Inferencia batch en riesgo de plazo | "GPU-h que faltan" vs "horas hasta las 07:00" | prioridad máxima, preemption de *sweeps*, capacidad extra pedida con antelación |

---

## 7. Trade-offs

| Decisión | Alternativa descartada | Por qué |
| :--- | :--- | :--- |
| Kueue + KubeRay/Trainer | planificador propio | resolver cuotas, préstamo, gang y preemption es un producto entero; mejor contribuir que reescribir |
| API propia delante de Kubernetes | que los usuarios escriban manifiestos | ergonomía, validación temprana, idempotencia, auditoría y libertad para cambiar el backend |
| Postgres como fuente de verdad | solo CRDs | consultas por equipo, retención de años, auditoría; a cambio, un reconciliador más |
| Ray y PyTorch como backends | un único framework | barridos y batch encajan en Ray; el multi-nodo PyTorch puro no lo necesita |
| Flyte (u orquestador existente) para pipelines | meter pipelines en la API | caché, tipos y linaje ya resueltos; llama a la misma API |
| Spot para barridos | todo bajo demanda | más barato y los barridos toleran expulsiones; los fine-tunings largos no |
| *Escape hatch*: manifiesto propio con política | prohibirlo | equipos avanzados (giro 6); las políticas de admisión obligan a etiquetas de cola, cuotas y seguridad |

---

## 8. Métricas y alertas

- **SLIs**: disponibilidad de la API; espera p95 por equipo y prioridad (`kueue_admission_wait_time_seconds`, guía 08);
  plazo de batch cumplido; trabajo perdido por incidente; utilización real de GPUs asignadas (DCGM).
- **Explicativas**: `kueue_pending_workloads` (activos e *inadmissible*), desalojos y preemptions por motivo, préstamo por
  cola, tasa de éxito de jobs **por clase de fallo** (no culpes a la plataforma de los errores del usuario, ni escondas los
  suyos), tiempo de arranque de pods (imágenes grandes), edad del último checkpoint de los jobs largos.
- **Alertas**: espera p95 de un equipo con garantía > 10 min (quema de presupuesto de error); batch en riesgo de plazo;
  GPUs asignadas con utilización < 10 % durante > 1 h (job colgado o *notebook* olvidado); pico de fallos de infraestructura
  en un nodo o rack; reconciliador sin latido.

---

## 9. Coste

- **Showback** mensual por equipo (OpenCost, guía 08): GPU-h **asignadas** (lo que bloqueaste) frente a GPU-h **usadas** (DCGM),
  más el coste ocioso repartido. Ver "pedí 8, usé 2" cambia comportamientos antes que cualquier política.
- Palancas: spot para barridos, apagar lo inactivo (jobs y *notebooks* con GPU al < 10 % se avisan y luego se paran), tamaños
  de GPU adecuados (barridos pequeños en GPUs fraccionadas o más baratas), checkpoints que evitan recomputar.
- Giro 5 (+40 % de factura "sin entrenar más"): mirar asignado vs usado por equipo, GPUs reservadas sin job, jobs que
  reintentan en bucle por un error del usuario mal clasificado como de infraestructura, y uso de capacidad bajo demanda extra.

---

## 10. Evolución

- **×5 usuarios**: varias cohortes (por área de negocio), *fair sharing* jerárquico, más *flavors* (GPU grandes y pequeñas).
- **Multi-región o multi-clúster**: MultiKueue para repartir jobs entre clústeres respetando la residencia de los datos (un job
  con PII solo puede ir a clústeres de su región).
- **Más cargas**: evaluación continua y *fine-tuning* como servicio (plantillas con hiperparámetros validados), y entrega al
  equipo de serving vía registro de modelos.
- **Elasticidad**: entrenamientos elásticos (torchrun `--nnodes=MIN:MAX`, Ray Train) que aprovechan capacidad prestada y
  encogen en vez de morir al ser expulsados.

---

## 11. Qué diferencia a un candidato Senior aquí

- Empieza por el **contrato con el usuario** (spec, estados, errores, idempotencia) y no por el diagrama de Kubernetes.
- Clasifica los fallos y explica por qué una preemption no gasta reintentos y un error del usuario no se reintenta.
- Hace la cuenta de capacidad (13.400 GPU-h pedidas para 12.288) y concluye que la cola es estructural: prioridades, cuotas y
  spot, no "más GPUs".
- Resuelve el plazo de la inferencia batch con capacidad reservada por horario y una alerta de "tiempo hasta el plazo".
- Trata la auditoría y la residencia de datos como requisitos de diseño, no como un apartado final.
- Mide utilización **real** (DCGM) frente a asignación y la convierte en *showback*.

**Conexión con lo practicado**: [lab B5.6](../../../b5_6_ml_platform_lab/README.md) (API con idempotencia, SDK, torchrun con
caída y reanudación, RayJob con Kueue), [lab K8s GPU](../../../b5_4_k8s_gpu_lab/LAB_EXERCISES.md) (cuotas, preemption,
remediación), Gym p36 (ciclo de vida), p37 (DRF), p38 (cuotas con préstamo), p35 (reintentos con backoff).
