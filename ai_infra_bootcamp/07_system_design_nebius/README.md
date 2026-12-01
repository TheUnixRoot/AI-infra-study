# 07 · System design para AI Cloud (P3)

Asignatura **P3 · System design** del Practicum ([Plan de Estudios](https://theunixroot.github.io/AI-infra-study/docs/temario/04-plan-de-estudios-master/)).
Cinco cuadernos de 60 minutos con el formato de una ronda de diseño Senior de **AI Infrastructure / ML Platform / GPU SRE**
en un proveedor de AI Cloud. Los escenarios son **genéricos "estilo AI Cloud"**: no describen la arquitectura interna de
Nebius ni de ningún otro proveedor. Las cifras de hardware, modelos y precios salen de la
[guía 06 · números](../00_study_guides_mobile/06_interview_cheat_numbers.md) (fuentes consultadas el 2026-11-29); todo lo
que sea hipótesis del enunciado va marcado como *ilustrativo*.

| Cuaderno | Escenario | Repasa antes |
| :--- | :--- | :--- |
| [SD-01](sd_01_multitenant_llm_serving.md) | Inferencia LLM multi-tenant | [Guía 01](../00_study_guides_mobile/01_llm_serving_internals.md) · [lab B2.2](../../b2_2_vllm_vs_sglang/README.md) |
| [SD-02](sd_02_gpu_cluster_scheduler.md) | Planificador de 1.000+ GPUs | [Guía 04](../00_study_guides_mobile/04_k8s_and_slurm_for_ai.md) · [lab K8s](../../b5_4_k8s_gpu_lab/README.md) · [lab Slurm](../../b5_5_slurm_lab/README.md) |
| [SD-03](sd_03_gpu_health_remediation.md) | Salud y auto-remediación de flota | [Guía 03](../00_study_guides_mobile/03_gpu_reliability_xid_dcgm.md) · [lab K8s, ej. 4–6](../../b5_4_k8s_gpu_lab/LAB_EXERCISES.md) |
| [SD-04](sd_04_distributed_checkpoint_storage.md) | Checkpoints de entrenamiento | [Guía 04 §5](../00_study_guides_mobile/04_k8s_and_slurm_for_ai.md) · [Guía 02](../00_study_guides_mobile/02_distributed_and_nccl.md) |
| [SD-05](sd_05_self_service_training_platform.md) | Plataforma *self-service* de training e inferencia batch | [Guía 07](../00_study_guides_mobile/07_ray_flyte_ml_platform.md) · [Guía 08](../00_study_guides_mobile/08_multitenancy_isolation_cost.md) · [lab B5.6](../../b5_6_ml_platform_lab/README.md) |

---

## 1. Método: el reloj de 60 minutos

Una ronda de diseño no evalúa si llegas a "la" arquitectura, sino **cómo razonas bajo restricciones**: qué preguntas, qué
números haces, qué descartas y por qué. El reloj evita el fallo más común: pasar 40 minutos dibujando cajas y no llegar
nunca a fallos ni coste.

```text
 0     8     15   20        30             45      53   58 60
 |-----|-----|----|---------|--------------|-------|----|-|
  req.  serv. API  arquitect.  deep dive    fallos  evol.
  SLOs  cuent.     alto nivel  (1-2 comp.)  trade-  resu-
                                            offs    men
```

| Fase | Min | Qué dejas escrito | Señal Senior |
| :--- | :---: | :--- | :--- |
| 1. Requisitos y SLOs | 0–8 | funcionales, no funcionales, SLOs con percentil, fuera de alcance | encuentra el requisito que domina el diseño |
| 2. Servilleta | 8–15 | 4–6 cuentas con supuestos | usa los números para descartar opciones |
| 3. API | 15–20 | endpoints o CRDs con campos | idempotencia, versionado, unidades |
| 4. Alto nivel | 20–30 | diagrama, flujo de datos y de control | separa plano de control y de datos |
| 5. Deep dive | 30–45 | 1–2 componentes a fondo | algoritmo, estado, límites |
| 6. Fallos y trade-offs | 45–53 | tabla fallo → detección → mitigación | radio de impacto, fallos correlacionados |
| 7. Evolución | 53–58 | qué cambia ×10, qué harías en v2 | coste por unidad, deuda asumida |

Los 2 minutos finales: **resumen en voz alta** (tres decisiones, dos riesgos, una métrica que vigilarías).

### Fase 1 · Requisitos y SLOs (0–8 min)

- Pregunta por **cliente y carga** (quién, cuánto, cómo de racheado), **SLOs** (latencia con percentil, disponibilidad,
  durabilidad), **restricciones** (hardware, presupuesto, regiones, cumplimiento) y **qué queda fuera**.
- Escribe los SLOs como SLI + objetivo + ventana: "TTFT p99 ≤ 1 s, 30 días". Un SLO sin percentil ni ventana no es un SLO
  (unidad canónica: [C2 B4.1 · SLOs y capacity](https://theunixroot.github.io/AI-infra-study/docs/campus/curso2/b4-sre-slos-multiregion/)).
- Cierra con una frase: "el diseño lo domina X" (la KV-cache, la fragmentación topológica, el MTTR, las ráfagas de escritura).

### Fase 2 · Cuentas de servilleta (8–15 min)

- Las fórmulas están en las guías; tráelas de memoria: Little $L=\lambda W$, KV por token $2 L n_{kv} d_{head} b$, techo de
  decode $BW/\text{bytes de pesos}$, $t_{AllReduce} \approx 2(n-1)/n \cdot S/\text{busbw}$, Young $\tau \approx \sqrt{2CM}$,
  USD por 1M tokens ([guía 06](../00_study_guides_mobile/06_interview_cheat_numbers.md)).
- Di el supuesto **antes** de la cuenta y redondea sin miedo. Comprueba el resultado por un segundo camino (p. ej. réplicas por
  concurrencia y por throughput de decode) si hay tiempo.
- Errores que tumban una entrevista: Gb frente a GB, NVLink bidireccional frente a por sentido, TFLOPS *sparse* frente a dense.

### Fase 3 · API (15–20 min)

- Pocas operaciones, con campos y unidades. En plataformas K8s, la API **es** un CRD: escribe `spec` y `status`.
- Idempotencia (`request_id`, `Idempotency-Key`), paginación y errores semánticos (429 con `Retry-After`, 503 frente a 500).

### Fase 4 · Arquitectura de alto nivel (20–30 min)

- Dibuja primero el **camino de una petición** (plano de datos) y después quién decide (plano de control) y dónde vive el
  estado. Cada caja con una responsabilidad; si una caja "lo hace todo", es la que te van a preguntar.

### Fase 5 · Deep dive (30–45 min)

- Elige tú si el entrevistador no lo hace: el componente con más riesgo o más diferencial (router, admisión con topología,
  máquina de estados de remediación, protocolo de commit del checkpoint). Algoritmo, estructuras de datos, complejidad,
  qué pasa con concurrencia y con reinicios. Aquí entran los ejercicios del [Coding Gym](../../docs/campus/bootcamp/gym.md)
  (p26–p35).

### Fase 6 · Fallos y trade-offs (45–53 min)

- Tabla **fallo → cómo se detecta → mitigación → radio de impacto**. Incluye el fallo del propio sistema de control
  (el detector que drena media flota, el autoscaler que oscila, el reintento que amplifica una caída).
- Cada trade-off con la alternativa descartada y el número o la restricción que la descarta.

### Fase 7 · Evolución (53–58 min)

- ×10 de tráfico o de GPUs, nueva generación (B200, NVL72), multi-región, nuevo tipo de cliente. Qué se rompe primero.

---

## 2. Cómo usar los cuadernos

1. **Lee solo el enunciado.** No abras la referencia: vive en `99_solutions_locked/system_design/` (mismo nombre de fichero)
   y no se publica en la web.
2. **Cronómetro de 60 min, en blanco**: papel o pizarra, en voz alta, siguiendo el reloj. Haz las preguntas de aclaración y
   solo entonces despliega las respuestas del entrevistador.
3. **Rellena la plantilla** del cuaderno (huecos `…`) con lo que dijiste, no con lo que pensaste después.
4. **Puntúate con la rúbrica** (sección 3). Después abre la referencia y anota **tres diferencias** con tu diseño.
5. **Repite** el mismo cuaderno a los +2, +7 y +21 días (misma regla que el Gym), la última vez **en inglés**: el plan de
   estudios marca el inglés técnico oral como hueco a cubrir en P3.
6. Sin IA mientras practicas (regla de M0.3). Con pareja: uno hace de entrevistador con la sección "giros" del cuaderno.

---

## 3. Rúbrica de mock

Puntúa cada criterio. Regla práctica (*ilustrativa*, no de ninguna empresa): ningún "no hire" en números, arquitectura ni
fiabilidad, y al menos tres "strong hire".

| Criterio | No hire | Hire | Strong hire |
| :--- | :--- | :--- | :--- |
| **Requisitos** | dibuja sin preguntar; SLOs vagos o sin percentil | funcionales, no funcionales y SLOs con percentil y ventana; fuera de alcance explícito | deriva SLOs del negocio (tiers, error budget) y nombra el requisito que domina el diseño |
| **Números** | sin cuentas o error de orden de magnitud (Gb/GB, sparse/dense) | servilleta correcta con supuestos dichos en voz alta | usa los números para descartar alternativas y encuentra el cuello real (p. ej. KV y no FLOPs) |
| **Arquitectura** | cajas genéricas, un componente mágico, sin estado | responsabilidades claras, flujo de datos y de control, estado localizado | plano de control/datos separados, interfaces estrechas, encaja con la topología (NVLink, IB) |
| **Fiabilidad** | "ponemos réplicas" | modos de fallo con detección y mitigación; idempotencia y reintentos | radio de impacto, fallos correlacionados, degradación elegante, el control plane como fuente de fallo |
| **Operabilidad** | "con Grafana" | SLIs, alertas sobre síntomas, runbooks | alertas por *burn rate*, métricas que explican la causa, despliegue progresivo y rollback |
| **Coste** | lo ignora | GPU-h y USD con fuente y fecha | coste por unidad de negocio (USD/1M tokens, GPU-h perdidas) y la curva coste–SLO |
| **Comunicación** | monólogo, sin gestión del tiempo | estructura visible, confirma con el entrevistador, respeta el reloj | guía la conversación, prioriza el deep dive con criterio, resume decisiones y riesgos |

**Banderas rojas** que anulan una buena sesión: confundir *gang scheduling* de Kubernetes con `PreemptMode=GANG` de Slurm
([guía 04](../00_study_guides_mobile/04_k8s_and_slurm_for_ai.md)); autoescalar inferencia por `GPU_UTIL`
([guía 01](../00_study_guides_mobile/01_llm_serving_internals.md)); "reiniciamos el pod" ante un XID 48
([guía 03](../00_study_guides_mobile/03_gpu_reliability_xid_dcgm.md)); checkpoints síncronos de 1 TB "porque el disco es
rápido" ([guía 04](../00_study_guides_mobile/04_k8s_and_slurm_for_ai.md)).

---

## 4. Material relacionado

| Pieza | Para qué en P3 |
| :--- | :--- |
| [Guía 06 · números](../00_study_guides_mobile/06_interview_cheat_numbers.md) | todas las cifras de servilleta, con fuente |
| [Guía 01](../00_study_guides_mobile/01_llm_serving_internals.md) · [lab `b2_1_kv_cache`](../../b2_1_kv_cache/README.md) | KV-cache, batching, Little (SD-01) |
| [Guía 02](../00_study_guides_mobile/02_distributed_and_nccl.md) · [kit `b4_4_nccl_tests`](../../b4_4_nccl_tests/README.md) | topología, busbw (SD-02, SD-04) |
| [Guía 03](../00_study_guides_mobile/03_gpu_reliability_xid_dcgm.md) | XID, DCGM, stragglers (SD-03) |
| [Guía 04](../00_study_guides_mobile/04_k8s_and_slurm_for_ai.md) | Kueue, Slurm, checkpoints (SD-02, SD-04) |
| [Guía 05](../00_study_guides_mobile/05_linux_networking_sre_cheatsheet.md) · [fire drills](../02_linux_fire_drills/README.md) | el "y si falla en el nodo" de cualquier diseño |
| [Kit vLLM](../../b2_2_vllm_vs_sglang/README.md) | TTFT/TPOT, prefix caching y `vllm bench serve` medidos (SD-01) |
| [Lab K8s GPU](../../b5_4_k8s_gpu_lab/LAB_EXERCISES.md) | Kueue, preemption, TAS, XID 79, controlador (SD-02, SD-03) |
| [Lab Slurm](../../b5_5_slurm_lab/LAB_SLURM.md) | particiones, preemption, drain, checkpoint/restart (SD-02, SD-04) |
| [Coding Gym](../../docs/campus/bootcamp/gym.md) ([local](../01_coding_gym/README.md)) | p26 rate limiter, p28 hashing, p29 batching, p30 percentiles, p32 stragglers, p34 DAG, p35 retry |
