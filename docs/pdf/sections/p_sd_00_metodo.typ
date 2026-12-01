#import "../theme.typ": *

= 07 · System design para AI Cloud (P3)

Asignatura *P3 · System design* del Practicum (#link("https://theunixroot.github.io/AI-infra-study/docs/temario/04-plan-de-estudios-master/")[Plan de Estudios]).
Cinco cuadernos de 60 minutos con el formato de una ronda de diseño Senior de *AI Infrastructure / ML Platform / GPU SRE*
en un proveedor de AI Cloud. Los escenarios son *genéricos "estilo AI Cloud"*: no describen la arquitectura interna de
Nebius ni de ningún otro proveedor. Las cifras de hardware, modelos y precios salen de la
#web-link("ai_infra_bootcamp/00_study_guides_mobile/06_interview_cheat_numbers.md")[guía 06 · números] (fuentes consultadas el 2026-11-29); todo lo
que sea hipótesis del enunciado va marcado como _ilustrativo_.

#styled-table(
  columns: (0.6fr, 0.6fr, 1.9fr),
  headers: ([Cuaderno], [Escenario], [Repasa antes]),
  rows: (
    ([#web-link("ai_infra_bootcamp/07_system_design_nebius/sd_01_multitenant_llm_serving.md")[SD-01]], [Inferencia LLM multi-tenant], [#web-link("ai_infra_bootcamp/00_study_guides_mobile/01_llm_serving_internals.md")[Guía 01] · #web-link("b2_2_vllm_vs_sglang/README.md")[lab B2.2]]),
    ([#web-link("ai_infra_bootcamp/07_system_design_nebius/sd_02_gpu_cluster_scheduler.md")[SD-02]], [Planificador de 1.000+ GPUs], [#web-link("ai_infra_bootcamp/00_study_guides_mobile/04_k8s_and_slurm_for_ai.md")[Guía 04] · #web-link("b5_4_k8s_gpu_lab/README.md")[lab K8s] · #web-link("b5_5_slurm_lab/README.md")[lab Slurm]]),
    ([#web-link("ai_infra_bootcamp/07_system_design_nebius/sd_03_gpu_health_remediation.md")[SD-03]], [Salud y auto-remediación de flota], [#web-link("ai_infra_bootcamp/00_study_guides_mobile/03_gpu_reliability_xid_dcgm.md")[Guía 03] · #web-link("b5_4_k8s_gpu_lab/LAB_EXERCISES.md")[lab K8s, ej. 4–6]]),
    ([#web-link("ai_infra_bootcamp/07_system_design_nebius/sd_04_distributed_checkpoint_storage.md")[SD-04]], [Checkpoints de entrenamiento], [#web-link("ai_infra_bootcamp/00_study_guides_mobile/04_k8s_and_slurm_for_ai.md")[Guía 04 §5] · #web-link("ai_infra_bootcamp/00_study_guides_mobile/02_distributed_and_nccl.md")[Guía 02]]),
    ([#web-link("ai_infra_bootcamp/07_system_design_nebius/sd_05_self_service_training_platform.md")[SD-05]], [Plataforma _self-service_ de training e inferencia batch], [#web-link("ai_infra_bootcamp/00_study_guides_mobile/07_ray_flyte_ml_platform.md")[Guía 07] · #web-link("ai_infra_bootcamp/00_study_guides_mobile/08_multitenancy_isolation_cost.md")[Guía 08] · #web-link("b5_6_ml_platform_lab/README.md")[lab B5.6]]),
  ),
)

== 1. Método: el reloj de 60 minutos

Una ronda de diseño no evalúa si llegas a "la" arquitectura, sino *cómo razonas bajo restricciones*: qué preguntas, qué
números haces, qué descartas y por qué. El reloj evita el fallo más común: pasar 40 minutos dibujando cajas y no llegar
nunca a fallos ni coste.

```text
 0     8     15   20        30             45      53   58 60
 |-----|-----|----|---------|--------------|-------|----|-|
  req.  serv. API  arquitect.  deep dive    fallos  evol.
  SLOs  cuent.     alto nivel  (1-2 comp.)  trade-  resu-
                                            offs    men
```

#styled-table(
  columns: (0.7fr, 0.6fr, 1.9fr, 1.3fr),
  headers: ([Fase], [Min], [Qué dejas escrito], [Señal Senior]),
  rows: (
    ([1. Requisitos y SLOs], [0–8], [funcionales, no funcionales, SLOs con percentil, fuera de alcance], [encuentra el requisito que domina el diseño]),
    ([2. Servilleta], [8–15], [4–6 cuentas con supuestos], [usa los números para descartar opciones]),
    ([3. API], [15–20], [endpoints o CRDs con campos], [idempotencia, versionado, unidades]),
    ([4. Alto nivel], [20–30], [diagrama, flujo de datos y de control], [separa plano de control y de datos]),
    ([5. Deep dive], [30–45], [1–2 componentes a fondo], [algoritmo, estado, límites]),
    ([6. Fallos y trade-offs], [45–53], [tabla fallo → detección → mitigación], [radio de impacto, fallos correlacionados]),
    ([7. Evolución], [53–58], [qué cambia ×10, qué harías en v2], [coste por unidad, deuda asumida]),
  ),
)

Los 2 minutos finales: *resumen en voz alta* (tres decisiones, dos riesgos, una métrica que vigilarías).

=== Fase 1 · Requisitos y SLOs (0–8 min)

- Pregunta por *cliente y carga* (quién, cuánto, cómo de racheado), *SLOs* (latencia con percentil, disponibilidad,
  durabilidad), *restricciones* (hardware, presupuesto, regiones, cumplimiento) y *qué queda fuera*.
- Escribe los SLOs como SLI + objetivo + ventana: "TTFT p99 ≤ 1 s, 30 días". Un SLO sin percentil ni ventana no es un SLO
  (unidad canónica: #link("https://theunixroot.github.io/AI-infra-study/docs/campus/curso2/b4-sre-slos-multiregion/")[C2 B4.1 · SLOs y capacity]).
- Cierra con una frase: "el diseño lo domina X" (la KV-cache, la fragmentación topológica, el MTTR, las ráfagas de escritura).

=== Fase 2 · Cuentas de servilleta (8–15 min)

- Las fórmulas están en las guías; tráelas de memoria: Little $L = lambda W$, KV por token $2 L n_(k v) d_(h e a d) b$, techo de
  decode $B W \/ "bytes de pesos"$, $t_(A l l R e d u c e) approx 2 ( n - 1 ) \/ n dot S \/ "busbw"$, Young $tau approx sqrt(2 C M)$,
  USD por 1M tokens (#web-link("ai_infra_bootcamp/00_study_guides_mobile/06_interview_cheat_numbers.md")[guía 06]).
- Di el supuesto *antes* de la cuenta y redondea sin miedo. Comprueba el resultado por un segundo camino (p. ej. réplicas por
  concurrencia y por throughput de decode) si hay tiempo.
- Errores que tumban una entrevista: Gb frente a GB, NVLink bidireccional frente a por sentido, TFLOPS _sparse_ frente a dense.

=== Fase 3 · API (15–20 min)

- Pocas operaciones, con campos y unidades. En plataformas K8s, la API *es* un CRD: escribe `spec` y `status`.
- Idempotencia (`request_id`, `Idempotency-Key`), paginación y errores semánticos (429 con `Retry-After`, 503 frente a 500).

=== Fase 4 · Arquitectura de alto nivel (20–30 min)

- Dibuja primero el *camino de una petición* (plano de datos) y después quién decide (plano de control) y dónde vive el
  estado. Cada caja con una responsabilidad; si una caja "lo hace todo", es la que te van a preguntar.

=== Fase 5 · Deep dive (30–45 min)

- Elige tú si el entrevistador no lo hace: el componente con más riesgo o más diferencial (router, admisión con topología,
  máquina de estados de remediación, protocolo de commit del checkpoint). Algoritmo, estructuras de datos, complejidad,
  qué pasa con concurrencia y con reinicios. Aquí entran los ejercicios del #web-link("docs/campus/bootcamp/gym.md")[Coding Gym]
  (p26–p35).

=== Fase 6 · Fallos y trade-offs (45–53 min)

- Tabla *fallo → cómo se detecta → mitigación → radio de impacto*. Incluye el fallo del propio sistema de control
  (el detector que drena media flota, el autoscaler que oscila, el reintento que amplifica una caída).
- Cada trade-off con la alternativa descartada y el número o la restricción que la descarta.

=== Fase 7 · Evolución (53–58 min)

- ×10 de tráfico o de GPUs, nueva generación (B200, NVL72), multi-región, nuevo tipo de cliente. Qué se rompe primero.

== 2. Cómo usar los cuadernos

1. *Lee solo el enunciado.* No abras la referencia: vive en `99_solutions_locked/system_design/` (mismo nombre de fichero)
   y no se publica en la web.
2. *Cronómetro de 60 min, en blanco*: papel o pizarra, en voz alta, siguiendo el reloj. Haz las preguntas de aclaración y
   solo entonces despliega las respuestas del entrevistador.
3. *Rellena la plantilla* del cuaderno (huecos `…`) con lo que dijiste, no con lo que pensaste después.
4. *Puntúate con la rúbrica* (sección 3). Después abre la referencia y anota *tres diferencias* con tu diseño.
5. *Repite* el mismo cuaderno a los +2, +7 y +21 días (misma regla que el Gym), la última vez *en inglés*: el plan de
   estudios marca el inglés técnico oral como hueco a cubrir en P3.
6. Sin IA mientras practicas (regla de M0.3). Con pareja: uno hace de entrevistador con la sección "giros" del cuaderno.

== 3. Rúbrica de mock

Puntúa cada criterio. Regla práctica (_ilustrativa_, no de ninguna empresa): ningún "no hire" en números, arquitectura ni
fiabilidad, y al menos tres "strong hire".

#styled-table(
  columns: (0.6fr, 0.9fr, 1.3fr, 1.5fr),
  headers: ([Criterio], [No hire], [Hire], [Strong hire]),
  rows: (
    ([*Requisitos*], [dibuja sin preguntar; SLOs vagos o sin percentil], [funcionales, no funcionales y SLOs con percentil y ventana; fuera de alcance explícito], [deriva SLOs del negocio (tiers, error budget) y nombra el requisito que domina el diseño]),
    ([*Números*], [sin cuentas o error de orden de magnitud (Gb/GB, sparse/dense)], [servilleta correcta con supuestos dichos en voz alta], [usa los números para descartar alternativas y encuentra el cuello real (p. ej. KV y no FLOPs)]),
    ([*Arquitectura*], [cajas genéricas, un componente mágico, sin estado], [responsabilidades claras, flujo de datos y de control, estado localizado], [plano de control/datos separados, interfaces estrechas, encaja con la topología (NVLink, IB)]),
    ([*Fiabilidad*], ["ponemos réplicas"], [modos de fallo con detección y mitigación; idempotencia y reintentos], [radio de impacto, fallos correlacionados, degradación elegante, el control plane como fuente de fallo]),
    ([*Operabilidad*], ["con Grafana"], [SLIs, alertas sobre síntomas, runbooks], [alertas por _burn rate_, métricas que explican la causa, despliegue progresivo y rollback]),
    ([*Coste*], [lo ignora], [GPU-h y USD con fuente y fecha], [coste por unidad de negocio (USD/1M tokens, GPU-h perdidas) y la curva coste–SLO]),
    ([*Comunicación*], [monólogo, sin gestión del tiempo], [estructura visible, confirma con el entrevistador, respeta el reloj], [guía la conversación, prioriza el deep dive con criterio, resume decisiones y riesgos]),
  ),
)

*Banderas rojas* que anulan una buena sesión: confundir _gang scheduling_ de Kubernetes con `PreemptMode=GANG` de Slurm
(#web-link("ai_infra_bootcamp/00_study_guides_mobile/04_k8s_and_slurm_for_ai.md")[guía 04]); autoescalar inferencia por `GPU_UTIL`
(#web-link("ai_infra_bootcamp/00_study_guides_mobile/01_llm_serving_internals.md")[guía 01]); "reiniciamos el pod" ante un XID 48
(#web-link("ai_infra_bootcamp/00_study_guides_mobile/03_gpu_reliability_xid_dcgm.md")[guía 03]); checkpoints síncronos de 1 TB "porque el disco es
rápido" (#web-link("ai_infra_bootcamp/00_study_guides_mobile/04_k8s_and_slurm_for_ai.md")[guía 04]).

== 4. Material relacionado

#styled-table(
  columns: (1.1fr, 0.9fr),
  headers: ([Pieza], [Para qué en P3]),
  rows: (
    ([#web-link("ai_infra_bootcamp/00_study_guides_mobile/06_interview_cheat_numbers.md")[Guía 06 · números]], [todas las cifras de servilleta, con fuente]),
    ([#web-link("ai_infra_bootcamp/00_study_guides_mobile/01_llm_serving_internals.md")[Guía 01] · #web-link("b2_1_kv_cache/README.md")[lab `b2_1_kv_cache`]], [KV-cache, batching, Little (SD-01)]),
    ([#web-link("ai_infra_bootcamp/00_study_guides_mobile/02_distributed_and_nccl.md")[Guía 02] · #web-link("b4_4_nccl_tests/README.md")[kit `b4_4_nccl_tests`]], [topología, busbw (SD-02, SD-04)]),
    ([#web-link("ai_infra_bootcamp/00_study_guides_mobile/03_gpu_reliability_xid_dcgm.md")[Guía 03]], [XID, DCGM, stragglers (SD-03)]),
    ([#web-link("ai_infra_bootcamp/00_study_guides_mobile/04_k8s_and_slurm_for_ai.md")[Guía 04]], [Kueue, Slurm, checkpoints (SD-02, SD-04)]),
    ([#web-link("ai_infra_bootcamp/00_study_guides_mobile/05_linux_networking_sre_cheatsheet.md")[Guía 05] · #web-link("ai_infra_bootcamp/02_linux_fire_drills/README.md")[fire drills]], [el "y si falla en el nodo" de cualquier diseño]),
    ([#web-link("b2_2_vllm_vs_sglang/README.md")[Kit vLLM]], [TTFT/TPOT, prefix caching y `vllm bench serve` medidos (SD-01)]),
    ([#web-link("b5_4_k8s_gpu_lab/LAB_EXERCISES.md")[Lab K8s GPU]], [Kueue, preemption, TAS, XID 79, controlador (SD-02, SD-03)]),
    ([#web-link("b5_5_slurm_lab/LAB_SLURM.md")[Lab Slurm]], [particiones, preemption, drain, checkpoint/restart (SD-02, SD-04)]),
    ([#web-link("docs/campus/bootcamp/gym.md")[Coding Gym] (#web-link("ai_infra_bootcamp/01_coding_gym/README.md")[local])], [p26 rate limiter, p28 hashing, p29 batching, p30 percentiles, p32 stragglers, p34 DAG, p35 retry]),
  ),
)
