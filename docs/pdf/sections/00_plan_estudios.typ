#import "../theme.typ": *

= Plan de Estudios · Máster en AI Infrastructure & ML Platform Engineering

Este documento *reorganiza todo lo que ya existe* en el repositorio (Tronco Común, Curso 1, Curso 2, Curso 3 y el Bootcamp de entrevistas) como un plan de estudios de máster: *módulos → asignaturas → unidades*, con una *fuente canónica por tema* para eliminar solapes y conectar las piezas que hoy están aisladas. No sustituye a los playbooks: les asigna un sitio.

#admonicion("info", [Cómo leerlo])[
  - *Fuente canónica*: el único sitio donde un tema se explica a fondo. El resto de documentos lo resumen en pocas líneas y enlazan aquí.
  - *Horas*: estimación de dedicación (lectura + práctica), no medida. Sirven para planificar, no como créditos oficiales.
  - Estado de cada unidad: el índice del #repo-link("README.md")[`README`] (✅ / 🟡 / ⬜) sigue siendo la referencia.
]

== 1. Estructura general

#infografia(
  "Estructura del Máster: módulos y especialidades",
  "Nivelación y Tronco Común obligatorios; tres especialidades (A, B, C) que convergen en el Practicum y el TFM. A y C comparten asignaturas (kernels y cuantización).",
  height: 232pt,
)[
  #diag-node(130pt, 4pt, 220pt, 30pt, "MÓDULO 0 · Nivelación", sub: "Linux/SRE · Algoritmia · Método", fill: bg-light, col: slate)
  #arrow-d(240pt, 34pt, 50pt)
  #diag-node(60pt, 50pt, 360pt, 40pt, "MÓDULO 1 · Tronco Común (obligatorio)", sub: "TC1 Rendimiento GPU · TC2 Física de la inferencia\nTC3 Metodología y evals · TC4 Observabilidad, SRE y economía", fill: bg-teal, col: teal)
  #arrow-d(80pt, 90pt, 106pt, col: navy)
  #arrow-d(240pt, 90pt, 106pt, col: purple)
  #arrow-d(400pt, 90pt, 106pt, col: amber)
  #diag-node(4pt, 106pt, 150pt, 40pt, "MÓDULO 2 · Especialidad A", sub: "Datacenter GPU Systems\n(Curso 1)", fill: bg-navy, col: navy)
  #diag-node(165pt, 106pt, 150pt, 40pt, "MÓDULO 3 · Especialidad B", sub: "Enterprise Agentic MLOps\n(Curso 2)", fill: bg-purple, col: purple)
  #diag-node(326pt, 106pt, 150pt, 40pt, "MÓDULO 4 · Especialidad C", sub: "Edge-AI y kernels portables\n(Curso 3)", fill: bg-amber, col: amber)
  #place(dx: 4pt, dy: 149pt, text(size: 6.8pt, fill: muted)[A ↔ C: asignaturas compartidas (A1 ↔ C3 kernels · A3 ↔ C2 cuantización)])
  #arrow-d(80pt, 158pt, 172pt)
  #arrow-d(240pt, 146pt, 172pt)
  #arrow-d(400pt, 158pt, 172pt)
  #diag-node(100pt, 172pt, 280pt, 26pt, "MÓDULO 5 · Practicum profesional", sub: "(Bootcamp de entrevistas)", fill: bg-light, col: slate)
  #arrow-d(240pt, 198pt, 210pt)
  #diag-node(170pt, 210pt, 140pt, 20pt, "TFM · Proyecto de portfolio", fill: bg-teal, col: teal)
]

#styled-table(
  columns: (1.4fr, 1.6fr, 2.4fr, 0.6fr),
  headers: ([Módulo], [Carácter], [Asignaturas], [Horas (est.)]),
  rows: (
    ([*0 · Nivelación*], [Obligatorio si hay carencias], [M0.1 Linux y troubleshooting · M0.2 Algoritmia en vivo · M0.3 Método], [\~17]),
    ([*1 · Tronco Común*], [Obligatorio], [TC1 · TC2 · TC3 · TC4], [\~17]),
    ([*2 · Especialidad A* (Curso 1)], [Obligatorio · primera en el orden (objetivo AI Cloud)], [A1 · A2 · A3 · A4 · A5 · A6], [\~50]),
    ([*3 · Especialidad B* (Curso 2)], [Obligatorio], [B1 · B2 · B3 · B4], [\~25]),
    ([*4 · Especialidad C* (Curso 3)], [Obligatorio], [C1 · C2 · C3 · C4], [\~20]),
    ([*5 · Practicum* (Bootcamp)], [Obligatorio], [P1 · P2 · P3 · P4], [\~18]),
    ([*TFM*], [Obligatorio], [Un proyecto de portfolio], [\~10]),
    ([*Total*], [], [], [*\~157*]),
  ),
)

*Todas las asignaturas forman parte del máster.* El calendario solo fija el *orden*: el ritmo lo marca el estudiante.

El Tronco Común deja de ser una lista de "6 pilares" transversales y pasa a tener *4 asignaturas con contenido propio*. Los pilares siguen existiendo como competencias (ver #web-link("docs/campus/tronco-comun.md")[Tronco Común]); aquí se indica dónde se enseña cada uno: pilar 1 → TC2 · pilar 2 → A2 y B2 · pilar 3 → TC3 · pilar 4 → TC1 y TC4 · pilar 5 → A5 y B3 · pilar 6 → M0.3.

== 2. Asignaturas y contenido asignado

=== Módulo 0 · Nivelación

#styled-table(
  columns: (1.5fr, 1.8fr, 1.6fr, 0.5fr),
  headers: ([Asignatura], [Contenido canónico], [Práctica], [Horas]),
  rows: (
    ([*M0.1 Linux, redes y troubleshooting SRE*], [Guía bootcamp 05 (chuleta por síntoma)], [#web-link("ai_infra_bootcamp/02_linux_fire_drills/README.md")[8 _fire drills_ en Docker]], [\~6]),
    ([*M0.2 Algoritmia y codificación en vivo*], [#web-link("docs/campus/bootcamp/gym.md")[Coding Gym] Bloque A (p01–p25)], [Editor web + tests, sin IA], [\~10]),
    ([*M0.3 Método de estudio*], [#web-link("docs/campus/tronco-comun.md")[Sistema de micro-sprints] y #web-link("docs/campus/progreso.md")[Progreso]], [Handover YAML, `PROGRESS.md`], [\~1]),
  ),
)

Es la parte *nueva* del bootcamp: ninguno de los tres cursos tenía troubleshooting Linux, algoritmia de entrevista ni Slurm.

=== Módulo 1 · Tronco Común

#styled-table(
  columns: (1.4fr, 1.8fr, 1.6fr, 1.1fr, 0.5fr),
  headers: ([Asignatura], [Unidades canónicas], [Laboratorio], [Refuerzo / repaso], [Horas]),
  rows: (
    ([*TC1 Arquitectura GPU y modelo de rendimiento*], [C1 #web-link("docs/campus/curso1/b1-arquitectura-cuda.md")[B1.1 Roofline], #web-link("docs/campus/curso1/b1-arquitectura-cuda.md")[B1.3 Profiling]], [#web-link("b1_1_strides/README.md")[`b1_1_strides`] ✅, #web-link("b1_3_profiling/README.md")[`b1_3_profiling`] 🟡], [Guía 06 (cifras)], [\~4]),
    ([*TC2 Física de la inferencia LLM*], [C1 #web-link("docs/campus/curso1/b2-motores-kv-cache.md")[B2.1 KV-cache y prefill/decode]], [#web-link("b2_1_kv_cache/README.md")[`b2_1_kv_cache`] ✅], [Guía 01 · Gym p29], [\~5]),
    ([*TC3 Metodología experimental, evals y Pareto*], [C1 #web-link("docs/campus/curso1/b5-cluster-benchmarking.md")[B5.1 Benchmarking] + #web-link("docs/campus/curso1/b3-cuantizacion-pareto.md")[B3.4 Pareto]], [Casos reales: #web-link("b3_2_gemma4_edge/README.md")[`b3_2_gemma4_edge`] (negativo) · #web-link("b3_8_gemma4_26b_moe_prune/README.md")[`b3_8_gemma4_26b_moe_prune`] (cerrado)], [C2 #web-link("docs/campus/curso2/b2-evals-rag-observabilidad.md")[B2.1 evals]], [\~4]),
    ([*TC4 Observabilidad, SRE y economía del token*], [C2 #web-link("docs/campus/curso2/b4-sre-slos-multiregion.md")[B4.1 SLOs y capacity] + C2 #web-link("docs/campus/curso2/b2-evals-rag-observabilidad.md")[B2.3 OTel/FinOps]], [—], [Guía 06 · Gym p30, p35], [\~4]),
  ),
)

=== Módulo 2 · Especialidad A · Datacenter GPU Systems (Curso 1)

#styled-table(
  columns: (1.3fr, 1.9fr, 2fr, 1.1fr, 0.5fr),
  headers: ([Asignatura], [Unidades], [Laboratorios (local → cloud)], [Repaso de entrevista], [Horas]),
  rows: (
    ([*A1 Programación GPU* _(compartida con C3)_], [B1.2 CUDA C++, B1.4 Triton/`ncu`], [#web-link("b1_2_cuda_gemm/README.md")[`b1_2_cuda_gemm`] ✅ → Cloud-1], [—], [\~6]),
    ([*A2 Motores de serving y cargas agénticas*], [#web-link("docs/campus/curso1/b2-motores-kv-cache.md")[B2.2, B2.3, B2.4], #web-link("docs/campus/curso1/b3-cuantizacion-pareto.md")[B3.3 SpecDecode], #web-link("docs/campus/curso1/b4-paralelismo-moe-nccl.md")[B4.3 PDD/routing]], [#web-link("b2_2_vllm_vs_sglang/README.md")[`b2_2_vllm_vs_sglang`] 🟡 → *kit vLLM = su ejecución `[CLD]`*], [Guía 01 · Gym p28 · SD-01], [\~8]),
    ([*A3 Cuantización* _(compartida con C2)_], [#web-link("docs/campus/curso1/b3-cuantizacion-pareto.md")[B3.1, B3.2]], [Cloud-3 · #web-link("b3_1_hadamard_bonsai/README.md")[`b3_1_hadamard_bonsai`] ✅], [—], [\~6]),
    ([*A4 Inferencia y entrenamiento distribuidos*], [#web-link("docs/campus/curso1/b4-paralelismo-moe-nccl.md")[B4.1, B4.2, B4.4], #web-link("docs/campus/curso1/b5-cluster-benchmarking.md")[B5.3 MFU]], [*kit NCCL = ejecución `[CLD]` de B4.4*], [Guía 02 · SD-04], [\~8]),
    ([*A5 Operación y fiabilidad de clústeres GPU*], [#web-link("docs/campus/curso1/b5-cluster-benchmarking.md")[B5.2 Acceptance/XID, B5.4 K8s/DCGM]], [*Lab K8s GPU (KWOK+Kueue) = práctica local de B5.4* · Lab Slurm (nuevo)], [Guías 03, 04 · Gym p32, p34 · SD-02, SD-03], [\~12]),
    ([*A6 Plataforma ML _self-service_ y multi-tenancy*], [API/SDK de envío, ciclo de vida de jobs, Ray/KubeRay, Flyte, torchrun elástico, aislamiento y visibilidad de coste (teoría)], [#web-link("b5_6_ml_platform_lab/README.md")[`b5_6_ml_platform_lab`] (local: API + SDK + DDP en CPU; RayJob + Kueue sobre el clúster de B5.4)], [Guías 07, 08 · Gym p36–p38 · SD-05], [\~10]),
  ),
)

*Dónde viven las prácticas de A* (decisión: una sola versión de cada práctica, dentro de los labs del Curso 1, con `run.sh`, `--smoke-test` y `artifacts/` como el resto): el kit vLLM con Prometheus/Grafana *amplía* `b2_2_vllm_vs_sglang/`; el kit de `nccl-tests` será `b4_4_nccl_tests/`; el lab local de Kubernetes GPU (`kind` + KWOK + Kueue + simulador DCGM/XID) será `b5_4_k8s_gpu_lab/`; el lab de Slurm, `b5_5_slurm_lab/`; y la plataforma ML de A6, `b5_6_ml_platform_lab/` (reutiliza el clúster `kind` de B5.4). El bootcamp las enlaza; no tiene copias propias.

=== Módulo 3 · Especialidad B · Enterprise Agentic MLOps (Curso 2)

#styled-table(
  columns: (2fr, 3fr, 0.5fr),
  headers: ([Asignatura], [Unidades], [Horas]),
  rows: (
    ([*B1 Plataforma Databricks, MLflow 3 y gobernanza*], [#web-link("docs/campus/curso2/b1-databricks-mlflow-uc.md")[B1.1–B1.3]], [\~7]),
    ([*B2 Evaluación agéntica y salud RAG*], [#web-link("docs/campus/curso2/b2-evals-rag-observabilidad.md")[B2.1–B2.2] (B2.3 se imparte en TC4)], [\~6]),
    ([*B3 Serving cloud-native y GitOps*], [#web-link("docs/campus/curso2/b3-serving-gitops-crossplane.md")[B3.1–B3.3]], [\~8]),
    ([*B4 Operación multi-región*], [#web-link("docs/campus/curso2/b4-sre-slos-multiregion.md")[B4.2] (B4.1 → TC4; B4.3 → Practicum)], [\~4]),
  ),
)

=== Módulo 4 · Especialidad C · Edge-AI y kernels portables (Curso 3)

#styled-table(
  columns: (2fr, 3fr, 0.5fr),
  headers: ([Asignatura], [Módulos del playbook], [Horas]),
  rows: (
    ([*C1 Infraestructura edge y energía (`mWh/token`)*], [#web-link("docs/campus/curso3/e0-e1-infra-baseline.md")[E0–E1]], [\~5]),
    ([*C2 Cuantización extrema sub-2-bit* _(teoría compartida con A3)_], [#web-link("docs/campus/curso3/e2-ptq-hadamard-gptq.md")[E2], #web-link("docs/campus/curso3/e3-gemma4-evals-pareto.md")[E3] — *PTQ Gemma 4 y poda MoE B3.8 cerradas* (ver #web-link("b3_8_gemma4_26b_moe_prune/README.md")[`B3.8`])], [\~5]),
    ([*C3 Kernels portables CUDA `sm_61` ↔ Vulkan* _(continúa A1)_], [#web-link("docs/campus/curso3/e4-kernels-cuda-vulkan.md")[E4]], [\~6]),
    ([*C4 Producto edge y QAT*], [#web-link("docs/campus/curso3/e5-e6-edge-server-logfit-qat.md")[E5–E6] (E5.3 LogFit → Practicum)], [\~4]),
  ),
)

=== Módulo 5 · Practicum profesional (Bootcamp)

#styled-table(
  columns: (1.4fr, 3fr, 1.3fr, 0.5fr),
  headers: ([Asignatura], [Contenido], [Absorbe], [Horas]),
  rows: (
    ([*P1 Coding de sistemas*], [Gym Bloque B (p26–p38): rate limiter, LRU-TTL, hashing consistente, batching, percentiles, worker pool, stragglers, merge K, DAG, retry, ciclo de vida de jobs, DRF, cuotas con préstamo], [—], [\~7]),
    ([*P2 Troubleshooting en vivo*], [_Fire drills_ cronometrados (los mismos de M0.1, sin chuleta)], [—], [\~2]),
    ([*P3 System design*], [5 cuadernos SD-01…SD-05 (`07_system_design_nebius/`) + mocks], [—], [\~7]),
    ([*P4 Portfolio y candidatura*], [`08_career_packaging/`: CV, README de `Logfit`, guion técnico en inglés], [C2 *B4.3* y C3 *E5.3* (eran duplicados)], [\~3]),
  ),
)

=== TFM · Proyecto de portfolio

Cada especialidad produce su proyecto de portfolio; *uno* se presenta como TFM (el más alineado con el puesto al que se aplica):

#styled-table(
  columns: (1.6fr, 0.9fr, 2.4fr),
  headers: ([Proyecto], [Especialidad], [Encaje con el objetivo (AI Cloud / GPU SRE)]),
  rows: (
    ([`gpu-cluster-acceptance-profiler`], [A4 + A5], [*Muy alto*: acceptance, XID/DCGM, NCCL, K8s/Slurm]),
    ([`agentic-inference-opt-lab`], [A2 + TC3], [Alto: serving, TTFT/TPOT, prefix caching]),
    ([`agentic-platform-golden-path`], [B], [Medio: más MLOps empresarial que AI Cloud]),
    ([`edge-ternary-lab` + `Logfit`], [C], [Bajo para el objetivo; valor académico (HPAC/UMA)]),
  ),
)

== 3. Registro de solapes y decisión

#styled-table(
  columns: (1.3fr, 1.8fr, 1.2fr, 2fr),
  headers: ([Tema], [Aparece en], [Fuente canónica], [Decisión]),
  rows: (
    ([Prefill/decode y KV-cache], [Tronco (pilar 1), C1 B2.1, C2 B4.1, C3 E1, guías 01 y 06], [*TC2* (C1 B2.1 + `b2_1_kv_cache`)], [Los demás resumen y enlazan]),
    ([Roofline], [C1 B1.1, Tronco, C3 E1, guía 01], [*TC1* (C1 B1.1)], [Ídem]),
    ([Evals, regresiones y Pareto], [C1 B3.4, C2 B2.1, C3 E3, Tronco (pilar 3)], [*TC3*], [C3 E3 pasa a ser el caso de estudio]),
    ([Benchmark de vLLM], [C1 B2.2 (`b2_2_vllm_vs_sglang`), C1 B5.1, kit vLLM del bootcamp], [*A2* (C1 B2.2)], [El kit *amplía* `b2_2` (observabilidad + barrido de concurrencia), no es otra carpeta paralela]),
    ([`nccl-tests`, `algbw`/`busbw`], [C1 B4.4, guía 02, kit NCCL], [*A4* (C1 B4.4)], [El kit es la práctica `[CLD]` de B4.4]),
    ([XID y DCGM], [C1 B5.2, guía 03, simulador del lab K8s, Gym p30], [*A5* (C1 B5.2)], [Guía 03 = ficha de repaso]),
    ([GPU en Kubernetes (Operator, MIG, DRA, Kueue)], [C1 B5.4, Tronco (pilar 5), C2 B3.1, guía 04, lab K8s], [*A5* (C1 B5.4)], [C2 B3 se centra en serving/GitOps, no en scheduling de GPU]),
    ([Plataforma ML _self-service_ (API/SDK, Ray, Flyte, multi-tenancy, coste)], [guías 07 y 08, lab B5.6, Gym p36–p38, SD-05; C2 B2.3 (FinOps) y B3 (GitOps)], [*A6*], [Kueue (cuotas y cohortes) se explica en A5/guía 04 y A6 lo usa; FinOps de tokens sigue en TC4, el coste de GPU por equipo en A6]),
    ([SLOs, error budgets, incidentes], [C2 B4.1, Tronco (pilar 4), SD-01/SD-03], [*TC4* (C2 B4.1)], [—]),
    ([Prefix caching y routing], [C1 B2.4 y B4.3, guía 01, Gym p28, SD-01], [*A2*], [—]),
    ([Cuantización], [C1 B3.1–B3.2, C3 E2, `b3_1`], [*A3* (formatos datacenter) + *C2* (sub-2-bit)], [Teoría común una sola vez en A3; C2 enlaza]),
    ([Preparación de entrevista y portfolio], [C2 B4.3, C3 E5.3 (README `Logfit`), bootcamp 08], [*P4*], [Un único entregable]),
    ([Uso de IA], [Tronco (pilar 6: delegar _boilerplate_ al agente) frente a bootcamp ("sin IA")], [*M0.3*], [Regla explícita: delegar se permite para *construir* labs; en M0.2, P1–P3 se practica *sin IA*]),
  ),
)

== 4. Contenido aislado (islas) y huecos

*Islas* (contenido sin conexión con el resto o con el objetivo):

- *Especialidad B (Databricks)*: estaba desconectada del resto. Ahora *TC4 toma de ella* las piezas transversales (SLOs, OpenTelemetry, FinOps) y B3 enlaza con A5 (GPU en Kubernetes); B se centra en lo que solo ella cubre: gobernanza, evaluación agéntica y GitOps.
- *Especialidad C*: la línea PTQ está cerrada con resultado negativo. Se reconecta: *E3 es el caso de estudio de TC3* (metodología), *E2 comparte teoría con A3* (cuantización) y *E4 continúa A1* (kernels).
- *Guías del bootcamp*: escritas como fichas autónomas; ahora cada micro-lectura enlaza su unidad canónica ("Dónde se profundiza").

*Huecos* (nada en el repo lo cubre todavía):

- *Almacenamiento para entrenamiento* (checkpoints, Lustre/Weka/object storage): solo SD-04 y una parte de la guía 04. Candidato a unidad en A4.
- *Operación de fabric InfiniBand/RoCE* (contadores, congestión, _rail-optimized_): solo teoría en B4.4 y guía 02.
- *Entrevista conductual* (STAR, incidentes que has vivido, liderazgo técnico): cubierta en parte por P4 (#web-link("ai_infra_bootcamp/08_career_packaging/PLATFORM_ROLE_PREP.md")[`PLATFORM_ROLE_PREP.md`]: 5 historias STAR por escribir).
- *Inglés técnico oral*: solo el guion de C2 B4.3. Candidato a P3 (mocks en inglés).

== 5. Orden de estudio recomendado (objetivo: entrevistas AI Cloud antes del 1 de marzo)

Todo el plan (\~157 h) entra en el máster; esta tabla solo da el *orden*, priorizando lo que antes se evalúa en una entrevista de AI Infrastructure. Las especialidades B y C se pueden intercalar en cualquier momento (por ejemplo, en los ratos `[MOB]`/`[LOC-AND]` del Curso 3).

#styled-table(
  columns: (0.5fr, 2.2fr, 0.5fr, 2.4fr),
  headers: ([Orden], [Contenido], [Horas], [Por qué en este orden]),
  rows: (
    ([1], [M0.1 + M0.2 (en paralelo, bloques cortos)], [\~16], [Lo que más se evalúa en vivo y lo que ningún curso cubría]),
    ([2], [Tronco Común TC1–TC4], [\~17], [Base de cualquier pregunta de diseño]),
    ([3], [Especialidad A (A2, A4, A5, A6 primero; A1 y A3 después)], [\~50], [Núcleo del puesto: serving, distribuido, operación de clústeres]),
    ([4], [Practicum P1–P4], [\~18], [Mocks semanales desde enero]),
    ([5], [TFM (recomendado `gpu-cluster-acceptance-profiler`)], [\~10], [Lo que se enseña en la entrevista]),
    ([6], [Especialidad B (Curso 2)], [\~25], [Amplía hacia puestos de ML Platform / MLOps empresarial]),
    ([7], [Especialidad C (Curso 3)], [\~20], [Kernels portables y edge; puente académico (HPAC/UMA)]),
  ),
)

Referencia de tiempo (estimación): \~10 h antes de Navidades + \~49 h de sprint (14 días × 3,5 h) + \~25 h en enero-febrero ≈ 80–90 h hasta el 1 de marzo, que cubren aproximadamente los pasos 1–5. Los pasos 6–7 continúan después sin que el plan cambie.
