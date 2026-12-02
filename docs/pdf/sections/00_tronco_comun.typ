#import "../theme.typ": *

= Tronco Común: Lo Común, Lo Específico y Tres Itinerarios

#admonicion("abstract", "Resumen del bloque", [Esta es la versión resumen (micro-sprints de 20 min). Para estudiarlo a fondo, leerlo o escucharlo, ve a la #web-link("docs/campus/tronco-comun-extendido.md")[Tronco Común · Edición extendida].])


Partiendo de un perfil *Senior DevOps / SRE* (Kubernetes, CI/CD, IaC en AWS/Azure, gestión de secretos/identidades, SLOs y Prometheus/Grafana) junto con base en sistemas C++/CUDA (`LogFit` y bloque local `B1.1`–`B2.1`), los tres itinerarios evitan duplicar fundamentos y concentran el esfuerzo en cerrar brechas específicas de *inferencia y plataformas de IA* sobre un *Tronco Común de 6 pilares* (~35–40 % transversal).

#admonicion("abstract", [Dentro del Máster: Módulo 1 · Tronco Común])[
  Los 6 pilares son *competencias transversales*. Se enseñan en cuatro asignaturas con contenido propio: *TC1* Rendimiento GPU (pilar 4),
  *TC2* Física de la inferencia (pilar 1), *TC3* Metodología, evals y Pareto (pilar 3) y *TC4* Observabilidad, SRE y economía (pilar 4).
  El pilar 2 se trabaja en A2/B2, el 5 en A5/B3 y el 6 (método) en M0.3. Ver el #web-link("docs/temario/04-plan-de-estudios-master.md")[Plan de Estudios].
]

*Arquitectura unificada:* el baseline DevOps/SRE + C++/CUDA alimenta los 6 pilares (1. Prefill vs Decode y KV-Cache · 2. Agentes, Tools y salida estructurada · 3. Rigor científico y frontera de Pareto · 4. Trazabilidad y FinOps / mWh · 5. Serving, K8s y portabilidad · 6. Micro-sprints de 20 min y Handover YAML), y los seis desembocan en los tres cursos; el Curso 1 y el Curso 3 se conectan además por la extensión `B3-Edge` (0 €).

#infografia(
  "Mapa Unificado: Baseline Técnico -> Tronco Común (6 Pilares) -> Tres Itinerarios",
  "Lo común (6 pilares transversales en el centro) alimenta las tres especializaciones: Datacenter GPU (Curso 1), Plataforma Agéntica (Curso 2) y Edge-AI Sub-2-Bit & Kernels Portables (Curso 3).",
  height: 245pt,
)[
  // Baseline superior
  #diag-node(120pt, 6pt, 230pt, 28pt, "BASELINE: Senior DevOps/SRE + C++/CUDA", sub: "K8s · CI/CD · Prometheus · CUDA sm_61 (B1.1–B2.1) · LogFit", fill: bg-light, col: slate)
  #arrow-d(235pt, 34pt, 50pt, col: slate)

  // Tronco común central
  #place(dx: 10pt, dy: 50pt, rect(width: 450pt, height: 68pt, fill: rgb("#F8FAFC"), stroke: 0.9pt + teal, radius: 5pt))
  #place(dx: 18pt, dy: 54pt, text(fill: teal, weight: "bold", size: 7.8pt)[TRONCO COMÚN · LO COMÚN (6 PILARES TRANSVERSALES)])
  #diag-node(18pt, 68pt, 140pt, 20pt, "1. Prefill/Decode & KV-Cache", fill: bg-teal, col: teal)
  #diag-node(165pt, 68pt, 140pt, 20pt, "2. Agentes, Tools & JSON", fill: bg-teal, col: teal)
  #diag-node(312pt, 68pt, 140pt, 20pt, "3. Rigor Científico & Pareto", fill: bg-teal, col: teal)
  #diag-node(18pt, 92pt, 140pt, 20pt, "4. Trazabilidad & FinOps/mWh", fill: bg-teal, col: teal)
  #diag-node(165pt, 92pt, 140pt, 20pt, "5. Serving & Portabilidad", fill: bg-teal, col: teal)
  #diag-node(312pt, 92pt, 140pt, 20pt, "6. Micro-Sprints 20m + Handover", fill: bg-teal, col: teal)

  // Trifurcación hacia Cursos 1, 2 y 3
  #arrow-d(84pt, 118pt, 140pt, col: navy)
  #arrow-d(235pt, 118pt, 140pt, col: purple)
  #arrow-d(386pt, 118pt, 140pt, col: amber)

  // Curso 1
  #diag-node(10pt, 140pt, 146pt, 96pt,
    "CURSO 1: AI Infra GPU",
    sub: "B1 CUDA/nsys -> B2 vLLM/SGLang\nB3 FP8/AWQ/SpecDecode\nB4 MoE/WideEP/PDD/NCCL\nB5 DCGM/MFU/K8s MIG\nProj A + B (Cloud H100/L40S)",
    fill: bg-navy, col: navy)

  // Curso 2
  #diag-node(162pt, 140pt, 146pt, 96pt,
    "CURSO 2: Agentic MLOps",
    sub: "B1 Databricks/MLflow/UC\nB2 Evals/RAG/OTel/FinOps\nB3 Seldon/Istio/Argo/Crossplane\nB4 SRE SLOs/Multi-Región UE\nProj: agentic-golden-path",
    fill: bg-purple, col: purple)

  // Curso 3
  #diag-node(314pt, 140pt, 146pt, 96pt,
    "CURSO 3: Edge-AI (0 EUR)",
    sub: "E0-E1 mWh/tok + Bonsai 2\nE2 Hadamard + GPTQ CPU\nE3 Gemma 4 E2B (<1 GB)\nE4 CUDA dp4a + Vulkan GLSL\nE5 <8W + LogFit-Edge + UMA",
    fill: bg-amber, col: amber)
]

== Matriz Comparativa de los Tres Itinerarios

#styled-table(
  columns: (0.85fr, 1.35fr, 1.35fr, 1.35fr),
  headers: ("Eje", "Curso 1: AI Infra & GPU", "Curso 2: Agentic MLOps", "Curso 3: Edge-AI Sub-2-Bit"),
  rows: (
    ([*Roles Objetivo*], [GPU Platform Benchmarking · Senior MLE Inference], [Staff/Senior MLOps · Agentic Platform Engineer], [Senior Edge Inference MLE · Portable Kernel Engineer (HPAC/UMA)]),
    ([*Hardware / Entorno*], [GTX 1050 `sm_61` (`B1`–`B2.1`) + Cloud (`L4`/`L40S`/`H100`)], [CPU local (Docker, Kind, MLflow) + Databricks Trial], [*0 EUR:* GTX 1050 `sm_61` + CPU 16GB+ + Android Termux (`ARM64` + Vulkan)]),
    ([*Métrica Reina*], [TTFT, TPOT, tok/s/GPU, `busbw`, MFU, Pareto `\$/1M`], [Task Success, Tool Reliability, `Recall@K`, SLOs, Audit], [`mWh/token` (W netos), `% BW pico`, `PPL`, `KLD`, `GSM8K`/`IFEval`, `€/año`]),
    ([*Entregables*], [`agentic-inference-opt-lab` + `gpu-cluster-acceptance`], [`agentic-platform-golden-path` (Audit-Ready + GitOps)], [`edge-ternary-lab` + `Logfit` README + Dossier UMA 1 pág.]),
  ),
)

== Los 6 Pilares del Tronco Común (Lo Común)

#styled-table(
  columns: (0.8fr, 1.2fr, 1.2fr, 1.2fr, 1.3fr),
  headers: ([Pilar Común], [Núcleo invariante], [Aplicación en Curso 1 (AI Infra)], [Aplicación en Curso 2 (Agentic MLOps)], [Aplicación en Curso 3 (Edge-AI Sub-2-Bit)]),
  rows: (
    ([*1. Física Prefill/Decode & KV-Cache*], [Prefill _compute-bound_ vs Decode _bandwidth-bound_ ($I approx 1 << I^*$) y KV lineal ($2 dot L dot n_("kv") dot d_("head") dot S dot B dot b$).], [Ecuación Roofline en H100/GTX 1050, `kv_calc.py`, KV-Cache FP8, MLA y PagedAttention.], [_Capacity planning_ (`TPM`/`RPM` vs VRAM), dimensionamiento de endpoints y latencia cross-region.], [Techo $"TPS"_(max) = "BW" / "Bytes"$ en `112 GB/s` y móvil; compresión sub-2-bit (`1.73 bpp`) + KV `q4_0` (`< 1 GB`).]),
    ([*2. Cargas Agénticas, Tools y Calidad Real*], [Prompts estructurados, invocación de herramientas JSON y trazas `<|think|>` donde la perplejidad no basta.], [_Prefix Caching_ (`APC`/`RadixAttention`) y gramáticas FSM (`XGrammar`) a alta concurrencia.], [Evaluación de trayectorias (`Task Success`, `Tool Reliability`), salud RAG (`Recall@K`, `index_lag`).], [Evaluación `GSM8K`, `IFEval`, JSON/_Tool Calling_, `<|think|>` y diagnóstico de fallos (`lm_head`, `PLE`, `<end_of_turn>`).]),
    ([*3. Rigor Científico y Frontera de Pareto*], [Warmup obligatorio, percentiles/varianza (`< 5 %`), cero cifras inventadas y optimización multi-objetivo.], [`p50`/`p95`/`p99` sin _coordinated omission_; Pareto `TPOT` vs `tok/s` vs `$/1M` vs calidad.], [`mlflow.genai.evaluate()` (gates bloqueantes en CI, `Tool >= 95%`) bloqueando promociones `@staging` $arrow.r$ `@champion`; _Canary Auto-Rollback_.], [Muestreo físico `sysfs`/`NVML` con línea base _idle_ (pantalla off/modo avión) y Pareto `MB` + `mWh/tok` vs `KLD`/calidad.]),
    ([*4. Trazabilidad End-to-End y Economía*], [Medición causal sin cajas negras del cuello de botella y del coste real por token.], [`nsys` + NVTX, `ncu` roofline, `perf` y coste `$/1M tokens` en L40S/H100.], [OpenTelemetry GenAI (`spans`), MLflow Tracing, OpenSearch y _circuit breakers_ FinOps.], [`nsys` sobre `GEMV` ternario `sm_61` (`> 65–75 %` pico), `perf`, potencia neta (W), `mWh/token` y coste eléctrico `€/año`.]),
    ([*5. Ejecución, Serving y Portabilidad*], [Llevar la inferencia a producción estable adaptada a las restricciones del entorno.], [GPU Operator K8s, `MIG` vs _Time-Slicing_, `LWS`, `PDD`/`NIXL` y _cold starts_ 70B.], [Seldon Core v2, Knative KPA por concurrencia, Istio canary/shadow, Crossplane XRDs y SRE UE.], [Kernels portables *CUDA `sm_61` $arrow.l.r$ Vulkan Compute GLSL* (_zero-copy_ móvil), _LogFit-Edge_ CPU+GPU y `llama-server < 8 W`.]),
    ([*6. Sistema Operativo 20m y Delegación*], [Micro-sprints de 20 min, _Handover_ YAML y delegación de boilerplate con tests obligatorios.], [Regla 1-a-1 `CHAT-B1..B5`, `[PREP]` $arrow.r$ `[CLD]`, `run.sh --smoke-test`, `sudo shutdown -h +90`.], [Regla 1-a-1 `CHAT-B1..B4`, `[MOB]`/`[LOC]`/`[LAB]`, `verify.sh < 60s` y `audit-evidence.json`.], [Regla de no bloqueo `[MOB]`/`[LOC-PC]`/`[LOC-AND]`/`[AGENT]`, Prompts Pre-Flight, tests unitarios y 1 commit por sprint.]),
  ),
)

== Lo Específico y Enganche Temporal (`Curso 1` $arrow.r$ `Curso 3`)

#concepto-clave(title: "Frontera entre lo Específico de Datacenter (C1), Plataforma (C2) y Edge (C3)")[
  - *Específico de Curso 1 (`AI Infra Datacenter`):* Programación moderna con *OpenAI Triton* y *Nsight Compute (`ncu`, `sm_70+`)*, motores de alto _throughput_ (`vLLM V1`, `SGLang`, `TensorRT-LLM`, `NVIDIA Dynamo`), precisión Tensor Core (`FP8`, `AWQ`, `NVFP4`), _Speculative Decoding_ (`EAGLE-3`, `MTP`), paralelismo multi-GPU (`TP`/`PP`/`EP`, `MoE`, `NCCL`, `PDD`) y aceptación física de clústeres (`dcgmi`, `Xid`, `Megatron MFU`).
  - *Específico de Curso 2 (`Enterprise Agentic MLOps`):* Gobernanza regulada en *Databricks Mosaic AI*, *MLflow 3* (`LoggedModel` + aliases), *Unity Catalog* (`lineage`, `RBAC`/`ABAC`, `audit-evidence.json`), observabilidad RAG/OTel, _GitOps_ en Kubernetes (*Seldon*, *Knative*, *Istio*, *ArgoCD*, *Crossplane*) y operación SRE multi-región UE con soberanía RGPD.
  - *Específico de Curso 3 (`Edge-AI Sub-2-Bit & Kernels Portables`):*
    + *Cuantización extrema sub-2-bit (`1.725–2.125 bpp`) a coste 0 €:* empaquetado base-3 `TQ1_0` sin divisiones (`(xi * 3) >> 8`), rotación ortogonal _Fast Hadamard Transform_ (`FHT`) para aplastar _outliers_, `GPTQ` con inversa Hessiana (Cholesky) capa a capa en CPU (`< 10 GB` RAM) y protección selectiva de `PLE`/`vision_tower`/`audio_tower`/`lm_head` en `Gemma 4 E2B`.
    + *Ingeniería de kernels portables sin _vendor lock-in_:* aritmética entera *`__dp4a` (`int8x4` vs `Q8_1`)* en Pascal `sm_61`, `FHT 1024` en _shared memory_ + _subgroups_, y portado idéntico a *Vulkan Compute (`GLSL 4.60` / SPIR-V)* validado tanto en GTX 1050 como en GPU móvil Adreno/Mali _zero-copy_ (`HOST_VISIBLE | DEVICE_LOCAL`), candidato a PR en `ggml-vulkan` (`llama.cpp`).
    + *Producto tangible y puente académico (`LogFit` $arrow.r$ HPAC/UMA):* servidor doméstico 24/7 `< 8 W`, experimento heterogéneo CPU+GPU _LogFit-Edge_ y dossier técnico de 1 página para *Rafael Asenjo* (puente con `TheUnixRoot/Logfit`).
]

#practica-box(title: "Checklist de Enganche sin Quemarte (Curso 1 ↔ Curso 3)")[
  1. *Mientras cierras Bloque 2 de Curso 1 (`B2.1`–`B2.4`):* ejecuta solo `E0` y `E1` en ratos sueltos (compilar `llama.cpp`/PrismML + calibrar `mWh/token`).
  2. *Al arrancar Bloque 3 (`B3.1` Cuantización) de Curso 1:* ejecuta `E2` y `E3` en CPU local (`0 EUR`) antes de alquilar `Cloud-3` (`H100`).
  3. *Tras cerrar Bloque 3 de Curso 1:* ejecuta `E4` (kernels CUDA `sm_61` + Vulkan GLSL) y `E5` (servidor `< 8 W` + *LogFit-Edge* + dossier para Rafael Asenjo).
]

== Sistema Operativo de Micro-Sprints (20 min)

+ *Regla de foco y no bloqueo:* un único chat por bloque/módulo; si una tarea de _boilerplate_ supera 20 minutos, delega al Agente de Código mediante el Prompt Pre-Flight con tests unitarios obligatorios y cierra cada sesión con `HANDOVER:` YAML.
+ *Documento completo:* consulta #web-link("docs/temario/02-tronco-comun-y-itinerarios.md")[`02-tronco-comun-y-itinerarios.md`] o descarga los manuales en #web-link("docs/campus/biblioteca-pdf.md")[Biblioteca PDF].

=== Plantillas Listas para Copiar

*A. Inicio / Fork de Chat `[FORK]`*

```text
[FORK CHAT]
Contexto: Lee el Master Playbook correspondiente en docs/temario/.
Curso: [Curso 1 - AI Infra / Curso 2 - Agentic MLOps / Curso 3 - Edge-AI Sub-2-Bit]
Bloque/Módulo activo: [Bx / Ex] | Unidad/Sprint actual: [Bx.y / Ex.y]
Estado previo (Handover): <pegar último bloque HANDOVER o "Inicio">
Tiempo disponible ahora: 20 minutos | Modo: [MOB / LOC / LOC-PC / LOC-AND / AGENT / PREP / CLD / LAB]
Objetivo de este micro-sprint: <ej. calibrar sysfs mWh/tok / validar KV-Cache>
Regla: Respuestas concisas, legibles en móvil, sin relleno. Al final dame el bloque HANDOVER actualizado.
```

*B. Cierre de Sesión (`HANDOVER` YAML)*

```yaml
HANDOVER:
  itinerario: "Curso 1 (AI Infra) | Curso 2 (Agentic MLOps) | Curso 3 (Edge-AI)"
  unidad_actual: "E0.4"
  estado: "en_progreso" # pendiente | en_progreso | done
  aprendido_o_verificado:
    - "Invariante o métrica verificada con evidencia real"
  artefacto_generado: "ruta/al/script_o_doc"
  bloqueos_o_dudas: "Detalle concreto pendiente"
  siguiente_micro_sprint_20m: "Ex.y [MODO] - Siguiente paso exacto"
```

*C. Delegación al Agente de Código*

```text
Actúa como Staff AI Infra / Kernel Engineer. Vamos a construir el entregable para [Bx.y / Ex.y].
Stack objetivo: [CUDA sm_61 / Vulkan GLSL / PyTorch CPU / llama.cpp / vLLM / MLflow / K8s].
Requisitos:
1. Código declarativo, reproducible y versionable en Git.
2. Script de validación `verify.sh` / `run.sh --smoke-test` / `--dry-run` (<60s) con tests unitarios obligatorios.
3. Evidencias estructuradas (JSON/CSV/Markdown) reales sin cifras simuladas.
```

#web-link("docs/campus/progreso.md")[Generar Handover Interactivo y Marcar Progreso →]

