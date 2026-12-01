#import "../theme.typ": *

// Etiqueta de modalidad de micro-sprint: en la web usa las clases de docs/stylesheets/campus.css.
#let modo(label, cls) = context {
  if target() == "html" { html-el("span", "campus-pill " + cls, label) } else { pill(label, col: teal) }
}

= Arquitectura del Campus y Rutas de Estudio

#context if target() == "html" {
  html-el("div", "campus-hero", {
    html-el("span", "campus-badge", [Campus Virtual · AI Infra · Agentic MLOps · Edge-AI])
    html.elem("p")[Tres especializaciones técnicas diseñadas sobre un *Tronco Común de 6 pilares*, combinando micro-sprints de 20 minutos, laboratorios reproducibles en local/móvil y manuales PDF compilados en Typst.]
  })
} else [
  Tres especializaciones técnicas diseñadas sobre un *Tronco Común de 6 pilares*, combinando micro-sprints de 20 minutos, laboratorios reproducibles en local/móvil y manuales PDF compilados en Typst.
]

== Plan de Estudios: un único Máster

Todo el campus es *un solo plan de estudios* con módulos y asignaturas: cada tema tiene una fuente canónica y el resto la enlaza. Detalle completo, registro de solapes y orden recomendado en el #web-link("docs/temario/04-plan-de-estudios-master.md")[Plan de Estudios (Máster)].

#infografia(
  "Un único Máster: de la Nivelación al TFM",
  "M0 y M1 son comunes; las especialidades A, B y C convergen en el Practicum (bootcamp de entrevistas) y el TFM. A y C comparten kernels y cuantización.",
  height: 200pt,
)[
  #diag-node(110pt, 4pt, 260pt, 30pt, "M0 · Nivelación", sub: "Linux/SRE · Algoritmia (Coding Gym) · Método", fill: bg-light, col: slate)
  #arrow-d(240pt, 34pt, 46pt)
  #diag-node(40pt, 46pt, 400pt, 36pt, "M1 · Tronco Común", sub: "TC1 Rendimiento GPU · TC2 Física de la inferencia · TC3 Metodología y evals · TC4 Observabilidad, SRE y economía", fill: bg-teal, col: teal)
  #arrow-d(80pt, 82pt, 96pt, col: navy)
  #arrow-d(240pt, 82pt, 96pt, col: purple)
  #arrow-d(400pt, 82pt, 96pt, col: amber)
  #diag-node(4pt, 96pt, 150pt, 34pt, "M2 · Especialidad A", sub: "AI Infrastructure & GPU (Curso 1)", fill: bg-navy, col: navy)
  #diag-node(165pt, 96pt, 150pt, 34pt, "M3 · Especialidad B", sub: "Agentic MLOps (Curso 2)", fill: bg-purple, col: purple)
  #diag-node(326pt, 96pt, 150pt, 34pt, "M4 · Especialidad C", sub: "Edge-AI y kernels (Curso 3)", fill: bg-amber, col: amber)
  #arrow-d(240pt, 130pt, 144pt)
  #diag-node(60pt, 144pt, 360pt, 30pt, "M5 · Practicum · Bootcamp de entrevistas", sub: "coding de sistemas · troubleshooting · system design · portfolio", fill: bg-light, col: slate)
  #arrow-d(240pt, 174pt, 182pt)
  #diag-node(170pt, 182pt, 140pt, 16pt, "TFM · proyecto de portfolio", fill: bg-teal, col: teal)
]

== Elige tu Itinerario o Sección

#card-grid((
  (title: [Plan de Estudios (Empezar aquí)], body: [Módulos, asignaturas, horas estimadas, *fuente canónica de cada tema* y orden recomendado de estudio.], links: web-link("docs/temario/04-plan-de-estudios-master.md")[Ver el Plan de Estudios →]),
  (title: [Tronco Común], body: [Los *6 pilares transversales*, matriz de *lo común vs. lo específico* entre los 3 cursos y el Sistema Operativo de *20 minutos*.], links: web-link("docs/campus/tronco-comun.md")[Ir al Tronco Común →]),
  (title: [Curso 1 · AI Infrastructure & GPU], body: [5 bloques (`B1`–`B5`, 20 unidades): memoria HBM, CUDA C++, `nsys`/`ncu`, vLLM/SGLang, FP8, DeepSeek MoE, NCCL y K8s GPU.], links: web-link("docs/campus/curso1/index.md")[Entrar al Curso 1 →]),
  (title: [Curso 2 · Agentic Platform MLOps], body: [4 bloques (`B1`–`B4`, 12 unidades): Databricks Mosaic AI, MLflow 3, Unity Catalog, evals agénticas, RAG, Seldon/Istio/Argo, Crossplane y SRE.], links: web-link("docs/campus/curso2/index.md")[Entrar al Curso 2 →]),
  (title: [Curso 3 · Edge-AI Sub-2-Bit & Kernels], body: [7 módulos (`E0`–`E6`, 33 sprints a `0 €`): `Qwen3.5-2B` → `Gemma 4 E2B`, Hadamard+GPTQ CPU, CUDA `sm_61` + Vulkan GLSL, `< 8 W` y Dossier UMA.], links: web-link("docs/campus/curso3/index.md")[Entrar al Curso 3 →]),
  (title: [Biblioteca PDF & Progreso], body: [Descarga los manuales de nivel Máster en *PDF* (y sus fuentes Typst), marca unidades completadas en los 3 cursos y genera bloques *Handover*.], links: [#web-link("docs/campus/biblioteca-pdf.md")[Biblioteca PDF] · #web-link("docs/campus/progreso.md")[Mi Progreso]]),
  (title: [Practicum · Bootcamp de entrevistas], body: [Coding Gym en vivo (38 problemas con tests en el navegador), fichas de repaso para el móvil y plan intensivo de 14 días.], links: [#web-link("docs/campus/bootcamp/gym.md")[Coding Gym →] · #web-link("ai_infra_bootcamp/README.md")[Plan del Bootcamp]]),
))

== Convenciones de Ejecución y Hardware

#admonicion("warning", [Reglas de Oro del Laboratorio (#web-link("AGENTS.md")[`AGENTS.md`])])[
  - *Hardware local de referencia:* *NVIDIA GTX 1050 (Pascal `sm_61`, 2 GB VRAM)* + PC CPU (`16 GB+` RAM) + móvil Android (`ARM64 NEON` + Vulkan). En Curso 1 todo experimento local usa tensores `< 256 MB`; en Curso 3 los modelos 2B sub-2-bit (`< 1 GB`) caben enteros en VRAM local (`0 €`).
  - *Sin Triton / FP8 / multi-GPU en Pascal:* las prácticas datacenter de Curso 1 siguen el protocolo `[PREP]` (código y tests listos a `0 EUR` en local) antes de alquilar GPU `[CLD]` (`L4`, `L40S`, `H100`).
  - *Auto-kill obligatorio en Cloud:* lo primero al arrancar cualquier VM de GPU en cloud es `sudo shutdown -h +90`.
  - *Cero cifras inventadas:* todas las métricas del #web-link("INFORME_RESULTADOS.md")[Informe de Resultados] salen de ejecuciones reales guardadas en `artifacts/`.
]

== Modalidades de Micro-Sprint (20 minutos)

#styled-table(
  columns: (0.9fr, 1.2fr, 1.6fr, 2.4fr),
  headers: ([Etiqueta], [Significado], [Entorno], [Qué haces en 20 min]),
  rows: (
    ([#modo("[MOB]", "pill-mob")], [Lectura y diseño], [Móvil / tablet], [Docs oficiales, ADRs, matemáticas en papel (Roofline, KV, base-3, Hadamard)]),
    ([#modo("[LOC]", "pill-loc")], [Laboratorio local], [GTX 1050 / Docker / Kind / CPU], [Scripts `run.sh`, CUDA `nvcc`, `kv_calc.py`, MLflow/OpenSearch local]),
    ([#modo("[LOC-PC]", "pill-loc-pc")], [PC local (Curso 3)], [CPU 16GB+ RAM / GTX 1050 `sm_61`], [PTQ+Hadamard+GPTQ en CPU, `llama-bench`, `nsys` en `gemv_ternary.cu` y Vulkan]),
    ([#modo("[LOC-AND]", "pill-loc-and")], [Móvil Android (Curso 3)], [Termux ARM64 NEON + Vulkan + `sysfs`], [Telemetría `mWh/token`, shaders Vulkan _zero-copy_ y servidor local `< 8 W`]),
    ([#modo("[AGENT]", "pill-agent")], [Delegación controlada], [Agente de código + tests obligatorios], [Boilerplate de medición, harness `hadamard`/`gptq` o portado GLSL vía Pre-Flight]),
    ([#modo("[PREP]", "pill-prep")], [Pre-Flight sin GPU], [Portátil / CI offline], [Dejar arnés, métricas Prometheus y tests listos antes de alquilar cloud]),
    ([#modo("[CLD]", "pill-cld")], [Ráfaga GPU Cloud], [L4 / L40S / 2–8×H100], [Ejecutar benchmarking ya preparado (`ncu`, `vLLM`, FP8, `nccl-tests`)]),
    ([#modo("[LAB]", "pill-lab")], [Sandbox 0 €], [Databricks Free/Trial · Colab T4 (E6)], [Unity Catalog / MLflow Registry (`C2`) o experimento bonus QAT STE+KL (`C3-E6`)]),
  ),
)
