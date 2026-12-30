#import "../theme.typ": *

= Curso 3 · De Cuantización Sub-2-Bit a Kernels Portables CUDA / Vulkan

#pill("Curso 3 · Edge-AI Sub-2-Bit & Portable Kernels (B3-Edge)")

7 módulos (`E0`–`E6`) y 33 micro-sprints de 20 minutos a presupuesto *0 €* para replicar el rendimiento de *Ternary Bonsai (PrismML)* sobre `Qwen3.5-2B` → `Gemma 4 E2B`, programar kernels `GEMV` y `FHT` en CUDA `sm_61` y Vulkan Compute (GLSL), y desplegar inferencia doméstica `< 8 W` + Dossier HPAC/UMA.

#admonicion("abstract", [Dentro del Máster: Módulo 4 · Especialidad C])[
  Asignaturas *C1* Infraestructura edge y energía · *C2* Cuantización sub-2-bit (teoría compartida con A3) · *C3* Kernels portables (continúa A1) · *C4* Producto edge y QAT. E3 (resultado negativo) es además el caso de estudio de *TC3*; E5.3 (README de `Logfit`) pasa al *Practicum*.

  Mapa completo, fuente canónica de cada tema y orden de estudio en el #web-link("docs/temario/04-plan-de-estudios-master.md")[Plan de Estudios (Máster)].
]

#admonicion("failure", [Estado: líneas cerradas (`E3` PTQ ternario y `B3.8` poda MoE de Gemma 4 26B-A4B)])[
  - *`E3` (`Gemma 4 E2B` ternario PTQ N3A-1.5):* dio *resultado negativo* (`KLD 1,106`, `SameTop 56,7 %` frente a `Q4_0` oficial `KLD 0,059`). Datos y lecciones en #repo-link("b3_2_gemma4_edge/README.md")[`b3_2_gemma4_edge/README.md`]; no se relanza `E4B` ni N3A con otros hiperparámetros sin QAT/destilación o bits mixtos.
  - *`B3.8` (`Gemma 4 26B-A4B` poda estructural MoE `128 → 37 / 24`, cerrado tras Tanda 0):* completó `moe_gemma4_t0` en H100 (`rc=0`, `31 min`, `1.141,7 tok/s`), pero el profesor sin podar obtuvo PPL `9.686` (`REJECT` por API) y la verificación offline de `K37 Q4_0` en `llama.cpp b13098` dio **`wiki` PPL `26.226,50 ± 2.241,52` y `mix` PPL `14.485,31 ± 1.624,06`** frente a `Gemma 4 E4B Q4_0` (`27,08` / `20,54`) y `Qwen4-9B-A3B v3 Q4_K_M` (`17,32` / `16,87`). Cerrado antes de gastar GPU en diagnóstico o healing (#repo-link("b3_8_gemma4_26b_moe_prune/README.md")[`b3_8_gemma4_26b_moe_prune/README.md`]).
]

#admonicion("success", [Estado: estudio cerrado (PR vs. GDN vs. GDP en `Qwen3-0.6B-Base`, Fases 1–3)])[
  Ablación controlada 3×2 en las 28 capas o en híbridos 3:1 (21 lineales + 7 softmax), con 40 M de _tokens_ por variante y `~50,9 EUR` de H100 (`~31,3 €` PR/GDN + `~19,6 €` GDP, todo destruido `0/0/0`).
  - Los modelos 100 % O(1) confirman el límite de capacidad en Passkey/NIAH (`gdn_100` cabe hasta `64K` en `489 MiB` a `5,49 tok/s` nativo; `gdp_100_v2` mejora `−2,92` PPL y lidera *State Tracking* `0,2917` en `544 MiB`).
  - En híbridos 3:1, `gdp_hybrid_3to1_v2` (`s=1,5`, estado FP32) lidera PPL `1K–32K` y las 4 tareas downstream tras el rescate causal `v1 → v2` (`5/30 → 19/30`, Fisher `p = 0,00048`); `gdn_hybrid_3_1` lidera decode H100 a `128K` (`41,4 tok/s`, empate en `32K`: `21/30` vs `19/30`).

  Detalle en el #web-link("docs/campus/curso3/power-retention-vs-gdn-fase1-informe.md")[informe técnico] y en #repo-link("artifacts/power_retention_gdp/README.md")[`artifacts/power_retention_gdp/`]. Los *6 modelos* están publicados en la #link("https://huggingface.co/collections/Theunixroot/power-retention-vs-gated-deltanet-qwen3-06b-6b2386083ebb56856eb8ebea")[colección de Hugging Face].
]

== Grafo de Módulos e Hitos (`edge-ternary-lab`)

#infografia(
  "Grafo de módulos del Curso 3",
  "E0 -> E1 -> E2 -> E3 -> E4 -> E5; E6 (QAT, opcional en Colab T4) parte de E3.",
  height: 132pt,
)[
  #diag-node(4pt, 6pt, 108pt, 52pt, "E0 · Infra & Telemetría", sub: "llama.cpp + PrismML + sysfs\nH0: mWh/token (< 5% var.)", fill: bg-navy, col: navy)
  #arrow-r(112pt, 32pt, 124pt)
  #diag-node(124pt, 6pt, 108pt, 52pt, "E1 · Baseline (H1)", sub: "Qwen3.5-2B vs Bonsai 2\nRoofline + KLD + PPL", fill: bg-teal, col: teal)
  #arrow-r(232pt, 32pt, 244pt)
  #diag-node(244pt, 6pt, 108pt, 52pt, "E2 · PTQ Sub-2-Bit (H2)", sub: "TQ1_0 + FHT + GPTQ CPU\n20–30% sign flips vs RTN", fill: bg-amber, col: amber)
  #arrow-r(352pt, 32pt, 364pt)
  #diag-node(364pt, 6pt, 108pt, 52pt, "E3 · Gemma 4 E2B (H3)", sub: "PLE/lm_head protegidos\nPareto · resultado negativo", fill: bg-red, col: crimson)
  #arrow-d(418pt, 58pt, 72pt, col: crimson)
  #diag-node(364pt, 72pt, 108pt, 52pt, "E4 · Kernels (H4)", sub: "CUDA sm_61 __dp4a\n+ Vulkan GLSL · PR ggml", fill: bg-purple, col: purple)
  #arrow-l(364pt, 98pt, 352pt, col: purple)
  #diag-node(244pt, 72pt, 108pt, 52pt, "E5 · Casa <8W & UMA (H5)", sub: "LogFit-Edge + README Logfit\nDossier 1 pág. UMA", fill: bg-light, col: slate)
  #diag-node(4pt, 72pt, 200pt, 52pt, "E6 Bonus · QAT STE + KL (H6)", sub: "Opcional en Colab T4 (desde E3)\nPesos latentes FP32 + code flips", fill: bg-light, col: slate)
]

== Hardware Disponible (0 € en Cloud)

#styled-table(
  columns: (1fr, 1.6fr, 1fr, 2fr),
  headers: ([Dispositivo], [Arquitectura / Cómputo], [Memoria y Ancho de Banda], [Rol en el Curso 3]),
  rows: (
    ([*PC Local (GPU)* `[LOC-PC]`], [NVIDIA GTX 1050 (Pascal `sm_61`, 640 cores CUDA, `__dp4a`, sin Tensor Cores)], [`2 GB` GDDR5 (`~112 GB/s`)], [Profiling `nsys`, kernels `GEMV` ternario `sm_61` + Vulkan; inferencia completa 2B sub-2-bit (`< 1 GB` VRAM).]),
    ([*PC Local (CPU)* `[LOC-PC]`], [`x86_64` + RAM del sistema], [`16 GB+` RAM], [Calibración PTQ + rotación Hadamard + GPTQ capa a capa (`< 10 GB` RAM) en Python FP32/BF16.]),
    ([*Móvil Android* `[LOC-AND]`], [SoC ARM64 (`NEON`/`dotprod`) + GPU Adreno/Mali], [Memoria unificada compartida], [Medición real `sysfs` `mWh/token`, shaders Vulkan _zero-copy_ y servidor OpenAI 24/7 (`3–8 W`).]),
    ([*Bonus Opcional* (`E6`)], [Google Colab / Kaggle `T4` gratuita], [`16 GB` VRAM], [Prueba QAT ligera (`1M–5M` tokens) con `STE` + destilación KL (salto tipo Bonsai 2.5).]),
  ),
)

== Módulos del Curso 3 (`E0`–`E6`)

#styled-table(
  columns: (0.6fr, 2.4fr, 0.5fr, 0.5fr, 1.2fr),
  headers: ([Módulo], [Foco principal], [Sprints], [Hito], [Módulo]),
  rows: (
    ([*E0 + E1*], [Infra `llama.cpp`/PrismML, telemetría `mWh/token` y baseline `Qwen3.5-2B` vs `Bonsai 2`], [`4 + 4`], [`H0`, `H1`], [#web-link("docs/campus/curso3/e0-e1-infra-baseline.md")[Abrir E0–E1 (Infra & Baseline) →]]),
    ([*E2*], [Bit-packing `TQ1_0`/`TQ2_0`, _Fast Hadamard Transform_ (`FHT`) y `GPTQ` CPU `g128`], [`6`], [`H2`], [#web-link("docs/campus/curso3/e2-ptq-hadamard-gptq.md")[Abrir E2 (Matemáticas & PTQ) →]]),
    ([*E3*], [Anatomía `Gemma 4 E2B` (`PLE`, `lm_head`, KV `q4_0`), `GSM8K`/`IFEval`/`<|think|>` y Pareto · _ejecutado: PTQ con resultado negativo (`KLD 1,106`)_], [`5`], [`H3`], [#web-link("docs/campus/curso3/e3-gemma4-evals-pareto.md")[Abrir E3 (Gemma 4 & Evals) →]]),
    ([*E4*], [Kernels desde cero: `gemv_tq2_0_dp4a` CUDA `sm_61` + `FHT 1024` + Vulkan GLSL/SPIR-V], [`7`], [`H4`], [#web-link("docs/campus/curso3/e4-kernels-cuda-vulkan.md")[Abrir E4 (Kernels CUDA & Vulkan) →]]),
    ([*E5 + E6*], [API `< 8 W` en casa, _LogFit-Edge_ heterogéneo, Dossier UMA y Bonus QAT (`STE + KL`)], [`4 + 3`], [`H5`, `H6`], [#web-link("docs/campus/curso3/e5-e6-edge-server-logfit-qat.md")[Abrir E5–E6 (Edge Server, UMA & QAT) →]]),
  ),
)

== Enganche con Curso 1 (`AI-infra-study`) sin Quemarte

+ *Durante Bloque 2 de Curso 1:* haz solo `E0` y `E1` en ratos sueltos (montar compilaciones y telemetría sin código complejo todavía).
+ *Al iniciar Bloque 3 (`B3.1` Cuantización) de Curso 1:* ejecuta `E2` y `E3` en paralelo a coste `0 €` antes de alquilar `Cloud-3` (`H100`).
+ *Al cerrar Bloque 3 de Curso 1:* construye `E4` (kernels CUDA `sm_61` + Vulkan) y `E5` (servidor doméstico + dossier para *Rafael Asenjo* en HPAC/UMA).

- *Manual PDF del Curso 3:* #web-link("docs/pdf/Curso_3_Edge_AI_Sub2Bit_Kernels.pdf")[Descargar `Curso_3_Edge_AI_Sub2Bit_Kernels.pdf`]
- *Playbook maestro completo:* #web-link("docs/temario/03-edge-ai-ternary-playbook.md")[Leer el Playbook Maestro del Curso 3]
- *Conexión con Cuantización Cloud (Curso 1 B3):* #web-link("docs/campus/curso1/b3-cuantizacion-pareto.md")[Ver Bloque 3 de Curso 1 →]
