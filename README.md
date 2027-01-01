# AI Infra, Agentic MLOps & Edge-AI · Campus Virtual

> **Sitio Web / Campus Virtual (GitHub Pages):** [`https://campus.theunixroot.dev/`](https://campus.theunixroot.dev/) · [Entrar al Tour del Campus](https://campus.theunixroot.dev/docs/campus/) · [Mi Progreso y Handover (20 min)](docs/campus/progreso.md)

Plataforma de aprendizaje técnico de nivel Máster con **tres itinerarios sobre un Tronco Común** de ingeniería de IA, prácticas reproducibles en GPU/local/móvil y manuales editados en **Typst → PDF**:

- 🎓 **Plan de Estudios (Máster): módulos, asignaturas y fuente canónica de cada tema:** [Plan de Estudios](https://campus.theunixroot.dev/docs/temario/04-plan-de-estudios-master/) — M0 Nivelación · M1 Tronco · M2–M4 Especialidades (Cursos 1–3) · M5 Practicum (Bootcamp) · TFM
- 🧭 **Tronco Común (6 Pilares + Lo Común vs. Lo Específico):** [Portal interactivo](https://campus.theunixroot.dev/docs/campus/tronco-comun/) · [Matriz comparativa](https://campus.theunixroot.dev/docs/temario/02-tronco-comun-y-itinerarios/)
- ⚙️ **Curso 1 · AI Infrastructure & GPU Systems:** [Portal Curso 1](https://campus.theunixroot.dev/docs/campus/curso1/) · [Playbook maestro](https://campus.theunixroot.dev/docs/temario/00-master-playbook/) · [PDF Curso 1](https://campus.theunixroot.dev/docs/pdf/Curso_1_AI_Infrastructure_GPU.pdf)
- 🤖 **Curso 2 · Enterprise MLOps & Agentic Platform:** [Portal Curso 2](https://campus.theunixroot.dev/docs/campus/curso2/) · [Playbook maestro](https://campus.theunixroot.dev/docs/temario/01-agentic-mlops-playbook/) · [PDF Curso 2](https://campus.theunixroot.dev/docs/pdf/Curso_2_Agentic_Platform_MLOps.pdf)
- 📱 **Curso 3 · Edge-AI Sub-2-Bit & Kernels Portables (`B3-Edge`, 0 €):** [Portal Curso 3](https://campus.theunixroot.dev/docs/campus/curso3/) · [Playbook maestro](https://campus.theunixroot.dev/docs/temario/03-edge-ai-ternary-playbook/) · [PDF Curso 3](https://campus.theunixroot.dev/docs/pdf/Curso_3_Edge_AI_Sub2Bit_Kernels.pdf)
- 📚 **Biblioteca PDF Unificada (Tronco + 3 Cursos):** [Volumen Máster Unificado](https://campus.theunixroot.dev/docs/pdf/Master_AI_Infra_y_Agentic_MLOps.pdf) · [Centro PDF y fuentes Typst](https://campus.theunixroot.dev/docs/campus/biblioteca-pdf/)
- 🏋️ **Practicum · Bootcamp de entrevistas AI Infra:** [Plan del Bootcamp](https://campus.theunixroot.dev/ai_infra_bootcamp/) · [Coding Gym en vivo](docs/campus/bootcamp/gym.md)
- 📊 **Resultados medidos de las prácticas:** [Informe de resultados](INFORME_RESULTADOS.md) · 🐳 [`Dockerfile`](Dockerfile) · 🤖 [`AGENTS.md`](AGENTS.md)

> Todas las cifras de este repositorio proceden de ejecuciones reales (`artifacts/`). Ninguna práctica genera
> resultados simulados.

## Hardware de referencia (local)

| Parámetro | NVIDIA GeForce GTX 1050 (PC Local) | Móvil Android (Curso 3 `[LOC-AND]`) |
| :--- | :--- | :--- |
| Microarquitectura / Compute Capability | Pascal GP107 / `sm_61` | ARM64 (`NEON`/`dotprod`) + GPU Adreno/Mali |
| SMs / CUDA cores | 5 SMs / 640 (`__dp4a` soportado) | GPU móvil con *subgroups* Vulkan 1.2+ |
| VRAM / Memoria | `2 GB` GDDR5, bus 128 bit, `~112 GB/s` teóricos | Memoria unificada compartida (`zero-copy`) |
| Caché L2 / Shared memory | `1 MB` / `48 KB` máx. por bloque (`96 KB/SM` en GP107) | Heap `HOST_VISIBLE \| DEVICE_LOCAL` |
| FP32 teórico / Energía | `~1,86 TFLOP/s` | Consumo objetivo `3–8 W` (`< 8 W` 24/7) |

Límites de la GTX 1050 (por qué hay unidades de Curso 1 en cloud): sin Triton ni `ncu` moderno (necesitan `sm_70+`), sin FP8, sin multi-GPU. En **Curso 3 (`0 €`)**, tanto los modelos 2B sub-2-bit (`< 1 GB`) como el PTQ CPU (`16 GB+` RAM) y los kernels `__dp4a`/Vulkan corren localmente.

## Temario del Campus e Índice de Prácticas

Estados: ✅ hecha y medida · 🟡 parcial · ⬜ pendiente. Modos: `[MOB]` lectura/notas, `[LOC]` local, `[LOC-PC]` PC local (`C3`), `[LOC-AND]` Android Termux (`C3`), `[AGENT]` delegación con tests (`C3`), `[PREP]`/`[CLD]` ráfaga cloud, `[LAB]` sandbox 0 €.

### Curso 1 · AI Infrastructure & GPU Systems ([Portal del Curso 1](https://campus.theunixroot.dev/docs/campus/curso1/))

#### [Bloque 1: Arquitectura GPU, CUDA C++ y Profiling](https://campus.theunixroot.dev/docs/campus/curso1/b1-arquitectura-cuda/)

| ID | Unidad | Modo | Estado | Práctica |
| :--- | :--- | :---: | :---: | :--- |
| B1.1 | Roofline, strides y `.contiguous()` en PyTorch | `[MOB]` `[LOC]` | ✅ | [`b1_1_strides/`](b1_1_strides/README.md) |
| B1.2 | CUDA C++: coalescencia, tiling y warp shuffles | `[MOB]` `[LOC]` | ✅ | [`b1_2_cuda_gemm/`](b1_2_cuda_gemm/README.md) |
| B1.3 | Profiling con `nsys` y `perf` | `[MOB]` `[LOC]` | 🟡 `nsys` real hecho; `perf` pendiente (Linux nativo/cloud) | [`b1_3_profiling/`](b1_3_profiling/README.md) |
| B1.4 | Triton y Nsight Compute (`ncu`) | `[PREP]` `[CLD]` | ⬜ Cloud-1 | [Unidad B1.4](https://campus.theunixroot.dev/docs/campus/curso1/b1-arquitectura-cuda/) |

#### [Bloque 2: Motores de inferencia, KV-Cache y cargas agénticas](https://campus.theunixroot.dev/docs/campus/curso1/b2-motores-kv-cache/)

| ID | Unidad | Modo | Estado | Práctica |
| :--- | :--- | :---: | :---: | :--- |
| B2.1 | Aritmética del KV-Cache | `[MOB]` `[LOC]` | ✅ | [`b2_1_kv_cache/`](b2_1_kv_cache/README.md) |
| B2.2 | vLLM vs SGLang y FlashInfer (+ kit cloud con observabilidad y suite `vllm bench serve`) | `[PREP]` ✅ `[CLD]` | 🟡 PREP hecho, Cloud-2 pendiente | [`b2_2_vllm_vs_sglang/`](b2_2_vllm_vs_sglang/README.md) |
| B2.3 | TensorRT-LLM y NVIDIA Dynamo | `[MOB]` `[LOC]` | ⬜ | [Unidad B2.3](https://campus.theunixroot.dev/docs/campus/curso1/b2-motores-kv-cache/) |
| B2.4 | Cargas agénticas (prefix cache + JSON) | `[PREP]` `[CLD]` | ⬜ Cloud-2 | [Unidad B2.4](https://campus.theunixroot.dev/docs/campus/curso1/b2-motores-kv-cache/) |

#### [Bloque 3: Cuantización y aceleración de decode](https://campus.theunixroot.dev/docs/campus/curso1/b3-cuantizacion-pareto/)

| ID | Unidad | Modo | Estado | Práctica |
| :--- | :--- | :---: | :---: | :--- |
| B3.1 | Teoría de cuantización (FP8/INT4/NVFP4) | \[MOB]\ | ⬜ | [Bloque 3](https://campus.theunixroot.dev/docs/campus/curso1/b3-cuantizacion-pareto/) |

| B3.1b | Cuantización extrema con Hadamard: Qwen3.5-2B vs Ternary-Bonsai-2-2B | \[LOC]\ | ✅ Completado (Docker + KV A/B/C) | [\3_1_hadamard_bonsai/\](b3_1_hadamard_bonsai/README.md) |

| B3.1c | Gemma 4 E2B ternario (Hadamard + GPTQ N3A-1.5), PTQ puro | \[LOC]\ | ❌ Resultado negativo documentado (`KLD 1,106`) | [`b3_2_gemma4_edge/`](b3_2_gemma4_edge/README.md) |
| B3.1d | `Qwen3.5-4B` precisión mixta (`imatrix` + `--tensor-type`, chatroom `0,99 €`) + MTP `blk.32` en 2 GB | \[LOC]\ | ✅ Completado (`KLD 0,438`, `PPL 15,79`, `21,85 tok/s` MTP, en [HF](https://huggingface.co/Theunixroot/Qwen3.5-4B-Exp007-GTX1050-GGUF)) | [`b3_3_qwen35_4b_mix/`](b3_3_qwen35_4b_mix/README.md) · [Informe Typst](https://campus.theunixroot.dev/docs/campus/curso3/b3-1d-qwen35-4b-mix-mtp-informe/) |
| B3.4 | Optimización kernel CUDA `sm_61` `PQ2_0 + Q8_1 __dp4a` (`R=2` + MTP `ncols=2..4`, `Ternary-Bonsai-2-4B`) | \[LOC]\ | ✅ Completado (`tg128 49,29`, `MTP 67,82 dev / 62,87 heldout`) | [`b3_4_pq2_mtp_ncols24/`](b3_4_pq2_mtp_ncols24/README.md) |
| B3.4b | Cirugía zero-training `Qwen4-35B-A3B` → `Qwen4-9B` (256→48 expertos, PLE compacto; v1 → v2 y cierre) + healing Nivel 1 en H100 + benchmarks públicos BF16 (`GPQA Diamond` vs 35B) | \[LOC\] \[CLD\] | ✅ v3 `COHERENT: true` (`base8 10,30`, `≈ 4,6 €`); benchmarks BF16: `GPQA` MC `29,29 %`, CoT `think=high` `21,21 %` `lm-eval` / `28,28 %` `\boxed{}` (vs `86,9 %` 35B), `WikiText` `24,38`, `ARC` `45,05 %` (`~2,1 €` L40S) | [`b3_4_qwen4_9b_surgery/`](b3_4_qwen4_9b_surgery/README.md) · [`bench/`](b3_4_qwen4_9b_surgery/bench/README.md) · [Diseño healing](infra/scaleway-train/HEALING_N1_DESIGN.md) |
| B3.5 | Escalera de ablación `Qwen4` 35B → 20B → 14B / 9B / 7B con LoRAs por dominio (gates preregistrados, Modal + vLLM/SGLang) | \[LOC\] \[CLD\] | ❌ Cerrado en `NO GO` tras Opción A (`1b` `34,32 %`, `0 %` código; `V2` `KL_cod 0,31688` vs umbral `0,31268`; `V3` `0/40` capas fusionables, `max_cos 0,0689`; gasto `$2,85`) | [`b3_5_qwen4_ladder/`](b3_5_qwen4_ladder/README.md) · [Cierre Opción A](b3_5_qwen4_ladder/artifacts/OVERNIGHT_OPTION_A_REPORT.md) · [Modal](infra/modal-train/README.md) |
| B3.6 | Opción B: micro-LLM denso `Qwen/Qwen3.5-4B` FP8 + Multi-LoRA (`r=32`, `attn+GDN+MLP`) destilado desde `Qwen4-35B-A3B` en `1× L4` con GPU Memory Snapshot (`topology-moe-gateway` en producción) | \[LOC\] \[CLD\] | ✅ Completado y en producción (`macro_qa` 6 suites **`66,452 %`**, `96,8 %` del techo `35B`; `2/8` LoRAs + `base`; `1× L4` `--max-loras 4`, `12,69 GiB` KV libre, restore GPU Snapshot `20,54 s` (sonda aislada, 3 LoRAs) y `14,21 s` hasta el primer token en el *smoke test* de producción en frío) | [`b3_6_micro_llm_distill/`](b3_6_micro_llm_distill/README.md) · [Informe](b3_6_micro_llm_distill/STAGE3_FINAL_VERDICT.md) · [Sonda Snapshot](b3_6_micro_llm_distill/artifacts/snapshot_probe_b1.json) |
| B3.8 | Poda de expertos `Gemma 4 26B-A4B` (`128 → 37 / 24`) + KL-healing H100 (`moe_gemma4`) | \[PREP]\ \[CLD]\ | ❌ Cerrado tras Tanda 0 (`1.142 tok/s`, `25,3 GiB`; profesor `PPL 9686`) + `K37 Q4_0` en `llama.cpp` (`wiki 26.226`, `mix 14.485`) | [`b3_8_gemma4_26b_moe_prune/`](b3_8_gemma4_26b_moe_prune/README.md) · [Blueprint](b3_8_gemma4_26b_moe_prune/PRUNING_BLUEPRINT.md) |
| B3.11 | E0a / E0a-32K / E0c: mecanismo de la norma del estado en los híbridos GDN/GDP de `Qwen3-0.6B-Base` (pre-registrados, CPU FP32) | \[LOC]\ | ✅ Completado (`0 €`): M1–M5 y S descartados; huella confirmada en semillas nuevas: con relleno repetitivo `gdp_v2` concentra la norma en la capa 25 (R/N `1,83` vs `0,72`/`0,68`, `2,55×`) y con 3 frases periódicas (12/12 celdas), sin daño medible; control positivo `v1` no reproducible → línea cerrada | [`b3_11_e0a_state_mechanism/`](b3_11_e0a_state_mechanism/README.md) · [Pre-registro E0a](b3_11_e0a_state_mechanism/PREREGISTRATION_E0a.md) · [E0a-32K](b3_11_e0a_state_mechanism/PREREGISTRATION_E0a32.md) · [E0c](b3_11_e0a_state_mechanism/PREREGISTRATION_E0c.md) |
| B3.2 | FP8 vs AWQ + KV-Cache FP8 | \[PREP]\ \[CLD]\ | ⬜ Cloud-3 | [Bloque 3](https://campus.theunixroot.dev/docs/campus/curso1/b3-cuantizacion-pareto/) |

| B3.3 | Speculative decoding | \[PREP]\ \[CLD]\ | ⬜ Cloud-3 | [Bloque 3](https://campus.theunixroot.dev/docs/campus/curso1/b3-cuantizacion-pareto/) |

| B3.4 | Evals de calidad y frontera de Pareto | \[PREP]\ \[CLD]\ | ⬜ Cloud-3 | [Bloque 3](https://campus.theunixroot.dev/docs/campus/curso1/b3-cuantizacion-pareto/) |


#### [Bloque 4: Inferencia distribuida, MoE y redes](https://campus.theunixroot.dev/docs/campus/curso1/b4-paralelismo-moe-nccl/)

| ID | Unidad | Modo | Estado | Práctica |
| :--- | :--- | :---: | :---: | :--- |
| B4.1 | Paralelismo (TP/PP/DP/CP) y NCCL | `[MOB]` | ⬜ | [Bloque 4](https://campus.theunixroot.dev/docs/campus/curso1/b4-paralelismo-moe-nccl/) |
| B4.2 | MoE y Wide Expert Parallelism | `[MOB]` | ⬜ | [Bloque 4](https://campus.theunixroot.dev/docs/campus/curso1/b4-paralelismo-moe-nccl/) |
| B4.3 | PDD, LMCache y routing cache-aware | `[PREP]` `[CLD]` | ⬜ Cloud-4 | [Bloque 4](https://campus.theunixroot.dev/docs/campus/curso1/b4-paralelismo-moe-nccl/) |
| B4.4 | Interconexiones y `nccl-tests` | `[PREP]` ✅ `[CLD]` | 🟡 kit y parser listos (smoke ✅), Cloud-4 pendiente | [`b4_4_nccl_tests/`](b4_4_nccl_tests/README.md) |

#### [Bloque 5: Benchmarking científico y cluster acceptance](https://campus.theunixroot.dev/docs/campus/curso1/b5-cluster-benchmarking/)

| ID | Unidad | Modo | Estado | Práctica |
| :--- | :--- | :---: | :---: | :--- |
| B5.1 | Metodología de benchmarking reproducible | `[MOB]` `[LOC]` | ⬜ | [Bloque 5](https://campus.theunixroot.dev/docs/campus/curso1/b5-cluster-benchmarking/) |
| B5.2 | Cluster acceptance (`dcgmi` + Xid) | `[PREP]` `[CLD]` | ⬜ Cloud-5 | [Bloque 5](https://campus.theunixroot.dev/docs/campus/curso1/b5-cluster-benchmarking/) |
| B5.3 | Entrenamiento con Megatron-LM y MFU | `[PREP]` `[CLD]` | ⬜ Cloud-5 | [Bloque 5](https://campus.theunixroot.dev/docs/campus/curso1/b5-cluster-benchmarking/) |
| B5.4 | K8s, DCGM y cold starts (+ lab `kind` + KWOK + Kueue + simulador DCGM/XID; lab Slurm) | `[MOB]` `[LOC]` | 🟡 labs listos (smoke ✅), sin ejecutar el clúster | [`b5_4_k8s_gpu_lab/`](b5_4_k8s_gpu_lab/README.md) · [`b5_5_slurm_lab/`](b5_5_slurm_lab/README.md) |
| B5.6 | Plataforma ML *self-service*: API + SDK, ciclo de vida de jobs, torchrun elástico, Ray Train, RayJob + Kueue (asignatura A6) | `[LOC]` | 🟡 local ✅ (API, DDP en CPU, Ray Train), RayJob en `kind` sin ejecutar | [`b5_6_ml_platform_lab/`](b5_6_ml_platform_lab/README.md) |

### Curso 2 · Enterprise MLOps & Agentic Platform ([Portal del Curso 2](https://campus.theunixroot.dev/docs/campus/curso2/))

| Chat | Bloque y Unidades | Modo | Portal Campus |
| :--- | :--- | :---: | :--- |
| `CHAT-B1` | **B1 (`B1.1`–`B1.3`) · Databricks Mosaic AI, MLflow 3 y Unity Catalog** | `[MOB]` `[LOC]` `[LAB]` | [Bloque 1 →](https://campus.theunixroot.dev/docs/campus/curso2/b1-databricks-mlflow-uc/) |
| `CHAT-B2` | **B2 (`B2.1`–`B2.3`) · Agentic Evals (`mlflow.genai.evaluate`), RAG Health y OTel/FinOps** | `[MOB]` `[LOC]` | [Bloque 2 →](https://campus.theunixroot.dev/docs/campus/curso2/b2-evals-rag-observabilidad/) |
| `CHAT-B3` | **B3 (`B3.1`–`B3.3`) · Serving K8s (Seldon/Knative), Istio + ArgoCD y Crossplane** | `[MOB]` `[LOC]` | [Bloque 3 →](https://campus.theunixroot.dev/docs/campus/curso2/b3-serving-gitops-crossplane/) |
| `CHAT-B4` | **B4 (`B4.1`–`B4.3`) · SRE SLOs, GameDay Blameless y Multi-Región UE** | `[MOB]` `[LOC]` | [Bloque 4 →](https://campus.theunixroot.dev/docs/campus/curso2/b4-sre-slos-multiregion/) |

### Curso 3 · Edge-AI Sub-2-Bit & Kernels Portables ([Portal del Curso 3](https://campus.theunixroot.dev/docs/campus/curso3/))

Extensión `B3-Edge` (`0 €`, 33 micro-sprints) que construye el repositorio `edge-ternary-lab` y tiende el puente directo desde `LogFit` hacia HPAC/UMA:

| Módulo | Foco principal y entregable (`H0`–`H6`) | Modo | Sprints | Portal Campus |
| :--- | :--- | :---: | :---: | :--- |
| `E0` | Infra `llama.cpp`/PrismML + Termux + telemetría `mWh/token` (`H0`) | `[LOC-PC]` `[LOC-AND]` `[AGENT]` | `4` | [Módulos E0–E1 →](https://campus.theunixroot.dev/docs/campus/curso3/e0-e1-infra-baseline/) |
| `E1` | Baseline `Qwen3.5-2B` vs `Ternary Bonsai 2 2B` + Roofline (`H1`) | `[MOB]` `[LOC-PC]` `[LOC-AND]` | `4` | [Módulos E0–E1 →](https://campus.theunixroot.dev/docs/campus/curso3/e0-e1-infra-baseline/) |
| `E2` | Packing base-3 `TQ1_0`, Hadamard (`FHT`) y `GPTQ` CPU capa a capa (`H2`) | `[MOB]` `[LOC-PC]` `[AGENT]` | `6` | [Módulo E2 →](https://campus.theunixroot.dev/docs/campus/curso3/e2-ptq-hadamard-gptq/) |
| `E3` | Portabilidad a `Gemma 4 E2B` (`< 1 GB`), `GSM8K`/`IFEval` y Pareto (`H3`) · **ejecutado en parte: PTQ N3A-1.5 con resultado negativo** ([resultados](b3_2_gemma4_edge/README.md)) | `[MOB]` `[LOC-PC]` `[LOC-AND]` `[AGENT]` | `5` | [Módulo E3 →](https://campus.theunixroot.dev/docs/campus/curso3/e3-gemma4-evals-pareto/) |
| `E4` | Kernels `GEMV` ternario `__dp4a` (`sm_61`), `FHT 1024` y Vulkan GLSL (`H4`) | `[MOB]` `[LOC-PC]` `[LOC-AND]` `[AGENT]` | `7` | [Módulo E4 →](https://campus.theunixroot.dev/docs/campus/curso3/e4-kernels-cuda-vulkan/) |
| `E5` | API doméstica `< 8 W`, *LogFit-Edge* CPU+GPU, `Logfit` + Dossier UMA (`H5`) | `[MOB]` `[LOC-PC]` `[LOC-AND]` | `4` | [Módulos E5–E6 →](https://campus.theunixroot.dev/docs/campus/curso3/e5-e6-edge-server-logfit-qat/) |
| `E6` | Bonus opcional: QAT mínimo con `STE` + destilación KL en T4 (`H6`) | `[MOB]` `[AGENT]` `[LOC-PC]` | `3` | [Módulos E5–E6 →](https://campus.theunixroot.dev/docs/campus/curso3/e5-e6-edge-server-logfit-qat/) |

### Documentos del temario

Los documentos completos del temario se mantienen en Markdown:

| Documento | Unidad |
| :--- | :--- |
| [Curso 1 · Master Playbook: AI Infrastructure & GPU Systems](https://campus.theunixroot.dev/docs/temario/00-master-playbook/) | Curso 1 (`B1`–`B5`) |
| [Curso 2 · Master Playbook: Agentic Platform MLOps](https://campus.theunixroot.dev/docs/temario/01-agentic-mlops-playbook/) | Curso 2 (`B1`–`B4`) |
| [Tronco común, lo común vs. lo específico y mapa de los tres itinerarios](https://campus.theunixroot.dev/docs/temario/02-tronco-comun-y-itinerarios/) | Base compartida (6 pilares) |
| [Curso 3 · Master Playbook: Edge-AI Sub-2-Bit & Kernels Portables](https://campus.theunixroot.dev/docs/temario/03-edge-ai-ternary-playbook/) | Curso 3 (`E0`–`E6` · `B3-Edge`) |

### Manuales de nivel Máster (Typst → PDF)

Ediciones autocontenidas con infografías vectoriales, temario extendido, ejercicios resueltos y fuentes primarias en la [Biblioteca PDF](https://campus.theunixroot.dev/docs/campus/biblioteca-pdf/):

| Edición | Fuente Typst | PDF Compilado |
| :--- | :--- | :--- |
| **Volumen Máster Unificado** (Tronco Común + Curso 1 + Curso 2 + Curso 3) | [`master_ai_infra_y_mlops.typ`](docs/pdf/master_ai_infra_y_mlops.typ) | [`Master_AI_Infra_y_Agentic_MLOps.pdf`](https://campus.theunixroot.dev/docs/pdf/Master_AI_Infra_y_Agentic_MLOps.pdf) |
| **Curso 1:** AI Infrastructure, GPU Systems & Inference Engines | [`curso1_ai_infra.typ`](docs/pdf/curso1_ai_infra.typ) | [`Curso_1_AI_Infrastructure_GPU.pdf`](https://campus.theunixroot.dev/docs/pdf/Curso_1_AI_Infrastructure_GPU.pdf) |
| **Curso 2:** Enterprise MLOps & Agentic Platform Engineering | [`curso2_agentic_mlops.typ`](docs/pdf/curso2_agentic_mlops.typ) | [`Curso_2_Agentic_Platform_MLOps.pdf`](https://campus.theunixroot.dev/docs/pdf/Curso_2_Agentic_Platform_MLOps.pdf) |
| **Curso 3:** Edge-AI Sub-2-Bit, Kernels Portables & Réplica PrismML | [`curso3_edge_ai.typ`](docs/pdf/curso3_edge_ai.typ) | [`Curso_3_Edge_AI_Sub2Bit_Kernels.pdf`](https://campus.theunixroot.dev/docs/pdf/Curso_3_Edge_AI_Sub2Bit_Kernels.pdf) |
| **Practicum:** Bootcamp de entrevistas (guías de estudio, system design y packaging de carrera) | [`practicum_bootcamp.typ`](docs/pdf/practicum_bootcamp.typ) | [`Practicum_Bootcamp_AI_Infra.pdf`](https://campus.theunixroot.dev/docs/pdf/Practicum_Bootcamp_AI_Infra.pdf) |

## Resultados medidos (GTX 1050)

| Práctica | Resultado principal |
| :--- | :--- |
| B1.1 | `transpose` no copia datos; `contiguous()` 33,4 GB/s (30 % del pico) frente a `clone()` a 91,8 GB/s (82 %) |
| B1.2 | `gemm_smem_tiled` (32×32) 11,7× más rápido que `naive` (281 GFLOP/s; incluye variante `16×16` pendiente de captura); cuBLAS 1627 GFLOP/s; softmax online 1,31× |
| B1.3 | `pin_memory` 2,1× en H2D; paso total 1,01× (domina el cómputo sin fusionar: fusión pendiente en B1.4) |
| B2.1 | Llama-3-8B FP16: 26 peticiones de 8k tokens en L40S, 55 en H100 |
| B3.1b | Hadamard + QAT (`Bonsai-2 PQ2_0`, `493 MiB`): **`70,1 tok/s`** y `PPL 25,48` (`KLD 0,524`) frente al colapso de `TQ1_0` (`PPL 1,93M`); Hadamard KV `q4_0` conserva calidad (`+0,031` PPL) pero `KV F16` es `+30 %` más rápido a `d=4096` en Pascal `sm_61` |
| B3.1c | Gemma 4 E2B `PQ2_0` ternario PTQ (N3A-1.5, `2,62 GiB`): `PPL 71,09` (F16 `38,28`), `KLD 1,106`, `SameTop 56,7 %` frente a `Q4_0` oficial (`PPL 40,84`, `KLD 0,059`, `88,0 %`). Pipeline verificado (identidad `KLD 4e-6`, paridad coseno `0,9999`) pero calidad inutilizable: línea cerrada, ver [`b3_2_gemma4_edge/README.md`](b3_2_gemma4_edge/README.md) |
| B3.1d | `Qwen3.5-4B` precisión mixta PTQ (`imatrix` + `--tensor-type`, `0,99 €`, `1448 MiB`): `KLD 0,438` (`-32,5 %` vs `IQ2_XXS`), `PPL 15,79`, `18,58 tok/s` en `1860 MiB` VRAM (`4/4` prompts); bate en PPL y `KLD dev` a `Ternary-Bonsai-2-4B` (`PPL 20,06`, `KLD 0,470`), mientras Bonsai lidera en tamaño (`1216 MiB`), decode (`32,1 tok/s`) y `KLD heldout` (`0,561` vs `0,621`), ver [`b3_3_qwen35_4b_mix/README.md`](b3_3_qwen35_4b_mix/README.md) |
| B3.4 | Kernel CUDA `sm_61` `PQ2_0 + Q8_1 __dp4a` en `Ternary-Bonsai-2-4B`: Fase 1 (`R=2` en `ncols=1`) lleva `tg128` de `32,10` a **`49,25 tok/s`** (`+53,4 %`, `KLD 0,0`); Fase 2 (MTP `ncols=2..4`, chatroom `0,95 €`) baja registros de `96/128/128` a **`64/95/96`** (`+18,8 %/+25,5 %/+37,7 %` en microbench), elevando `MTP decode` a **`67,82 tok/s`** (`dev`, `+15,9 %` sobre `58,50`) y **`62,87 tok/s`** (`heldout`, `+16,6 %` sobre `53,94`), `KLD <= 2,2e-4`, ver [`b3_4_pq2_mtp_ncols24/README.md`](b3_4_pq2_mtp_ncols24/README.md) |
| B3.5 vs B3.6 (Modal Cloud) | **Poda MoE vs. Destilación Micro-LLM (`2.195` ítems `gen_pack`):** poda `Qwen4-20B K=144 [1b]` cae a **`34,319 %`** (`0,00 %` código; cirugía `V2` `NO GO` a `0 €`, `V3` `0/40` capas fusionables; `$2,85` Modal); **`Qwen/Qwen3.5-4B` (`B1`) + Multi-LoRA `r=32` en `1× L4`** alcanza **`66,452 %`** en 6 suites (`96,8 %` del techo `35B [0]` `68,650 %`, IC95 `[-4,53, +0,19]`) con solo `2/8` LoRAs en producción (`lora_finanzas_sft`, `lora_ciencia`, degradando `NUTRICION` a `base` tras juez `benchmark_v2`), `12,69 GiB` KV libres (`--max-loras 4`) y GPU Memory Snapshot (`15,98 s` cold TTFT en smoke real; `$0,0042`/despertar), ver [`b3_6_micro_llm_distill/README.md`](b3_6_micro_llm_distill/README.md) |
| C3 · Atención lineal (cerrado) | **PR vs GDN vs GDP (`n_h=2`) sobre `Qwen3-0.6B-Base` (40 M tok c/u, `~50,9 €` H100, 6 modelos en [HF](https://huggingface.co/collections/Theunixroot/power-retention-vs-gated-deltanet-qwen3-06b-6b2386083ebb56856eb8ebea)):** híbrido `gdp_hybrid_3to1_v2` (`s=1,5`, estado FP32) lidera PPL `1K–32K` (`12,47` held-out) y las 4 tareas downstream tras rescate `v1→v2` en `32K` (`5/30→19/30`, Fisher `p=0,00048`); `gdn_hybrid_3_1` lidera decode H100 `128K` (`41,4 tok/s`, empate `32K`: `21/30` vs `19/30`); en 2 GB Windows nativo, `gdn_100` llega a `64K` en **`489,3 MiB`** (`5,49 tok/s`) y `gdp_100_v2` en `543,6 MiB` (`4,89 tok/s`, `−2,92` PPL, #1 *State Tracking* `0,2917`). Ver [`artifacts/power_retention_gdp/`](artifacts/power_retention_gdp/README.md) e [Informe Typst](https://campus.theunixroot.dev/docs/campus/curso3/power-retention-vs-gdn-fase1-informe/) |

Detalle, tablas y limitaciones: [`INFORME_RESULTADOS.md`](INFORME_RESULTADOS.md).

## Cómo ejecutar las prácticas

Requisitos: GPU NVIDIA, Python 3.10+ y PyTorch con CUDA. Cada práctica tiene un `run.sh` con `--smoke-test` (< 30 s).

```bash
# Python (B1.1, B1.3, B2.1): venv del repositorio
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install torch numpy huggingface_hub --index-url https://download.pytorch.org/whl/cu126 --extra-index-url https://pypi.org/simple
(cd b1_1_strides && ./run.sh --smoke-test)
(cd b2_1_kv_cache && ./run.sh)

# CUDA C++ y profiling (B1.2, B1.3) en Linux: imagen Docker con nvcc, nsys y ncu
docker build -t ai-infra-study:cuda12.6 --build-arg INSTALL_TORCH=0 .
docker run --rm --gpus all -v "$PWD":/work ai-infra-study:cuda12.6 bash -c "cd b1_2_cuda_gemm && ./run.sh --smoke"
```

Notas: `nsys` en WSL2 no identifica la GPU (usa Nsight Systems nativo de Windows o Linux); las trazas `.nsys-rep` no se versionan
porque embeben las variables de entorno del proceso. Cloud: `--build-arg CUDA_ARCH=sm_90` (H100) o `sm_89` (L4/L40S); apaga la VM
con `sudo shutdown -h +90`.

## Estructura

```
├── docs/campus/           # Campus Virtual web (Tronco Común, Curso 1, Curso 2, Curso 3, Biblioteca PDF, Progreso)
├── docs/temario/          # Temario Markdown (Master Playbooks C1/C2/C3 y Tronco Común)
├── docs/pdf/              # Fuente única del temario en Typst (.typ); PDF y web se generan en el build
├── b1_1_strides/          # B1.1 strides, .contiguous() y baseline clone()
├── b1_2_cuda_gemm/        # B1.2 CUDA C++ (GEMM 32x32/16x16, warp online softmax)
├── b1_3_profiling/        # B1.3 antipatrones y nsys
├── b2_1_kv_cache/         # B2.1 calculadora de KV-cache
├── b2_2_vllm_vs_sglang/   # B2.2 comparativa vLLM vs SGLang + FlashInfer ([PREP])
├── b3_1_hadamard_bonsai/  # B3.1b Hadamard: Qwen3.5-2B vs Ternary-Bonsai-2-2B (Docker + KV A/B/C)
├── b3_2_gemma4_edge/      # B3.1c/E3 Gemma 4 E2B ternario PTQ (N3A-1.5): pipeline, gates y resultado negativo
├── b3_3_qwen35_4b_mix/    # B3.1d Qwen3.5-4B precisión mixta (< 1 EUR) en GTX 1050 2 GB vs Ternary-Bonsai-2-4B
├── b3_4_pq2_mtp_ncols24/  # B3.4 Kernel CUDA sm_61 PQ2_0 + Q8_1 __dp4a para MTP ncols=2..4 en Bonsai-2-4B
├── b3_4_qwen4_9b_surgery/ # B3.4b Cirugía zero-training Qwen4-35B-A3B → Qwen4-9B (v1/v2, cierre) y base del healing N1
├── b3_5_qwen4_ladder/     # B3.5 Escalera MoE Qwen4 35B → 20B (cerrado en NO GO tras Opción A)
├── b3_6_micro_llm_distill/ # B3.6 Opción B Ganadora: destilación Qwen3.5-4B Multi-LoRA en 1× L4 + deploy producción
├── b3_8_gemma4_26b_moe_prune/ # B3.8 Poda MoE Gemma 4 26B-A4B (128 → 37/24), baselines, Tanda 0 H100 y diagnóstico
├── b3_11_e0a_state_mechanism/ # B3.11 E0a: mecanismo de ||S|| en híbridos GDN/GDP (CPU FP32, pre-registrado)
├── infra/modal-train/     # Pasos de pago de B3.5 en Modal (crédito Starter, preflight obligatorio)
├── infra/scaleway-train/  # Terraform de micro-tandas de entrenamiento en Scaleway (nada aplicado) + diseño HEALING_N1

├── artifacts/             # Salidas JSON/CSV/TXT reales generadas por los runners (incl. power_retention_gdp/)
├── tests/                 # Suite unitaria offline (sin GPU)
├── tools/                 # Generador del sitio estático (MkDocs + KaTeX)
├── AGENTS.md              # Guía única para agentes y entornos (Windows/Linux/WSL2/Docker/Termux)
├── INFORME_RESULTADOS.md  # Informe de resultados medidos
├── mkdocs.yml             # Configuración de GitHub Pages (MkDocs Material)
└── Dockerfile             # Entorno CUDA reproducible (local y cloud)
```
