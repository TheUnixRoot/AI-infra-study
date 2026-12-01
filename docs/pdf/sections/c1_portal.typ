#import "../theme.typ": *

= Curso 1 · Del Silicio CUDA a Clústeres Multi-GPU

#pill("Curso 1 · Itinerario AI Infrastructure & GPU Systems")

5 bloques y 20 unidades didácticas (`B1.1`–`B5.4`) para dominar memoria GPU, kernels CUDA/Triton, motores vLLM/SGLang/TensorRT-LLM, cuantización FP8, MoE/NCCL y benchmarking reproducible de clústeres.

#admonicion("abstract", [Dentro del Máster: Módulo 2 · Especialidad A])[
  Asignaturas *A1* Programación GPU · *A2* Motores de serving · *A3* Cuantización · *A4* Distribuido y NCCL · *A5* Operación de clústeres GPU · *A6* Plataforma ML _self-service_ y multi-tenancy. B1.1/B1.3 y B2.1 se imparten en el *Tronco Común* (TC1, TC2), y B3.4/B5.1 en *TC3*. Las fichas de repaso del Bootcamp (guías 01–04, 07 y 08) y los labs (vLLM, `nccl-tests`, K8s GPU, Slurm, plataforma ML) son prácticas de este curso, no contenido aparte.

  Mapa completo, fuente canónica de cada tema y orden de estudio en el #web-link("docs/temario/04-plan-de-estudios-master.md")[Plan de Estudios (Máster)].
]

== Grafo de Dependencias y Proyectos del Curso 1

#infografia(
  "Grafo de dependencias del Curso 1",
  "Los cinco bloques se encadenan B1 -> B5; el Proyecto A se apoya en B2 y B3, y el Proyecto B cierra B5.",
  height: 120pt,
)[
  #diag-node(4pt, 8pt, 84pt, 44pt, "Bloque 1", sub: "GPU, Strides,\nCUDA y nsys", fill: bg-navy, col: navy)
  #arrow-r(88pt, 30pt, 100pt)
  #diag-node(100pt, 8pt, 84pt, 44pt, "Bloque 2", sub: "KV-Cache, vLLM,\nSGLang y PDD", fill: bg-teal, col: teal)
  #arrow-r(184pt, 30pt, 196pt)
  #diag-node(196pt, 8pt, 84pt, 44pt, "Bloque 3", sub: "FP8, AWQ, TRT-LLM\ny SpecDecode", fill: bg-amber, col: amber)
  #arrow-r(280pt, 30pt, 292pt)
  #diag-node(292pt, 8pt, 84pt, 44pt, "Bloque 4", sub: "TP/PP/DP,\nMoE y NCCL", fill: bg-purple, col: purple)
  #arrow-r(376pt, 30pt, 388pt)
  #diag-node(388pt, 8pt, 84pt, 44pt, "Bloque 5", sub: "K8s GPU/MIG, MFU\ny DCGM Burn-in", fill: bg-red, col: crimson)
  #arrow-d(190pt, 52pt, 72pt, col: teal)
  #diag-node(100pt, 72pt, 180pt, 38pt, "Proyecto A", sub: "agentic-inference-opt-lab (B2 + B3)", fill: bg-light, col: slate)
  #arrow-d(430pt, 52pt, 72pt, col: crimson)
  #diag-node(320pt, 72pt, 152pt, 38pt, "Proyecto B", sub: "gpu-cluster-acceptance-profiler (B5)", fill: bg-light, col: slate)
]

== Tabla de Hardware Local vs. Cloud (`[LOC]` vs. `[PREP]` → `[CLD]`)

#styled-table(
  columns: (1.3fr, 1.2fr, 0.9fr, 0.6fr, 2fr),
  headers: ([Entorno], [GPU], [Arquitectura], [VRAM], [Qué unidades ejecuta]),
  rows: (
    ([*Portátil Local (`[LOC]`)*], [NVIDIA GeForce GTX 1050], [Pascal `sm_61`], [*2 GB*], [`B1.1`, `B1.2`, `B1.3`, `B2.1`, `B5.1`, simuladores/calculadoras]),
    ([*Cloud L4 (`[CLD]`)*], [NVIDIA L4], [Ada `sm_89`], [24 GB], [`B1.4` (`torch.compile` + Triton + `ncu`)]),
    ([*Cloud L40S (`[CLD]`)*], [NVIDIA L40S], [Ada `sm_89`], [48 GB], [`B2.2`, `B2.4`, `B3.x` (FP8 nativo en nodo único)]),
    ([*Cloud H100 (`[CLD]`)*], [NVIDIA H100 (1x / 2x–8x)], [Hopper `sm_90`], [80 GB], [`B3.x`, `B4.3`, `B4.4`, `B5.2`, `B5.3` (NVLink, multi-GPU)]),
  ),
)

== Módulos del Curso 1

#styled-table(
  columns: (0.8fr, 2.6fr, 1.3fr, 1fr),
  headers: ([Bloque], [Unidades], [Estado en Repo], [Módulo]),
  rows: (
    ([*Bloque 1*], [`B1.1` Strides · `B1.2` CUDA C++ · `B1.3` `nsys`/`perf` · `B1.4` Triton/`ncu`], [✅ Local `B1.1`–`B1.3`], [#web-link("docs/campus/curso1/b1-arquitectura-cuda.md")[Abrir Bloque 1 →]]),
    ([*Bloque 2*], [`B2.1` KV-Cache · `B2.2` vLLM vs SGLang · `B2.3` TRT-LLM/Dynamo · `B2.4` Agentes], [✅ `B2.1` / 🟡 `B2.2 [PREP]`], [#web-link("docs/campus/curso1/b2-motores-kv-cache.md")[Abrir Bloque 2 →]]),
    ([*Bloque 3*], [`B3.1` Cuantización · `B3.2` FP8 vs AWQ · `B3.3` SpecDecode · `B3.4` Evals Pareto], [⬜ `[PREP]` / `[CLD]`], [#web-link("docs/campus/curso1/b3-cuantizacion-pareto.md")[Abrir Bloque 3 →]]),
    ([*Bloque 4*], [`B4.1` TP/PP/DP · `B4.2` MoE/EP · `B4.3` PDD/LMCache · `B4.4` `nccl-tests`], [⬜ `[MOB]` / 🟡 `B4.4` kit `[PREP]`], [#web-link("docs/campus/curso1/b4-paralelismo-moe-nccl.md")[Abrir Bloque 4 →]]),
    ([*Bloque 5*], [`B5.1` Benchmarking · `B5.2` DCGM/Xid · `B5.3` Megatron/MFU · `B5.4` K8s/MIG (+ `B5.6` plataforma ML)], [⬜ `[LOC]` / `[CLD]` · 🟡 labs `B5.4`–`B5.6`], [#web-link("docs/campus/curso1/b5-cluster-benchmarking.md")[Abrir Bloque 5 →]]),
  ),
)

- *Manual PDF del Curso 1:* #web-link("docs/pdf/Curso_1_AI_Infrastructure_GPU.pdf")[Descargar `Curso_1_AI_Infrastructure_GPU.pdf`]
- *Playbook maestro original:* #web-link("docs/temario/00-master-playbook.md")[Leer el Playbook Maestro del Curso 1]
- *Resultados medidos reales:* #repo-link("INFORME_RESULTADOS.md")[Ver `INFORME_RESULTADOS.md`]
