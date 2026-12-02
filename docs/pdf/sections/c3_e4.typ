#import "../theme.typ": *
#import "../biblio.typ": lecturas

= Curso 3 · Módulo E4: Kernels Portables CUDA (`sm_61`) y Vulkan Compute (GLSL)

#admonicion("abstract", "Resumen del bloque", [Esta es la versión resumen (micro-sprints de 20 min). Para estudiarlo a fondo, leerlo o escucharlo, ve a la #web-link("docs/campus/curso3/e4-kernels-cuda-vulkan-extendido.md")[Curso 3 · E4 · Edición extendida].])


#pill("[MOB]") #pill("[LOC-PC] nvcc + nsys + glslc", col: teal) #pill("[LOC-AND] Vulkan Zero-Copy", col: amber) #pill("[AGENT]", col: purple)

*Objetivo (`H4`):* Pasar de usuario de motores a *ingeniero de kernels portables*, implementando `GEMV` ternario `g128` y `FHT 1024` primero en CUDA Pascal (`sm_61` con *`__dp4a`*) y después en *Vulkan Compute (GLSL/SPIR-V)* ejecutando exactamente el mismo shader en la GTX 1050 y en la GPU Adreno/Mali de tu móvil.

*Mapa del módulo:* CUDA Pascal `sm_61` (B1.2: `blockIdx`, `threadIdx`, `__shared__`, warp de 32 + `__shfl_down_sync` + `__dp4a`) $arrow.l.r$ mapeo 1-a-1 con Vulkan Compute GLSL/SPIR-V (`gl_WorkGroupID`, `gl_LocalInvocationID`, `shared`, `GL_KHR_shader_subgroup_arithmetic`) $arrow.r$ en PC, GTX 1050 por PCIe (`> 65–75 %` de `112 GB/s`, \~73–84 GB/s); en el móvil, Adreno/Mali con memoria unificada `HOST_VISIBLE | DEVICE_LOCAL` (_zero-copy_) $arrow.r$ candidato a PR en `ggml-vulkan` (`llama.cpp`): `FHT 1024` / `TQ1_0` / `TQ2_0`.

#block-banner(
  "E4",
  "GEMV Ternario `__dp4a` (`sm_61`), Fast Hadamard 1024 y Compute Shaders Vulkan",
  "Extensión B3-Edge + Puente HPAC/UMA: de CUDA Pascal a Vulkan portátil (GTX 1050 + Android)",
  "7 sprints de 20m (H4)",
)[
  Escribe los *kernels* críticos de inferencia desde cero: primero en CUDA `sm_61` aprovechando la instrucción entera *`__dp4a`* de Pascal y optimizando con `nsys` hasta superar el `65–75%` de los `112 GB/s`; después en *Vulkan Compute (GLSL/SPIR-V)* ejecutándose sin cambios en PC y móvil *zero-copy*.
]

#infografia(
  "Aceleración __dp4a en Pascal sm_61 y Portabilidad Zero-Copy en Vulkan Compute",
  "Arriba: reducción de presión ALU mediante 32 llamadas __dp4a por bloque de 128 pesos. Abajo: eliminación de copias PCIe H2D/D2H en memoria unificada móvil.",
  height: 188pt,
)[
  // Arriba: Kernel __dp4a
  #place(dx: 8pt, dy: 4pt, text(fill: navy, weight: "bold", size: 8pt)[Kernel GEMV Ternario g128 por Warp (1 Warp = 32 hilos = 1 Fila · 4 pesos/hilo)])
  #diag-node(8pt, 18pt, 108pt, 46pt, "1. Carga Vectorizada", sub: "TQ2_0 coalescente\nuint32 / uint4 (128-bit)\n>65–75% de 112 GB/s", fill: bg-light, col: slate)
  #arrow-r(116pt, 41pt, 130pt, col: slate)
  #diag-node(130pt, 18pt, 114pt, 46pt, "2. Unpack Branchless", sub: "{0,1,2} -> {-1,0,+1}\nEmpaquetado int8x4\nActivación x en Q8_1", fill: bg-teal, col: teal)
  #arrow-r(244pt, 41pt, 258pt, col: teal)
  #diag-node(258pt, 18pt, 106pt, 46pt, "3. 32x __dp4a (1 ciclo)", sub: "acc_i32 += dp4a(w,x)\n1 FMA (sw * sx) final\npor bloque de 128", fill: bg-navy, col: navy)
  #arrow-r(364pt, 41pt, 378pt, col: navy)
  #diag-node(378pt, 18pt, 90pt, 46pt, "4. Reducción Warp", sub: "__shfl_down_sync\n(CUDA) o subgroupAdd\n(Vulkan GLSL)", fill: bg-purple, col: purple)

  #place(dx: 8pt, dy: 74pt, line(length: 460pt, stroke: 0.5pt + border-gray))

  // Abajo: FHT 1024 y Zero-copy
  #place(dx: 8pt, dy: 80pt, text(fill: navy, weight: "bold", size: 8pt)[FHT 1024 Híbrida y Arquitectura de Memoria PC (PCIe) vs Móvil (Unificada)])
  #diag-node(8pt, 96pt, 146pt, 82pt, "FHT 1024 (10 Etapas Mariposa)", sub: "• Etapas 1–5: registros / warp\n  (subgroupShuffleXor en GLSL)\n• Etapas 6–10: shared sdata[1024]\n  sin bank conflicts\n• Compatible subgroup 32 / 64", fill: bg-amber, col: amber)
  #diag-node(162pt, 96pt, 146pt, 82pt, "PC Discreto (GTX 1050)", sub: "CPU RAM <-- PCIe 3.0 --> VRAM\nCopiar activaciones cuesta us.\nConviene mantener todo el\nmodelo residente en 2 GB VRAM.", fill: bg-light, col: slate)
  #diag-node(316pt, 96pt, 152pt, 82pt, "Móvil ARM + Adreno/Mali", sub: "Vulkan HOST_VISIBLE |\nDEVICE_LOCAL (Zero-Copy!)\nCPU NEON y GPU comparten\npáginas físicas -> ideal para\nscheduler híbrido LogFit-Edge.", fill: bg-teal, col: teal)
]

== Equivalencias CUDA `sm_61` $arrow.r.l$ Vulkan Compute (GLSL)

#styled-table(
  columns: (1.2fr, 1.4fr, 1.8fr),
  headers: ("Concepto", "CUDA C++ (B1.2 / sm_61)", "Vulkan Compute (GLSL 4.60 / SPIR-V)"),
  rows: (
    ([*Workgroup / Block ID*], [`blockIdx.{x,y,z}`], [`gl_WorkGroupID.{x,y,z}`]),
    ([*Local Thread ID*], [`threadIdx.{x,y,z}`], [`gl_LocalInvocationID.{x,y,z}`]),
    ([*Shared Memory*], [`__shared__ float sdata[N];`], [`shared float sdata[N];`]),
    ([*Barrera de Bloque*], [`__syncthreads();`], [`barrier();` (+ `memoryBarrierShared();`)]),
    ([*Warp / Subgroup Ops*], [`__shfl_down_sync` (`32` hilos)], [`subgroupAdd` / `subgroupShuffleDown` (`gl_SubgroupSize` 32/64)]),
  ),
)

== Sprints E4.1–E4.7 (`Hito H4`)

#unit-header(
  "E4",
  "Kernels GEMV Ternario y FHT en CUDA sm_61 y Vulkan GLSL",
  "[MOB] 1s + [LOC-PC] 4s + [AGENT] 1s + [LOC-AND] 1s",
  "B1.2, E3",
  "E5, PR llama.cpp",
  "GTX 1050 (nvcc/nsys/glslc) + Android Vulkan",
  "gemv_tq2_0_dp4a > 65-75% de 112 GB/s; mismos shaders .spv en GTX 1050 y móvil.",
)

#practica-box(title: "Ruta de Implementación E4.1–E4.7")[
  1. *E4.1 `[MOB]`:* Consolidar la tabla CUDA $arrow.r.l$ Vulkan y manejo dinámico de `gl_SubgroupSize` (`32` NVIDIA/Adreno vs `64` Mali/AMD).
  2. *E4.2–E4.3 `[LOC-PC]`:* Escribir `kernels/cuda_sm61/gemv_ternary.cu` (`gemv_tq2_0_dp4a` para $2048 times 2048$ y $6144 times 2048$, error `< 1e-2`): *1 warp (32 hilos) calcula 1 fila de $W$* (4 pesos/hilo en bloques de `128`), con cargas coalescentes de 32/64 bits, desempaquetado _branchless_ de 2 bits `{0->-1, 1->0, 2->+1}` a `int8x4`, `__dp4a` contra activaciones `Q8_1` (`int8` + escala FP16) y reducción `__shfl_down_sync`; perfilar con `nsys` y vectorizar cargas (`uint4`) superando `65–75%` del pico (`~73–84 GB/s`).
  3. *E4.4 `[LOC-PC]`:* Implementar `kernels/cuda_sm61/fht.cu` (`512`/`1024`) combinando shuffles intra-warp y *shared memory* sin conflictos de banco (para $N = 1024$: 5 etapas iniciales en registros/_warp shuffles_ + 5 etapas finales en SMEM).
  4. *E4.5–E4.6 `[AGENT]`+`[LOC-PC]`+`[LOC-AND]`:* Portar a `gemv_ternary.comp` y `fht_1024.comp` (compilados con `glslc`), validar en `bench_kernels.cpp` sobre GTX 1050 y correr idéntico SPIR-V en móvil *zero-copy* midiendo `GB/s` y `mWh/op` frente a NEON.
  5. *E4.7 `[LOC-PC]`:* Revisar *issues* de `ggml-vulkan` en `llama.cpp` (FHT 1024 o `TQ1_0`/`TQ2_0`) e integrar tu shader en rama local como candidato a PR público.
]

#ejercicio-box[
  *Ejercicio E4-A (`__dp4a` en Pascal):* Diseña el ciclo de 128 pesos `TQ2_0` contra activaciones `Q8_1` (`int8` + escala $s_x$) usando `__dp4a(a, b, c)` y calcula cuántas instrucciones flotantes ahorras por bloque.

  *Ejercicio E4-B (*Zero-Copy* Móvil y `LogFit`):* Explica cómo el mapeo persistente `HOST_VISIBLE | DEVICE_LOCAL` en Vulkan habilita un *scheduler* híbrido CPU+GPU sin copias PCIe, conectando con `TheUnixRoot/Logfit`.
]

#solucion-box[
  - *Sol. E4-A:* (1) Cada hilo del warp carga 1 byte `TQ2_0` (4 pesos de 2 bits), extrae los 4 signos $\{-1, 0, +1\}$ sin ramas (`(packed >> shift) & 3` menos `1`) y los empaqueta como `int8x4` en un único `int32` (`w_i8x4`, vía `__byte_perm` o máscaras/shifts); (2) carga los 4 `int8` correspondientes de la activación `Q8_1` en otro `int32` (`x_i8x4`); (3) ejecuta 1 sola `__dp4a(w_i8x4, x_i8x4, acc_i32)` por cada 4 elementos (*32 llamadas* para el bloque de 128); (4) al cerrar el bloque convierte `acc_i32` a `float` una única vez: `sum_f += float(acc_i32) * (sw * sx)`. Frente a convertir 128 pesos + 128 activaciones a FP32 y hacer 128 FMAs (`~256+` conversiones + `128` FMA), son `32` `__dp4a` + `2` FMAs de escala (*\~8x–10x menos presión de ALU/registros*), de modo que el kernel queda limitado solo por los `112 GB/s` de GDDR5.
  - *Sol. E4-B:* En PCIe discreto, descargar un operador pequeño (p. ej. _router_ MoE o _embeddings_ dispersos) a CPU exige `D2H` + sincronización + `H2D`, devorando el ahorro. En memoria unificada móvil con mapeo persistente Vulkan (`vkMapMemory` sobre un _heap_ `HOST_VISIBLE | DEVICE_LOCAL`) basta una barrera de coherencia/caché, sin copiar bytes. Sin bus PCIe de por medio, CPU ARM NEON y GPU Vulkan ven el mismo búfer físico: CPU ejecuta *embeddings* / PLE o *router* mientras Vulkan lanza GEMV ternario denso sin copias H2D/D2H, replicando el reparto adaptativo de `LogFit` (`oneTBB`) en silicio móvil moderno: el _scheduler_ puede asignar _embeddings_/PLE, muestreo de _logits_ o _prefill_ corto a CPU NEON mientras `ggml-vulkan` ejecuta las capas densas.
]

#fuentes-box[
  1. NVIDIA CUDA Math API (`__dp4a`): `https://docs.nvidia.com/cuda/cuda-math-api/`
  2. Khronos GLSL Subgroup Extensions (`GL_KHR_shader_subgroup`): `https://github.com/KhronosGroup/GLSL`
  3. `llama.cpp` `ggml-vulkan`: `https://github.com/ggml-org/llama.cpp/tree/master/ggml/src/ggml-vulkan`
]

#lecturas("roofline", "pmpp", "llmc")
