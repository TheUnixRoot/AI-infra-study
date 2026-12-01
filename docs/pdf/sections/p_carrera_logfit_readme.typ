#import "../theme.typ": *

= Borrador de README para `TheUnixRoot/Logfit` (en inglés, listo para copiar)

#quote(block: true)[
  *Antes de publicarlo, rellena o confirma todo lo que está entre `<...>`.* Las cifras de la tabla salen de los ficheros
  `benchmarking/Barnes{Graph,Pipeline,OnePipeline,OneApi}.75step.txt` de tu copia local del TFG (mediana de 5 ejecuciones por
  configuración, formato de línea `CPU threads\GPU\time`). *Confirma la unidad de tiempo, el hardware y que la interpretación
  de las columnas es correcta*; si algo no cuadra, corrígelo o quita la tabla. No añadas cifras que no hayas medido.
]

== LogFit — adaptive CPU+GPU work partitioning on oneTBB, OpenCL and SYCL

LogFit is a C++ library that splits a data-parallel loop between CPU cores and a GPU *at run time*: it measures the throughput of
each device on the chunks it has already processed and sizes the next chunk so that both finish together. It started as my
Bachelor's thesis (\<university, year>) on top of Intel TBB, and I later refactored it into pluggable engines and schedulers to
compare OpenCL (TBB flow graph) and SYCL/oneAPI back-ends on the same workloads.

=== Architecture

```text
  IScheduler  ── StartParallelExecution()
     │  owns
     ├── IEngine   ── getCPUChunk(begin, end) / getGPUChunk(begin, end)
     │               recordCPUTh(chunk, time) / recordGPUTh(chunk, time)
     │               reStart()
     └── IBody     ── OperatorCPU(begin, end) / <GPU operator>
```

#styled-table(
  columns: (0.6fr, 1.9fr, 0.9fr),
  headers: ([Interface], [Implementations], [Responsibility]),
  rows: (
    ([`IEngine`], [`LogFitEngine`, `DynamicEngine`], [Chunk-size policy from measured CPU/GPU throughput]),
    ([`IScheduler`], [`GraphScheduler` (TBB flow graph + `opencl_node`), `PipelineScheduler`, `OnePipelineScheduler`, `OneApiScheduler` (SYCL)], [Drives the iteration space and dispatches chunks to devices]),
    ([`IBody`], [`IGraphBody`, `IPipelineBody`, `IOneApiBody` + per-benchmark bodies], [The actual kernel (CPU and GPU versions)]),
  ),
)

A `SchedulerFactory` wires an engine, a scheduler and a body through templates, so a benchmark can switch back-end without
touching the kernel code. Decoupling these three concerns reduced the cyclomatic complexity of the scheduling code from
`<before>` to `<after>` (measured with `<tool, e.g. lizard>`).

=== Results: Barnes-Hut, 75 time steps

Median of 5 runs per configuration (`<time unit>`; lower is better) on `<CPU model, N cores>` + `<GPU model>`, `<OS, compiler, TBB/oneAPI versions>`.

#styled-table(
  columns: (1.9fr, 0.6fr, 0.9fr, 0.9fr, 0.9fr),
  headers: ([Scheduler (back-end)], [GPU only], [8 CPU threads only], [7 CPU threads + GPU], [8 CPU threads + GPU]),
  rows: (
    ([`GraphScheduler` (OpenCL, `opencl_node`)], [27 248], [63 174], [20 483], [62 158]),
    ([`OneApiScheduler` (SYCL / oneAPI)], [26 886], [62 192], [20 786], [39 354]),
    ([`OnePipelineScheduler`], [26 906], [38 813], [26 821], [39 210]),
    ([`PipelineScheduler`], [30 060], [40 700], [40 413], [40 384]),
  ),
)

==== What the data shows: the host thread that "waits" for the GPU is not free

With *7 CPU threads + GPU* both back-ends get the best time of the table, but adding the *8th CPU thread* destroys the
OpenCL flow-graph version: it falls back to CPU-only performance, i.e. the GPU stops contributing. The SYCL/oneAPI version also
degrades, but keeps part of the GPU's benefit.

The explanation I tested: in the `opencl_node` path the thread that submits work to the GPU *busy-waits* for completion, so it
needs a core of its own; when all cores run CPU chunks it competes with them, and the GPU is starved of work. A runtime whose host
side *waits passively* (blocking on an event, yielding the core) degrades much less under oversubscription. Evidence:
`<per-thread CPU usage during a GPU chunk (top -H / perf) showing ~100 % on the submitting thread>`; fix in practice: reserve one
core for device management (N−1 CPU workers) or use a back-end with passive waits.

This is the same lesson I now apply to GPU servers for ML inference: the CPU thread that feeds the accelerator is part of the
critical path, and an oversubscribed host can make an expensive GPU idle.

=== Build and run

```bash
<cmake configure/build commands and dependencies: oneTBB 2020, OpenCL ICD, oneAPI DPC++ version>
<example command to run Barnes-Hut with a given scheduler and number of CPU threads>
```

=== Where this went next

LogFit was my first contact with heterogeneous scheduling. My current work on AI infrastructure (GPU profiling, KV-cache sizing,
inference serving and cluster operations, with measured results) is at
#link("https://github.com/TheUnixRoot/AI-infra-study")[TheUnixRoot/AI-infra-study]\. `<Optional: link to the portable CUDA/Vulkan kernel work (edge-ternary-lab) once it is public.>`

=== License

`<license>`
