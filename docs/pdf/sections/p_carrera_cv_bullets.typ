#import "../theme.typ": *

= Bullets de CV para Senior AI Infrastructure / ML Platform / GPU SRE (en inglés)

Cómo usarlo: elige *3–4 bullets por experiencia* y sustituye cada `[...]` por *cifras reales* de tu trabajo (si no puedes medirlo,
reescribe el bullet sin número: un dato inventado se cae en la primera pregunta de la entrevista). Fórmula: _verbo de impacto +
qué construiste + con qué tecnología + resultado medible_. Los bullets de la sección C se apoyan en este repositorio: enlaza la
carpeta concreta para que el entrevistador pueda comprobarlo.

== Titular y resumen (elige uno y ajústalo)

#quote(block: true)[
  *Senior Platform / SRE engineer moving into AI infrastructure* — \[N\] years running production Kubernetes and cloud platforms
  (AWS/Azure, IaC, CI/CD, SLOs), with a background in heterogeneous CPU+GPU computing (C++, oneTBB, OpenCL/SYCL) and hands-on GPU
  work: CUDA profiling, LLM serving (vLLM), KV-cache capacity planning and GPU cluster operations (DCGM, Kueue, Slurm).
]

== A. Plataforma y SRE en producción (tu empresa actual)

- Designed and operated \[N\] Kubernetes clusters on \[AWS/Azure\] serving \[N\] services / \[N\] req/s, keeping \[availability SLO, e.g. 99.9 %\]
  with error budgets and on-call runbooks.
- Cut deployment lead time from \[X\] to \[Y\] by building GitOps pipelines (\[ArgoCD/Flux\], \[Terraform/Terragrunt\]) with policy checks.
- Reduced MTTR from \[X\] to \[Y\] min by introducing \[Prometheus/Grafana/alerting\] dashboards, SLO burn-rate alerts and blameless post-mortems.
- Lowered cloud spend by \[X %\] (\[N\] EUR/month) through right-sizing, autoscaling and \[spot/reserved\] capacity.
- Managed secrets and identities at scale (\[Vault/KMS/Workload Identity\]) across \[N\] environments with zero \[incidents/findings\] in \[audit\].

== B. Computación heterogénea C++/GPU (TFG `Logfit`)

- Built LogFit, a C++ library that partitions data-parallel loops between CPU cores and a GPU at run time from measured device
  throughput, with pluggable engines/schedulers for oneTBB flow graph (OpenCL) and SYCL/oneAPI back-ends.
- Diagnosed why the OpenCL flow-graph back-end lost the GPU's contribution under CPU oversubscription in Barnes-Hut (busy-waiting
  host thread) while the SYCL back-end kept \[X %\] of it; documented the N−1 core reservation fix. _(Confirma las cifras con
  `LOGFIT_README_DRAFT.md` antes de usar este bullet.)_
- Refactored the scheduler into decoupled `IEngine` / `IScheduler` / `IBody` interfaces, reducing cyclomatic complexity from \[X\] to \[Y\].

== C. AI infrastructure (portfolio verificable: `TheUnixRoot/AI-infra-study`)

Usa solo lo que hayas hecho de verdad; cada bullet enlaza su evidencia.

- Profiled GPU kernels and PyTorch workloads on a Pascal GPU with Nsight Systems, CUDA C++ (coalescing, tiling, warp shuffles) and
  roofline analysis; all results measured and published (`INFORME_RESULTADOS.md`).
- Built a KV-cache capacity calculator (MHA/GQA/MLA) and used it to size LLM serving replicas against TTFT/TPOT SLOs (`b2_1_kv_cache/`).
- Benchmarked vLLM on \[GPU\] with an automated load suite (`vllm bench serve`, concurrency × shared-prefix matrix) and Prometheus/Grafana
  dashboards: \[X\] output tok/s at \[N\] concurrency with TTFT p95 \[Y\] ms; prefix caching cut TTFT p95 by \[Z %\] (`b2_2_vllm_vs_sglang/`).
  _(Solo cuando hayas ejecutado el kit cloud.)_
- Measured NCCL collectives (AllReduce/AllGather/AllToAll) on \[N\]× \[GPU\] with nccl-tests: \[X\] GB/s busbw with NVLink P2P vs \[Y\] GB/s
  without (`b4_4_nccl_tests/`). _(Solo tras ejecutarlo.)_
- Built a local GPU-cluster lab (kind + KWOK fake GPU nodes + Kueue gang scheduling/preemption + DCGM/XID fault simulator) and an
  auto-remediation controller that cordons and taints nodes on critical XIDs (`b5_4_k8s_gpu_lab/`).
- Practised live troubleshooting with 8 containerised Linux incidents (cgroup OOM, FD exhaustion, DNS, PID 1 signals, inode
  exhaustion, nginx 502/504, deadlocks), each with automated pass/fail checks (`ai_infra_bootcamp/02_linux_fire_drills/`).
- Ran a controlled 3×2 linear-attention ablation on `Qwen3-0.6B-Base` (Power Retention, Gated DeltaNet, Gated DeltaProduct `n_h=2`; 100 % and 3:1 hybrid, 40M tokens each, ~50.9 EUR total on Scaleway H100 with Terraform auto-teardown verified `0/0/0`); published 6 Apache-2.0 models and raw JSON metrics in Hugging Face (`Theunixroot/power-retention-vs-gated-deltanet-qwen3-06b`).
- Root-caused a 32K retrieval collapse in Gated DeltaProduct (`beta_1 > 1` saturation in 29.3 % of activations + BF16 margin erosion) via CPU FP32 causal autopsy, lifting combined 32K Passkey/NIAH from `5/30` to `19/30` (Fisher `p=0.00048`) and leading hybrid PPL (`1K–32K`) and downstream tasks (`beta_scale=1.5`, decoupled `b_proj` LR, FP32 state cache); also isolated `fla-core 0.6.1` chunked `T=1` decode via `nsys` (`357/476` launches) and a `10.7×` Docker/WSL2 orchestration overhead on a 2 GB GTX 1050 (`64K` context in `489–544 MiB` native Windows) (`artifacts/power_retention_gdp/`).

== D. Educación, idiomas y otros

- BSc in \[degree\], \[university\], \[year\] — thesis: heterogeneous CPU+GPU scheduling (LogFit).
- Languages: Spanish (native), English (\[level\]; ready for technical interviews in English).

== Comprobación final antes de enviar

- ☐ Ninguna cifra inventada; cada `[...]` relleno o el bullet reescrito sin número.
- ☐ Los enlaces del portfolio apuntan a carpetas con resultados reales (no a kits sin ejecutar presentados como resultados).
- ☐ Una página; verbos en pasado; tecnologías clave del anuncio (vLLM, Kubernetes, Slurm, NCCL, DCGM) presentes donde sean ciertas.
