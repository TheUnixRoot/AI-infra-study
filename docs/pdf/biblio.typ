// =============================================================================
// biblio.typ - Bibliografía canónica del máster (fuente única).
// La usa la sección 00_bibliografia.typ (catálogo completo) y `#lecturas(...)` dentro de cada unidad.
// Verificación: título, autores, año y licencia comprobados en la página canónica (arXiv abs, editorial o
// web oficial) el 2026-12-02. `local` = copia en biblio/papers/ (solo licencias CC que permiten
// redistribuir; el resto se enlaza). Para añadir una entrada: añádela aquí y cítala con #lecturas("clave").
// =============================================================================
#import "theme.typ": *

#let unidades = (
  c1b1: ("C1 · B1 GPU y roofline", "docs/campus/curso1/b1-arquitectura-cuda.md"),
  c1b2: ("C1 · B2 Serving y KV-cache", "docs/campus/curso1/b2-motores-kv-cache.md"),
  c1b3: ("C1 · B3 Cuantización", "docs/campus/curso1/b3-cuantizacion-pareto.md"),
  c1b4: ("C1 · B4 Paralelismo y MoE", "docs/campus/curso1/b4-paralelismo-moe-nccl.md"),
  c1b5: ("C1 · B5 Clústeres", "docs/campus/curso1/b5-cluster-benchmarking.md"),
  c3e2: ("C3 · E2 PTQ, Hadamard y GPTQ", "docs/campus/curso3/e2-ptq-hadamard-gptq.md"),
  c3e3: ("C3 · E3 Gemma 4 y Pareto", "docs/campus/curso3/e3-gemma4-evals-pareto.md"),
  c3e4: ("C3 · E4 Kernels CUDA y Vulkan", "docs/campus/curso3/e4-kernels-cuda-vulkan.md"),
  g01: ("Guía 01 · LLM serving", "ai_infra_bootcamp/00_study_guides_mobile/01_llm_serving_internals.md"),
  g02: ("Guía 02 · Distribuido y NCCL", "ai_infra_bootcamp/00_study_guides_mobile/02_distributed_and_nccl.md"),
  g06: ("Guía 06 · Cifras", "ai_infra_bootcamp/00_study_guides_mobile/06_interview_cheat_numbers.md"),
)

#let biblio = (
  // ---------------------------------------------------------------- A · Cómo funciona un LLM por dentro
  udl: (bloque: "A", cita: [Simon J. D. Prince (2023). _Understanding Deep Learning_. MIT Press.],
    url: "https://udlbook.github.io/udlbook/", local: none, licencia: "PDF gratuito del autor (CC BY-NC-ND 4.0)",
    por: [Pérdidas, paisajes de optimización, autoatención y normalización con rigor matemático.], en: ("c1b1", "c1b2")),
  circuits: (bloque: "A", cita: [N. Elhage et al. (2021). _A Mathematical Framework for Transformer Circuits_. Transformer Circuits Thread (Anthropic).],
    url: "https://transformer-circuits.pub/2021/framework/index.html", local: none, licencia: "HTML libre",
    por: [El Transformer como _residual stream_ donde atención y MLP leen y escriben subespacios: explica los _outliers_ por canal y por qué cuantizar sin rotar destruye el modelo.], en: ("c1b3", "c3e2")),
  llmc: (bloque: "A", cita: [Andrej Karpathy. _llm.c_ (`train_gpt2.c`). GitHub, licencia MIT.],
    url: "https://github.com/karpathy/llm.c", local: none, licencia: "MIT (código)",
    por: [Forward, backward y AdamW de GPT-2 en C puro: quita la "magia" del framework.], en: ("c1b1", "c3e4")),
  // ---------------------------------------------------------------- B · Cuantización y compresión
  gersho: (bloque: "B", cita: [A. Gersho, R. M. Gray (1992). _Vector Quantization and Signal Compression_. Kluwer/Springer.],
    url: "https://link.springer.com/book/10.1007/978-1-4615-3626-0", local: none, licencia: "Libro con copyright",
    por: [Lloyd-Max, retículas y por qué cuantizar coordenadas sueltas pierde frente a rotar antes de redondear.], en: ("c1b3", "c3e2")),
  obs: (bloque: "B", cita: [B. Hassibi, D. G. Stork (1992). _Second order derivatives for network pruning: Optimal Brain Surgeon_. NIPS 5.],
    url: "https://papers.nips.cc/paper/1992/hash/303ed4c69846ab36c2904d3ba8573050-Abstract.html", local: none, licencia: "Actas NeurIPS (lectura libre)",
    por: [Origen de la corrección con el Hessiano inverso que reutiliza GPTQ.], en: ("c3e2",)),
  llmint8: (bloque: "B", cita: [T. Dettmers, M. Lewis, Y. Belkada, L. Zettlemoyer (2022). _LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale_. NeurIPS 2022.],
    url: "https://arxiv.org/abs/2208.07339", local: "biblio/papers/2022_dettmers_llm_int8.pdf", licencia: "CC BY 4.0",
    por: [Descubre los _outliers_ emergentes en las activaciones de los Transformers.], en: ("c1b3", "c3e2")),
  gptq: (bloque: "B", cita: [E. Frantar, S. Ashkboos, T. Hoefler, D. Alistarh (2023). _GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers_. ICLR 2023.],
    url: "https://arxiv.org/abs/2210.17323", local: "biblio/papers/2022_frantar_gptq.pdf", licencia: "CC BY 4.0",
    por: [Optimal Brain Surgeon por bloques con Cholesky, a escala de LLM.], en: ("c1b3", "c3e2")),
  quip: (bloque: "B", cita: [J. Chee, Y. Cai, V. Kuleshov, C. De Sa (2023). _QuIP: 2-Bit Quantization of Large Language Models With Guarantees_. arXiv.],
    url: "https://arxiv.org/abs/2307.13304", local: none, licencia: "Licencia arXiv (solo enlace)",
    por: [Procesamiento de incoherencia: pesos casi gaussianos antes de cuantizar.], en: ("c3e2",)),
  quipsharp: (bloque: "B", cita: [A. Tseng, J. Chee, Q. Sun, V. Kuleshov, C. De Sa (2024). _QuIP\#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks_. ICML 2024.],
    url: "https://arxiv.org/abs/2402.04396", local: "biblio/papers/2024_tseng_quip_sharp.pdf", licencia: "CC BY 4.0",
    por: [Rotaciones Hadamard y _codebooks_ en retícula E8: la base del pipeline Hadamard del curso.], en: ("c1b3", "c3e2")),
  quarot: (bloque: "B", cita: [S. Ashkboos et al. (2024). _QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs_. arXiv.],
    url: "https://arxiv.org/abs/2404.00456", local: none, licencia: "Licencia arXiv (solo enlace)",
    por: [Invariancia computacional: plegar rotaciones ortogonales en RMSNorm y pesos sin cambiar la función.], en: ("c1b3", "c3e2")),
  spinquant: (bloque: "B", cita: [Z. Liu et al. (2024). _SpinQuant: LLM quantization with learned rotations_. ICLR 2025.],
    url: "https://arxiv.org/abs/2405.16406", local: none, licencia: "Licencia arXiv (solo enlace)",
    por: [Rotaciones aprendidas en vez de Hadamard aleatoria.], en: ("c3e2",)),
  precision: (bloque: "B", cita: [T. Kumar et al. (2024). _Scaling Laws for Precision_. arXiv.],
    url: "https://arxiv.org/abs/2411.04330", local: "biblio/papers/2024_kumar_scaling_laws_for_precision.pdf", licencia: "CC BY 4.0",
    por: [Cuántos bits por parámetro compensan en entrenamiento y post-entrenamiento: explica el resultado negativo del PTQ ternario de E3.], en: ("c1b3", "c3e3")),
  bitnet: (bloque: "B", cita: [S. Ma et al. (2024). _The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits_. arXiv.],
    url: "https://arxiv.org/abs/2402.17764", local: none, licencia: "Licencia arXiv (solo enlace)",
    por: [BitNet b1.58: redes ternarias entrenadas desde cero.], en: ("c3e3",)),
  efficientqat: (bloque: "B", cita: [M. Chen et al. (2024). _EfficientQAT: Efficient Quantization-Aware Training for Large Language Models_. ACL 2025.],
    url: "https://arxiv.org/abs/2407.11062", local: "biblio/papers/2024_chen_efficientqat.pdf", licencia: "CC BY 4.0",
    por: [Cómo se recupera calidad con QAT a pocos bits: el camino que faltó en E3.], en: ("c3e3",)),
  awq: (bloque: "B", cita: [J. Lin et al. (2023). _AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration_. MLSys 2024.],
    url: "https://arxiv.org/abs/2306.00978", local: none, licencia: "Licencia arXiv (solo enlace)",
    por: [Escalado de canales salientes: la referencia W4A16 que sirven vLLM y TensorRT-LLM.], en: ("c1b3",)),
  smoothquant: (bloque: "B", cita: [G. Xiao et al. (2023). _SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models_. ICML 2023.],
    url: "https://arxiv.org/abs/2211.10438", local: "biblio/papers/2022_xiao_smoothquant.pdf", licencia: "CC BY 4.0",
    por: [Migra los _outliers_ de activaciones a los pesos para W8A8.], en: ("c1b3",)),
  fp8: (bloque: "B", cita: [P. Micikevicius et al. (2022). _FP8 Formats for Deep Learning_. arXiv.],
    url: "https://arxiv.org/abs/2209.05433", local: "biblio/papers/2022_micikevicius_fp8_formats.pdf", licencia: "CC BY 4.0",
    por: [Define E4M3 y E5M2, los FP8 de Hopper y Ada.], en: ("c1b3",)),
  // ---------------------------------------------------------------- C · Hardware y presupuesto físico
  roofline: (bloque: "C", cita: [S. Williams, A. Waterman, D. Patterson (2009). _Roofline: an insightful visual performance model for multicore architectures_. Communications of the ACM 52(4).],
    url: "https://doi.org/10.1145/1498765.1498785", local: none, licencia: "ACM (informe técnico UCB/EECS-2008-134 de acceso libre)",
    por: [Toda la física de la inferencia local: por qué el _decode_ es de ancho de banda.], en: ("c1b1", "c3e4", "g06")),
  scalingbook: (bloque: "C", cita: [J. Austin et al. (2025). _How to Scale Your Model: A Systems View of LLMs on TPUs_. Google DeepMind (libro online).],
    url: "https://jax-ml.github.io/scaling-book/", local: none, licencia: "HTML libre",
    por: [Cuentas de servilleta de bytes, FLOPs, activaciones y tiempo para cualquier Transformer.], en: ("c1b2", "c1b4", "g06")),
  pmpp: (bloque: "C", cita: [W. Hwu, D. Kirk, I. El Hajj (2022). _Programming Massively Parallel Processors_, 4.ª ed. Morgan Kaufmann.],
    url: "https://shop.elsevier.com/books/programming-massively-parallel-processors/kirk/978-0-323-91231-0", local: none, licencia: "Libro con copyright",
    por: [Jerarquía de memoria, warps y aritmética de baja precisión en CUDA.], en: ("c1b1", "c3e4")),
  caqa: (bloque: "C", cita: [J. L. Hennessy, D. A. Patterson (2017). _Computer Architecture: A Quantitative Approach_, 6.ª ed. Morgan Kaufmann.],
    url: "https://shop.elsevier.com/books/computer-architecture/hennessy/978-0-12-811905-1", local: none, licencia: "Libro con copyright",
    por: [Jerarquía de memoria y razonamiento cuantitativo de arquitectura.], en: ("c1b1",)),
  // ---------------------------------------------------------------- D · Serving de LLM
  attention: (bloque: "D", cita: [A. Vaswani et al. (2017). _Attention Is All You Need_. NeurIPS 2017.],
    url: "https://arxiv.org/abs/1706.03762", local: none, licencia: "Licencia arXiv (solo enlace)",
    por: [El bloque de atención cuyo KV-cache y cómputo gobiernan todo el serving.], en: ("c1b2", "g01")),
  flash: (bloque: "D", cita: [T. Dao et al. (2022). _FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness_. NeurIPS 2022.],
    url: "https://arxiv.org/abs/2205.14135", local: none, licencia: "Licencia arXiv (solo enlace)",
    por: [Atención consciente de la jerarquía HBM/SRAM: el roofline aplicado a un kernel.], en: ("c1b1", "c1b2")),
  flash2: (bloque: "D", cita: [T. Dao (2023). _FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning_. arXiv.],
    url: "https://arxiv.org/abs/2307.08691", local: none, licencia: "Licencia arXiv (solo enlace)",
    por: [Reparto de trabajo entre bloques y warps.], en: ("c1b2",)),
  flash3: (bloque: "D", cita: [J. Shah et al. (2024). _FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision_. arXiv.],
    url: "https://arxiv.org/abs/2407.08608", local: "biblio/papers/2024_shah_flashattention3.pdf", licencia: "CC BY 4.0",
    por: [Especialización de warps en Hopper y atención FP8.], en: ("c1b2", "c1b3")),
  paged: (bloque: "D", cita: [W. Kwon et al. (2023). _Efficient Memory Management for Large Language Model Serving with PagedAttention_. SOSP 2023.],
    url: "https://arxiv.org/abs/2309.06180", local: "biblio/papers/2023_kwon_pagedattention_vllm.pdf", licencia: "CC BY 4.0",
    por: [El KV-cache paginado de vLLM: fragmentación y gestión por bloques.], en: ("c1b2", "g01")),
  orca: (bloque: "D", cita: [G.-I. Yu et al. (2022). _Orca: A Distributed Serving System for Transformer-Based Generative Models_. OSDI 2022.],
    url: "https://www.usenix.org/conference/osdi22/presentation/yu", local: none, licencia: "USENIX (lectura libre)",
    por: [Planificación por iteración: el origen del _continuous batching_.], en: ("c1b2", "g01")),
  sglang: (bloque: "D", cita: [L. Zheng et al. (2023). _SGLang: Efficient Execution of Structured Language Model Programs_. arXiv.],
    url: "https://arxiv.org/abs/2312.07104", local: none, licencia: "Licencia arXiv (solo enlace)",
    por: [RadixAttention y reutilización de prefijos del KV-cache.], en: ("c1b2", "g01")),
  specdec: (bloque: "D", cita: [Y. Leviathan, M. Kalman, Y. Matias (2023). _Fast Inference from Transformers via Speculative Decoding_. ICML 2023.],
    url: "https://arxiv.org/abs/2211.17192", local: "biblio/papers/2022_leviathan_speculative_decoding.pdf", licencia: "CC BY 4.0",
    por: [El algoritmo y el análisis de aceptación del decodificado especulativo.], en: ("c1b3", "g01")),
  distserve: (bloque: "D", cita: [Y. Zhong et al. (2024). _DistServe: Disaggregating Prefill and Decoding for Goodput-optimized LLM Serving_. OSDI 2024.],
    url: "https://arxiv.org/abs/2401.09670", local: "biblio/papers/2024_zhong_distserve.pdf", licencia: "CC BY-SA 4.0",
    por: [_Goodput_ bajo SLO con prefill y decode separados.], en: ("c1b2", "g01")),
  splitwise: (bloque: "D", cita: [P. Patel et al. (2023). _Splitwise: Efficient Generative LLM Inference Using Phase Splitting_. arXiv.],
    url: "https://arxiv.org/abs/2311.18677", local: "biblio/papers/2023_patel_splitwise.pdf", licencia: "CC BY-NC-SA 4.0",
    por: [Prefill (cómputo) y decode (memoria) en pools de máquinas distintos.], en: ("c1b2", "g01")),
  // ---------------------------------------------------------------- E · Entrenamiento distribuido y escala
  megatron: (bloque: "E", cita: [M. Shoeybi et al. (2019). _Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism_. arXiv.],
    url: "https://arxiv.org/abs/1909.08053", local: none, licencia: "Licencia arXiv (solo enlace)",
    por: [El diseño canónico de paralelismo de tensor.], en: ("c1b4", "g02")),
  zero: (bloque: "E", cita: [S. Rajbhandari et al. (2020). _ZeRO: Memory Optimizations Toward Training Trillion Parameter Models_. SC20.],
    url: "https://arxiv.org/abs/1910.02054", local: none, licencia: "Licencia arXiv (solo enlace)",
    por: [Las etapas ZeRO 1–3 y la contabilidad de memoria de FSDP.], en: ("c1b4", "g02")),
  gpipe: (bloque: "E", cita: [Y. Huang et al. (2019). _GPipe: Efficient Training of Giant Neural Networks using Pipeline Parallelism_. NeurIPS 2019.],
    url: "https://arxiv.org/abs/1811.06965", local: none, licencia: "Licencia arXiv (solo enlace)",
    por: [Micro-batches y la "burbuja" del paralelismo de pipeline.], en: ("c1b4", "g02")),
  switch: (bloque: "E", cita: [W. Fedus, B. Zoph, N. Shazeer (2022). _Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity_. JMLR.],
    url: "https://arxiv.org/abs/2101.03961", local: none, licencia: "Licencia arXiv (solo enlace)",
    por: [Enrutado top-1 y _capacity factor_ en MoE.], en: ("c1b4",)),
  gshard: (bloque: "E", cita: [D. Lepikhin et al. (2020). _GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding_. arXiv.],
    url: "https://arxiv.org/abs/2006.16668", local: none, licencia: "Licencia arXiv (solo enlace)",
    por: [Sharding automático de MoE entre aceleradores.], en: ("c1b4", "g02")),
  deepseekv3: (bloque: "E", cita: [DeepSeek-AI (2024). _DeepSeek-V3 Technical Report_. arXiv.],
    url: "https://arxiv.org/abs/2412.19437", local: none, licencia: "Licencia arXiv (solo enlace)",
    por: [MoE a gran escala con entrenamiento FP8, MLA y paralelismo de expertos multi-nodo.], en: ("c1b4", "g02")),
  kaplan: (bloque: "E", cita: [J. Kaplan et al. (2020). _Scaling Laws for Neural Language Models_. arXiv.],
    url: "https://arxiv.org/abs/2001.08361", local: none, licencia: "Licencia arXiv (solo enlace)",
    por: [Leyes de potencia de la pérdida frente a parámetros, datos y cómputo.], en: ("c1b5",)),
  chinchilla: (bloque: "E", cita: [J. Hoffmann et al. (2022). _Training Compute-Optimal Large Language Models_. arXiv.],
    url: "https://arxiv.org/abs/2203.15556", local: none, licencia: "Licencia arXiv (solo enlace)",
    por: [Relación óptima tokens/parámetros para planificar presupuestos de entrenamiento.], en: ("c1b5", "g06")),
  llama3: (bloque: "E", cita: [A. Grattafiori et al. (2024). _The Llama 3 Herd of Models_. arXiv.],
    url: "https://arxiv.org/abs/2407.21783", local: none, licencia: "Licencia arXiv (solo enlace)",
    por: [Fiabilidad e interrupciones al entrenar en clústeres de miles de GPUs.], en: ("c1b5", "g06")),
)

#let bloques = (
  A: "Bloque A · Cómo funciona un LLM por dentro (matemática y geometría, no APIs)",
  B: "Bloque B · Teoría de cuantización y compresión",
  C: "Bloque C · Hardware y presupuesto físico (detectar humo con papel y lápiz)",
  D: "Bloque D · Serving de LLM",
  E: "Bloque E · Entrenamiento distribuido, MoE y escala",
)

// Una referencia formateada (cita + enlace + copia local si existe).
#let ref-item(key) = {
  let r = biblio.at(key)
  [#r.cita #link(r.url)[Enlace]#if r.local != none [ · #repo-link(r.local)[copia en el repo]]]
}

// Lecturas canónicas de una unidad: #lecturas("gptq", "quarot").
#let lecturas(..keys) = admonicion("quote", "Lecturas canónicas (bibliografía del máster)", [
  #for k in keys.pos() [- #ref-item(k) #biblio.at(k).por]
  Catálogo completo: #web-link("docs/temario/05-bibliografia.md")[Bibliografía canónica].
])
