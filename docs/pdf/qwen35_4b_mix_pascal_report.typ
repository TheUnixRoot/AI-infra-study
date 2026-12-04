#import "theme.typ": *

#show: master-setup.with(
  title: "Qwen3.5-4B Exp 007 · Cuantización Mixta y MTP en GTX 1050 (2 GB VRAM)",
  subtitle: "Optimización Hardware-in-the-Loop (Worker + Auditor, 0,99 EUR) y ablación blk.32.* en Pascal sm_61",
  edition: "Informe Técnico · AI Infra Study (B3.1d)",
)

#cover-page(
  "Informe Técnico Reproducible · B3.1d (GTX 1050 2 GB)",
  "Qwen3.5-4B Mixto + MTP en Pascal",
  "Compresión sub-3-bit auditada desde BF16 en 2 GB VRAM WDDM con divergencia KL mínima y decodificación especulativa nativa",
  [
    Documento técnico autocontenido del experimento _`b3_3_qwen35_4b_mix`_: anatomía de tensores híbridos _24 Gated DeltaNet + 8 GQA_, arnés _Worker + Auditor_ con oráculos sellados en CUDA 12.6 (`-32,52 %` KLD por `0,9867 EUR`), comparativa homogénea frente a _Ternary-Bonsai-2-4B_ (QAT) y ablación controlada de la capa nativa `blk.32.*` MTP para ajustar `-c 2048 f16` sin _spill_ PCIe.
  ],
  (
    (
      title: "Exp 007 (Sin MTP · 1447,70 MiB)",
      bg: bg-teal,
      col: teal,
      body: [
        `KLD dev = 0,4382` (`-32,52 %` vs uniforme), `PPL dev = 15,7895`, `VRAM = 1860–1877 MiB` en `-c 2048 f16`, `tg128 = 18,44–18,58 tok/s` (`5/5` prompts).
      ],
    ),
    (
      title: "Exp 007-MTP (blk.32 mixto · 1491,35 MiB)",
      bg: bg-navy,
      col: navy,
      body: [
        Mismo tronco (`KLD = 0,4382` exacto) + `blk.32.{eh_proj,attn_v,attn_output}=Q4_K` y resto `Q2_K`: *`21,72–21,85 tok/s`* (`59,97 %` accept) en `-c 2048 f16` sin _spill_.
      ],
    ),
    (
      title: "Gobernanza Anti-Trampas",
      bg: bg-purple,
      col: purple,
      body: [
        `12` experimentos en _worktrees_ aislados con _oráculo dev sellado_ + _heldout ciego disjunto_ (`12x512` BF16) + batería determinista `--temp 0`.
      ],
    ),
    (
      title: "Artefactos Abiertos (Apache-2.0)",
      bg: bg-amber,
      col: amber,
      body: [
        Código y métricas en `TheUnixRoot/AI-infra-study`; ambos GGUFs verificados con `SHA-256` e `imatrix` publicados en Hugging Face (`Theunixroot/Qwen3.5-4B-Exp007-GTX1050-GGUF`).
      ],
    ),
  ),
)

#include "sections/c3_b3_3_qwen35_4b_report.typ"
