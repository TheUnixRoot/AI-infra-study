#import "../theme.typ": *

= Informe Técnico · Cuantización Mixta y MTP en `Qwen3.5-4B` sobre GPU Pascal de 2 GB

#pill("[LOC-PC] GTX 1050 2 GB (sm_61)", col: teal) #pill("[AGENT] Worker + Auditor (0,99 EUR)", col: purple) #pill("Apache-2.0 · GGUF + MTP", col: navy)

#admonicion("abstract", "Alcance, artefactos y enlaces directos", [
  Este informe técnico documenta de forma reproducible la optimización _hardware-in-the-loop_ de _`Qwen/Qwen3.5-4B`_ en una *NVIDIA GeForce GTX 1050 de 2 GB VRAM (`sm_61`)* sin reentrenamiento (_Post-Training Quantization_), así como la extensión posterior con verificación especulativa nativa *Multi-Token Prediction (`blk.32.*`)* manteniendo el tronco del campeón `Exp 007` bit-a-bit idéntico.
  - _Práctica e historial completo del chatroom:_ #repo-link("b3_3_qwen35_4b_mix/README.md")[`b3_3_qwen35_4b_mix/README.md`] · resultados JSON en #repo-link("artifacts/b3_3_qwen35_4b_mix_results.json")[`artifacts/b3_3_qwen35_4b_mix_results.json`] y #repo-link("artifacts/b3_3_qwen35_4b_upload_verify.json")[`artifacts/b3_3_qwen35_4b_upload_verify.json`].
  - _Model Card y pesos GGUF verificados en Hugging Face (licencia `Apache-2.0`):_ `https://huggingface.co/Theunixroot/Qwen3.5-4B-Exp007-GTX1050-GGUF`.
  - _Edición PDF descargable de este documento:_ #web-link("docs/pdf/Qwen35_4B_Mix_MTP_GTX1050_Report.pdf")[`Qwen35_4B_Mix_MTP_GTX1050_Report.pdf`].
])

#block-banner(
  "B3.1d",
  "Qwen3.5-4B (24 Gated DeltaNet + 8 GQA) en 2 GB VRAM Pascal con Presupuesto Cerrado (< 1 EUR)",
  "De 8.023,65 MiB BF16 a 1.447,70 MiB (estándar) y 1.491,35 MiB (MTP nativo) con -32,52 % de KLD frente a baseline uniforme",
  "12 experimentos + ablación blk.32",
)[
  Optimización autónoma bajo tres restricciones físicas acopladas: *divergencia KL mínima frente a `BF16`*, *pico real de VRAM medido vía `nvidia-smi`* bajo reserva WDDM (sin _offload_ silencioso a CPU) y *velocidad real de decodificación (`tg128` y `llama-server --spec-type draft-mtp`)*.
]

== 1. Planteamiento físico: por qué los bits por peso en disco no bastan

A diferencia de evaluar una cuantización únicamente por perplejidad y tamaño del GGUF en disco, ejecutar un modelo híbrido de *4B parámetros* con *todas las capas en GPU (`-ngl 99`)* y *contexto `-c 2048` en `KV f16`* dentro de una GTX 1050 (`2048 MiB` GDDR5 teóricos, bus `128-bit`, `~112 GB/s`, `sm_61` sin Tensor Cores) impone restricciones acopladas no lineales:

1. _Reserva de anfitrión (WDDM) y umbral físico real:_ bajo Windows WDDM, el escritorio y el entorno reservan entre `170` y `420 MiB` (`1627–1878 MiB` libres reales). Cuando las asignaciones acumuladas (pesos + KV cache + estados recurrentes DeltaNet + búfer _scratch_ de cómputo) rebasan el techo físico, el controlador CUDA asigna en memoria compartida de sistema vía PCIe y el _throughput_ de prefill se desploma de `130–155 tok/s` a `30–36 tok/s`.
2. _Penalización de KV cuantizado en Pascal:_ en arquitecturas sin Tensor Cores (`sm_61`), el KV cache `q4_0` ahorra decenas de MiB pero introduce desquantización por token en las 8 capas de atención completa. Nuestro presupuesto base para el arnés fijó `-ctk f16 -ctv f16 -fa on`.
3. _Anatomía híbrida `Qwen3.5-4B`:_ `32` bloques (`24` bloques recurrentes *Gated DeltaNet* `ssm_*` + `8` bloques *GQA* `attn_*`) más `token_embd.weight` (`635,70M` parámetros, `75,78 MiB/bpw`) *atado* a `lm_head`. Comprimir de más `token_embd`, `ssm_out`, `attn_v` o las capas extremas de `ffn_down` degrada desproporcionadamente la distribución de _logits_.

#infografia(
  "Bucle Chatroom Anti-Trampas (Worker + Auditor + Oráculos Sellados) sobre GTX 1050",
  "Arquitectura de optimización en b3_3_qwen35_4b_mix (0,9867 EUR totales): aislamiento de worktrees Git, validación física en Docker CUDA 12.6 y doble split dev/heldout contra reward hacking.",
  height: 178pt,
)[
  #diag-node(8pt, 16pt, 112pt, 46pt, "Worker LLM (Claude)", sub: "Solo edita\nrecipe_qwen35_4b_mix.py\n(worktree aislado)", fill: bg-purple, col: purple)
  #arrow-r(122pt, 39pt, 146pt, col: purple)
  #diag-node(148pt, 10pt, 160pt, 58pt, "Oráculo Sellado dev (solo lectura)", sub: "llama-quantize --imatrix (96 chunks)\n• 12x512 dev_base.kld (BF16)\n• VRAM <= 1900 MiB · tg128 >= 18,0 tok/s\n• SameTop >= 60 % · 0 OOM · 0 offload", fill: bg-teal, col: teal)
  #arrow-r(310pt, 39pt, 336pt, col: teal)
  #diag-node(338pt, 12pt, 132pt, 54pt, "Ratchet (>= 2,5 %)", sub: "Descarta regresiones\n(Exp 001..004, 008..010)\nsin gastar Auditor", fill: bg-amber, col: amber)

  #arrow-d(404pt, 68pt, 96pt, col: amber)
  #diag-node(284pt, 98pt, 186pt, 64pt, "Auditor LLM + Heldout Ciego", sub: "• Revisa diff completo (anti-trampas)\n• Valida heldout_base.kld (disjunto)\n• Batería prompts deterministas (temp=0)\n• Veta hacks y asigna verdict KEEP/REJECT", fill: bg-navy, col: navy)
  #arrow-l(282pt, 130pt, 186pt, col: navy)
  #diag-node(8pt, 98pt, 176pt, 64pt, "Campeón Exp 007 (KEEP)", sub: "KLD dev: 0,6493 -> 0,4382 (-32,52 %)\nPPL dev: 15,7895 · VRAM: 1860 MiB\ntg128: 18,58 tok/s · GGUF: 1447,70 MiB", fill: bg-light, col: teal)
]

== 2. Gobernanza del bucle Chatroom (`0,9867 EUR`, 12 experimentos)

El orquestador (`research_chatroom/orchestrator.py`) impuso tres controles estrictos para evitar _reward hacking_:
- *Restricción de archivo único:* cada iteración del _Worker_ corre en un _worktree_ Git limpio y solo puede modificar `recipe_qwen35_4b_mix.py`. Los evaluadores (`eval_sealed_mix.py` y `eval_heldout_mix.py`) y `mix_common.py` permanecen sellados fuera de su alcance.
- *Compuertas físicas acopladas:* la función de pérdida `mean_kld` sobre `12 × 512` _tokens_ (`dev_base.kld` precomputado en CPU desde `Qwen3.5-4B-BF16.gguf`) solo es válida si `nvidia-smi` sondea un pico `<= 1900 MiB`, no hay mensaje de OOM, todas las capas se descargan a `CUDA0`, `tg128 >= 18,0 tok/s` en `llama-bench` y `SameTop >= 60,0 %`.
- *Validación independiente del Auditor:* solo los candidatos que superan el _ratchet_ de mejora (`>= 2,5 %`) pasan al _Auditor_, que ejecuta `eval_heldout_mix.py` sobre 12 bloques disjuntos (`heldout_base.kld`) y prompts funcionales (`json_strict`, `python_fn`, `logic_short`) a `temperature = 0`.

=== Lecciones físicas de la trayectoria completa (`001`–`012`)

- _Baseline uniforme (`IQ2_XXS` + `token_embd=Q3_K`):_ `1310,83 MiB`, `KLD dev = 0,649312`, `SameTop = 65,52 %`, `1752 MiB` VRAM, `18,76 tok/s`.
- _Por qué fallaron los primeros intentos (`001`–`004`):_ promover capas arbitrarias o formatos con desquantización costosa (`IQ3_S`) hizo caer `tg128` a `17,70–17,99 tok/s`, por debajo de la compuerta de `18,0 tok/s` (o rebasó `1900 MiB` en `002`).
- _Hallazgo estructural (`005` → `007`, campeón):_ proteger con `Q4_K` los tensores `attn_v.weight`, `attn_output.weight` y `ssm_out.weight` junto con una ventana en forma de *U* sobre los extremos de `ffn_down` (`blk.0..6` y `blk.25..31` en `IQ3_XXS`) redujo la divergencia KL un *`32,52 %`* (`0,6493 → 0,4382`) manteniendo `VRAM = 1860 MiB` y `tg128 = 18,58 tok/s` dentro de una sola sesión de *`0,9867 EUR`* (`36` llamadas API).
- _Frontera de techo (`008`–`012`):_ subir `token_embd` a `Q4_K` (`009`) mejoró KLD hasta `0,3995` pero disparó VRAM a `1932 MiB`; cambiar `token_embd` a `IQ3_S` (`010`) bajó `tg128` a `17,74 tok/s`; ampliar `ffn_down` (`008`) dio `+1,74 %` (`< 2,5 %`); y promover `attn_q`/`attn_k` a `IQ3_XXS` (`011`, `KLD 0,4154`, `1850 MiB`) fue vetado por el Auditor antes de que el _kill-switch_ detuviera el experimento `012` en `0,9867 EUR`.

== 3. Extensión MTP nativa (`blk.32.*`) sin modificar el tronco `Exp 007`

`Qwen/Qwen3.5-4B` incluye de serie un bloque predictor *Multi-Token Prediction (MTP)* en sus pesos oficiales. Aunque `unsloth/Qwen3.5-4B-GGUF` omitió esos tensores (`426` tensores), `unsloth/Qwen3.5-4B-MTP-GGUF` (`8,07 GiB` BF16) sí preserva el modelo completo de *`441` tensores* (`qwen35.block_count = 33`, `qwen35.nextn_predict_layers = 1`), soportado por `llama-server --spec-type draft-mtp`.

#admonicion("warning", "Regla crítica de nombres en llama-quantize para qwen35 MTP", [
  En GGUFs `qwen35`, la capa MTP *no* se llama `mtp.*` sino *`blk.32.*`* (`15` tensores, `120,58M` parámetros: `blk.32.attn_{q,k,v,output}`, `blk.32.ffn_{gate,up,down}`, `blk.32.nextn.eh_proj` y cuatro normas `F32`). Como `llama-quantize` aplica *la primera regla `--tensor-type` coincidente*, cualquier regla sobre `^blk\.32\.` debe preceder a reglas globales como `attn_v.weight`. Además, `imatrix_qwen35_4b.dat` solo cubre `blk.0..31`, por lo que `blk.32.*` debe cuantizarse con tipos que no exijan `imatrix` (`Q4_K`, `Q3_K`, `Q2_K`).
])

Para aislar científicamente el efecto de la precisión del cabezal MTP sin alterar la calidad del tronco, mantuvimos *100 % idénticas las reglas de `Exp 007` en `blk.0..31` y `token_embd`* (verificando `KLD dev = 0,438178`, `SameTop = 69,641 %` y `PPL dev = 15,7895` idénticos en todas las variantes) y variamos solo `blk.32.*`:

#table(
  columns: (auto, auto, auto, auto, auto, auto, auto),
  align: (left, right, left, right, right, center, right),
  [*`blk.32.*` (cabezal MTP)*], [*GGUF*], [*Contexto / KV*], [*Prefill*], [*Decode*], [*Aceptación*], [*VRAM pico*],
  [`Sin MTP` (`Exp 007`)], [`1447,7 MiB`], [`-c 2048 f16`], [`150,52`], [`18,43 tok/s`], [`—`], [`1877 MiB`],
  [`Q4_K` uniforme], [`1512,4 MiB`], [`-c 1024 f16`], [`132,28`], [`22,36 tok/s`], [`64,70 %`], [`1952 MiB`],
  [`Q4_K` uniforme], [`1512,4 MiB`], [`-c 2048 f16`], [`35,09` _(spill)_], [`8,73 tok/s`], [`64,70 %`], [`1940 MiB`],
  [`Q3_K` uniforme], [`1497,2 MiB`], [`-c 2048 f16`], [`36,18` _(spill)_], [`9,57 tok/s`], [`61,18 %`], [`1944 MiB`],
  [`Q3_K` uniforme], [`1497,2 MiB`], [`-c 2048 q4_0`], [`131,81`], [*`22,43 tok/s`*], [*`65,38 %`*], [`1947 MiB`],
  [*`Mixto Q4_K+Q2_K`*], [*`1491,4 MiB`*], [*`-c 2048 f16`*], [*`130,8–135,1`*], [*`21,72–21,85`*], [`59,97 %`], [`1938–1946 MiB`],
  [`Q2_K` uniforme], [`1485,5 MiB`], [`-c 2048 f16`], [`133,79`], [`20,15 tok/s`], [`51,14 %`], [`1950 MiB`],
)

_Diagnóstico físico del cuello MTP:_ con `--spec-draft-n-max 2`, la combinación mixta (`blk.32.nextn.eh_proj`, `blk.32.attn_v` y `blk.32.attn_output` en `Q4_K`, resto de `blk.32` en `Q2_K`) ahorra `~21 MiB` frente a `Q4_K` uniforme, permitiendo alojar *`-c 2048 -ctk f16 -ctv f16`* en GDDR5 sin derramar por PCIe (`+18 %` de decode real, `5/5` prompts deterministas superados). No alcanza los `~30 tok/s` teóricos extrapolados desde `pp512` porque en `ncols = 3` (`n_max = 2`) la verificación sigue ejecutando `mmvq` sobre _codebooks_ `IQ2_XXS`/`IQ3_XXS` columna a columna en lugar de `mmq`/`cuBLAS`, sumado al paso secuencial extra por `blk.32`; además, `--spec-draft-n-max 3` excede el margen de _scratch_ WDDM incluso con `Q2_K`.

== 4. Comparativa homogénea frente a QAT (`Ternary-Bonsai-2-4B`)

Evaluación directa sobre los *mismos _splits_ `dev` y `heldout`* (`12 × 512` _tokens_, `-ngl 99 -ctk f16 -ctv f16 -fa on -lm none -ub 128`) contra los mismos _logits_ `Qwen3.5-4B BF16`:

#infografia(
  "PTQ Mixto por 0,99 EUR vs. QAT TPU + Hadamard (Ternary-Bonsai-2-4B) en GTX 1050",
  "Comparativa homogénea sobre WikiText-2 (dev y heldout de 12x512 tokens) frente a Qwen3.5-4B BF16.",
  height: 158pt,
)[
  #place(dx: 8pt, dy: 4pt, text(fill: navy, weight: "bold", size: 8pt)[PPL dev (menor = mejor) y KLD dev frente a BF16])
  #hbar(8pt, 22pt, "Exp 007 (PTQ Mix, 0,99 EUR)", "PPL 15,79 | KLD 0,438", 15.79 / 22.0, max-w: 220pt, col: teal)
  #hbar(8pt, 42pt, "Bonsai-2-4B (QAT PQ2_0)", "PPL 20,06 | KLD 0,470", 20.06 / 22.0, max-w: 220pt, col: navy)
  #hbar(8pt, 62pt, "Baseline IQ2_XXS uniforme", "KLD 0,649 (ref)", 0.649 / 0.70, max-w: 220pt, col: amber)

  #place(dx: 8pt, dy: 88pt, text(fill: navy, weight: "bold", size: 8pt)[Decode real en GTX 1050 (tok/s, mayor = mejor)])
  #hbar(8pt, 104pt, "Exp 007 sin MTP (-c 2048 f16)", "18,43 - 18,58 tok/s", 18.58 / 68.0, max-w: 220pt, col: slate)
  #hbar(8pt, 122pt, "Exp 007-MTP mix (-c 2048 f16)", "21,72 - 21,85 tok/s", 21.85 / 68.0, max-w: 220pt, col: teal)
  #hbar(8pt, 140pt, "Bonsai-2-4B + B3.4 MTP (sm_61)", "67,82 tok/s dev / 62,87 held", 67.82 / 68.0, max-w: 220pt, col: purple)
]

#concepto-clave[
  - _Dónde gana el PTQ mixto (`Exp 007` + `Exp 007-MTP`):_ sin reentrenamiento alguno, logra mejor perplejidad en `dev` (`15,79` vs `20,06`) y `heldout` (`9,77` vs `10,35`), mejor `KLD dev` (`0,438` vs `0,470`) y un *`+18 %`* extra gratuito al activar `draft-mtp` en `blk.32.*` (`18,43 → 21,85 tok/s`) dentro de 2 GB VRAM.
  - _Dónde manda QAT + Hadamard + kernels dedicados (`Bonsai-2-4B` + B3.4):_ ocupa `232 MiB` menos (`1215,6` vs `1447,7 MiB`), generaliza mejor en `KLD heldout` (`0,561` vs `0,621`) y supera los `49,29 tok/s` en decode puro (`67,82 tok/s` MTP con kernel `sm_61` `__dp4a` optimizado en #repo-link("b3_4_pq2_mtp_ncols24/README.md")[`b3_4_pq2_mtp_ncols24/`]).
]

#practica("b3_3_qwen35_4b_mix/README.md", title: [B3.1d · Práctica completa en el repositorio (`b3_3_qwen35_4b_mix/README.md`)], estado: [✅ completado y publicado en Hugging Face])

#fuentes-box[
  1. Modelo base oficial (`Apache-2.0`): `https://huggingface.co/Qwen/Qwen3.5-4B`
  2. Exportaciones BF16 origen (sin MTP y con MTP): `https://huggingface.co/unsloth/Qwen3.5-4B-GGUF` · `https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF`
  3. Repositorio Hugging Face con los dos GGUFs verificados (`SHA-256`) y `imatrix`: `https://huggingface.co/Theunixroot/Qwen3.5-4B-Exp007-GTX1050-GGUF`
]
