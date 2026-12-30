#import "../theme.typ": *

= Informe Técnico · Atención de Estado Fijo en `Qwen3-0.6B-Base`: Power Retention vs. Gated DeltaNet vs. Gated DeltaProduct (Cerrado)

#pill("[CLD] H100 PCIe 80 GB · 8 tandas", col: navy) #pill("[LOC-PC] GTX 1050 2 GB (sm_61)", col: teal) #pill("~50,9 EUR total", col: amber) #pill("Apache-2.0 · 6 modelos en HF", col: purple)

#admonicion("abstract", "Alcance, artefactos y cierre de línea", [
  Cierre definitivo de los experimentos de atención lineal sobre `Qwen/Qwen3-0.6B-Base` (Fases 1–3, originalmente desarrollados en el entorno local `power-retention-sm61`). Se sustituye la atención softmax por tres mezcladores de estado fijo —*Power Retention* (PR, grado 2), *Gated DeltaNet* (GDN) y *Gated DeltaProduct* (GDP, $n_h = 2$, `allow_neg_eigval=True`)— en dos topologías:
  - *100 % lineal* (`28/28` capas): `pr_100`, `gdn_100`, `gdp_100_v2` (`s=1,5`).
  - *Híbridos 3:1* (`21` lineales + `7` softmax en `[3, 7, 11, 15, 19, 23, 27]`): `pr_hybrid_3_1`, `gdn_hybrid_3_1`, `gdp_hybrid_3to1` (`v1`, ablación `s=2,0`) y `gdp_hybrid_3to1_v2` (`s=1,5`).

  Todas las variantes se reentrenan bajo el *mismo* presupuesto exacto de *`40 009 728` _tokens_* (`longcrawl64`, semilla 0, `8K → 16K`).
  - _Colección pública en Hugging Face (pesos BF16, código ejecutable y `metrics/` completos, Apache-2.0):_ #link("https://huggingface.co/collections/Theunixroot/power-retention-vs-gated-deltanet-qwen3-06b-6b2386083ebb56856eb8ebea")[`power-retention-vs-gated-deltanet-qwen3-06b`]
    - #link("https://huggingface.co/Theunixroot/Qwen3-0.6B-Base-PowerRetention-100")[`PowerRetention-100`] · #link("https://huggingface.co/Theunixroot/Qwen3-0.6B-Base-GatedDeltaNet-100")[`GatedDeltaNet-100`] · #link("https://huggingface.co/Theunixroot/Qwen3-0.6B-Base-GatedDeltaProduct-100-v2")[`GatedDeltaProduct-100-v2`]
    - #link("https://huggingface.co/Theunixroot/Qwen3-0.6B-Base-PowerRetention-Hybrid-3to1")[`PowerRetention-Hybrid-3to1`] · #link("https://huggingface.co/Theunixroot/Qwen3-0.6B-Base-GatedDeltaNet-Hybrid-3to1")[`GatedDeltaNet-Hybrid-3to1`] · #link("https://huggingface.co/Theunixroot/Qwen3-0.6B-Base-GatedDeltaProduct-Hybrid-3to1-v2")[`GatedDeltaProduct-Hybrid-3to1-v2`]
  - _Artefactos locales consolidados en este repo:_ #repo-link("artifacts/power_retention_gdp/README.md")[`artifacts/power_retention_gdp/`] (`fase1_comparativa.json`, `forensics_32k_v1.json`, `nsys_*`, paridad Windows nativo GTX 1050).
  - _Disciplina de GPU de pago:_ #repo-link("infra/scaleway-train/LECCIONES_GPU_DE_PAGO.md")[`LECCIONES_GPU_DE_PAGO.md`] (preflight gratuito, un paso a la vez, destrucción verificada `0/0/0` por API tras cada tanda).
])

#block-banner(
  "C3 · Kernels portables y arquitecturas lineales",
  "Comparativa 3×2 controlada: PR vs. GDN vs. GDP (n_h=2) en Qwen3-0.6B-Base",
  "El híbrido GDP v2 lidera PPL (1K–32K) y las 4 tareas downstream con rescate 32K (5/30→19/30); GDN híbrido lidera decode H100 a 128K (41,4 tok/s); los 100 % O(1) confirman el límite de capacidad en Passkey/NIAH",
  "8 tandas H100 + GTX 1050 Windows nativo",
)[
  Experimento cerrado: mismos datos, misma semilla, mismos pasos y mismas evaluaciones para las tres familias. Ninguna cifra se simula ni se extrapola.
]

== 1. Pregunta, arquitecturas y protocolo bloqueado

La atención softmax de `Qwen3-0.6B-Base` guarda un _KV-cache_ de 112 KiB/_token_ en FP16 (`14,0 GiB` a `128K`). Los tres mezcladores lo reemplazan por un estado recurrente constante:
- *Power Retention* (grado 2): estado `9 216 × 128` por cabeza KV (`1 019 MiB` en 28 capas FP32) y compuerta `g_proj`.
- *Gated DeltaNet* (regla delta con compuertas): estado `[1, 8, 128, 128]` = *`0,50 MiB/capa`* FP32 (`14,0 MiB` en 28 capas; `10,5 MiB` en 21 capas FP32 / `5,25 MiB` BF16) más `a_proj` y `b_proj`.
- *Gated DeltaProduct* ($n_h = 2$, `allow_neg_eigval=True`): *mismo tamaño de estado* que GDN (`14,0 MiB` / `10,5 MiB` FP32), pero encadena dos reflexiones de Householder generalizadas por token (`k_proj_2`, `v_proj_2`, `b_proj_2`), añadiendo `+44,2 M` parámetros (`+7,41 %`) en híbrido (`640,6 M`) y `+59,0 M` (`+9,88 %`) en 100 % (`655,5 M`). _(Nota teórica: según `arXiv:2502.10297` v5, resolver problemas de palabras de grupos no abelianos con DeltaProduct requiere *4 capas — 3 con $n_h >= 2$* —, no 1 sola capa.)_

#table(
  columns: (auto, 1fr),
  align: (left, left),
  [*Parámetro*], [*Valor bloqueado (idéntico en PR, GDN y GDP)*],
  [Datos y presupuesto], [`1 221` pasos × `32 768` _tokens_ = *`40 009 728` _tokens_* de `longcrawl64` (shards `0–7`), semilla `0`],
  [Optimización], [lr `3e-4` coseno (mín. `0,1`, _warmup_ `50`); pasos `977–1221` a `16K`; pérdida `KL(base) + CE` por tramos de `1 024`],
  [Warm-start local], [Destilación capa a capa en GTX 1050 (`seq_len=128`); GDP parte de `distill_gdn_28layers.pt` con `b_proj_2.bias=-5,0`],
  [Kernels H100], [PR: `triton`; GDN: `fla` (`GQA repeat`); GDP: `fla-core 0.6.1` `route_a` nativa (`chunk_gated_delta_product`)],
  [Evaluación], [PPL `1K–32K`; Passkey (sem. `7`) y NIAH (sem. `11`), 5 profundidades × 3 claves (`N=15`/celda `32K`); HellaSwag, ARC-E, PIQA (`acc_norm`), GSM8K (100); `state_tracking_v1` (`N=64`/tarea, `192` totales, `parse_err=0,0`)],
)

== 2. Resultados unificados (8 configuraciones)

#table(
  columns: (auto, auto, auto, auto, auto, auto, auto, auto, auto),
  align: (left, right, right, right, right, right, right, right, right),
  [*Métrica*], [*`base`*], [*`pr_100`*], [*`gdn_100`*], [*`gdp_100_v2`*], [*`pr_h3:1`*], [*`gdn_h3:1`*], [*`gdp_h3:1` v1*], [*`gdp_h3:1` v2*],
  [PPL held-out init→final], [—], [`920→17,2`], [`108→24,1`], [`94,7→21,2`], [`40→12,5`], [`89→12,8`], [`89,4→13,0`], [*`76,4→12,5`*],
  [PPL 1K / 8K / 32K], [`17,0/12,0/11,4`], [`30,8/25,3/27,5`], [`34,7/29,3/32,5`], [`32,4/27,1/29,6`], [`27,1/19,5/20,0`], [`27,1/19,8/19,8`], [`27,8/20,5/20,3`], [*`26,4/19,3/19,2`*],
  [Passkey media / 32K], [`100/100 %`], [`20,0/20,0 %`], [`1,7/6,7 %`], [`1,7/0,0 %`], [`41,7/13,3 %`], [*`93,3/73,3 %`*], [`78,3/20,0 %`], [`86,7/53,3 %`],
  [NIAH media / 32K], [`100/100 %`], [`11,7/6,7 %`], [`0,0/0,0 %`], [`0,0/0,0 %`], [`66,7/26,7 %`], [`90,0/66,7 %`], [`76,7/13,3 %`], [*`93,3/73,3 %`*],
  [HS · ARC-E · PIQA#sub[norm]], [`53,7·65,5·69,9`], [`34,1·46,6·61,9`], [`33,2·48,1·61,2`], [`33,9·47,9·61,0`], [`34,7·44,1·59,7`], [`34,7·47,7·61,1`], [`34,0·46,1·60,0`], [*`35,3·48,4·61,2`*],
  [GSM8K 100 (str / flex)], [`52 / 52 %`], [`0 / 1 %`], [`0 / 3 %`], [`0 / 1 %`], [`0 / 2 %`], [`0 / 0 %`], [`0 / 1 %`], [*`0 / 3 %`*],
  [State Track. (`N=192`)], [`0,2969`], [`0,2135`], [`0,1979`], [*`0,2917`*], [`0,2656`], [`0,2552`], [`0,2500`], [`0,2396`],
  [ST `s3 / s4 / reg`], [`0,22/0,27/0,41`], [`0,30/0,20/0,14`], [`0,22/0,20/0,17`], [`0,28/`*`0,34`*`/0,25`], [`0,28/0,20/0,31`], [`0,27/0,27/0,23`], [`0,27/0,22/0,27`], [`0,22/0,19/`*`0,31`*],
  [H100 dec. 32K/128K], [`56,2/31,6`], [`31,0/30,8`], [`39,6/39,6`], [`20,5/21,1`], [`32,6/32,9`], [*`42,4/41,4`*], [`24,9/24,6`], [`24,5/23,6`],
  [H100 caché total 128K], [`14 340 MiB`], [`1 019 MiB`], [*`14,0 MiB`*], [*`14,0 MiB`*], [`4 349 MiB`], [`3 595 MiB`], [`3 595 MiB`], [`3 595 MiB`],
  [GTX 1050 máx. L (MiB)], [`4K (923)`], [`64K (1 551)`], [*`64K (489)`*], [`64K (544)`], [`4K (1 377)`], [`16K (1 003)`], [`16K (1 024)`], [`16K (1 024)`],
  [GTX 1050 dec. (tok/s)], [`0,83`], [`3,04`], [`3,15`], [`4,89`#super[\*]], [`1,83`], [`0,84`], [`3,92`#super[\*]], [`3,93`#super[\*]],
)

#admonicion("warning", "Cómo leer la tabla sin sesgos", [
  - La PPL *held-out* (shard 255, 8 secuencias) y la PPL *por longitud* son métricas distintas; no se cruzan.
  - En los híbridos 3:1 (`gdn_h3:1`, `gdp_h3:1`), *`3 595,4 MiB`* es la *caché total del híbrido a `128K`* (`3 584,0 MiB` de KV BF16 en las 7 capas softmax + `10,5 MiB` de estado recurrente FP32 en las 21 capas lineales + `~0,9 MiB` de sobrecarga). En los 100 % lineales, `14,0 MiB` es todo el estado FP32 de las 28 capas.
  - #super[\*]En GTX 1050, los `tok/s` marcados fueron medidos en *Windows nativo*, mientras que los históricos de Fases 1–2 en `fase1_comparativa.json` corrieron en *Docker/WSL2*. Ver la tabla de paridad directa en la sección 4.
])

== 3. Extensión DeltaProduct (`v1 → autopsia 32K → v2`)

La primera corrida de `gdp_hybrid_3to1` (`v1`, `tanda3a`, `gdp_beta_scale=2,0`, `b_proj` en `lr_gate=3e-3`, caché pre-v2) presentó un precipicio brusco entre `16K` (Passkey `93,3 %`, NIAH `100 %`) y `32K` (Passkey `20,0 %`, NIAH `13,3 %`; `5/30` combinado), aun sin explosión de PPL (`19,35 → 20,30`). Antes de gastar más crédito, se ejecutó una autopsia causal a `0 €` en CPU FP32 (`artifacts/power_retention_gdp/forensics_32k_v1.json`):

- *Causa raíz (Categoría B, no un bug de `route_a`):* saturación de $beta_1 > 1,0$ en el *`29,28 %`* de activaciones (`p95 = 2,000` en 9 capas), $beta_2 > 1,0$ en el `4,79 %`, crecimiento de cola `max ||S_t||_F` (`400 → 510 → 611` en `8K → 16K → 32K`) y erosión numérica BF16 sobre márgenes estrechos (`d=1,0` acertó en CPU FP32 con `+0,710` logits pero falló `0/3` en H100 BF16). Con $norm(A_t)_2 <= 1$, los errores BF16 *no* se multiplican `32 000×`; se acumulan y erosionan márgenes pequeños. En la micro-ablación causal en CPU FP32, `d=0,5` pasó de fallo a acierto exacto (`' 93743'`) tanto acotando `beta <= 1,0` (`+2,86` logits) como anulando `beta_2 = 0`.
- *Receta `v2` (3 parches quirúrgicos):* (1) `gdp_beta_scale = 1,5` ($1 - beta in (-0,5, 1)$, conserva rotaciones reales con contracción estricta $|1 - beta| <= 0,5$ cuando $beta > 1$); (2) sacar `b_proj_1/2` de `lr_gate` (`3e-3 → 3e-4`); (3) estado recurrente `S` en `torch.float32` dentro de `PowerAttentionDynamicCache` (aceptado directamente por `fla-core 0.6.1`).

#table(
  columns: (auto, auto, auto, auto),
  align: (left, right, right, right),
  [*Métrica (`gdp_hybrid_3to1`)*], [*v1 (`s=2,0`)*], [*v2 (`s=1,5`)*], [*Cambio / Fisher*],
  [`beta1 > 1,0` / `beta2 > 1,0`], [`29,28 % / 4,79 %` _(32K CPU)_], [`23,24 % / 0,26 %` _(step 1200)_], [`beta2` casi sin saturar],
  [Held-out PPL final], [`13,03`], [*`12,47`*], [`−0,56`],
  [PPL 1K / 8K / 16K / 32K], [`27,84 / 20,46 / 19,35 / 20,30`], [*`26,36 / 19,34 / 18,32 / 19,24`*], [n.º 1 híbrido en cada L],
  [Passkey 32K (`N=15`)], [`3/15` (`20,0 %`)], [`8/15` (`53,3 %`)], [vs `gdn` `11/15`: `p = 0,45`],
  [NIAH 32K (`N=15`)], [`2/15` (`13,3 %`)], [`11/15` (`73,3 %`)], [vs `gdn` `10/15`: `p = 1,00`],
  [*32K combinado (`N=30`)*], [`5/30` (`16,7 %`)], [*`19/30` (`63,3 %`)*], [*`p = 0,00048`* (rescate)],
  [Coste H100 (est.)], [`~6,58 €` _(incl. intento 1)_], [`~6,42 €`], [`0/0/0` destruido],
)

*¿Y `gdp_100_v2` (28/28 GDP)?* A igualdad exacta de estado (`14,0 MiB`), mejora a `gdn_100` en *`−2,92` PPL held-out* (`21,16` vs `24,08`), en PPL `1K–32K` (`−2,25` a `−2,90`) y lidera _State Tracking_ entre todos los modelos convertidos (*`0,2917`*, `s4_swaps = 0,3438` n.º 1 absoluto, `+9,4 pp` sobre `gdn_100`). Sin embargo, cae a _`Passkey 6,7 % (2K) / 0,0 % (8K–32K)` y `NIAH 0,0 %`_: un segundo paso de Householder mejora dinámica y compresión, pero _no rompe el límite de capacidad de un estado de 14 MiB_ sin capas softmax.

== 4. Perfilado de sistemas (`nsys` H100 y paridad GTX 1050 Windows nativo)

- *Cuello de botella de `decode` en `fla-core 0.6.1` (`nsys` 32K):* en `route_a`, tanto en `gdp_hybrid_3to1_v2` como en `gdp_100_v2`, los kernels _chunked_ (`chunk_gated_delta_product_fwd_kernel_h_blockdim64`, `merge_16x16_to_64x64_inverse_kernel`, `chunk_gated_delta_rule_fwd_kernel_wy`, `chunk_gated_delta_product_fwd_kernel_o`) se invocan *`357` veces* (`21 × 17`) y *`476` veces* (`28 × 17`) respectivamente durante 1 prefill + 16 pasos de _decode_. *No existe ruta `fused_recurrent` para `T=1` en `route_a`*: eso explica que el decode en H100 caiga a `24,5/23,6 tok/s` (híbrido) y `20,5/21,1 tok/s` (100 %) frente a `42,4/41,4` y `39,6` en GDN, manteniendo un prefill competitivo (`53,8K–60,8K tok/s`).
- *Autopsia de memoria H100 (Fases 1–2):* en prefill de una sola llamada, el pico de GDN crece a `92,8 KiB/token` (frente a `26,5 KiB/token` en base/PR) por el casteo a FP32 y el modo GQA `repeat` de 8 a 16 cabezas. Con prefill troceado en edge desaparece.
- *Paridad GTX 1050 en Windows nativo (elimina el sesgo Docker/WSL2):* se descargaron y re-midieron `gdn_hybrid_3_1` y `gdn_100` en el mismo entorno Windows nativo que GDP (INT4 g128 + INT8, FP32, tope `1 600 MiB`).

#table(
  columns: (auto, auto, auto, auto, auto, auto),
  align: (left, right, right, right, right, right),
  [*Modelo (Windows nativo)*], [*Pesos*], [*`L` máx.*], [*Pico VRAM*], [*Prefill máx.*], [*Decode máx.*],
  [`gdn_hybrid_3_1` _(antes WSL2: `0,84`)_], [`366,0 MiB`], [`16K`], [`1 002,6 MiB`], [`535,3 tok/s` (`30,6 s`)], [*`4,20 tok/s`*],
  [`gdp_hybrid_3to1_v2`], [`388,0 MiB`], [`16K`], [`1 024,2 MiB`], [`394,9 tok/s` (`41,5 s`)], [`3,93 tok/s` (`−6,4 %`)],
  [`gdn_100` _(antes WSL2: `3,15`)_], [`366,2 MiB`], [`64K`], [*`489,3 MiB`*], [`766,9 tok/s` (`85,5 s`)], [*`5,49 tok/s`*],
  [`gdp_100_v2`], [`395,5 MiB`], [`64K`], [`543,6 MiB`], [`546,4 tok/s` (`120,0 s`)], [`4,89 tok/s` (`−10,9 %`)],
)

La VRAM coincide al decimal con Fases 1–2 (`1 002,6` vs `1 003,0 MiB`, `489,3` vs `489,3 MiB`). La brecha de `tok/s` en Fases 1–2 provenía de la sobrecarga de orquestación en Docker/WSL2 (`b_atencion_local_y_orquestacion = 230,1 ms` frente a `21,6 ms` en Windows nativo, `10,7×`).

== 5. FinOps, límites y cierre

- *Gasto total estimado en H100 (Scaleway `H100-1-80G@fr-par-2`, `0,047775 €/min`):* *`~31,3 €`* en Fases 1–2 (`tanda0+1a+1b+2a+2b`) + *`~19,62 €`* en la extensión GDP (`tanda3a` v1 incl. intento 1 abortado `~6,58 €`, `tanda3b_hyb_v2` `~6,42 €`, `tanda3c_full_v2` `~6,62 €`) = *`~50,92 €`* totales. Todos los servidores, volúmenes, IPs y buckets destruidos y verificados por API (`0/0/0`).
- *Límites honestos:* una sola semilla (`seed=0`), *held-out* de 8 secuencias, `N=15` por tarea en `32K` (sin significancia entre `gdp_hybrid_3to1_v2` y `gdn_hybrid_3_1`: `p=0,45` y `p=1,00`), `N=64`/tarea en *State Tracking* y degradación en prompts muy cortos (`< 64` _tokens_). Ninguna variante de 40 M de _tokens_ recupera `GSM8K` (`52 % → 0–3 %`).
- *Decisión final:* *línea de atención lineal cerrada.* El estudio queda completamente reproducido, publicado en Hugging Face (6 modelos Apache-2.0 + colección) y sintetizado en `artifacts/power_retention_gdp/`.

#pregunta("¿Qué arquitectura elegir según la restricción real?", [
  - *Recuperación larga + velocidad H100:* `gdn_hybrid_3_1` (decode `41,4 tok/s` a `128K`, empate estadístico con GDP v2 en `32K` combinado `21/30` vs `19/30`, `-44 M` parámetros).
  - *Mejor calidad de lenguaje y downstream con caché idéntica (`3 595 MiB` a `128K`):* `gdp_hybrid_3to1_v2` (n.º 1 híbrido en PPL `1K–32K` y en las 4 tareas downstream; pendiente ruta `fused_recurrent` `T=1` en `fla`).
  - *Edge 2 GB hasta `64K`:* `gdn_100` (`489 MiB`, `5,49 tok/s` nativo) o `gdp_100_v2` (`544 MiB`, `4,89 tok/s`, `−2,92` PPL y n.º 1 en _State Tracking_ `0,2917`) cuando no haga falta recuperación literal de agujas.
])
