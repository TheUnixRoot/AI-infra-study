#import "../theme.typ": *

= Informe Técnico · Atención de Estado Fijo en `Qwen3-0.6B-Base`: Power Retention frente a Gated DeltaNet (Fases 1 y 2)

#pill("[CLD] H100 PCIe 80 GB · 5 tandas", col: navy) #pill("[LOC-PC] GTX 1050 2 GB (sm_61)", col: teal) #pill("~31,3 EUR", col: amber) #pill("Apache-2.0 · 4 modelos en HF", col: purple)

#admonicion("abstract", "Alcance, artefactos y enlaces", [
  Cierre del estudio `power-retention-sm61`. Se parte del mismo `Qwen/Qwen3-0.6B-Base` y se sustituye su atención softmax por un mezclador de estado fijo, *Power Retention* (PR) o *Gated DeltaNet* (GDN), en dos configuraciones:
  - en las *28 capas* (Fase 1: `pr_100`, `gdn_100`);
  - en *21 de 28*, conservando 7 capas softmax (Fase 2, híbridos 3:1: `pr_hybrid_3_1`, `gdn_hybrid_3_1`).

  Las cuatro variantes se reentrenan con el *mismo* presupuesto de 40 M de _tokens_. Después se mide calidad, contexto largo y coste de inferencia en una H100 y en una GTX 1050 de 2 GB.
  - _Pesos, código, parches del fork de `retention` y métricas JSON (Apache-2.0):_
    - #link("https://huggingface.co/Theunixroot/Qwen3-0.6B-Base-PowerRetention-100")[`PowerRetention-100`];
    - #link("https://huggingface.co/Theunixroot/Qwen3-0.6B-Base-GatedDeltaNet-100")[`GatedDeltaNet-100`];
    - #link("https://huggingface.co/Theunixroot/Qwen3-0.6B-Base-PowerRetention-Hybrid-3to1")[`PowerRetention-Hybrid-3to1`];
    - #link("https://huggingface.co/Theunixroot/Qwen3-0.6B-Base-GatedDeltaNet-Hybrid-3to1")[`GatedDeltaNet-Hybrid-3to1`].
  - _Tabla consolidada:_ `metrics/fase1_comparativa.json` en cualquiera de los cuatro repos. La genera `scripts/fase1_summary.py` a partir de los JSON medidos; ninguna cifra está escrita a mano.
  - _Disciplina de GPU de pago:_ #repo-link("infra/scaleway-train/LECCIONES_GPU_DE_PAGO.md")[`LECCIONES_GPU_DE_PAGO.md`] (preflight local gratuito, un paso de pago a la vez, destrucción verificada por API).
])

#block-banner(
  "C3 · Kernels portables",
  "Sustituir la atención softmax de un LLM por un estado O(1) y medir qué se pierde",
  "El híbrido GDN 3:1 recupera el 93 % de passkey (73 % a 32K) con el decode más rápido a 128K; los modelos 100 % O(1) no recuperan contexto largo",
  "5 tandas H100 + 5 GTX 1050",
)[
  Experimento controlado: mismos datos, misma semilla, mismos pasos y mismas evaluaciones para las cuatro variantes. Solo cambian el mezclador y cuántas capas sustituye.
]

== 1. Pregunta y diseño

La atención softmax guarda un _KV-cache_ que crece con el contexto: en `Qwen3-0.6B-Base`, 112 KiB por _token_ en FP16, es decir, 14 GiB a 128K. Los mezcladores de *estado fijo* sustituyen ese caché por un estado de tamaño constante:
- *Power Retention* (grado 2): estado de `9 216 × 128` por cabeza KV, más una compuerta aprendida `g_proj`.
- *Gated DeltaNet* (regla delta con compuertas): estado de `128 × 128` por cabeza KV, más `a_proj` y `b_proj`.

Se reutilizan las proyecciones Q/K/V/O, los MLP y los _embeddings_ originales; solo las compuertas son pesos nuevos. Los híbridos 3:1 conservan la atención softmax en las capas 3, 7, 11, 15, 19, 23 y 27, así que guardan 1/4 del KV de la base.

El protocolo tiene dos etapas:
+ *Destilación capa a capa* frente a la atención original: WikiText-2, secuencias de 128 _tokens_, GTX 1050.
+ *Metamorphosis* en la H100: KL frente al modelo original congelado (profesor) + CE.

#table(
  columns: (auto, 1fr),
  align: (left, left),
  [*Parámetro*], [*Valor (idéntico en las cuatro variantes)*],
  [Datos], [`1 221` pasos × `32 768` _tokens_ = *`40 009 728` _tokens_* de longcrawl64 (shards 0-7), semilla 0],
  [Optimización], [lr `3e-4` coseno (mín. 0,1, _warmup_ 50); pasos 977-1221 a 16K de contexto],
  [Pérdida], [KL(profesor) + CE por tramos de 1 024 _tokens_ dentro de `torch.utils.checkpoint`],
  [Kernels (paridad estricta)], [PR con `triton` (B=1 × ga=4); GDN con `fla` (GQA `repeat`, B=4 × ga=1); softmax con SDPA `FLASH_ATTENTION` forzado],
  [Evaluación], [PPL 1K-32K sin caché; passkey (semilla 7) y NIAH (semilla 11), 5 profundidades × 3 claves; HellaSwag, ARC-E y PIQA completos; GSM8K (100)],
)

== 2. Resultados

#table(
  columns: (auto, auto, auto, auto, auto, auto),
  align: (left, right, right, right, right, right),
  [*Métrica*], [*base*], [*`pr_100`*], [*`gdn_100`*], [*`pr_hybrid_3_1`*], [*`gdn_hybrid_3_1`*],
  [PPL held-out, inicial → final], [—], [`920 → 17,2`], [`108 → 24,1`], [`40 → 12,5`], [`89 → 12,8`],
  [PPL de eval 1K / 8K / 32K], [`17,0 / 12,0 / 11,4`], [`30,8 / 25,3 / 27,5`], [`34,7 / 29,3 / 32,5`], [`27,1 / 19,5 / 20,0`], [`27,1 / 19,8 / 19,8`],
  [Passkey / NIAH, media 2K-32K], [`100 / 100 %`], [`20 / 12 %`], [`2 / 0 %`], [`42 / 67 %`], [*`93 / 90 %`*],
  [Passkey a 32K], [`100 %`], [`20 %` (solo 1,0)], [`7 %`], [`13 %` (solo 1,0)], [*`73 %`*],
  [HellaSwag · ARC-E · PIQA], [`54 · 66 · 70 %`], [`34 · 47 · 62 %`], [`33 · 48 · 61 %`], [`35 · 44 · 60 %`], [`35 · 48 · 61 %`],
  [GSM8K (100), strict / flexible], [`52 / 52 %`], [`0 / 1 %`], [`0 / 3 %`], [`0 / 2 %`], [`0 / 0 %`],
  [H100: decode a 32K / 128K (tok/s)], [`56,2 / 31,6`], [`31,0 / 30,8`], [`39,6 / 39,6`], [`32,6 / 32,9`], [*`42,4 / 41,4`*],
  [H100: caché a 128K], [`14 340 MiB`], [`1 019 MiB`], [*`14 MiB`*], [`4 349 MiB`], [`3 595 MiB`],
  [H100: pico a 128K (prefill en una llamada)], [`18 899 MiB`], [`5 579 MiB`], [`13 072 MiB`], [`8 909 MiB`], [`16 137 MiB`],
  [GTX 1050 2 GB: contexto máximo], [OOM a 8K (`923 MiB` a 4K)], [`64K` (`1 551 MiB`)], [*`64K` (`489 MiB`)*], [OOM a 8K], [`16K` (`1 003 MiB`)],
  [GTX 1050 2 GB: decode en el máximo], [`0,83 tok/s` (4K)], [`3,04 tok/s`], [`3,15 tok/s`], [`1,83 tok/s` (4K)], [`0,84 tok/s` (16K)],
)

#admonicion("warning", "Cada fila de PPL se lee por separado", [
  La PPL *held-out* del entrenamiento (longcrawl64 shard 255, 8 secuencias) y la PPL *por longitud* de la evaluación son métricas distintas, con otro texto y otra longitud. No se cruzan entre sí.
])

== 3. Lectura

+ *Los modelos 100 % O(1) no recuperan contexto largo.* Todos los aciertos de passkey y NIAH de `pr_100` y `gdn_100` están en la profundidad 1,0, con la clave justo antes de la pregunta. Es memoria reciente. Entre ellos, PR gana en calidad (held-out 17,2 frente a 24,1) y GDN en coste: estado de 14 MiB, decode plano a 39,6 tok/s y 64K en 2 GB con 489 MiB.
+ *Siete capas softmax cambian el resultado.* Los dos híbridos bajan la PPL held-out a 12,5-12,8 y la PPL por longitud a ~20, y recuperan información del interior del contexto.
+ *GDN híbrido es el mejor modelo del estudio:*
  - acierta passkey en todas las profundidades hasta 16K, incluida la 0,0, donde todos los demás fallan;
  - conserva el 73 % a 32K, el doble del contexto de entrenamiento;
  - tiene el decode más rápido a 128K (41,4 tok/s, un 31 % más que la base).

  El híbrido PR empata en PPL, pero nunca acierta en la profundidad 0 y a 32K solo recupera la clave reciente.
+ *Tareas cortas: nadie recupera.* HellaSwag, ARC-E y PIQA quedan 8-22 puntos por debajo de la base en las cuatro variantes, y GSM8K cae a ~0. 40 M de _tokens_ no bastan para recuperar el razonamiento de varios pasos.
+ *En edge (2 GB), la elección depende del objetivo:*
  - `gdn_100` cabe hasta 64K con 489 MiB y decode plano;
  - `gdn_hybrid_3_1` llega a 16K (4 veces la base) con recuperación casi perfecta, pero su decode cae con el contexto (2,46 → 0,84 tok/s), porque las capas softmax leen un KV creciente;
  - el híbrido PR hace OOM a 8K como la base, porque el estado FP32 de 21 capas ocupa ~760 MiB más el KV de 7 capas.

== 4. Autopsia de memoria: el pico de GDN a 128K

Se ajustó el pico frente a la longitud en los _benchmarks_ de la H100, restando el caché medido. Todos los modelos tienen la misma ordenada, unos `1 166-1 184 MiB`: son los pesos BF16. Todos crecen lineales porque el _benchmark_ hace el prefill en una sola llamada. Lo que cambia es la pendiente: base y PR comparten un transitorio de *`26,5 KiB/token`*, y GDN llega a *`92,8 KiB/token`*.

Los ~66 KiB/_token_ extra vienen del mezclador:
- el modelo pasa `q`, `k`, `v` y las compuertas a FP32 antes de `fla`;
- el modo GQA `repeat` duplica `k`, `v`, `g` y `beta` de 8 a 16 cabezas.

En la GTX 1050 no aparece, porque allí el prefill va en tramos de 512 _tokens_. Ninguna optimización se aplicó, para no romper la paridad entre tandas:
- φ(Q)·S de PR en Tensor Cores;
- `fla` en BF16 y GQA `native`;
- prefill troceado;
- CUDA Graphs en el decode.

#admonicion("note", "Lección de método (1): la memoria pico", [
  Una cifra de memoria pico solo es comparable si se sabe *qué la produce*. El mismo modelo da 489 MiB en edge (prefill troceado) y 12,8 GiB en la H100 (prefill de 128K de una vez). Ajusta pico frente a $L$ y separa ordenada (pesos), caché y transitorio.
])

#admonicion("note", "Lección de método (2): los prompts cortos", [
  Los modelos convertidos siempre se entrenaron con ventanas de 8-16K y son malos en los primeros ~64 _tokens_. En WikiText-2 la PPL es ~175-215 en los _tokens_ 0-64 y ~22-27 en los 512-1024. Una prueba de carga con una frase de 5 _tokens_ «falla» aunque el modelo esté bien: valida siempre con cientos de _tokens_ de contexto.
])

== 5. Límites

- Una sola semilla, 40 M de _tokens_ y un modelo de 0,6 B: no hay intervalos de confianza sobre las diferencias.
- Held-out de 8 secuencias. Agujas con 3 claves por celda: una sola mueve la celda un 33 %.
- La columna «base» es el modelo original, no un control reentrenado con los mismos 40 M de _tokens_.
- Coste total: ~31,3 EUR en cinco tandas de H100 (Tanda 0 de entorno y tandas 1A, 1B, 2A y 2B), todas destruidas y verificadas por API. Hubo dos días sin stock de H100 ni de L40S en ninguna zona de Scaleway.

#pregunta("¿Por qué el 20 % de passkey de `pr_100` no demuestra memoria de contexto largo, y el 93 % de `gdn_hybrid_3_1` sí?", [
  Porque todos los aciertos de `pr_100` están en la profundidad 1,0: la clave está inmediatamente antes de la pregunta, dentro de lo que cualquier mezclador con compuerta de olvido conserva. En 0-0,75 acierta 0 de 3 a todas las longitudes. `gdn_hybrid_3_1` acierta en las cinco profundidades hasta 16K, incluida la clave al principio del contexto. Un resultado agregado oculta la curva por profundidad: mírala siempre.
])
