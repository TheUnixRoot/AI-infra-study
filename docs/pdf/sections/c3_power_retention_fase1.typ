#import "../theme.typ": *

= Informe Técnico · Atención de Estado Fijo en `Qwen3-0.6B-Base`: Power Retention frente a Gated DeltaNet (Fase 1)

#pill("[CLD] H100 PCIe 80 GB · 3 tandas", col: navy) #pill("[LOC-PC] GTX 1050 2 GB (sm_61)", col: teal) #pill("~18,2 EUR", col: amber) #pill("Apache-2.0 · safetensors + código", col: purple)

#admonicion("abstract", "Alcance, artefactos y enlaces", [
  Cierre de la *Fase 1* del proyecto `power-retention-sm61`. Se parte del mismo `Qwen/Qwen3-0.6B-Base` y se sustituyen las *28 capas* de atención softmax por un mezclador de estado fijo: *Power Retention* (`pr_100`) o *Gated DeltaNet* (`gdn_100`). Después se reentrena con el *mismo* presupuesto de 40 M de _tokens_ y se mide calidad, contexto largo y coste de inferencia en una H100 y en una GTX 1050 de 2 GB.
  - _Pesos, código, parches del fork de `retention` y métricas JSON (Apache-2.0):_ #link("https://huggingface.co/Theunixroot/Qwen3-0.6B-Base-PowerRetention-100")[`Theunixroot/Qwen3-0.6B-Base-PowerRetention-100`] y #link("https://huggingface.co/Theunixroot/Qwen3-0.6B-Base-GatedDeltaNet-100")[`Theunixroot/Qwen3-0.6B-Base-GatedDeltaNet-100`].
  - _Tabla consolidada:_ `metrics/fase1_comparativa.json` en cualquiera de los dos repos. La genera `scripts/fase1_summary.py` a partir de los JSON medidos; ninguna cifra está escrita a mano.
  - _Disciplina de GPU de pago aplicada:_ #repo-link("infra/scaleway-train/LECCIONES_GPU_DE_PAGO.md")[`LECCIONES_GPU_DE_PAGO.md`] (preflight local gratuito, un paso de pago a la vez, destrucción verificada por API).
])

#block-banner(
  "C3 · Kernels portables",
  "Sustituir la atención softmax de un LLM por un estado O(1) y medir qué se pierde",
  "Calidad gana PR (PPL held-out 17,2 frente a 24,1); coste gana GDN (estado de 14 MiB, decode plano a 39,6 tok/s hasta 128K); ninguno recupera contexto largo",
  "3 tandas H100 + 2 GTX 1050",
)[
  Experimento controlado: mismos datos, misma semilla, mismos pasos y mismas evaluaciones para las dos variantes. Lo único que cambia es el mezclador de secuencia.
]

== 1. Pregunta y diseño

La atención softmax guarda un _KV-cache_ que crece con el contexto: en `Qwen3-0.6B-Base`, 112 KiB por _token_ en FP16, es decir, 14 GiB a 128K. Los mezcladores de *estado fijo* sustituyen ese caché por un estado de tamaño constante:
- *Power Retention* (grado 2): estado de `9 216 × 128` por cabeza KV, más una compuerta aprendida `g_proj`.
- *Gated DeltaNet* (regla delta con compuertas): estado de `128 × 128` por cabeza KV, más `a_proj` y `b_proj`.

En los dos casos se reutilizan las proyecciones Q/K/V/O, los MLP y los _embeddings_ originales; solo las compuertas son pesos nuevos.

El protocolo tiene dos etapas:
+ *Destilación capa a capa* de cada mezclador frente a la atención original: WikiText-2, secuencias de 128 _tokens_, GTX 1050.
+ *Metamorphosis* en la H100: KL frente al modelo original congelado (profesor) + CE.

#table(
  columns: (auto, 1fr),
  align: (left, left),
  [*Parámetro*], [*Valor (idéntico en `pr_100` y `gdn_100`)*],
  [Datos], [`1 221` pasos × `32 768` _tokens_ = *`40 009 728` _tokens_* de longcrawl64 (shards 0-7), semilla 0],
  [Optimización], [lr `3e-4` coseno (mín. 0,1, _warmup_ 50); pasos 977-1221 a 16K de contexto],
  [Pérdida], [KL(profesor) + CE por tramos de 1 024 _tokens_ dentro de `torch.utils.checkpoint`],
  [Kernels (paridad estricta)], [PR con `triton` (B=1 × ga=4); GDN con `fla` (GQA `repeat`, B=4 × ga=1); base con SDPA `FLASH_ATTENTION` forzado],
  [Evaluación], [PPL 1K-32K sin caché; passkey (semilla 7) y NIAH (semilla 11), 5 profundidades × 3 claves; HellaSwag, ARC-E y PIQA completos; GSM8K (100)],
)

== 2. Resultados

#table(
  columns: (auto, auto, auto, auto),
  align: (left, right, right, right),
  [*Métrica*], [*base*], [*`pr_100`*], [*`gdn_100`*],
  [PPL held-out del entrenamiento, inicial → final], [—], [`920 → 17,2`], [`108 → 24,1`],
  [PPL de eval a 1K / 8K / 32K], [`17,0 / 12,0 / 11,4`], [`30,8 / 25,3 / 27,5`], [`34,7 / 29,3 / 32,5`],
  [Passkey, media 2K-32K], [`100 %`], [`20 %`], [`2 %`],
  [NIAH, media 2K-32K], [`100 %`], [`12 %`], [`0 %`],
  [HellaSwag · ARC-E · PIQA], [`54 · 66 · 70 %`], [`34 · 47 · 62 %`], [`33 · 48 · 61 %`],
  [GSM8K (100), strict / flexible], [`52 / 52 %`], [`0 / 1 %`], [`0 / 3 %`],
  [H100: decode a 32K / 128K], [`56,2 / 31,6 tok/s`], [`31,0 / 30,8 tok/s`], [*`39,6 / 39,6 tok/s`*],
  [H100: caché a 128K], [`14 340 MiB` (KV)], [`1 019 MiB` (estado FP32)], [*`14 MiB`*],
  [H100: pico a 128K (prefill en una llamada)], [`18 899 MiB`], [`5 579 MiB`], [`13 072 MiB`],
  [GTX 1050 2 GB: contexto máximo / pico], [OOM a `8 193` (`923 MiB` a 4K)], [`64K / 1 551 MiB`], [*`64K / 489 MiB`*],
  [GTX 1050 2 GB: decode en el máximo], [`0,83 tok/s` (4K)], [`3,04 tok/s`], [`3,15 tok/s`],
)

#admonicion("warning", "Cada fila de PPL se lee por separado", [
  La PPL *held-out* del entrenamiento (longcrawl64 shard 255, 8 secuencias: `17,2` frente a `24,1`) y la PPL *por longitud* de la evaluación (`25,3 / 27,5` frente a `29,3 / 32,5` a 8K / 32K) son métricas distintas, con otro texto y otra longitud. No se cruzan: comparar el `17,2` de una con el `29,3` de la otra es un error.
])

== 3. Lectura

+ *Calidad: gana Power Retention.* Con los mismos 40 M de _tokens_, `pr_100` queda unos 7 puntos por debajo en PPL held-out y 4-5 puntos por debajo en PPL por longitud. Además parte de mucho más lejos (920 frente a 108), así que recupera más con el mismo presupuesto.
+ *Contexto largo: ninguno de los dos.* Todos los aciertos de passkey y NIAH de `pr_100` están en la *profundidad 1,0*, con la clave justo antes de la pregunta. En las profundidades 0-0,75, los dos modelos dan 0 en todas las longitudes. Es memoria reciente, no recuperación. La base da 100 %.
+ *Tareas cortas: empate entre los dos*, 8-20 puntos por debajo de la base. GSM8K cae a ~0 en los dos: 40 M de _tokens_ no bastan para recuperar el razonamiento de varios pasos.
+ *Coste de inferencia: gana Gated DeltaNet.* El estado ocupa 14 MiB, frente a 1 019 MiB de PR y 14 GiB de KV de la base a 128K. El decode es plano a 39,6 tok/s, por encima de la base y de PR a 128K. Además está limitado por el lanzamiento de kernels (la GPU trabaja 4,9 de cada 25,3 ms), así que tiene margen con CUDA Graphs.
+ *Edge 2 GB: los dos O(1) llegan a 64K donde la base hace OOM a 8K.* GDN lo hace con un tercio de la VRAM de PR y un prefill unas 6,6 veces más rápido. El decode empata (~3 tok/s) porque lo domina el desempaquetado INT4 (231-236 de 315-332 ms/_token_), no el mezclador.

== 4. Autopsia de memoria: el pico de 12,8 GiB de GDN a 128K

Se ajustó el pico frente a la longitud en los cuatro _benchmarks_ de la H100, restando el caché medido. Todos los modelos tienen la misma ordenada, unos `1 166-1 184 MiB`: son los pesos BF16. Todos crecen lineales porque el _benchmark_ hace el prefill en una sola llamada. Lo que cambia es la pendiente: base y PR comparten un transitorio de *`26,5 KiB/token`* (MLP y flujo residual), y GDN llega a *`92,8 KiB/token`*.

Los ~66 KiB/_token_ extra vienen del mezclador:
- el modelo pasa `q`, `k`, `v` y las compuertas a FP32 antes de `fla`, así que el kernel trabaja entero en FP32;
- el modo GQA `repeat` duplica `k`, `v`, `g` y `beta` de 8 a 16 cabezas.

En la GTX 1050 no aparece, porque allí el prefill va en tramos de 512 _tokens_.

Ninguna de las optimizaciones identificadas se aplicó, para no romper la paridad entre tandas:
- φ(Q)·S de PR en Tensor Cores;
- `fla` en BF16 y GQA `native`;
- prefill troceado;
- CUDA Graphs en el decode.

#admonicion("note", "Lección de método", [
  Una cifra de memoria pico solo es comparable si se sabe *qué la produce*. El mismo modelo da 489 MiB en edge (prefill troceado) y 12,8 GiB en la H100 (prefill de 128K de una vez). Antes de comparar mezcladores, ajusta pico frente a $L$ y separa ordenada (pesos), caché y transitorio.
])

== 5. Límites y Fase 2

- Una sola semilla, 40 M de _tokens_ y un modelo de 0,6 B: no hay intervalos de confianza sobre las diferencias.
- Held-out de 8 secuencias. Agujas con 3 claves por celda: una sola mueve la celda un 33 %.
- La columna «base» es el modelo original, no un control reentrenado con los mismos 40 M de _tokens_.
- *Fase 2, preparada y pendiente de stock:* los híbridos 3:1, con 21 capas O(1) + 7 softmax en las capas 3, 7, …, 27 (`pr_hybrid_3_1` y `gdn_hybrid_3_1`). Siguen el mismo protocolo, con preflight en verde y peor caso de 10,27 y 7,88 EUR. Scaleway no tuvo H100 ni L40S en ninguna zona entre el 15 y el 16 de diciembre de 2026.

#pregunta("¿Por qué el 20 % de passkey de `pr_100` no demuestra memoria de contexto largo?", [
  Porque todos sus aciertos están en la profundidad 1,0: la clave está inmediatamente antes de la pregunta, dentro de la ventana que cualquier mezclador con compuerta de olvido conserva. En las profundidades 0-0,75 acierta 0 de 3 a todas las longitudes. Un resultado agregado (`20 %`) oculta que la curva por profundidad es un escalón en el último punto.
])
