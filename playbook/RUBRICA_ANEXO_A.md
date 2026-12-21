# Anexo A · parámetros de la rúbrica · `annex_version` A1 (2026-12-21)

> Valores aprobados por el dueño y respaldados por las mediciones de `reevaluaciones/`. Cambiar el anexo crea `A2`, `A3`…; el cuerpo de la rúbrica (`v1.0`) no cambia.

| Parámetro | Valor |
| :-- | :-- |
| Estadística | Bootstrap pareado, B ≥ 1000 remuestreos, IC95, **por bloques de 512 tokens**; mínimo **64 bloques** por evaluación |
| δ (ΔKLD admitido en A) | **0,005**; δ′ (ΔSameTop) = **1,0 pp**. Calibrados con [`reevaluaciones/baseline_qwen35_2b_unsloth.md`](reevaluaciones/baseline_qwen35_2b_unsloth.md) (Qwen3.5-2B, GGUF de unsloth, 64 bloques): IC95 pareado de ΔKLD = ±0,0020 (Q4_0 propio frente a publicado) y ±0,0012 (Q4_0 frente a Q4_K_M de unsloth); δ = 2,5× el mayor ruido y ≈ 21 % de la KLD del Q4_K_M de unsloth (0,0236). ΔSameTop: SE individuales de 0,21–0,27 pp en los Q4 (δ′ queda por encima del ruido). Un solo modelo y corpus: se revalida el ruido al añadir una familia nueva |
| Variante de "Q4" por familia | Se produce siempre un **Q4_0 propio** (*one shot*: `llama-quantize` directo desde el F16/BF16 de referencia, sin imatrix ni QAT, en el mismo harness) y se compara con el **Q4 publicado**: el oficial del autor (p. ej. Q4_0 QAT de Gemma) y, si no hay oficial, el de unsloth. El propio mide lo que se consigue de un solo disparo; el publicado es la vara de medir. Si no existe ningún Q4 publicado, la referencia es el propio (se anota como *FQ propia*) |
| Fuente de respaldo y de GGUF | Solo cuantizaciones oficiales del autor o, si no hay, las de unsloth (`unsloth/<modelo>-GGUF`); o producidas en el mismo harness. Nunca cifras de terceros ni GGUF de otros repos |
| Ventana de RC | ±10 % de VRAM y mismo propósito |
| Puerta de identidad entre harnesses | KLD < 1e-3 y SameTop > 99,5 % (valores de `b3_2_gemma4_edge/identity_gate.py`) |
| Control (b): PPL base vs `llama-perplexity` | Diferencia ≤ 1 % (medido en Qwen3.5-2B: 0,07 %) |
| Control (c): Q8_0 publicado vs REF | KLD < 0,01 (medido en Qwen3.5-2B con GGUF de unsloth: 0,00099) |
| Disyunción de corpus | 0 ventanas de 32 tokens compartidas entre calibración, entrenamiento y evaluación (criterio ya aplicado en b3_4 §8 y b3_6) |
| Tarea de recuperación (estado acotado) | **RULER v1** (`NVIDIA/RULER`, Apache-2.0), rama `rulerv1-ns` en el commit `e8bbff6` (2025-11-13); la rama `main` del repo está marcada como obsoleta por sus autores. Las 13 configuraciones de tareas por defecto, a **4K y 32K**, con datos generados con el tokenizer del modelo evaluado y semilla fija. El pipeline vigente usa NeMo-Skills con vLLM, SGLang o TensorRT-LLM: no corre en la GTX 1050, es una unidad `[PREP]` + `[CLD]`. Se confirma el commit antes de lanzar |
| Suite de tareas | La declarada en el `spec`, con hash; diferencia pareada por ítem frente al Q4 del base, IC bootstrap |
| Corpus y splits | Se fijan por hash en el `spec` de cada experimento; corpus de referencia: WikiText-2 raw (`wiki.test.raw`), `-c 512`, 64 bloques; su hash se anota en el `metrics.json` de cada experimento |
| Commit del harness | Se anota en cada `metrics.json` |
