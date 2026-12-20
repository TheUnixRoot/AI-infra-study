# Anexo A · parámetros de la rúbrica · `annex_version` A1-rc1

> Los valores marcados **[PROPUESTO]** son una propuesta que el dueño debe confirmar antes de congelar. Cambiar el anexo crea `A2`, `A3`…; el cuerpo de la rúbrica no cambia.

| Parámetro | Valor |
| :-- | :-- |
| Estadística | Bootstrap pareado, B ≥ 1000 remuestreos, IC95, **por bloques de 512 tokens**; mínimo **64 bloques** por evaluación **[PROPUESTO]** |
| δ (ΔKLD admitido en A) | 0,01 **[PROPUESTO]**; δ′ (ΔSameTop) = 1,0 pp **[PROPUESTO]** |
| Variante de "Q4" por familia | La cuantización oficial Q4 publicada por el autor (p. ej. Q4_0 QAT de Gemma). Si no hay, Q4_K_M de `llama.cpp` con imatrix de calibración documentada, producida en el mismo harness (se anota como *FQ propia*) |
| Fuente de respaldo | Solo cuantizaciones oficiales o producidas en el mismo harness; nunca cifras de terceros |
| Ventana de RC | ±10 % de VRAM y mismo propósito |
| Puerta de identidad entre harnesses | KLD < 1e-3 y SameTop > 99,5 % (valores de `b3_2_gemma4_edge/identity_gate.py`) |
| Control (b): PPL base vs `llama-perplexity` | Diferencia ≤ 1 % **[PROPUESTO]** |
| Control (c): Q8_0 oficial vs REF | KLD < 0,01 **[PROPUESTO]** |
| Disyunción de corpus | 0 ventanas de 32 tokens compartidas entre calibración, entrenamiento y evaluación (criterio ya aplicado en b3_4 §8 y b3_6) |
| Tarea de recuperación (estado acotado) | NIAH o RULER a 4K y 32K **[PROPUESTO]**; se fija la versión antes de lanzar |
| Suite de tareas | La declarada en el `spec`, con hash; diferencia pareada por ítem frente al Q4 del base, IC bootstrap |
| Corpus y splits | Se fijan por hash en el `spec` de cada experimento; los de referencia actuales se listan al congelar A1 |
| Commit del harness | Se anota en cada `metrics.json` |
