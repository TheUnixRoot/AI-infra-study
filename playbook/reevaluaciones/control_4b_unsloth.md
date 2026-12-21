# Control previo y frontera FQ de Qwen3.5-4B · `rubric_version` v1.0 · `annex_version` A1

Fecha: 2026-12-21. Medido en Modal (L4, job `b4_ctl_4b`), con **llama.cpp oficial** (`1.2.0-dev`, build 13559, commit `6a72ead81`, imagen `ghcr.io/ggml-org/llama.cpp` `full-cuda`, digest en `infra/modal-train/modal_app.py`). Un solo arnés para todos los modelos: `llama-perplexity`, 64 chunks de 512 tokens de `wiki.test.raw` (SHA256 fijado, el mismo corpus que el baseline del 2B), `-fa on -b 128 -ub 128`. Logs en [`control_4b_unsloth/`](control_4b_unsloth/).
Fuentes: `unsloth/Qwen3.5-4B-GGUF` (Apache-2.0), revisión `e87f1764…`; `Theunixroot/Qwen3.5-4B-Exp007-GTX1050-GGUF`, revisión `af835d21…`. Todos los ficheros verificados por SHA256 antes de medir. REF = BF16 de unsloth.

## Controles (§3)

| Control | Resultado | Umbral | |
| :-- | --: | --: | :-: |
| (b) PPL de la REF, final frente a los chunks puntuados | 9,3834 frente a 9,3770 (0,07 %) | ≤ 1 % | ✅ |
| (c) Q8_0 frente a REF: KLD medio | 0,00206 (error estándar 0,00069) | < 0,01 | ✅ |

La familia 4B es **evaluable** en este arnés. El control (a) no aplica: hay un solo arnés.

## Frontera FQ y candidato (KLD medio frente a REF BF16)

| Modelo | MiB | KLD | Error estándar | SameTop | PPL |
| :-- | --: | --: | --: | --: | --: |
| REF BF16 | 8034 | 0 | – | 100 % | 9,377 |
| Q8_0 (control) | 4275 | 0,00206 | 0,00069 | 98,37 % | 9,388 |
| Q4_K_M (unsloth) | 2614 | 0,0202 | 0,0008 | 93,06 % | 9,500 |
| Q4_0 (unsloth) | 2464 | 0,0405 | 0,0013 | 90,59 % | 9,493 |
| UD-Q2_K_XL (unsloth) | 1851 | 0,2131 | 0,0032 | 79,30 % | 11,167 |
| UD-IQ2_M (unsloth) | 1678 | 0,2426 | 0,0034 | 77,67 % | 11,456 |
| UD-IQ2_XXS (unsloth) | 1450 | 0,5340 | 0,0057 | 67,25 % | 15,252 |
| **Exp007 IQ2_XXS-mix** | **1448** | **0,4402** | **0,0050** | **68,72 %** | **13,508** |

El IC95 es 1,96 × el error estándar. Exp007 (0,4402 ± 0,0097) frente al punto oficial más pequeño (UD-IQ2_XXS, 0,5340 ± 0,0112): la diferencia es −0,094 (IC95 sin pareo ±0,015). **Con pareo bloque a bloque** (KLD por bloque reconstruida de las medias acumuladas del log y validada: la media de los bloques coincide con el `Mean KLD` impreso; bootstrap de 20 000 remuestreos sobre 64 bloques de 512 tokens, `infra/modal-train/kld_blocks.py`): ΔKLD(Exp007 − UD-IQ2_XXS) = **−0,0938, IC95 [−0,1047, −0,0831]** y ΔSameTop = **+1,47 pp, IC95 [+0,79, +2,14]**. Ruido pareado Q4_0 − Q4_K_M: +0,0203, IC95 [+0,0183, +0,0224]. Cruce de validación: el KLD dev de Exp007 medido en su día en otro arnés fue 0,4382; aquí 0,4402.

## Limitaciones

- Tamaño en disco, no VRAM: Exp007 pesa 2 MiB menos que UD-IQ2_XXS; la VRAM no se midió en este job.
- No hay ningún punto oficial ≤ 1448 MiB (por debajo solo existen modelos ternarios), así que "FQ a la memoria del candidato" es el punto oficial más cercano por arriba. El dueño de la rúbrica confirma (2026-12-21) que es la lectura buscada: ese hueco es el interés de la clase B.
- `PQ2_0` solo existe en el fork PrismML: `Qwen3.5-4B-KLQAT-PQ2_0` y `Ternary-Bonsai-2-4B` **no** están medidos aquí.
- Una sola ejecución; el modelo es determinista y la única aleatoriedad es el remuestreo del bootstrap (semilla fija 20261221).
