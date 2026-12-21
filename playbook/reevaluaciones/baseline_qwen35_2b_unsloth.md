# Baseline de cuantización · Qwen3.5-2B · GGUF de unsloth

Medición real, 2026-12-21. Sustituye a [`calibracion_kld_qwen35_2b.md`](calibracion_kld_qwen35_2b.md) y a [`control_c_q8_0_qwen35_2b.md`](control_c_q8_0_qwen35_2b.md), cuyos GGUF venían de `titan0115`. Logs completos, salidas de `calibrate_noise.py` y lanzadores en `baseline_qwen35_2b_unsloth/`.

## Condiciones

- Fuente de los GGUF: `unsloth/Qwen3.5-2B-GGUF`, revisión `f6d5376be1edb4d416d56da11e5397a961aca8ae` (Apache-2.0, base `Qwen/Qwen3.5-2B`), con SHA256 verificado en cada descarga. No hay un repo GGUF oficial accesible de Qwen3.5-2B (`Qwen/Qwen3.5-2B-GGUF` no responde); por la regla del Anexo A se usa unsloth.
- Referencia (REF): `Qwen3.5-2B-BF16.gguf` de esa revisión (SHA256 `dc11be2c…9f1`). El `base.kld` resultante pesa 8,1 GB y no se versiona.
- Q4_0 propio (*one shot*): `llama-quantize` directo desde el BF16, sin imatrix ni QAT, en el mismo harness.
- Corpus `wikitext-2-raw/wiki.test.raw`, `-c 512`, 64 chunks (mismos para todos), `-ngl 0 -lm none -fa on -b 128 -ub 128 -t 8`; binario del fork PrismML en Docker, GTX 1050 (2 GB). Se usa `-ngl 0` porque con 2 GB de VRAM el cálculo de logits con `-b 128` (vocabulario de 248 k) agota la memoria.
- Nota de método: en modo `--kl-divergence`, `llama-perplexity` usa los chunks guardados en `base.kld` e ignora `--chunks`.

## Resultados (KLD frente al BF16)

| Cuantización | Mean KLD | IC95 (script) | ΔPPL | Same top p | RMS Δp |
| :-- | --: | --: | --: | --: | --: |
| Q4_0 propio (*one shot*) | 0,0804 ± 0,0009 | ±0,0026 | +1,152 ± 0,053 | 85,74 ± 0,27 % | 7,21 % |
| Q4_0 unsloth | 0,0495 ± 0,0006 | ±0,0015 | +0,715 ± 0,040 | 88,36 ± 0,25 % | 5,63 % |
| Q4_K_M unsloth | 0,0236 ± 0,0003 | ±0,0009 | +0,319 ± 0,025 | 92,16 ± 0,21 % | 3,89 % |
| Q8_0 unsloth | 0,00099 ± 0,00001 | ±0,00003 | +0,025 ± 0,007 | 98,30 ± 0,10 % | 0,77 % |

PPL de la REF en los chunks puntuados: 12,0486. PPL final de `llama-perplexity` sobre el BF16: 12,0565 ± 0,263.

## Comparaciones pareadas (`calibrate_noise.py`, 64 chunks)

| Par | ΔKLD media | SE bootstrap | IC95 |
| :-- | --: | --: | --: |
| Q4_0 propio frente a Q4_0 unsloth (*one shot* frente a publicado) | +0,03083 | 0,00101 | ±0,00197 |
| Q4_0 unsloth frente a Q4_K_M unsloth | +0,02590 | 0,00061 | ±0,00119 |

## Controles

- **(b) PPL de la REF frente a `llama-perplexity`:** 12,0486 frente a 12,0565, diferencia del 0,07 % (≤ 1 %).
- **(c) Q8_0 frente a REF:** KLD 0,00099, unas 10 veces por debajo de 0,01.

## Lectura

- El ruido pareado de ΔKLD con 64 bloques es de ±0,0012 a ±0,0020. El δ = 0,005 del Anexo A queda en 2,5× el mayor.
- El Q4_0 publicado es sensiblemente mejor que el *one shot* (KLD 0,0495 frente a 0,0804). No se ha verificado cómo lo produce unsloth (por ejemplo, si usa imatrix).
- Con la fuente anterior (`titan0115`), el Q4_K_M daba KLD 0,0429, casi el doble que el de unsloth (0,0236): la fuente importa, y por eso el Anexo A la fija.
- Alcance: un solo modelo, un solo corpus y 64 chunks. Se revalida al añadir una familia.
