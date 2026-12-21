# Calibración de ruido de la KLD · Qwen3.5-2B (Q4_0 frente a Q4_K_M)

> **Sustituida** por [`baseline_qwen35_2b_unsloth.md`](baseline_qwen35_2b_unsloth.md): los GGUF de esta nota venían de `titan0115`, fuente que el Anexo A (A1-rc4) no admite. Se conserva como registro de la medición.

Medición real, no ilustrativa. Ejecutada el 2026-12-20 con `playbook/calibrate_noise.py` sobre los logs de `llama-perplexity` (logs completos en `calibracion_kld_qwen35_2b/`).

## Condiciones

- Modelo base: `Qwen3.5-2B-F16.gguf`. Candidatos: `Q4_0` (cuantizado con `llama-quantize` desde el F16) y `Q4_K_M` (oficial, descargado).
- Corpus: `wikitext-2-raw/wiki.test.raw`, `-c 512`, `--chunks 64` (mismos chunks para ambos candidatos, requisito del cálculo pareado).
- Binario: fork PrismML (`b3_1_hadamard_bonsai/.build/bin-prism`) dentro del contenedor `ai-infra-study:llama-cuda12.6`, en una GTX 1050 (2 GB).
- Flags: `-ngl 0 -lm none -fa on -b 128 -ub 128 -t 8`. Se usó `-ngl 0` en lugar de `-ngl 99` porque con 2 GB de VRAM el cálculo de logits con `-b 128` (vocabulario de 248 k) agota la memoria (ver `b3_1_hadamard_bonsai/README.md`).
- Los logits base (`base.kld`, 8,1 GB) no se versionan; se regeneran con el primer comando de la receta.

## Resultados

| Candidato | Mean KLD | PPL(Q) | ΔPPL frente a base |
| :-- | --: | --: | --: |
| Q4_0 | 0,0802 ± 0,0009 | 13,202 | +1,153 |
| Q4_K_M | 0,0429 ± 0,0005 | 12,562 | +0,513 |

PPL base (en los chunks puntuados): 12,0488. PPL final del F16: 12,0567 ± 0,263.

Salida de `calibrate_noise.py` (pareado):

```
chunks=64  Δ KLD media=+0.03731  SE bootstrap (pareado)=0.00102  IC95 ±0.00200
→ δ_KLD no debería ser menor que 0.00200 con esta muestra (más chunks lo reducen ~1/√n)
```

## Lectura

- Con 64 chunks, la diferencia de KLD entre dos cuantizaciones cercanas se mide con un IC95 de ±0,0020, es decir, ~5 % de la diferencia observada entre Q4_0 y Q4_K_M. Un δ_KLD inferior a 0,0020 no se distingue del ruido con esta muestra.
- Alcance: un solo modelo (2B), un solo corpus y 64 chunks (32 768 tokens puntuados). No se extrapola a otros modelos ni a otro `n_ctx`.
