# Control (c) · Q8_0 frente a F16 · Qwen3.5-2B

> **Sustituida** por [`baseline_qwen35_2b_unsloth.md`](baseline_qwen35_2b_unsloth.md): los GGUF de esta nota venían de `titan0115`, fuente que el Anexo A (A1-rc4) no admite. Se conserva como registro de la medición.

Medición real, 2026-12-21. Comprueba el control (c) del Anexo A (`KLD < 0,01` para el Q8_0 frente a REF). Logs completos en `control_c_q8_0_qwen35_2b/`.

## Condiciones

- Mismos logits base y mismos flags que [`calibracion_kld_qwen35_2b.md`](calibracion_kld_qwen35_2b.md): `Qwen3.5-2B-F16.gguf` como base, `wiki.test.raw`, `-c 512`, 64 chunks, `-ngl 0 -lm none -fa on -b 128 -ub 128 -t 8`, binario del fork PrismML en Docker, GTX 1050.
- Candidato: `Qwen3.5-2B-Q8_0.gguf` de `titan0115/Qwen3.5-2B` (misma fuente que el F16). **No es una cuantización de un autor oficial**: no se encontró un repo GGUF oficial accesible de Qwen3.5-2B (`Qwen/Qwen3.5-2B-GGUF` no responde). El control se cumple con la fuente disponible; la palabra "oficial" del Anexo A queda sin verificar.
- Nota de método: se lanzó con `--chunks 32`, pero en modo `--kl-divergence` `llama-perplexity` usa los chunks guardados en `base.kld`; el log dice `computing over 64 chunks` y tiene 64 filas. La medición es, por tanto, de 64 chunks.

## Resultados

| Métrica | Valor |
| :-- | --: |
| Mean KLD | 0,000963 ± 0,000011 |
| IC95 bootstrap (`calibrate_noise.py`) | ±0,00004 |
| PPL(Q) frente a PPL(base) | 12,0722 frente a 12,0488 (ΔPPL +0,023 ± 0,007) |
| Same top p | 98,27 ± 0,10 % |
| RMS Δp | 0,765 ± 0,014 % |

```
chunks=64  KLD media=0.00096  SE bootstrap=0.00002  IC95 ±0.00004
```

## Lectura

- KLD = 0,00096, unas 10 veces por debajo del umbral propuesto (0,01): el control (c) se cumple con margen.
- Alcance: un solo modelo, un solo corpus y 64 chunks. No fija el umbral por sí solo; el valor sigue marcado `[PROPUESTO]` en el Anexo A hasta que lo confirme el dueño.
