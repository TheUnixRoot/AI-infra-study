# exp-prelude · S0-S1 (Prelude 9B base) · `rubric_version` v1.0 · `annex_version` A1

Fecha: 2026-12-21. Modelo: `openeurollm/prelude-base`, revisión `39a614cf` (Apache-2.0, Qwen3, 36 capas, vocabulario 262145). Arnés único: llama.cpp oficial `1.2.0-dev` (build 13559, commit `6a72ead81`) en L4, 64 chunks de 512 tokens de `wiki.test.raw`. Solo inglés (WikiText-2): el caso multilingüe europeo no se mide. Evidencia en [`exp_prelude/`](exp_prelude/).

## Fidelidad del GGUF y controles

| Comprobación | Resultado | Umbral |
| :-- | --: | --: |
| Paridad de ids de `llama-tokenize` frente a HF (301 741 tokens) con el conversor tal cual | 1 id distinto (el primero) | 0 |
| Igual, con `tokenizer.ggml.add_space_prefix=false` | **0 distintos** | 0 |
| PPL HF transformers (BF16, GPU) frente a llama.cpp, 8 chunks | 6,8532 frente a 6,8404 (0,19 %) | ≤ 1 % |
| Control (b): PPL final de la REF frente a la puntuada | 0,05 % | ≤ 1 % |
| Control (c): KLD del Q8_0 propio frente a la REF | 0,000921 | < 0,01 |
| Ruido pareado ΔKLD(Q4_0 − Q4_K_M), semianchura del IC95 | 0,0012 | ≤ 0,002 |

REF: BF16 convertido por nosotros (no hay GGUF oficial ni de unsloth del base), PPL 6,5632 en 64 chunks. El conversor no escribe `add_space_prefix` y llama.cpp añade entonces un prefijo de espacio que el modelo (`prepend_scheme: never`) no vio en entrenamiento; se corrige con un envoltorio.

## Frontera FQ propia (one-shot desde el BF16, sin imatrix)

| Modelo | MiB | KLD | SameTop | PPL |
| :-- | --: | --: | --: | --: |
| Q2_K | 3625 | 0,3352 | 73,24 % | 9,01 |
| Q3_K_M | 4472 | 0,0610 | 87,72 % | 6,96 |
| Q4_0 | 5150 | 0,0420 | 89,57 % | 6,78 |
| Q4_K_M | 5391 | 0,0197 | 93,09 % | 6,69 |

Pareado (bootstrap de 64 bloques): Q4_0 − Q4_K_M = +0,0223 [+0,0211, +0,0235]; Q3_K_M − Q4_0 = +0,0190 [+0,0166, +0,0214]; Q2_K − Q3_K_M = +0,2742 [+0,2655, +0,2836].
No hay punto propio por debajo de 3625 MiB: los tipos de menos bits exigen imatrix y se generan en S2 con la misma imatrix que el candidato.

## Referencia de comunidad (mradermacher): no sirve como RC de este base

Las 13 cuantizaciones de `mradermacher/prelude-base-GGUF` y `-i1-GGUF` dieron KLD ≈ 19-22 y SameTop ≈ 0,5 % **en todos los niveles**, con PPL de 1,1·10⁹ a 2,3·10¹⁰ (sube con la calidad de la cuantización, no baja). Dos causas, ambas comprobadas:

1. **Fallo de nuestro arnés.** El log de cada una dice `kl_divergence: inconsistent vocabulary (262145 vs 262272)`: llama.cpp solo avisa y sigue leyendo el `base.kld` con el vocabulario de la REF (262145) mientras el modelo entrega logits de 262272 por posición, así que las filas se desalinean. Las cifras de KLD, SameTop y PPL de esas 13 mediciones **no son válidas**. (Visible en los logs guardados; lo localizó el agente de investigación y lo verifiqué en `log_rc_i1_iq1_s.txt` y `log_rc_std_q4_k_m.txt`.)
2. **Son otro checkpoint.** El `main` del 16-nov (`1ef9b614`: 4 shards `model-0000X-of-00004.safetensors`, `rope_theta=100000`, contexto 4096, `vocab_size=262272`) tiene pesos distintos del `main` actual (un solo `model.safetensors`, oid `b96c999f…`, `rope_theta=2e7`, contexto 262144, 262145 tokens); el commit "Replace with prelude-long" (25-nov, `4eafcf90`) cambió los pesos. mradermacher cuantizó el de noviembre (su cabecera: `mradermacher.quantized_at=2026-11-16`, `freq_base=100000`, `context_length=4096`, tensores de 262272 filas). Su KLD frente a nuestra REF mediría la diferencia entre checkpoints, no la calidad de la cuantización.

**Corrección de lo que escribí antes:** la hipótesis del RoPE era errónea (1e5 es lo correcto para *ese* checkpoint; `--rope-freq-base 20000000` lo empeoraría) y mis cifras de PPL (124 595 a 3,2 M) eran una lectura errónea de dos columnas pegadas.
**Conclusión:** no hay RC válida para este base; B+ no es evaluable con estas cuantizaciones. El único candidato es `mradermacher/prelude-long-GGUF` (cabecera con `freq_base=2e7`, 262145 tokens), cuyos pesos serían los actuales por el nombre del commit, **sin comprobar** (`openeurollm/prelude-long` ya no es accesible). No se mide: decisión del dueño de no gastar en modelos ajenos.

## S2-S5: candidato Exp007 adaptado frente a la FQ propia con imatrix (medido)

Misma REF (BF16, `base.kld` de S1a), mismo arnés, 64 chunks de `wiki.test`. Todas las cuantizaciones de esta tabla llevan **la misma imatrix** (96 chunks de `wiki.train`; 0 ventanas de 32 tokens compartidas con valid y test). El candidato es una sola variante fijada antes de medir: IQ2_XXS base, `token_embd` y `output` en Q3_K (sin atar), `ffn_down` de los 8 bloques de cada extremo en IQ3_XXS, `attn_v` y `attn_output` en Q4_K. Smoke previo en `wiki.valid`: PPL 1,38× de la REF y KLD 0,352 frente a 0,398.

| Modelo | Disco MiB | VRAM 4K MiB | VRAM 32K MiB | KLD | SameTop | PPL |
| :-- | --: | --: | --: | --: | --: | --: |
| IQ1_S | 2456 | 3435 | 7467 | 1.0590 ± 0.0080 | 56.51 % | 19.09 |
| IQ1_M | 2590 | 3685 | 7717 | 0.6873 ± 0.0064 | 64.62 % | 13.15 |
| IQ2_XXS | 2813 | 3793 | 7825 | 0.3983 ± 0.0041 | 72.64 % | 9.74 |
| **Candidato (Exp007 adaptado)** | 2924 | 3799 | 7831 | 0.3643 ± 0.0037 | 71.66 % | 9.43 |
| IQ2_XS | 3009 | 3989 | 8021 | 0.2827 ± 0.0032 | 76.38 % | 8.70 |
| IQ2_S | 3214 | 4089 | 8121 | 0.2498 ± 0.0029 | 77.68 % | 8.39 |
| IQ2_M | 3392 | 4267 | 8299 | 0.1868 ± 0.0022 | 80.44 % | 7.85 |
| IQ3_XXS | 3695 | 4571 | 8603 | 0.1001 ± 0.0013 | 85.17 % | 7.20 |

REF PPL 6,56. VRAM = pico de `nvidia-smi` menos la línea base de la GPU, KV f16, flash-attn, `-b/-ub 512`, offload completo (`-ngl 99`). **Ninguna cabe en 2 GiB** (solo los pesos del candidato son 2,86 GiB).

Pareado (bootstrap de 64 bloques): ΔKLD(cand − IQ2_XXS) = −0,0340 [−0,0417, −0,0262]; ΔKLD(cand − IQ2_XS) = +0,0816 [+0,0734, +0,0896].

**Lectura (el veredicto lo decide el dueño):**
- Por la letra de §5 (FQ escalón, sin interpolar), a 4K y a 32K el candidato pesa 6 MiB más de VRAM que IQ2_XXS, así que `FQ(VRAM del candidato)` es IQ2_XXS (KLD 0,398), y el candidato queda por debajo con el IC95 completo: **cumple B**.
- **Salvedad fuerte:** es un B débil. IQ2_XS pesa solo 85 MiB más en disco (190 MiB en VRAM) y su KLD es 0,283, mucho mejor que el 0,364 del candidato; el candidato queda por **encima** de la recta IQ2_XXS–IQ2_XS (interpolada daría ≈ 0,333). La receta de Exp007 mejora a IQ2_XXS uniforme, pero gasta ese espacio peor que el escalón siguiente.
- SameTop del candidato 71,66 ± 0,35 % frente a 72,64 ± 0,35 % de IQ2_XXS: no mejora (no se calculó el IC pareado; la diferencia, 0,97 pp, está justo bajo δ′ = 1,0 pp).
- La FQ aquí es **propia** (no hay cuantizaciones oficiales del 9B, A1): las IQ con imatrix las generé yo con la misma receta de `llama-quantize`. No existe RC válida, así que **B+ no es evaluable**.

**Desviaciones de la rúbrica (declaradas):** la memoria se midió con `nvidia-smi` (pico menos línea base), no con el allocator del runtime como pide §2 (el parseo de buffers del log salió vacío). La diferencia entre modelos es consistente (misma sobrecarga constante), pero las cifras absolutas no son las de la rúbrica. Solo inglés (WikiText-2). Una sola variante del candidato. Alcance: este tamaño y esta configuración, sin extrapolar.

## Publicación (2026-12-21)

**Clase asignada por el dueño: B** (la rúbrica no tiene rangos; el margen débil queda dicho arriba y en la ficha). Publicado en [`Theunixroot/prelude-base-GGUF`](https://huggingface.co/Theunixroot/prelude-base-GGUF) (revisión `d60d935260`, público, Apache-2.0): **12 GGUF** (candidato, 7 FQ con imatrix y las 4 FQ one-shot Q2_K/Q3_K_M/Q4_0/Q4_K_M), `imatrix_prelude.dat`, `recipe.json`, `SHA256SUMS` y una ficha en inglés con todas las cifras medidas y el aviso de solo inglés. Cada GGUF se subió de uno en uno y su SHA256 se verificó contra el que registra HF. Las 4 one-shot se habían borrado tras medirlas en S1b (error mío, ver `LECCIONES_GPU_DE_PAGO.md`); se recrearon con `b5_prelude_own` y reprodujeron el KLD y el tamaño de S1b exactamente. Su VRAM no se midió (`n/m` en la ficha).
La mejora de la receta se hará en un **experimento separado** (declarado antes de medir).

## Datos operativos

- Copia Volume → disco local: BF16 16,94 GiB en 20 s (867 MiB/s) y `base.kld` 7,97 GiB en 7 s; bajar el safetensors de HF tardó 225-243 s.
- S1a (segundo intento): ~9 min de reloj; S1b: ~25 min.
