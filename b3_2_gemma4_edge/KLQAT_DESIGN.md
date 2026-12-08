# Fase B · Gemma 4 E2B → ternario `PQ2_0` por KL-QAT: diseño (0 € hasta la puerta física)

Estado: **diseño**, sin código de entrenamiento todavía. Fuente de las dimensiones: `gemma4_anatomy.json` (cabecera real del GGUF `gemma-4-E2B-it-qat.F16.gguf`) y los gates de `README.md`.

## 1. Qué se cuantiza y qué no (datos reales)

| Grupo | Tensores | Tamaño F16 | Tratamiento |
| :-- | --: | --: | :-- |
| `DECODER_LINEAR` (attn q/k/v/o, ffn gate/up/down) | 205 | 3.501 MiB (≈1,84 B parámetros) | **ternario `PQ2_0` g128**, entrenable (latentes bf16 + STE) |
| `PROTECTED_TEXT` (`token_embd` 768 MiB, `per_layer_token_embd` 4.480 MiB, `inp_gate`/`proj` por capa, `per_layer_model_proj`) | 73 | 5.327 MiB | se quedan en `Q6_K` (no entrenables en la primera tanda) |
| Normas, `layer_output_scale`, `rope_freqs` | 263 | 1,1 MiB | F32, fijas |

- 35 capas, `n_embd 1536`, 8 cabezas / 1 KV, `head_dim 256` (SWA, ventana 512) y 512 (capas globales, cada 5.ª), 20 de 35 capas con KV compartido (donantes 13 y 14), FFN 6144 (capas 0–14) y 12288 (15–34), PLE 256 por capa, softcap final, `tied_output`.
- Anchos de entrada de los lineales entrenables: 1536 (135), 2048 (28), 4096 (7), 6144 (15), 12288 (20). **Todos divisibles por 512**: Hadamard de bloque 512 sin relleno. Ojo: ancho de entrada ≠ `n_embd` en 4096 y 2048 (el mismo error que el GPTQ del Qwen3.5-4B tuvo con `ssm_out`: nada puede asumir `n_embd`).
- Capas donantes de KV: las capas 15–34 reutilizan K/V de las 13 y 14. En el estudiante, ese KV debe salir del propio estudiante (no del profesor).

## 2. Estudiante

Reutiliza el forward ya validado (`gemma4_ref.py`, coseno mín. 0,99990 con 640 tokens, top-1 100 %) cambiando **solo de dónde sale cada peso**:

- `Gemma4Student(Gemma4Ref)`: `w(name)` devuelve, para los lineales entrenables, `W_eff = STE_PQ2_0(latente)` (con `d` en fp16, igual que en el estudiante de Qwen3.5) y, para los **protegidos, su valor ya redondeado a `Q6_K`** (round-trip `Q6_K` → float, una sola vez al construir): el estudiante entrena con el mismo `token_embd`/PLE que se desplegará, sin fuga. El profesor usa los originales F16.
- **El forward del estudiante NO puede ser `Gemma4Ref.forward`**: esa función lleva `@torch.no_grad()` y `w()` convierte desde el `memmap` en cada llamada. El estudiante implementa su propio `forward_train` que llama a `embed`/`layer`/`head` (que no llevan `no_grad`), con los pesos ya residentes en la GPU, y mantiene `forward` sin gradiente solo para los gates de paridad.
- **Memoria**: logits completos `[B,T,262144]` no caben; la KL se calcula en trozos de posiciones (como en Qwen) y `head()` se evalúa por trozos con `torch.utils.checkpoint`. Sin checkpoint por capa el activado de 35 capas con FFN 12288 se evalúa en el gate 5.
- Latentes en bf16 con Adam en fp32 (mismo estado que Qwen: `KEEP_STATE=full`).
- Punto de partida: el F16 con Hadamard plegado (`apply_hadamard_gemma4.py`, gate de identidad KLD 4e-6) cuantizado por el N3A-1.5 ya existente (`gptq_gemma4.py`) → *warm start* equivalente al `S_rot` de Qwen3.5. Requiere repetir la GPTQ (~4,8 h en la GTX 1050).
- Pérdida, profesor, KL en trozos, reglas de parada y calendario: **idénticos** a `qat_handoff_2b_4b/` (sin reinventar hiperparámetros). El profesor es el F16 original sin rotar.

## 3. Gates en orden (cada uno a 0 €, en CPU o GTX 1050)

1. **Paridad del estudiante sin cuantizar** (STE desactivado) frente a `Gemma4Ref`: con latentes **fp32** (copia exacta de los pesos F16) logits idénticos (< 1e-5) en 640 tokens; con latentes bf16 se mide además la deriva (el error de redondear F16 → bf16) y se fija el umbral con ese dato, sin suponerlo.
2. **Diferenciabilidad**: `loss.backward()` sobre una secuencia **de más de 512 tokens** (para ejercitar la ventana SWA); gradientes finitos en los 205 latentes; ninguna capa sin gradiente (en particular las 20 con KV compartido: el gradiente de las capas 15–34 debe llegar a K/V de 13 y 14).
3. **STE = `PQ2_0` real**: sobre **un F16 con Hadamard plegado cualquiera** (p. ej. el del gate de identidad), `W_eff` del estudiante == dequant del GGUF `PQ2_0` que genera `llama-quantize` a partir de ese mismo F16 (byte a byte, como `roundtrip_real.py`). Es independiente del *warm start* GPTQ: el warm start es otro F16 ya cuantizado y su round-trip debe ser exacto (idempotencia del STE).
4. **Exportador de cero fuga** (`klqat_export` análogo): `PQ2_0` explícito sobre los 205 lineales y `Q6_K` fijado con `--tensor-type` para los 73 protegidos (`token_embd`, `per_layer_token_embd`, `per_layer_model_proj`, `inp_gate`, `proj`), auditado con `pq2_guard.py`. Los conteos (205 y 73; anchos 135/28/7/15/20) se **leen de la cabecera**, no se fijan en el código.
5. **Gate 0 en CUDA local** con el backend real y con una emulación de las restricciones de la H100, y **VRAM estimada** para profesor + estudiante + Adam (debe caber en 80 GiB con margen).
6. Preflight de GPU de pago (`preflight_paid_run.py`) adaptado, con política de parada explícita y coste máximo calculado. **Sin OK explícito del usuario no se enciende nada.**

## 3b. Lo que YA existe en esta carpeta (no se rehace; verificado en `README.md`, `artifacts/` y el módulo E3 del Curso 3)

- **Gates ya superados con este mismo origen** (`gemma-4-E2B-it-qat.F16.gguf`): identidad del F16 con Hadamard plegado (KLD 4e-6, SameTop 99,90 %), paridad del forward Python con `llama.cpp` (coseno mín. 0,99990, top-1 100 %, 640 tokens, ejercita la ventana SWA), guardia `PQ2_0` (205 `PQ2_0`, protegidos en `Q6_K`, 0 fugas).
- **Warm start disponible por código, no por fichero:** `gptq_gemma4.py` (receta N3A-1.5, ~4,8 h con Hessianos en CPU y forward en la GTX 1050, con `--resume`). El F16 N3A-1.5 de entonces **no está en disco** (se borró): hay que regenerarlo. Pasos en `README.md` §9 (descarga, `build_calib_gemma4.py`, `apply_hadamard_gemma4.py`, `gptq_gemma4.py`, `pq2_guard.py`, `kld_eval.py`).
- **Resultado del PTQ (el punto de partida):** PPL 71,09 (F16 38,28), KLD 1,106, SameTop 56,7 %; `Q4_0` oficial de Google 3,12 GiB, KLD 0,059, SameTop 88,0 %. El README §7 cierra la línea PTQ y dice qué haría falta para retomarla: QAT/destilación sobre pesos latentes (esta fase), bits mixtos, o validar con `GSM8K`/`IFEval` solo si el KLD baja de ~0,3.
- **El módulo E6** del Curso 3 ya describe un STE ternario (`TernaryLinearG128`) con pérdida KL contra el profesor congelado, en pequeño (T4, 1-5 M tokens, Adafactor): aquí se hace el mismo método en una H100 con el motor KL-QAT validado.
- **El objetivo `H3` del curso (`< 1 GB`) no es alcanzable** con esta arquitectura: `per_layer_token_embd` pesa 1,8 GiB incluso en `Q6_K` (y ~1,2 GiB en `Q4_0`). El tamaño realista es el de la tabla del README (2,6 GiB con PLE en `Q6_K`); esta fase no promete menos.
- **Trampas ya documentadas que el exportador debe respetar:** `-ngl 0` no oculta la GPU (`CUDA_VISIBLE_DEVICES=-1`); `llama-quantize` aplastaría el PLE sin `--tensor-type` explícito; el id de `PQ2_0` es `ftype 141` pero **tipo de tensor 142**; `per_layer_token_embd` vive en RAM del host.

## 4. Lo que NO se promete

- No hay garantía de que el KL-QAT baje de KLD ≈ 0,5: en el Qwen3.5-2B la Tanda 2 (427 pasos) dejó el KLD en 0,78 y el hueco con `Bonsai` sigue abierto. La línea de Gemma solo se reabre porque el PTQ puro ya está documentado como cerrado (KLD 1,106).
- Referencia de calidad honesta: `Q4_0` oficial de Google (3,12 GiB, KLD 0,059, SameTop 88 %). El ternario ahorra ≈ 0,5 GiB de fichero; si el KLD final queda en torno a 0,8 no compensa y se documenta como resultado negativo.
- Comparación entre familias solo en bits por byte y huella real en la GTX 1050, nunca PPL/KLD brutos entre tokenizadores (248k frente a 262k).

## 5. Riesgos conocidos

- El F16 son 8,6 GiB y la GPTQ de calentamiento lleva ~4,8 h: va **en serie** tras el Qwen3.5-4B (GPU de 2 GB y RAM de 16 GiB compartidas).
- `per_layer_token_embd` (4,4 GiB) vive en RAM del host en inferencia local: cuenta para la huella real.
- Los entregables de B y de D son código nuevo: no se consideran hechos sin sus gates.
