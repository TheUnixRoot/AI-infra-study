# Plan Maestro: Cirugía BF16 Sin Entrenamiento `Qwen/Qwen4-35B-A3B` → `Qwen4-9B-BF16`

Plan técnico reproducible para extraer una subred autónoma **Qwen4-9B en BF16 puro** (~9.0B parámetros, ~18.0 GB BF16 en formato Hugging Face `safetensors` + `config.json` + tokenizador) desde el checkpoint oficial sin cuantizar `Qwen/Qwen4-35B-A3B` (~113.65 GB), respetando restricciones estrictas de hardware local (`16 GB` RAM, `GTX 1050 2 GB`, `D:` con ~`31.5 GiB` libres y cero escrituras en `C:`).

---

## Inventario de fases y archivos

| Fase | Entregable principal | Estado |
| :--- | :--- | :---: |
| **Chatroom** | [scripts/sonnet_room_runner.py](scripts/sonnet_room_runner.py) (`claude-sonnet-5-5`, estado en `.sonnet_room/`, caché deslizante 3 breakpoints, retry exponencial, batch `--resume`, tope escalonado `10 → 22 → 30 EUR`) | ✅ Listo |
| **Fase 0** | [scripts/audit_contract.py](scripts/audit_contract.py), [contract_audit.json](contract_audit.json) | ✅ Completada |
| **Fase 1** | [scripts/build_calib_corpus.py](scripts/build_calib_corpus.py), [scripts/extract_ple_bf16.py](scripts/extract_ple_bf16.py) | ⬜ Pendiente |
| **Fase 2 + 3** | [scripts/stream_surgery_bf16.py](scripts/stream_surgery_bf16.py), `artifacts/router_selection_48.json`, `out/Qwen4-9B-BF16/` | ⬜ Pendiente |
| **Fase 4** | Validación `transformers` (`meta` / shapes) + `bin-qwen4` (`ggml-org/llama.cpp`) + [scripts/smoke_test_9b.py](scripts/smoke_test_9b.py) → `artifacts/smoke_test_9b.json` | ⬜ Pendiente |
| **Fase 5** | `tests/test_qwen4_bf16_surgery.py`, `artifacts/qwen4_router_sparsity.png`, `README.md`, `MODEL_CARD_HF.md`, `tools/build_site.py --strict` | ⬜ Pendiente |

---

## Contrato técnico verificado (Fase 0)

- **Modelo origen:** `Qwen/Qwen4-35B-A3B` (`Qwen4MoeForConditionalGeneration`, `113,646,523,896 B` de pesos en `33` shards; tronco de lenguaje 100% **`BF16`**, 1099 tensores `BF16` + 3 constantes `I64`).
- **Modelo destino:** `Qwen4-9B-BF16` (`Qwen4MoeForCausalLM`, `model_type: "qwen4_moe_text"`, prefijo `model.*`, sin `vision_config`/`model.visual.*` ni `mtp.*`, `num_experts: 48`, `40/40` capas intactas, `split_ngram_parts: 1`, `ngram_vocab_size_base: 74000`).
  - **Parámetros totales verificados en `meta`:** `8,999,892,096` (`8.9999B`), `18.000 GB` (`16.764 GiB`) en `BF16` puro.
- **Mapeo PLE (`ple_layer_ids: [2]`):**
  - En `config.json` es 1-based → corresponde a **`layers.1`** en PyTorch (`model.language_model.layers.1.ple.*` en origen, `model.layers.1.ple.*` en destino).
  - Hash PLE de 64 bits verificado idéntico en `transformers==5.26.0` (`Qwen4MoeTextNGramEmbedding`) y `ggml-org/llama.cpp` (`src/models/qwen4exp.cpp`):
    - `_splitmix64` con `seed=1234`, `ple_layer_index=0`, `eos_token_id=248044`.
    - Los multiplicadores cumplen `mult <= floor((2^63 - 1) / 248320)`, por lo que el producto e indexación en `int64` con signo son idénticos bit a bit a `uint64`.
- **Tokenizador dual (`transformers` + `llama.cpp`):**
  - Mantener `tiktoken.model`, `tokenization_qwen4.py`, `encoding_qwen4.py`, `tokenizer_config.json`, `README-tokenizer.md` + subdirectorio `tokenizer-compat/` **sin** colocar `tokenizer.json` en la raíz (regla de `Qwen4ExpTextModel.set_vocab()`).

---

## Blindajes obligatorios (Fases 1–4)

1. **Extracción PLE sin saturar HF (`HTTP 429`):**
   - Prohibido lanzar ~1M de peticiones HTTP Range por fila.
   - Usar **streaming HTTP secuencial en memoria** (chunks de `8–16 MiB`, `0 B` extra de caché en disco para los 40.96 GB) recorriendo las `128` partes contiguas `ngram_embedding.shard_0..shard_127` en sus offsets exactos, extrayendo en **una sola pasada**:
     - La tabla compacta destino (`1,185,792 × 128 BF16` = `303.56 MB`), rellenando ranuras sin hits y padding (`1185514..1185791`) con ceros `BF16`.
     - El mini-mapa exacto `s_orig -> vector BF16` activado por `router_calib.txt` para que la capa `1` (`ple`) de Fase 2 ejecute los embeddings exactos del profesor 35B.
   - Soporte obligatorio de `--resume` con checkpoint por shard en `.tmp/ple_stream_ckpt/`.

2. **Auditoría de los 3 tensores `I64` y contrato exacto contra `meta`:**
   - Inspeccionar primero los 3 `I64` (`layer_multipliers`, `ngram_heads_offsets`, `ngram_heads_vocab_sizes`).
   - NO copiar `ngram_heads_vocab_sizes` ni `ngram_heads_offsets` del 35B (base `10,000,000`); regenerarlos exactamente para `ngram_vocab_size_base = 74000` (16 primos consecutivos `74017..74167`).
   - Antes de escribir el primer shard de salida en Fase 3, ejecutar un `diff` exacto de claves, shapes y dtypes contra `Qwen4MoeForCausalLM` en `device="meta"` (con `split_ngram_parts = 1`).
   - Preservar `.ple.norm_*` y `.indexer.*_layernorm` en convención HF cruda (cero-centrados; `convert_hf_to_gguf.py` suma `+1` automáticamente al convertir a GGUF).

3. **Presupuesto de CPU en Fase 2:**
   - `data/router_calib.txt`: fijado en **64 chunks × 512 tokens = 32,768 tokens** (`~262,144` activaciones top-8 por capa).
   - Benchmark automático en `layers.0` sobre 1 chunk comparando `bf16` vs `fp32` en CPU para escoger el dtype de cómputo más rápido durante el profiling; los pesos exportados se mantienen siempre en **`BF16` puro** (original sin recomputar).

4. **Margen de disco en Fase 4:**
   - Todo caché (`HF_HOME`, `HUGGINGFACE_HUB_CACHE`, `TMP`, `TEMP`, `TMPDIR`) forzado en `b3_4_qwen4_9b_surgery/.tmp`.
   - Verificar `free_gib >= 26.0` antes de Fase 1/2/3 (`D:` actual = `31.535 GiB`).
   - Antes de lanzar `convert_hf_to_gguf.py --outtype q8_0` (~`8.9 GiB`) + `llama-quantize` (~`5.5 GiB` `Q4_K_M` o ~`4.2 GiB` `Q3_K_M`), comprobar el espacio libre real en `D:` y **detenerse a avisar si `free_gib < 15.0`** (o usar `Q3_K_M` si el margen es ajustado).
   - Nunca tocar `bin-prism` (`PrismML-Eng/llama.cpp`) ni `docs/pdf/sections/ext/c3_e4_ext.typ`. Compilar `ggml-org/llama.cpp` `master` en `bin-qwen4` aparte si hace falta.
