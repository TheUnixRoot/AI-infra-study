# B3.8 · Poda de expertos de `google/gemma-4-26B-A4B-it` (MoE 128 → 37 / 24) y KL-healing en H100

> **Estado honesto (2026-12-09, tras la Tanda 0):** la Tanda 0 (`moe_gemma4_t0`, 1× H100 `fr-par-2`, 31 min, `rc=0` operativo) descargó el 26B, midió velocidad real de healing (**1.141,7 tok/s** con `micro_rows=4`, pico **25,31 GiB VRAM**) y generó los podados `K37` y `K24`. **Sin embargo, el profesor sin podar salió con PPL 9.686 en WikiText-2 (sano esperado: ~15–30) y los modelos podados al 75 % puntuaron «mejor» que el profesor (`reap_24` = 3.296).** El forward del 26B en nuestro arnés está roto en algún punto en H100 `bf16`: un validador independiente por API dio **REJECT** ([`20261209_213638_moe_t0_teacher_anomaly.json`](../research_chatroom/room_state/validations/20261209_213638_moe_t0_teacher_anomaly.json)). **Por tanto, la caché del profesor, las KL de `mask_eval`, la elección del criterio `count` y los checkpoints `K37`/`K24` se consideran INVÁLIDOS hasta completar el diagnóstico. La Tanda 1 (healing) está bloqueada.**

## 1. Objetivo y diseño

Reducir el tamaño en disco y memoria de `google/gemma-4-26B-A4B-it` (30 capas, 128 expertos/capa, top-8 activos, `hidden_size=2816`, `moe_intermediate=704`, MLP denso paralelo, sin PLE, `Apache-2.0`) mediante poda estructural de expertos y recuperación con destilación KL top-64 (`LoRA` por experto + atención + MLP denso + router + normas descongelados, `AdamW8bit`). Especificación completa y anatomía medida por HTTP Range en [`PRUNING_BLUEPRINT.md`](PRUNING_BLUEPRINT.md).

Variantes definidas sobre el mismo profesor congelado:

| Variante | Expertos/capa | % conservado | Parámetros texto | BF16 (GiB) | Q4_K_M est. (GiB) | Papel en la comparativa |
| :--- | --: | --: | --: | --: | --: | :--- |
| Profesor `26B-A4B` | 128 | 100,0 % | 25,23 B | 47,00 | 15,85 | Techo sin podar |
| **A (`K37`)** | **37** | 28,9 % | **8,99 B** | **16,76** | ≈ 5,80 | Iguala parámetros totales con `Qwen4-9B` |
| **B (`K24`)** | **24** | 18,75 % | **6,67 B** | **12,44** | ≈ 4,37 | Iguala % de expertos conservados en `Qwen4-9B` (48/256) |

## 2. Líneas base reales medidas (0 EUR, CPU, `llama.cpp b13098`)

Medido con [`ppl_eval.py`](ppl_eval.py) en contenedor aislado `--network none` sobre dos textos comunes (`wiki` = 32 chunks de `wiki.test.raw`, `mix` = 20 chunks del held-out multilingüe EN/ES/código/chat/razonamiento, `ctx=512`, `b=128`); `bpb` = bits por byte aproximados ($\log_2(\text{PPL}) / \text{bytes por token}$):

| Modelo | Cuantización | GiB | `wiki` PPL | `wiki` bpb | `mix` PPL | `mix` bpb | Artefacto |
| :--- | :--- | --: | --: | --: | --: | --: | :--- |
| Gemma 4 E2B oficial | `Q4_0` (QAT) | 3,12 | 40,92 ± 1,81 | 1,225 | 28,31 ± 1,65 | 1,163 | [`ppl_gemma4_e2b_q4_0.json`](artifacts/ppl_gemma4_e2b_q4_0.json) |
| Gemma 4 E4B oficial | `Q4_0` (QAT) | 4,80 | 27,08 ± 1,13 | 1,089 | 20,54 ± 1,16 | 1,051 | [`ppl_gemma4_e4b_q4_0.json`](artifacts/ppl_gemma4_e4b_q4_0.json) |
| Qwen4-9B-A3B v3 (nuestro) | `Q4_K_M` | 5,23 | 17,32 ± 0,56 | 0,947 | 16,87 ± 0,76 | 0,946 | [`ppl_qwen4_9b_v3_q4_k_m.json`](artifacts/ppl_qwen4_9b_v3_q4_k_m.json) |

Fuente consolidada: [`artifacts/baselines_table.md`](artifacts/baselines_table.md).

## 3. Verificación offline previa (modelo dummy, 0 EUR)

Antes de la Tanda 0, [`verify_offline.py`](verify_offline.py) pasó todas las puertas (`all_passed: true`, [`verify_offline_report.json`](verify_offline_report.json)) sobre un modelo dummy MoE (`16 → 8` expertos, vocabulario 262.144):
- Poda estructural vs router enmascarado: `max_abs_logit_diff = 5,72e-6` (`fp32`), `mask_eval_abs_diff = 5,96e-8`.
- Puerta del minuto 2 con `AdamW8bit` residente (`opt.step(lr=0)` + descarte + checksum de pesos), reanudación exacta (`resume_max_abs_diff = 0,0`) y fusión LoRA equivalente (`4,53e-6`).
- Conversión GGUF (`llama.cpp ca123ba` / `b13098`), paridad con `llama.cpp` (`cos_min = 0,9999995`, top-1 `100 %`) y paridad del evaluador PPL (`1.346.513` vs `1.346.331`, diferencia **0,013 %**, `22.017` tokens idénticos).

**Limitación crítica descubierta a posteriori:** en la GTX 1050 local (`sm_61`), `torch.nn.functional.grouped_mm` cae al fallback de PyTorch y el dummy tiene pesos aleatorios; nada de eso ejercitó `grouped_mm` en `bf16` sobre H100 (`sm_90`) ni el checkpoint real de 48 GiB.

## 4. Tanda 0 en H100 (`moe_gemma4_t0`, 2026-12-09): mediciones y anomalía

Instancia `H100-1-80G` en `fr-par-2` (~31 min de runner, ≈ 1,7–2,0 EUR estimados por tarifa × minutos; autodestruida al finalizar, tope peor caso 6,21 EUR). Artefactos en [`artifacts/tanda0/`](artifacts/tanda0/):

### Operativa y rendimiento medidos
- **Etapas (`stages.jsonl`):** `setup` 16 s · `download` 107 s (48 GiB verificados por SHA-256) · `teacher` 1.175 s (524.288 tokens de calibración + caché top-64 de 3.948 × 2.048 tokens) · `plans` 13 s · `mask_eval` 215 s · `prune_37` 14 s (`8,99 B`) · `prune_24` 11 s (`6,67 B`) · `probe` 242 s.
- **Sonda de healing (`plan_t1.json`, `K=37`):** `micro_rows=1` → 550,0 tok/s (22,12 GiB) · `micro_rows=2` → 817,9 tok/s (22,53 GiB) · **`micro_rows=4` → 1.141,7 tok/s, pico 25,31 GiB VRAM** (`rows_per_step=16`).

### Anomalía bloqueante en PPL y KL (`bpb_eval.json`, `mask_eval.json`)

| Modelo / Plan (enmascarado en el 26B) | `wiki` PPL (`bpb`) | `mix` PPL (`bpb`) | KL vs caché (`mask_eval`) |
| :--- | --: | --: | --: |
| **Profesor 26B sin podar** | **9.686,2** (`3,029`) | **1.675,2** (`2,586`) | `teacher_self_kl` = **0,0367** |
| `reap_64` / `count_64` | 4.311,0 / 21.067,3 | 1.910,2 / 4.989,7 | 5,036 / 4,124 |
| `reap_48` / `count_48` | 9.530,1 / 15.762,2 | 4.984,9 / 5.747,5 | 6,208 / 4,862 |
| `reap_37` / `count_37` | 13.825,5 / 21.690,0 | 5.013,1 / 8.638,4 | 6,310 / 5,581 |
| `reap_24` / `count_24` | **3.296,1** / 17.680,9 | 1.943,6 / 7.991,3 | 6,967 / 6,869 |

**Por qué invalida la Tanda 0:**
1. Un modelo 26B sano debería situarse en ~15–30 de PPL en WikiText-2 (`E4B Q4_0` oficial mide 27,08). PPL 9.686 indica un forward roto.
2. Modelos podados al 75–81 % (`reap_64`, `reap_24`) obtienen menor PPL que el profesor sin podar, y la PPL no es monótona en $K$.
3. `teacher_self_kl = 0,0367` nats entre `make_cache` (`micro_rows=4`) y `mask_eval` (`micro_rows=2`) —ambos usando el camino nativo `grouped_mm` sobre el mismo profesor— está órdenes de magnitud por encima del ruido esperado de `bf16`/`fp16` (~`1e-4`).

## 5. Qué se ha descartado (0 EUR) y plan de diagnóstico

Verificado localmente sobre el código real de `transformers 5.26.0` ([`ops/diag_cfgchk.py`](ops/diag_cfgchk.py), [`ops/diag_bufchk.py`](ops/diag_bufchk.py) y comprobaciones sobre el entorno):
- **Descartado:** diff de configuración (`Gemma4TextConfig.from_dict` vs `Gemma4Config.get_text_config()` = `{}`), `inv_freq` RoPE proporcional en `fp32` (64/256 frecuencias no nulas en capas globales, diff `0,0`), `lm_head` atado al embedding (`data_ptr` idéntico), `layer_scalar` persistente, equivalencia de máscaras (`create_masks_for_generate` vs `create_causal_mask`/`create_sliding_window_causal_mask`) y dummy CUDA `bf16` (`Gemma4ForConditionalGeneration` vs `Gemma4ForCausalLM`, coseno `1,000000`). Única diferencia menor conocida: `embed_scale` en `bf16` queda en `53,0` vs `53,066` (`0,12 %`).
- **Pendiente (en curso):**
  1. **(a)** Terminar la descarga de salidas de Tanda 0 del bucket `aiinfra-moegemma4-d059de86`, verificar tamaños (`verify_outputs.ps1`), destruir el cómputo (`-Destroy -KeepBucket`) y auditar `0/0/0` por API.
  2. **(b) 0 EUR:** convertir `K37/pruned` a GGUF con `llama.cpp` *upstream* (`b13098`), cuantizar `Q4_K_M`/`Q4_0` y medir PPL en `llama.cpp` CPU (`ppl_eval.py`). Discrimina si los pesos podados (seleccionados con `ExpertRecorder` en modo `eager`) estaban sanos o también rotos.
  3. **(c) Preparada sin lanzar (`moe_gemma4_diag`, ≤20 min, tope 1,50 EUR, requiere OK explícito):** [`diag_26b_h100.py`](diag_26b_h100.py) comparará en H100 `AutoModelForCausalLM.from_pretrained` oficial (`Gemma4ForConditionalGeneration`) contra `moe_common.load_text_causal_lm` en 2 chunks de 512 tokens, los tres backends de expertos (`grouped_mm`, `eager`, `batched_mm`) capa a capa, `use_cache=True/False` y `generate`.

## 6. Reproducción y estado operativo

- Plan maestro y reglas operativas actualizadas: [`ESTADO_Y_PROMPT_MAESTRO.md`](ESTADO_Y_PROMPT_MAESTRO.md).
- Tests offline actuales: `python -m unittest tests.test_moe_infra tests.test_user_data_multipart -v` (27/27 OK) y `python infra/scaleway-train/preflight_paid_moe_gemma4.py --tanda moe_gemma4_diag` (OK, 0 EUR).
