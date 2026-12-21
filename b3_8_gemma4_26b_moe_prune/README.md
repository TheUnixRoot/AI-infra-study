# B3.8 · Poda de expertos de `google/gemma-4-26B-A4B-it` (MoE 128 → 37 / 24): cierre tras Tanda 0 y diagnóstico offline

> **Estado final (2026-12-10): EXPERIMENTO CERRADO / ABANDONADO.**
> Se completó la Tanda 0 en H100 (`moe_gemma4_t0`, `rc=0` operativo, `31 min`), el cierre y verificación de outputs (`FetchAll` + `Verify` + `DestroyKeep` `0/0/0`) y la verificación offline en `llama.cpp b13098` sobre `K37` (`0 EUR`). **La PPL de `K37 Q4_0` en `llama.cpp` (`26.226,50 ± 2.241,52` en `wiki` y `14.485,31 ± 1.624,06` en `mix`, además de `31.486 ± 8.222` en 4 chunks) confirmó el orden de magnitud medido en H100 (`21.690`), mientras el profesor sin podar había dado `9.686` en el arnés (`REJECT`).** Se decidió detener el programa antes de gastar más GPU en `moe_gemma4_diag`, repetir la Tanda 0 y lanzar la Tanda 1 de healing.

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

**Limitación crítica:** en la GTX 1050 local (`sm_61`), `torch.nn.functional.grouped_mm` cae al fallback de PyTorch y el dummy tiene pesos aleatorios; nada de eso ejercitó `grouped_mm` en `bf16` sobre H100 (`sm_90`) ni el checkpoint real de 48 GiB.

## 4. Tanda 0 en H100 (`moe_gemma4_t0`, 2026-12-09): mediciones y anomalía

Instancia `H100-1-80G` en `fr-par-2` (~31 min de runner, ≈ 1,7–2,0 EUR estimados por tarifa × minutos; autodestruida al finalizar, tope peor caso 6,21 EUR). Artefactos (`artifacts/tanda0/`): [`summary.json`](artifacts/tanda0/summary.json) · [`bpb_eval.json`](artifacts/tanda0/bpb_eval.json) · [`mask_eval.json`](artifacts/tanda0/mask_eval.json):

### Operativa, rendimiento y estadísticas de routing medidos
- **Etapas (`stages.jsonl`):** `setup` 16 s · `download` 107 s (48 GiB verificados por SHA-256) · `teacher` 1.175 s (524.288 tokens de calibración + caché top-64 de 3.948 × 2.048 tokens) · `plans` 13 s · `mask_eval` 215 s · `prune_37` 14 s (`8,99 B`) · `prune_24` 11 s (`6,67 B`) · `probe` 242 s.
- **Sonda de healing (`plan_t1.json`, `K=37`):** `micro_rows=1` → 550,0 tok/s (22,12 GiB) · `micro_rows=2` → 817,9 tok/s (22,53 GiB) · **`micro_rows=4` → 1.141,7 tok/s, pico 25,31 GiB VRAM** (`rows_per_step=16`).
- **Distribución de expertos (`expert_stats.json`, primeras 256 filas con `ExpertRecorder` en `eager`):** en `K=37/128`, el criterio `count` retuvo una media del **63,57 %** de las selecciones top-8 por capa (`50,84 %` mín. – `76,02 %` máx.); en cambio, el criterio `reap` (`act / count`, media por token activado) solo retuvo un **28,82 %** (`14,31 %` – `46,30 %`), equivalente a elegir al azar (`37/128 = 28,91 %`), al premiar expertos raramente activados.

### Anomalía bloqueante en PPL y KL (`bpb_eval.json`, `mask_eval.json`)

| Modelo / Plan (enmascarado en el 26B) | `wiki` PPL (`bpb`) | `mix` PPL (`bpb`) | KL vs caché (`mask_eval`) |
| :--- | --: | --: | --: |
| **Profesor 26B sin podar** | **9.686,2** (`3,029`) | **1.675,2** (`2,586`) | `teacher_self_kl` = **0,0367** |
| `reap_64` / `count_64` | 4.311,0 / 21.067,3 | 1.910,2 / 4.989,7 | 5,036 / 4,124 |
| `reap_48` / `count_48` | 9.530,1 / 15.762,2 | 4.984,9 / 5.747,5 | 6,208 / 4,862 |
| `reap_37` / `count_37` | 13.825,5 / 21.690,0 | 5.013,1 / 8.638,4 | 6,310 / 5,581 |
| `reap_24` / `count_24` | **3.296,1** / 17.680,9 | 1.943,6 / 7.991,3 | 6,967 / 6,869 |

Validación independiente por API: **REJECT** ([`20261209_213638_moe_t0_teacher_anomaly.json`](../research_chatroom/room_state/validations/20261209_213638_moe_t0_teacher_anomaly.json), `0,1844 EUR`).

## 5. Verificación posterior a 0 EUR (`transformers` local y `llama.cpp` sobre `K37`)

1. **Descartado en `transformers 5.26.0` (local, 0 EUR):**
   - `Gemma4TextConfig.from_dict(tc).to_dict()` vs `Gemma4Config.from_dict(full).get_text_config().to_dict()`: diff `{}`.
   - `rotary_emb` (`sliding` y `full` proporcional con 64/256 frecuencias no nulas): diff `0,0`.
   - `lm_head` atado al embedding (`data_ptr` idéntico), `layer_scalar` persistente, equivalencia de máscaras (`create_masks_for_generate` vs `create_causal_mask`/`create_sliding_window_causal_mask`) y dummy CUDA `bf16` (`Gemma4ForConditionalGeneration` vs `Gemma4ForCausalLM`, coseno `1,000000`). Única diferencia menor conocida: `embed_scale` en `bf16` (`53,0` vs `53,066` = `0,12 %`).
   - En `K24/pruned` shard 4/4: 54 tensores, `0` no finitos.
2. **Evaluación independiente de `K37` en `llama.cpp b13098` (CPU, `--network none`, 0 EUR):**
   - Convertido `K37/pruned` (`16,76 GiB`) con `convert_hf_to_gguf.py` *upstream* → GGUF `bf16` (`16,77 GiB`, 658 tensores, `gemma4.expert_count=37`, `expert_used_count=8`) y cuantizado en contenedor Docker aislado a `Q4_0` (`4,91 GiB`, `5.016,15 MiB`).
   - Medido con [`ppl_eval.py`](ppl_eval.py) ([`ops/convert_eval_k.sh`](ops/convert_eval_k.sh)) sobre el protocolo completo (`ctx=512`, 32 chunks `wiki.test.raw`, `295.216` tokens + 20 chunks `mix`, `14.546` tokens):
     **`wiki` PPL = `26.226,50 ± 2.241,52` (`bpb = 3,358`)**, **`mix` PPL = `14.485,31 ± 1.624,06` (`bpb = 3,333`)** ([`ppl_gemma4_26b_pruned_k37_unhealed_q4_0.json`](artifacts/ppl_gemma4_26b_pruned_k37_unhealed_q4_0.json)). En una segunda corrida de 4 chunks en `wiki`, **PPL = `31.486,18 ± 8.222,09` (`bpb = 3,418`)** ([`ppl_k37_pruned_q4_0_c4.json`](artifacts/ppl_k37_pruned_q4_0_c4.json)).
   - Coincide en orden de magnitud con los **`21.690` (`bpb 3,295`)** reportados por `count_37` en el arnés PyTorch (en prueba corta de texto, `llama-cli` de `b13098` rechazó `-no-cnv` y falló el parser de plantilla con `--no-jinja`, sin emitir tokens).

## 6. Por qué abandonamos aquí el experimento

1. **Confirmación independiente de que `K37` sin healing está severamente roto (~26k PPL):** `llama.cpp` (completamente independiente de PyTorch, `transformers` y `grouped_mm`) obtiene **PPL 26.226 en `wiki` y 14.485 en `mix`** con `K37 Q4_0`, tres órdenes de magnitud por encima de las referencias ya medidas (`Gemma 4 E4B Q4_0` oficial: `4,80 GiB`, **PPL 27,08** / **20,54**; `Qwen4-9B-A3B v3 Q4_K_M`: `5,23 GiB`, **PPL 17,32** / **16,87**). Esto descarta que el resultado de `K37` fuese un mero error de cálculo de `text_nll` o del evaluador PyTorch.
2. **Routing mucho más distribuido que en Qwen4 y criterio `reap` mal formulado:** en `Gemma 4 26B-A4B`, conservar 37 de 128 expertos por frecuencia (`count`) solo retiene el **63,57 %** medio de activaciones por capa (en 30 capas, la mayoría de tokens pierde ~3 de sus 8 expertos por capa); y la fórmula `reap = act / count` usada en Tanda 0 retuvo solo **28,82 %** (no mejor que aleatorio) al no ponderar por frecuencia (`REAP-total = sum(w * ||f||_2)`).
3. **Relación coste/beneficio desfavorable para continuar en GPU de pago:** el proyecto ya cuenta con un `9B` MoE curado y funcional (`Qwen4-9B-A3B v3`, **PPL 17,32** en `wiki`, **16,87** en `mix`) y las referencias oficiales QAT de Google (`E4B Q4_0` **27,08**). Continuar aquí exigiría:
   - Ejecutar la mini-tanda diagnóstica [`moe_gemma4_diag`](../infra/scaleway-train/tandas/moe_gemma4_diag.tfvars) (≤1,50 EUR) para aislar por qué el profesor 26B dio PPL 9.686 en H100 (causa raíz que **queda sin determinar** al cerrar antes de lanzar esa tanda).
   - Corregir el arnés y el criterio (`REAP-total` en lugar de `act/count`) y **repetir íntegramente la Tanda 0** (~2 EUR) para regenerar `cache/` y podados.
   - Pagar la **Tanda 1 de healing** (~8–10 EUR adicionales a `1.141,7 tok/s`), partiendo de una poda estructural muy agresiva (~71–81 % de expertos eliminados) sin garantía de acercarse a `E4B Q4_0` o `Qwen4-9B v3`.

## 7. Lecciones retenidas (reutilizables)

- **Validación end-to-end sobre pesos reales antes de generar cachés largas:** en Tanda 0, `teacher` consumió 1.175 s generando 3.948 filas de caché antes de medir la PPL del profesor en `mask_eval`. Cualquier pipeline futuro debe evaluar 1–2 chunks del profesor (con umbral de PPL sano, p. ej. `< 50`) *antes* de calcular y escribir gigabytes de caché.
- **Criterio REAP en MoE:** usar siempre la suma acumulada ($\sum w \cdot \|f\|_2$), no la media ($\text{act}/\text{count}$), para evitar sesgar la selección hacia expertos elegidos una sola vez con norma alta.
- **Pruebas en dummy ≠ H100 `bf16`:** el dummy en GTX 1050 (`sm_61`) no ejercita `torch.nn.functional.grouped_mm` nativo (`sm_80+`).
- **Infraestructura Scaleway probada con 0 pérdidas:** subida multiparte de 64 MiB desde instancia, `verify_outputs.ps1` (67 objetos, `32,12 GiB` verificados antes de destruir tras detectar y abortar 4 subidas multiparte duplicadas pendientes) y `-DestroyKeep` con auditoría API `0/0/0`.
- **Cierre de recursos:** purgado completo en Scaleway (`-Destroy -PurgeBucket -Force`: `0` proyectos `aiinfra*`, `0` servidores, `0` volúmenes, `0` IPs, `0` buckets) y eliminados los pesos/GGUF descargados en local (`results/moegemma4/` y `b3_8_gemma4_26b_moe_prune/models/`), conservando en el repositorio únicamente los JSON/logs/métricas ligeras en [`artifacts/`](artifacts/baselines_table.md).
