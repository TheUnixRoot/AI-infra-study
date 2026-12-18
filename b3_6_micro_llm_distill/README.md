# B3.6 · Opción B: Destilación de Micro-LLMs Especialistas (`Qwen/Qwen3.5-4B` Multi-LoRA en `1× L4`)

**Estado: ✅ Completado y desplegado en producción (`SELF_HOSTED_ROLLOUT = "on"` en `topology-moe-gateway`).**  
Comparativa cerrada frente a la rama de poda MoE ([`b3_5_qwen4_ladder/README.md`](../b3_5_qwen4_ladder/README.md), cerrada en `NO GO`): servir `Qwen/Qwen3.5-4B` denso (`Apache-2.0`) en FP8 sobre **`1× L4` (24 GB, `$0,74/h`)** con **`2/8` LoRAs activos** (`lora_finanzas_sft`, `lora_ciencia`, resto en `base` + *fichas* condicionales) y **Modal GPU Memory Snapshot** alcanza **`66,452 %` `macro_qa`** en las `6` suites objetivas (`96,8 %` del profesor `Qwen4-35B-A3B [0]`) con **`12,69 GiB` de KV-cache libre** (`218.453` tokens) y restauración en frío en **`14,21 s` cliente** (`20,54 s` media en sonda aislada).

> Ver informe base de diseño y análisis de costes: [`RESEARCH_OPTION_B.md`](RESEARCH_OPTION_B.md) · [`cost_model.json`](cost_model.json).  
> Informes por fase: [`STAGE1_VERDICT.md`](STAGE1_VERDICT.md) · [`STAGE2_PILOT_VERDICT.md`](STAGE2_PILOT_VERDICT.md) · [`STAGE3_FINAL_VERDICT.md`](STAGE3_FINAL_VERDICT.md).

---

## 1. Arquitectura y Hallazgo Técnico Clave

1. **Tokenizador compartido (`0` pérdida por mapeo):** `Qwen4-35B-A3B` (`248.320` tokens) y `Qwen/Qwen3.5-4B` (`248.044` base / `248.320` con slots especiales) comparten exactamente el vocabulario y tokens especiales (`<|endoftext|>`, `<|im_start|>`, `<|im_end|>`, `<think>`, `</think>`), con coincidencia **100 % token a token** en `10/10` ejemplos reales ([`artifacts/tokenizer_alignment_check.json`](artifacts/tokenizer_alignment_check.json)).
2. **Multi-LoRA completo sobre `GatedDeltaNet` (`G-B-S0 = full_gdn_lora`):** En [`artifacts/s0_b_probe.json`](artifacts/s0_b_probe.json), vLLM (`0.1.dev26393`, FP8 + `--enable-prefix-caching`) soporta adaptadores LoRA `r=32, α=64` en los **`248` módulos lineales 2D** (`self_attn`, `GatedDeltaNet linear_attn` y `MLP`) de `Qwen3.5-4B` en `1× L4` (`375,22 tok/s` en batch mixto vs `415,49 tok/s` base; `12,66 GiB` KV libres con `--max-loras 4`).
3. **Producción `--max-loras 4` en Modal (`qwen4-vllm`):** Desplegado desde `topology-moe-gateway/serving/modal_vllm.py` (`MODEL_DIR=/vol/b3_6/models/Qwen3.5-4B`, `max_model_len=8192`, `gpu_memory_utilization=0.90`, `scaledown_window=90`, `max_containers=1`, `enable_memory_snapshot=True`, `enable_gpu_snapshot=True`, `VLLM_ENABLE_V1_MULTIPROCESSING=0`). Logs reales del arranque en frío inicial:
   - Carga FP8: **`5,45 GiB`** en `8,64 s` (`6,34 GiB` pesos + buffers + `1,31 GiB` CUDA graphs).
   - **KV-cache libre (`--max-loras 4`):** **`12,69 GiB`** (`218.453` tokens; concurrencia máxima `26,67×` @ `8K` vs `9,69 GiB` / `188.074` tok con `--max-loras 8`).
   - Re-verificación del bucle detectado en Fase 3 (`esc:esc-es-05` servido por `base` FP8 bajo `--max-loras 8`, `rr4 = 0,3193`): bajo **`--max-loras 4`**, `esc:esc-es-05` cerró en **`rep_4 = 0,0000`** (`0` bucles, `177` tokens en `4,61 s` con `temperature=0,0, presence_penalty=0,0`; y `0,0000`, `159` tok en `4,16 s` con `presence_penalty=0,2`).

---

## 2. Resultado Experimental Consolidado (Fases 1–3)

### 2.1 Comparativa limpia `Sequence-SFT` vs. `Top-64 KL` alineado (`FINANZAS`)

En Fase 2 (`modal_b_distill.py`), `lora_finanzas_sft` superó a `lora_finanzas_kl` en `+10,531 pp` (`61,255 %` vs `50,724 %`) debido al desajuste entre generar trazas con `SYS_FIN` y extraer `prompt_logprobs=64` sin `SYS_FIN`. En Fase 3 (Bloque 1, [`artifacts/kl_vs_sft_clean_verdict.json`](artifacts/kl_vs_sft_clean_verdict.json)) se re-extrajo `Top-64 KL` pasando el mismo `SYS_FIN` (`2.181` ejemplos, `234.286` tokens de asistente; NLL del profesor `1,0309 → 0,4845`, probabilidad `t=0` `0,4534 → 0,7294`):

| Variante `FINANZAS` | `FinQA` (`300`) | `MMLU-ProX ES` (`400`) | Dominio `FINANZAS` | `HumanEval` (`164`, OOD) | `escritura loops>0.2` |
|---|---:|---:|---:|---:|---:|
| `Qwen4-35B [0]` *(techo)* | `46,67 %` | **`49,50 %`** | `45,763 %` | **`92,07 %`** | `0` |
| `Qwen3.5-4B` virgen (`B-virgin`) | `15,33 %` | `40,50 %` | `27,293 %` | `84,15 %` | `0` |
| `lora_finanzas_kl` *(Fase 2 sin `SYS_FIN`)* | `39,00 %` | `40,00 %` | `41,463 %` | `73,17 %` | `5` |
| `lora_finanzas_kl_aligned` *(`SYS_FIN` + `α=0,25`)* | **`54,67 %`** | `46,25 %` | `53,969 %` | `76,22 %` | `1` |
| **`lora_finanzas_sft` *(ganador)*** | **`54,67 %`** | **`48,00 %`** | **`54,436 %`** | **`81,71 %`** | `1` |

`lora_finanzas_kl_aligned` recuperó el rendimiento en `FinQA` (`39,00 % → 54,67 %`, `McNemar p = 1,0` frente a SFT), pero quedó `-0,467 pp` detrás en `FINANZAS` (`IC95 [-5,442, +4,206]`) y cayó `-5,49 pp` OOD en `HumanEval`. Gate `G-B-KL-vs-SFT` fijó **`Sequence-SFT`** (`$1,9886` para 6 dominios en L40S, todos con mínimo de `val_loss` en `epoch 1,0`).

### 2.2 Comparativa global sobre `2.195` ítems (`gen_pack.jsonl`)

| Suite (`N`) / Dominio | `Qwen4-35B [0]` | `Qwen4-20B K=144 [1b]` *(Opción A)* | `Qwen3.5-4B` virgen | `B1-gated-pilot` *(`1/8` LoRA)* | `B1-domain-v2` / **Prod `2/8`** |
|---|---:|---:|---:|---:|---:|
| **`macro_qa` (`6` suites objetivas)** | **`68,650 %`** | `34,319 %` | `58,156 %` | `65,309 %` | **`66,452 %`** *(`96,8 %` del `35B`)* |
| `finqa` (`300`) | `46,67 %` | `28,67 %` | `15,33 %` | `53,00 %` | **`55,00 %`** *(`+8,33 pp`, `p=0,0124` vs `35B`)* |
| `headqa_es` (`400`) | **`83,25 %`** | `73,75 %` | `78,50 %` | `78,50 %` | `79,00 %` *(`p=0,078` vs `35B`)* |
| `humaneval` (`164`) | **`92,07 %`** | `0,00 %` | `84,15 %` | `84,15 %` | `84,76 %` *(`base`)* |
| `mbpp` (`257`) | **`83,66 %`** | `0,00 %` | `71,21 %` | `71,21 %` | `71,21 %` *(`base`)* |
| `medmcqa` (`400`) | `56,75 %` | `56,00 %` | `59,25 %` | `59,25 %` | **`59,75 %`** *(`+3,00 pp` vs `35B`)* |
| `mmlu_prox_es` (`400`) | **`49,50 %`** | `47,50 %` | `40,50 %` | `45,75 %` | **`49,00 %`** *(`p=0,933` vs `35B`)* |
| Dominio `CIENCIA` | **`72,159 %`** | `66,016 %` | `61,399 %` | `61,399 %` | **`67,472 %`** *(`+6,07 pp` vs virgen)* |
| Dominio `FINANZAS` | `45,763 %` | `36,763 %` | `27,293 %` | **`55,939 %`** | `53,668 %` *(`+7,91 pp` vs `35B`)* |
| `escritura loops>0.2` (`48`) | `0` (`rep4 0,098`) | `0` (`rep4 0,177`) | `0` (`rep4 0,013`) | `0` (`rep4 0,013`) | `1*` (`max-loras 8`) → **`0`** (`max-loras 4` `esc-05`) |

*Nota:* en las `6` suites objetivas (`1.969` ítems), la configuración final de producción **`2/8` (`lora_finanzas_sft` + `lora_ciencia`, resto `base`)** es idéntica bit a bit en enrutado a `B1-domain-v2` (`66,452 %`, ya que `NUTRICION` solo aparece en `benchmark_v2`). Frente a `35B [0]`, la diferencia pareada es **`-2,198 pp` (`IC95 = [-4,530, +0,189]`)**; frente a `20B [1b]`, **`+32,133 pp` (`IC95 = [+29,80, +34,40]`)**; frente a `B-virgin`, **`+8,296 pp` (`IC95 = [+6,824, +9,778]`)** ([`artifacts/score_b1_domain_v2_vs_0.json`](artifacts/score_b1_domain_v2_vs_0.json)).

---

## 3. Juez `benchmark_v2` (`Workers AI @cf/openai/gpt-oss-120b`) y Gate de Producción `lora_nutricion`

Artefacto: [`artifacts/judge_b2/judge_b2_verdict.json`](artifacts/judge_b2/judge_b2_verdict.json) (script [`scripts/judge_b2_workers_ai.py`](scripts/judge_b2_workers_ai.py)).

- **Cobertura alcanzada (`640/736` llamadas gratuitas, `40.621,41` neuronas, `$0,00`):** Completados al `100 %` **`gen_0` (`226/226`)**, **`b_virgin` (`226/226`)** y **`6/8` dominios completos + `19/28` `CODIFICACION` en `b1_domain_v2` (`188/226`)**. Los `96` juicios restantes (`38` ítems servidos por `base` en `b1_domain_v2` [`9 CODIFICACION + 29 ESCRITURA`], `29 screen_deporte` y `29 screen_escritura`) quedaron bloqueados temporalmente por cuota diaria gratuita de Workers AI (`HTTP 429 code 4006: 10.000 neurons/día`).
- **Puntuaciones de `7` suites en brazos completos (`226/226` `benchmark_v2` + `1.969` objetivas):**
  - **`Qwen4-35B [0]`:** **`75,22 %`** estricto (`88,24 %` core) en `benchmark_v2` → **`macro_qa` 7 suites = `69,588 %`** ([`artifacts/judge_b2/score_7suites_gen_0.json`](artifacts/judge_b2/score_7suites_gen_0.json)).
  - **`Qwen3.5-4B` virgen (`b_virgin`):** **`39,38 %`** estricto (`65,30 %` core, `IC95 = [-44,20, -27,70]` vs `35B`) en `benchmark_v2` (`LONGEVIDAD` destaca con `78,57 %` estricto vs `82,14 %` del `35B`) → **`macro_qa` 7 suites = `55,474 %`** ([`artifacts/judge_b2/score_7suites_b_virgin.json`](artifacts/judge_b2/score_7suites_b_virgin.json)).
- **Veredicto del gate `lora_nutricion` (`28/28` ítems de `NUTRICION` completos en ambos brazos):**
  - `B-virgin` (`NUTRICION`): **`11/28` (`39,29 %` estricto)**, **`68,15 %` core**, `0` trampas.
  - `lora_nutricion`: **`10/28` (`35,71 %` estricto, `-3,57 pp`)**, **`63,69 %` core (`-4,46 pp`)**, `0` trampas, `0` bucles.
  - **Decisión automática:** **`downgrade_nutricion_to_base` (`2/8` LoRAs activos en producción: `lora_finanzas_sft` y `lora_ciencia`)**. El resto de dominios (`NUTRICION`, `CODIFICACION`, `LEGAL`, `LONGEVIDAD`, `DEPORTE`, `ESCRITURA`) y el alias genérico `topological-moe-base` / `topological-moe-xl` enrutan a **`base`** con inyección condicional de *fichas* (`DOMAIN_FACTS` + `SUBDOMAIN_BLOCKS`, desactivadas cuando actúa un LoRA).

---

## 4. Arranque en Frío (GPU Memory Snapshots) y Economía `$8/mes`

Sonda aislada ([`artifacts/snapshot_probe_b1.json`](artifacts/snapshot_probe_b1.json)) y verificación end-to-end de producción ([`artifacts/prod_smoke_b1.json`](artifacts/prod_smoke_b1.json)):

- **Sonda Modal GPU Snapshot (`3` LoRAs, `modal_b_snapshot_probe.py`):** `gpu_snapshot_supported = true` (`0` NaNs); arranque sin snapshot **`280,35 s`** (`338,05 s` wall) → restauración con snapshot **`18,44 s` y `22,65 s` cliente (media `20,54 s`; `1,12 s` server-side; `13,63×` *speedup*)**.
- **Economía en `1× L4` (`$0,74/h`):** **`$0,0042` por despertar en frío** (`13,7×` más barato que `$0,0576` sin snapshot) y **`$0,0289` por sesión interactiva** (`20,5 s` arranque + `30 s` inferencia + `90 s` `scaledown_window`), permitiendo **`~276,9` sesiones/mes** o **`10,81 h` activas** dentro del umbral demo de **`$8/mes`**.
- **Producción `topology-moe-gateway`:** desplegado Worker (`SELF_HOSTED_ROLLOUT = "on"`, `SELF_HOSTED_TTFB_MS = 65000`, timeout no-*streaming* `120000`, *fichas* solo sin LoRA activo) y endpoint Modal `qwen4-vllm` (`1× L4`, `--max-loras 4`, `scaledown_window=90`, reposo verificado en `Tasks = 0` a `$0/h`).
- **Smoke test en frío real (`exit 0`, [`artifacts/prod_smoke_b1.json`](artifacts/prod_smoke_b1.json)):** despertar SSE `waking_gpu` en **`130 ms`** (`< 200 ms`), *heartbeats* a `5,14 s` y `10,14 s`, primer token de `FINANZAS` (`lora_finanzas_sft`, `X-Subdomain-Status: disabled`, `0` fichas inyectadas) en **`14,21 s`** (`< 30 s`), `CODIFICACION` en `base` con capa/fichas IEEE 754 (`22,21 s`), `topological-moe-xl` en Modal (`25,24 s`) y failover limpio a Workers AI (`4 ms`) ante indisponibilidad de Modal.

---

## 5. Registro Acumulado de Gasto Modal (`ledger_b.jsonl`)

| Fase | Concepto | Coste (`$`) | Acumulado Opción B (`$`) |
|---|---|---:|---:|
| Fase 1 | Sonda `S0-B` (`full_gdn_lora`) + control `B-virgin` (`2.195` ítems en `1× L4`) | `0,3375` | `0,3375` |
| Fase 2 | `brief-cot` (`L4`) + `Qwen4-35B` gen/cache H200 + `4` LoRAs `L40S` + eval A/B + compuesto `L4` | `3,0129` | `3,3504` |
| Fase 3 | `KL` alineado (`H200+L40S+L4`) + `6` dominios (`H200+L40S+L4`) + `2.195` compuesto + sonda GPU Snapshot | `4,6069` | `7,9573` |
| Cierre | Juez Workers AI (`$0,00`, `640/736`) + deploy `qwen4-vllm` `1× L4` (`1.080 s` en snapshot+smokes) | `0,2220` | **`8,1793`** |

**Balance global de diciembre (`AI-infra-study` Modal Starter `$28/mes`):** `$2,85` (Opción A [`ledger.jsonl`](../infra/modal-train/ledger.jsonl)) + **`$8,1793`** (Opción B + deploy) = **`$11,03` acumulados** (`$16,97` libres para demo en producción).
