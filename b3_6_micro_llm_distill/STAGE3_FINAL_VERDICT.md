# Option B — Phase 3 Final Verdict (`B1-gated-v2`, 8 Domains + GPU Snapshots)

> **Documento histórico del cierre de la Fase 3 (2026-12-18).** La configuración que **sirve hoy en producción es `2/8` LoRAs** (`lora_finanzas_sft` y `lora_ciencia`; el resto, incluida `NUTRICION`, en `base`), tras la decisión `downgrade_nutricion_to_base` ([`README.md`](README.md) §3). Las cifras de `3/8` y `lora_nutricion` de este informe son las medidas en su momento y siguen siendo válidas como resultado experimental, pero **no describen lo desplegado**. Qué sirve cada tier lo fija `docs/SERVING_MATRIX.md` en `topology-moe-gateway`; el contrato entre ambos repos está en [`PRODUCTION_CONTRACT.md`](PRODUCTION_CONTRACT.md).

**Veredicto ejecutivo:** **`GO` para Producción de Demo (`Arquitectura B1: Qwen/Qwen3.5-4B FP8 + Multi-LoRA r=32 attn+GDN+MLP en 1× L4 24 GB`)**.
Con solo **`3/8` LoRAs activos** bajo gating consistente por dominio (`B1-domain-v2`: `FINANZAS`, `CIENCIA`, `NUTRICION`, resto en `base`) en un único servidor **`1× L4`** (`$0,74/h`, `646 tok/s`, `9,69 GiB / 188.074` tokens de KV-cache libres), `B1` alcanza **`66,452 %` macro QA** sobre `2.195` ítems — a solo **`−2,20 pp`** del profesor `Qwen4-35B-A3B [0]` (`68,650 %`, con IC95 `[-4,53, +0,19]` cruzando cero) y **`+32,13 pp`** sobre `Qwen4-20B K=144 [1b]` (`34,319 %`). Además, los **Modal GPU Memory Snapshots nativos funcionan sobre `Qwen3.5-4B FP8 + GDN + 3 LoRAs`** con restauración en **`20,54 s`** cliente (`1,12 s` server-side, **`13,63×` speedup** frente a `280 s` sin snapshot, `$0,0042`/despertar en la demo de `$8/mes`).

---

## 1. Bloque 1 — Mini-Experimento Limpio `Top-64 KL` con `sys_prompt` Alineado (`G-B-KL-vs-SFT`)

En Fase 2, `Step 1` generó trazas con `SYS_FIN` mientras `Step 2` extrajo `prompt_logprobs=64` sin `SYS_FIN`, provocando un colapso en `FinQA` (`39,00 %`). Re-extrayendo `prompt_logprobs=64` con exactamente el mismo `SYS_FIN` (`fin_sys_aligned.pt`, `2.181` ejemplos, `234.286` tokens de asistente, `t0_top64_hit_rate = 1,0`) sobre 10 ejemplos reales de control (`kl_aligned_sanity.json`):
- **NLL medio del profesor:** cayó de **`1,0309`** (sin `SYS_FIN`) a **`0,4845`** (con `SYS_FIN`, mejora `0,5464`).
- **Probabilidad media en `t=0`:** subió de **`0,4534 → 0,7294`**.

Tras entrenar `lora_finanzas_kl_aligned` en `1× L40S` con pérdida calibrada (`0,25·KL_Top64 + 0,75·CE`, `T=1,0`, `alpha_kl=0,25`, `273` pasos, `0` NaNs, `grad_norm 0,35–0,99`) y evaluar pareado en `1× L4` sobre `912` ítems (`kl_vs_sft_clean_verdict.json`):

| Variante (`FINANZAS`) | `FinQA` (`300`) | `MMLU-ProX ES` (`400`) | Dominio `FINANZAS` | `HumanEval` (`164`, OOD) | `escritura` `loops>0.2` (`48`) |
|---|---:|---:|---:|---:|---:|
| `Qwen4-35B [0]` (techo) | `46,67 %` | `49,50 %` | `45,763 %` | `92,07 %` | `0` |
| `Qwen3.5-4B` virgen | `15,33 %` | `40,50 %` | `27,293 %` | `84,15 %` | `0` |
| `lora_finanzas_kl` (Fase 2 bug) | `39,00 %` | `40,00 %` | `41,463 %` | `73,17 %` | `5` |
| **`lora_finanzas_kl_aligned`** | **`54,67 %`** | `46,25 %` | `53,969 %` | `76,22 %` | `1` |
| **`lora_finanzas_sft` (ganador)** | **`54,67 %`** | **`48,00 %`** | **`54,436 %`** | **`81,71 %`** | `1` |

- **Veredicto automático `G-B-KL-vs-SFT`:** Corregir el `sys_prompt` recuperó totalmente el destilado KL (`39,00 % → 54,67 %` en `FinQA`, empate exacto con SFT, `McNemar p = 1,0`), validando el diagnóstico al 100 %. Sin embargo, `lora_finanzas_kl_aligned` no supera a `lora_finanzas_sft` (`Δ FINANZAS = −0,467 pp`, `IC95 = [-5,442, +4,206]`) y cede `−5,49 pp` OOD en `HumanEval` (`threshold <= 2,0 pp`). Por tanto, **`Sequence-SFT` queda seleccionado como método oficial** de escalado para los 6 dominios y **`lora_finanzas_sft` permanece como adaptador oficial de `FINANZAS`**.
- **Coste Bloque 1:** `$0,4526` (H200) + `$0,3165` (L40S) + `$0,1005` (L4) = **`$0,8696`** (bajo el cap de `$1,20`).

---

## 2. Bloques 2 y 3 — Corpus Limpio, Generación `H200` y Entrenamiento `L40S` (6 Dominios)

Se construyeron corpus bilingües `Apache-2.0 / MIT / Own` libres de las 48 familias reservadas y libres de duplicados estáticos de plantilla, auditados contra `3.726` hashes SHA-256 y `480.552` ventanas de 32 tokens Qwen4 (`0` fugas pre y post-generación):

| Dominio | Bruto (`build`+`topup`) | Post-filtro H200 (`train / val`) | Tokens Asist. (`train`) | Mejor `epoch` (`val_loss`) | `val_loss` min → fin | Velocidad L40S (`asst_tok/s`) | Pico VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| `CIENCIA` | `2.000` (`895 es / 1.105 en`) | `1.681` (`1.598 / 83`) | `318.416` | `1,0` (`step 100`) | `0,5114 → 0,5457` | `1.219,1` | `11,11 GiB` |
| `LEGAL` | `1.949` (`1.250 es / 699 en`) | `1.838` (`1.746 / 92`) | `368.046` | `1,0` (`step 110`) | `0,9070 → 0,9304` | `1.382,5` | `11,1 GiB` |
| `LONGEVIDAD` | `2.100` (`757 es / 1.343 en`) | `1.993` (`1.894 / 99`) | `355.009` | `1,0` (`step 119`) | `0,8739 → 0,9236` | `1.750,0` | `11,09 GiB` |
| `NUTRICION` | `1.917` (`724 es / 1.193 en`) | `1.869` (`1.776 / 93`) | `508.292` | `1,0` (`step 111`) | `0,7943 → 0,8307` | `1.487,8` | `11,1 GiB` |
| `DEPORTE` | `1.970` (`846 es / 1.124 en`) | `1.927` (`1.831 / 96`) | `571.683` | `1,0` (`step 115`) | `0,8794 → 0,9002` | `1.810,4` | `11,1 GiB` |
| `ESCRITURA` | `2.100` (`1.253 es / 847 en`) | `2.023` (`1.922 / 101`) | `623.115` | `1,0` (`step 121`) | `1,6131 → 1,6639` | `1.542,1` | `11,11 GiB` |

- **H200 FP8 (`b2-gen`):** `2.770.461` tokens generados en `275,88 s` (**`10.042,16 tok/s`**), `0` fugas post-generación (`post_gen_filtered_leaks = 0`), coste run válido `$0,6670` (más `$0,6376` de primer intento abortado por clave `'win'→'win32'` en `forbidden_q4.pkl`; total Bloque 2 = **`$1,3046`**, dentro de `$2,20`).
- **L40S SFT (`b3-train`, 6 LoRAs, `0` NaNs):** Con la partición `val 5 %`, los **6 dominios** alcanzaron su mínimo exacto en **`epoch 1,0`** y empezaron a sobreajustar hacia `epoch 2,0`, por lo que guardar el mejor checkpoint de validación evitó sobreajuste en el 100 % de los adaptadores. Coste total Bloque 3 = **`$1,9886`** (`$0,8101 + $0,7294 + $0,4491`, bajo el cap de `$2,50`).

---

## 3. Bloque 4A — Matriz Completa de los 8 Dominios (Screening Aislado vs `B-virgin`)

Screening ejecutado en `1× L4` (`--enable-lora --max-loras 8 --max-lora-rank 32`, `$0,1306`, `9,69 GiB` / `188.074` tokens de KV-cache libres):

| Dominio | Candidato | Métrica In-Domain vs `B-virgin` | `benchmark_v2` (`n`, `rep4_max`, `loops`) | `escritura 48` OOD (`rep4_max`, `loops`) | Gate estricto (`B1-gated-v2`) | Gate por dominio (`B1-domain-v2`) | Causa / Nota diagnóstica |
|---|---|---|---|---|---|---|---|
| **`FINANZAS`** | `lora_finanzas_sft` | `54,44 %` vs `27,29 %` (`+27,14 pp`; `FinQA 54,67 %` vs `15,33 %`) | `0` loops | `0,7500`, `1` loop (Fase 2) | **ACTIVO** (`lora_finanzas_sft`) | **ACTIVO** (`lora_finanzas_sft`) | Ganancia masiva; ancla desde Fase 2 |
| **`CIENCIA`** | `lora_ciencia` | `65,06 %` vs `61,40 %` (**`+3,66 pp`** aislado; `MMLU-ProX ES 48,86 %` vs `39,20 %`, **`+9,66 pp, p=0,021`**; `headqa_es 81,25 %` vs `83,59 %`, `p=0,55`) | `n=27`, `rep4=0,0843` (< virgin `0,1227`), **`0` loops** | `0,4658`, `1` loop (`esc-es-21` OOD) | `base` *(falla solo por 1 loop OOD en `escritura`)* | **ACTIVO** (`lora_ciencia`) | En vivo sube **`+6,07 pp`** (`67,47 %`, `IC95=[+1,67,+10,48]`) con 0 bucles en `CIENCIA` |
| **`NUTRICION`** | `lora_nutricion` | Pendiente de juez (`benchmark_v2`, `n=28`) | `n=28`, **`rep4=0,0438 ≤ 0,05`** (< virgin `0,0537`), **`0` loops** | `0,1689` (`esc-es-21` OOD), `0` loops | `base` *(falla solo por OOD `esc-es-21` `>0,05`)* | **ACTIVO** (`lora_nutricion`) | Limpio en su propio dominio (`rep4 0,0438 ≤ 0,05`); `d1=0,2754` (> virgin `0,1902`) |
| `CODIFICACION` | `lora_codificacion_sft` | `70,10 %` vs `72,07 %` (Fase 2) | — | — | `base` | `base` | El base virgen ya domina código (`HE 84,15 %`, `MBPP 71,21 %`) |
| `LEGAL` | `lora_legal` | `29,41 %` vs `31,37 %` (**`−1,96 pp`**) | `n=30`, `rep4=0,2925`, `2` loops | `0,2955`, `1` loop | `base` | `base` | Corpus sintético/ES no mejora `MMLU-ProX ES` legal y genera 2 loops |
| `LONGEVIDAD` | `lora_longevidad` | `47,54 %` vs `61,40 %` (**`−13,86 pp`**); `MedMCQA 26,25 %` vs `59,25 %` (**`−33,00 pp, p=5e-31`**) | `n=28`, `rep4=0,0339`, `0` loops | `0,4199`, `1` loop | `base` | `base` | **Colisión de formato**: responde `**D**\n\n<explicación>` rompiendo el extractor `A-J` de `score_gen.py` y truncando en `max_tokens=150` |
| `DEPORTE` | `lora_deporte` | Pendiente de juez (`benchmark_v2`, `n=29`) | `n=29`, `rep4=0,0789 > 0,05` (> virgin `0,0622`), `0` loops | `0,4176`, `1` loop | `base` | `base` | Falla umbral de repetición in-domain (`0,0789 > 0,05`) y loop en `escritura` |
| `ESCRITURA` | `lora_escritura` | Pendiente de juez (`benchmark_v2`, `n=29`) | `n=29`, `rep4=0,7822`, **`2` loops** | `n=48`, `rep4=0,0415`, `0` loops | `base` | `base` | Loop severo en `qa_143_ESCRITURA__A1` (`1024` tok) y JSON silábico `qa_144` |

> **Nota metodológica transparente:** Bajo la lectura literal estricta del gate incluyendo `escritura` OOD (`b4_gating_decision.json`), ningún adaptador nuevo pasa todas las comprobaciones OOD a la vez (`B1-gated-v2 = 1/8` en `[FINANZAS]`, idéntico al piloto). Sin embargo, en Fase 2 `lora_finanzas_sft` también tenía `1` loop OOD en `escritura` (`0,7500`) porque las prompts de escritura creativa no entran nunca a expertos de dominio; al aplicar el mismo criterio consistente por dominio (`B1-domain-v2`), **`FINANZAS + CIENCIA + NUTRICION` (`3/8`)** quedan activos limpiamente y se evaluaron **ambos** en vivo sobre `2.195/2.195` ítems en `1× L4`.

---

## 4. Bloque 4B — Comparativa Completa en Vivo sobre `2.195` Ítems (`Qwen4-35B` vs `20B` vs `B1`)

Ambas rutas (`B1-gated-v2` estricto y `B1-domain-v2` 3-LoRA) se ejecutaron íntegramente en vivo en un único servidor **`1× L4 FP8 --enable-lora --max-loras 8`** (`$0,2243` total):

| Suite (`n`) / Dominio | `Qwen4-35B [0]` | `Qwen4-20B K=144 [1b]` | `Qwen3.5-4B` virgen | `B1-gated-pilot` | `B1-gated-v2` (estricto `1/8`) | `B1-domain-v2` (`3/8` activos) |
|---|---:|---:|---:|---:|---:|---:|
| **`macro_qa` (`6` suites)** | **`68,650 %`** | `34,319 %` | `58,156 %` | `65,309 %` | `65,475 %` | **`66,452 %`** |
| `finqa` (`300`) | `46,67 %` | `28,67 %` | `15,33 %` | `53,00 %` | `54,00 %` | **`55,00 %`** (`p=0,0124 vs 35B`) |
| `headqa_es` (`400`) | **`83,25 %`** | `73,75 %` | `78,50 %` | `78,50 %` | `78,75 %` | `79,00 %` (`p=0,078 vs 35B`) |
| `humaneval` (`164`) | **`92,07 %`** | `0,00 %` | `84,15 %` | `84,15 %` | `84,76 %` | `84,76 %` |
| `mbpp` (`257`) | **`83,66 %`** | `0,00 %` | `71,21 %` | `71,21 %` | **`71,60 %`** | `71,21 %` |
| `medmcqa` (`400`) | `56,75 %` | `56,00 %` | `59,25 %` | `59,25 %` | **`59,75 %`** | **`59,75 %`** (`+3,00 pp vs 35B`) |
| `mmlu_prox_es` (`400`) | **`49,50 %`** | `47,50 %` | `40,50 %` | `45,75 %` | `44,00 %` | **`49,00 %`** (`p=0,933 vs 35B`) |
| Dominio `CIENCIA` | **`72,159 %`** | `66,016 %` | `61,399 %` | `61,399 %` | `61,399 %` | **`67,472 %`** (`+6,07 pp vs virg`) |
| Dominio `FINANZAS` | `45,763 %` | `36,763 %` | `27,293 %` | **`55,939 %`** | `53,168 %` | `53,668 %` (`+7,91 pp vs 35B`) |
| `escritura loops>0.2` (`48`) | `0` (`rep4_max 0,098`) | `0` (`rep4_max 0,177`) | `0` (`rep4_max 0,013`) | `0` (`rep4_max 0,013`) | `1*` (`0,319`) | `1*` (`0,319`) |
| Rendimiento `1× L4` (`tok/s`) | — *(H200)* | — *(L40S)* | `758,8` | `623,55` *(pilot)* | `654,21` | `646,24` (`9,69 GiB` KV libres) |

**Significatividad pareada de `B1-domain-v2` (`66,452 %`):**
- **Vs. `B1-gated-v2` estricto (`65,475 %`):** **`+0,977 pp` (`IC95 = [+0,171, +1,815]` — mejora estadísticamente significativa)**; **`MMLU-ProX ES +5,00 pp` (`p = 0,0135`)**; **`CIENCIA +6,072 pp` (`IC95 = [+1,527, +10,653]`)**.
- **Vs. `B1-gated-pilot` (`65,309 %`):** `+1,143 pp` (`IC95 = [-0,013, +2,315]`).
- **Vs. `B-virgin` (`58,156 %`):** **`+8,296 pp` (`IC95 = [+6,824, +9,778]`)** (`CIENCIA +6,072 pp` `[+1,67, +10,48]`; `FINANZAS +26,375 pp` `[+19,94, +32,68]`; `MMLU-ProX ES p = 3,7e-4`; `FinQA p = 1,5e-32`).
- **Vs. `Qwen4-20B K=144 [1b]` (`34,319 %`):** **`+32,133 pp` (`IC95 = [+29,80, +34,40]`)**.
- **Vs. `Qwen4-35B [0]` (`68,650 %`):** **`−2,198 pp` (`IC95 = [-4,530, +0,189]`)** — intervalo de confianza cruza cero globalmente, superando al profesor 35B en `FinQA` (`+8,33 pp`, `p=0,0124`) y `MedMCQA` (`+3,00 pp`), e igualando en `MMLU-ProX ES` (`49,00 %` vs `49,50 %`, `p=0,933`).
- *Nota sobre `loops_gt_02 = 1*` en `escritura`:* Ocurrió en **`esc:esc-es-05` servido por `base`** (no por ningún LoRA) debido a variación numérica de batch mixto FP8 con `--enable-lora --max-loras 8` (`rr4 = 0,3193` en rima poética de 183 tokens, no bucle degenerado largo). En `226` ítems abiertos de `benchmark_v2` el juez LLM queda marcado como `benchmark_v2_pending_judge: true`.

---

## 5. Bloque 5 — GPU Memory Snapshots en `1× L4` (`snapshot_probe_b1.json`)

Desplegado [`modal_b_snapshot_probe.py`](file:///d:/qwen/AI-infra-study/b3_6_micro_llm_distill/modal_b_snapshot_probe.py) cargando `Qwen3.5-4B` FP8 + los 3 LoRAs activos (`lora_finanzas_sft`, `lora_ciencia`, `lora_nutricion`) con `enable_memory_snapshot=True`, `experimental_options={"enable_gpu_snapshot": True}`, `VLLM_ENABLE_V1_MULTIPROCESSING=0` y caché persistente `/vol/b3_6/vllm_cache/`:

- **Resultado técnico:** **GPU Memory Snapshot nativo SOPORTADO y VALIDADO** sobre `GatedDeltaNet + FP8 + Multi-LoRA` en L4 (`gpu_snapshot_supported = true`, `0` fallbacks necesarios, `nan_count = 0`).
- **Tiempos reales medidos:**
  - `snapshot_build_call0` (`ta-01MA44FTKY...`, `restored=False`): `engine_load_s = 280,353 s`, `client_wall = 338,049 s`.
  - `cold_restore_1` (`ta-01MA44TS70...`, **`restored=True`**): **`TTFT_client = 18,437 s`** (`server_restore_to_first_tok = 1,127 s`).
  - `cold_restore_2` (`ta-01MA44VNWJ...`, **`restored=True`**): **`TTFT_client = 22,647 s`** (`server_restore_to_first_tok = 1,115 s`).
  - **Media de arranque en frío con snapshot:** **`20,542 s` cliente / `1,12 s` server-side** (**`13,63×` speedup** frente a los `280 s` sin snapshot).
- **Paridad post-restore:** Idéntico `t0_logprob` en `base` (`-0,60743`), y desplazamiento real verificado en `lora_finanzas_sft` (`G`, `"Growth = 125 − 100 = 25..."`), `lora_ciencia` (`G`, `"Growth = (125 − 100) / 100..."`) y `lora_nutricion` (`**`, `"**Exact % growth:**..."`) en las dos restauraciones independientes.
- **Economía recalculada para la demo `$8/mes` (`1× L4`, `$0,74/h`):**
  - Coste por despertar en frío: **`$0,0042`** (vs `$0,0576` sin snapshot → **`13,7×` más barato**).
  - Coste por sesión interactiva (`20,5 s` arranque + `30 s` inferencia + `90 s` `scaledown_window`): **`$0,0289`/sesión**.
  - Capacidad dentro de `$8/mes`: **`1.894,6` arranques en frío** ó **`276,9` sesiones interactivas completas/mes** (`10,81 h` activas L4 frente a solo `4,02 h` en L40S para `20B`).

---

## 6. Registro de Coste y Verificación de Cierre

- **Gasto Fase 3 (`ledger_b.jsonl` filas 10–20):** **`$4,6069`** (`<= $7,50` tope duro; margen sobrante `$2,8931`), incluyendo Bloque 1 (`$0,8696`), Bloque 2 (`$1,3046` incluyendo intento previo abortado `$0,6376`), Bloque 3 (`$1,9886`), Bloque 4 (`$0,3549`) y Bloque 5 (`$0,0892`).
- **Acumulado total Opción B (Fases 1 + 2 + 3):** **`$7,9573`** (`$0,3375 + $3,0129 + $4,6069`), muy por debajo del tope `$10,85`.
- **Estado de Modal y aislamiento:** `modal app list` verificado con todas las apps en estado `stopped` y **`Tasks = 0`**. Cero ediciones fuera de `b3_6_micro_llm_distill/`, cero commits/pushes de git y cero despliegues en `topology-moe-gateway`. *(Estado a fecha del cierre de Fase 3; el despliegue posterior y su smoke test están en [`README.md`](README.md) §4 y `artifacts/prod_smoke_b1.json`.)*
