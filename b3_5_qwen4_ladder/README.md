# B3.5 · Escalera de ablación Qwen4 35B → 20B → 14B / 9B / 7B con LoRAs por dominio

**Estado: ❌ Cerrado como resultado negativo acotado tras Opción A (`V2`/`V3`, 0 € adicionales en Modal; gasto total `B3.5 = $2,85`).** Se demostró en [`artifacts/OVERNIGHT_OPTION_A_REPORT.md`](artifacts/OVERNIGHT_OPTION_A_REPORT.md) que la poda de expertos del `Qwen4-35B-A3B` (`256 → 144 / 96`) tropieza con ortogonalidad casi total (`0/40` capas fusionables) y degradación zero-shot en código (`0,00 %` en `1b`). Para producción en `topology-moe-gateway` se adopta la ruta sustituta **Opción B** ([`b3_6_micro_llm_distill/README.md`](../b3_6_micro_llm_distill/README.md)).

Continúa [B3.4b](../b3_4_qwen4_9b_surgery/README.md). Allí, cortar `Qwen4-35B-A3B` a 48 de 256 expertos y curarlo recuperó la PPL
(1,49× el teacher), pero GPQA-diamond cayó a 28–29 % frente al 86,9 % del 35B. Esta práctica mide **dónde se rompe el razonamiento**
con una poda gradual:

- 35B → 20B (K=128/144), con curado condicional;
- 8 LoRAs por dominio, y el 35B + LoRA como techo;
- dos ramas: 14B multidominio (K=96/80) y especialistas 9B/7B por dominio (K=48/32), con un gate Go/No-Go.

Todo se compara con un protocolo único: carril analítico BF16, carril generativo FP8 en vLLM y una columna aparte con el delta de Q4.

| Documento | Contenido |
| :-- | :-- |
| [`PLAN.md`](PLAN.md) | Plan consolidado: datos, protocolo, gates, fases por mes, presupuesto y tabla Antes → Después de los 11 cambios metodológicos |
| [`gates.json`](gates.json) | **Preregistro** de los 14 gates. Se congela antes de medir y se evalúa con `scripts/eval_gates.py` |
| [`datasets_manifest.json`](datasets_manifest.json) | Datasets con licencia, uso y estado de verificación; política en `ladder/manifest.py` (sin CC-BY-SA ni NC en pesos) |
| [`HANDOFF_LOCAL.md`](HANDOFF_LOCAL.md) | Instrucciones para el agente local (GTX 1050 + CPU) que ejecuta la Fase 0 |
| [`eval/ESCRITURA_PROTOCOL.md`](eval/ESCRITURA_PROTOCOL.md) | Protocolo de ESCRITURA: 48 prompts fijos, juez ciego pareado, distinct-n y repetición |
| [`../infra/modal-train/README.md`](../infra/modal-train/README.md) | Infraestructura de pago en Modal (Fase 1 en adelante), con preflight obligatorio |

## Decisiones cerradas por medición

### S0-probe (2026-12-16): vLLM sí, SGLang cerrado

Sonda en L40S con `--quantization fp8` sobre el 9B v3 (`Theunixroot/Qwen4-9B-A3B@3cec23b`) en formato oficial (el 20B de 1b aún no
existe; PLAN §4 Mes 1.2). Datos: [`artifacts/s0_probe_vllm.json`](artifacts/s0_probe_vllm.json),
[`artifacts/s0_probe_sglang.json`](artifacts/s0_probe_sglang.json) y [`artifacts/s0_probe_sglang_base.log`](artifacts/s0_probe_sglang_base.log);
claves en `artifacts/measurements.json` (`scripts/s0_measurements.py`) y veredictos en `artifacts/gate_verdicts.json`.

| Motor | Arranca con la PLE compacta | KV libre (FP8, sin LoRA) | LoRA attn | LoRA expertos | LoRA shared | LoRA `mlp.gate` | Gate |
| :-- | :-: | --: | :-: | :-: | :-: | :-: | :-- |
| vLLM (`vllm-openai:qwen4`) | ✅ (240 s) | 27,3 GiB | ✅ | ✅ (5.760 módulos) | ✅ | ❌ ignorado en silencio | G-S0-vllm → `vllm_ok` |
| SGLang (`sglang:qwen4`) | ❌ muere al capturar el CUDA graph de decode | 13,8 GiB reservados | — | — | — | — | G-S0-sglang → `all_domains_vllm` |

**Por qué se cierra SGLang.** Carga los pesos y la PLE compacta, pero el backend propio de Qwen4
(`qwen_sparse_attn_backend._forward_paged_attention`) llama siempre a `flash_attn_varlen_func` de FlashAttention CuTe, y ese kernel no
compila en Ada (sm_89): `MLIRError: unable to compute crd2idx ...` en `pack_gqa.store_O`. Se probó con el backend por defecto y con
`--attention-backend triton`: mismo fallo, porque la atención dispersa de Qwen4 no pasa por el backend elegido. Desactivar los CUDA graphs
solo movería la compilación a la primera generación. El servido del plan es L40S (la demo de 8 $/mes no cabe en H100), así que:

- **Todos los dominios se sirven con vLLM**, incluidos CODIFICACION y CIENCIA (`on_fail` preregistrado de G-S0-sglang).
- **G-B2.2 no se ejecuta**: no hay segundo motor que comparar en el hardware de servido. El harness de B2.2 sigue siendo válido para
  otros modelos.
- Se reabre solo si una imagen de SGLang posterior compila ese kernel en sm_89 (basta repetir `jobs/s0_probe_sglang.json`, ~0,3 $).

**Consecuencias para el Paso 2** (G-S0-exps y G-S0-gate): los LoRA de dominio entrenan atención + expertos; `mlp.gate` no se entrena en
el Paso 2 porque vLLM lo ignora, y solo se descongela en la pasada de concentración previa a la Rama 3B, que se fusiona en pesos.

**Formato de servido.** Los checkpoints de la cirugía (`qwen4_moe_text` / `Qwen4MoeForCausalLM`, claves `model.*`) no los reconoce vLLM.
`infra/modal-train/s0_probe.py::export_served` los pasa al formato oficial (`qwen4_moe` / `Qwen4MoeForConditionalGeneration`,
`text_config` propio, `language_model_only: true`, claves `model.language_model.*` y los ficheros del procesador oficial).

## Código

| Ruta | Función |
| :-- | :-- |
| `ladder/ple_layout.py` | Unidades de la PLE: `B_c` es la base **por cabeza**. 74k → 1,19M filas (0,30 GB); 1,5M → 24M filas (6,14 GB) |
| `ladder/select_c5.py` | Criterio C5: REAP normalizado por capa y dominio + α·backbone + protección incondicional de los top-8 del backbone; K uniforme |
| `ladder/paired_stats.py` | McNemar exacto y bootstrap pareado estratificado del macro-QA (IC95) |
| `ladder/gates.py` | Evaluador de `gates.json` (`check`, `for_each`, `requires` y selección G-PLE) |
| `ladder/splits.py` · `scripts/build_8domain_splits.py` | Splits disjuntos por sha256, hold-out por familia (incluidas las 48 reservadas de benchmark-v2), control de ventanas y tope de 3 épocas en ES |
| `ladder/text_metrics.py` | distinct-n y tasa de repetición |
| `ladder/ladder.py` | Validación de `artifacts/ablation_ladder.json` (precisión por carril, motor fijado, cada métrica con su artefacto) |

## Uso

```bash
./run.sh --smoke-test   # < 1 s: tests offline, política de licencias, gates y tabla PLE (no escribe en artifacts/)
./run.sh --check        # obligatorio antes de descargar datos: revisiones fijadas y licencias verificadas
./run.sh --ple-sizes    # tabla del barrido PLE
python3 scripts/eval_gates.py --measurements artifacts/measurements.json --out artifacts/gate_verdicts.json
```

`artifacts/measurements.json` es un diccionario plano `clave → número` (definiciones en `gates.json`). Lo escriben los harness
reales; nunca se edita a mano.

## Dónde se ejecuta cada cosa

| Fase | Entorno | Coste |
| :-- | :-- | :-- |
| 0 (datos, PLE, G0, 1a, 1b, carril analítico, GGUF) | PC local: CPU + GTX 1050 (`layer_stream`), con el espejo del 35B en `D:` | 0 € |
| 1–2 (healing, LoRAs, 0+, carril generativo, S0-probe, B2.2) | Modal (L4, L40S, H100 y H200), un paso cada vez, con `preflight_modal.py` | `$2,85` (`ledger.jsonl`) |
| 3 (servido) | Opción A (`20B`) descartada en `NO GO`; sustituida por [`b3_6_micro_llm_distill/README.md`](../b3_6_micro_llm_distill/README.md) (`Qwen3.5-4B` Multi-LoRA en `1× L4`) | — |

## Cierre experimental (2026-12-17/18): Poda MoE `35B → 20B` (`NO GO`)

Artefactos congelados e íntegros en disco: [`artifacts/measurements.json`](artifacts/measurements.json), [`artifacts/gate_verdicts.json`](artifacts/gate_verdicts.json), [`artifacts/score_gen_0.json`](artifacts/score_gen_0.json), [`artifacts/score_gen_1b.json`](artifacts/score_gen_1b.json), [`artifacts/OVERNIGHT_OPTION_A_REPORT.md`](artifacts/OVERNIGHT_OPTION_A_REPORT.md).

1. **PLE (`1a`, `B_c = 1.500.000`, `τ = 1`, `6,144 GB` BF16):** `KL_all = 0,15724`, `KL_cod = 0,22323` (`ES 0,36229 / EN 0,08417`), `PPL_all = 6,7995`, `top-1 = 86,63 %`.
2. **Podado `1b` (`C5` estático `K=144`, `α=0,15`):** `KL_all = 0,27399`, `KL_cod = 0,36786`, `PPL_all = 7,1978`, `top-1 = 82,93 %`. En evaluación generativa L40S FP8 (`gen_eval_1b`, `$0,45`): **`macro_qa = 34,319 %`** (`finqa 28,67 %`, `headqa_es 73,75 %`, **`humaneval 0,00 %`**, **`mbpp 0,00 %`**, `medmcqa 56,00 %`, `mmlu_prox_es 47,50 %`, `0` bucles en `escritura`), frente al techo **`Qwen4-35B [0]` `68,650 %`** (H200 FP8 `$1,45`).
3. **Cirugía Opción A en CPU (`0 €` en Modal):**
   - **`V1`** (*max-pool* + cuota 12 + protección top-8 backbone): bajó `KL_cod` de `0,36786 → 0,33550` (`−8,80 %`), pero elevó `KL_all` a `0,28232`.
   - **`V2`** (cascada secuencial + **Ridge local en 40/40 capas**, reducción de MSE `1,03–7,41 %`, mediana `2,63 %`): bajó **`KL_cod` a `0,31688` (`−13,86 %` vs `1b`)** y **`CODIFICACION.en` a `0,15707` (`−36,1 %` vs `1b`)** (`PPL_all = 7,0374`, `PPL_cod = 6,8953`), pero quedó en **`NO GO`** por `0,00420` respecto al umbral `<= 0,31268` (`−15 %`) con **`CODIFICACION.es` plano (`0,47669` vs `0,48995` en `1b`)** y `KL_all = 0,27431` (`> 0,255`).
   - **`V3`** (**HC-SMoE** + auto-gate): la similitud coseno máxima entre los 112 expertos descartados y los 144 retenidos tuvo rango `[0,0294, 0,5157]` y mediana **`0,0689`**, resultando en **`0/40` capas fusionables** (`0,0 %`) y confirmando **ortogonalidad estructural de los 256 expertos**.
   - **Sonda especialista `K=96 COD`:** dedicar 96 expertos solo a código empeoró `KL_cod` a **`0,46046`** frente a `0,31688` (`V2 K=144`) y colapsó `KL_all` a `0,87975` (`KL_ood = 0,93965`).
4. **Cierre financiero `B3.5` ([`ledger.jsonl`](../infra/modal-train/ledger.jsonl)):** **`$2,85` reales** en 14 entradas de diciembre (`+$0,00` en Opción A). Para detalles completos véase [`artifacts/OVERNIGHT_OPTION_A_REPORT.md`](artifacts/OVERNIGHT_OPTION_A_REPORT.md).
