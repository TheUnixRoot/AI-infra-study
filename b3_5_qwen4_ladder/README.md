# B3.5 · Escalera de ablación Qwen4 35B → 20B → 14B / 9B / 7B con LoRAs por dominio

**Estado: ⬜ plan aprobado y boilerplate listo; sin mediciones todavía.** Este README no contiene cifras medidas: las tablas de
resultados se añaden cuando existan artefactos reales en `artifacts/` (AGENTS.md §5.1).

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
| 1–2 (healing, LoRAs, 0+, carril generativo, S0-probe, B2.2) | Modal (L4, L40S, H100 y H200), un paso cada vez, con `preflight_modal.py` | crédito Starter |
| 3 (servido) | Modal (vLLM en L40S; SGLang cerrado por S0) + gateway en Cloudflare (`topology-moe-gateway`) | crédito Starter |
