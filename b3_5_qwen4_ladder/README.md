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
| 3 (servido) | Modal (vLLM / SGLang en L40S) + gateway en Cloudflare (`topology-moe-gateway`) | crédito Starter |
