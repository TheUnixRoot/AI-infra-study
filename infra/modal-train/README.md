# Modal · pasos de pago de B3.5 (crédito Starter, 30 $/mes)

Sustituye a Scaleway para la [escalera B3.5](../../b3_5_qwen4_ladder/PLAN.md) por los problemas de stock. **Estado (2026-12-19):** los pasos `m0_smoke`, `s0_probe_vllm`, `s0_probe_sglang`, `verify_served_9b`, `cpu_surgery_20b`, `gen_eval_1b` y `gen_eval_0_synth` ya se ejecutaron (14 lanzamientos en `ledger.jsonl`, `$2,85` reales conciliados con el panel); el resto de `jobs/*.json` siguen siendo plantillas. **Esta carpeta solo cubre B3.5.** B3.6 (Opción B) usa sus propios scripts `modal_b_*.py` y su propio ledger [`b3_6_micro_llm_distill/ledger_b.jsonl`](../../b3_6_micro_llm_distill/ledger_b.jsonl) (esquema distinto: `est_usd` / `cum_usd`). El crédito mensual de Modal se concilia **sumando los dos ledgers** y contrastándolo con el panel.
**Pipeline de experimentos, reparto del crédito y gates:** [`PIPELINE.md`](PIPELINE.md). Gasto del mes sumando ambos ledgers: `python infra/modal-train/ledger_report.py`.

Disciplina (AGENTS.md §5.9, extendida a Modal):

- Un paso de pago cada vez.
- Preflight gratuito antes de cada `modal run`.
- Peor caso dentro del crédito del mes; nada se paga fuera de él.
- Tras un fallo: parar, analizar y anotarlo en [`LECCIONES_GPU_DE_PAGO.md`](../scaleway-train/LECCIONES_GPU_DE_PAGO.md) antes de reintentar.

| Fichero | Función |
| :-- | :-- |
| `modal_app.py` | App `qwen4-ladder`: un runner por GPU (L4, L40S, H100, H200), Volume `qwen4-ladder` en `/vol`, `retries` para preemption y `commit` del Volume cada 5 min |
| `modal_budget.py` | Tarifas de catálogo (consultadas el 2026-12-16), peor caso por job, crédito del mes según `ledger.jsonl` y hash del bundle. Sin importar `modal`: testeable offline |
| `preflight_modal.py` | Job `ready`, py_compile, tests, Gate 0 y prueba de reanudación en la GTX 1050 (jobs que entrenan), presupuesto → `preflight_ok.json` |
| `m0_smoke.py` | M0: checkpoint en el Volume, preemption simulada (`rc=17`) y reanudación verificada en el reintento |
| `jobs/*.json` | Un job por paso del plan. Solo `m0_smoke` está `ready`; el resto son plantillas (`template`) que el preflight rechaza |
| `ledger.jsonl` | Registro real de lanzamientos (lo crea `modal_app.py`). Anota `actual_usd` con el gasto del panel al terminar cada paso |

## Uso

```bash
pip install modal && modal setup                 # una vez; en el panel: spend limit 0 $ por encima del crédito
python infra/modal-train/preflight_modal.py --job m0_smoke
modal run infra/modal-train/modal_app.py --job m0_smoke    # solo con OK explícito del usuario
```

Antes del primer lanzamiento:

- El tope de gasto del workspace está fijado en **28 $** en el panel de Modal (confirmado por el dueño, 2026-12-21) y coincide con `WORKSPACE_CAP_USD` de `modal_budget.py`.
- Además del panel, el freno en código es: `timeout` por job, `max_containers=1` y el crédito de `ledger.jsonl`.
