# Modal · pasos de pago de B3.5 (crédito Starter, 30 $/mes)

Sustituye a Scaleway para la [escalera B3.5](../../b3_5_qwen4_ladder/PLAN.md) por los problemas de stock. **Nada de esto se ha ejecutado.**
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

- Comprueba en el panel si el plan Starter permite fijar un *workspace budget*. No está verificado.
- Si no lo permite, el tope efectivo es el de este directorio: `timeout` por job, `max_containers=1` y el crédito de `ledger.jsonl`.
