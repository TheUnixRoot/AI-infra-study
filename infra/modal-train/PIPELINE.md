# Pipeline de experimentos en Modal (crédito Starter, 30 $/mes)

No es un framework: es el **orden de trabajo** sobre lo que ya existe (`jobs/*.json`, `preflight_modal.py`, `modal_app.py`, los dos ledgers).
Cada experimento es un `experiments/<id>.json` (plantilla: [`experiments/_template.json`](experiments/_template.json)) que enlaza jobs y declara sus gates.

## Reparto del mes

| Concepto | USD | Dónde se aplica |
| :-- | --: | :-- |
| Crédito Starter | 30 | Modal (se renueva cada mes, no se acumula) |
| Tope de workspace | 28 | `WORKSPACE_CAP_USD` (colchón de 2 $ para desviaciones del panel) |
| Reserva de servido | 8 (**3 solo en 2026-12**, decisión del dueño; `SERVING_RESERVE_OVERRIDES`, vuelve a 8 en enero) | `SERVING_RESERVE_USD` (= `demo_serving_budget_usd_mo` de `b3_6/cost_model.json`): LoRAs en producción, cold starts, evals de humo |
| **Disponible para experimentos** | **20** (**25** en 2026-12) | `credit_check` (preflight y `modal_app.py`) suma **ambos ledgers** y se niega si el peor caso no cabe |

`python infra/modal-train/ledger_report.py` imprime lo gastado y lo que queda. Manda siempre el panel de Modal.
El tope de workspace de Modal **no está verificado** en el plan Starter (ver README): hasta entonces el único freno real es este.

## Etapas

Cada etapa es un job independiente y **un paso de pago a la vez con OK explícito** (AGENTS.md §5.9/§5.10). Un gate puede *parar* el pipeline solo; **nunca lo avanza**.

| Etapa | Dónde | Peor caso típico | Gate para pasar a la siguiente |
| :-- | :-- | --: | :-- |
| S0 · Prep local | GTX 1050 / CPU | 0 $ | Tests, Gate 0 CUDA, prueba de reanudación (el preflight ya lo exige a los jobs que entrenan) |
| S1 · Baseline | L4 / L40S | 0,3–0,8 $ | Baseline (PPL/KLD/suite) en `artifacts/` antes de modificar nada |
| S2 · Candidato | CPU-16G o H100/H200 | 0,5–2 $ | El candidato se genera y carga; hash del bundle en el ledger |
| S3 · Smoke | L4, ≤ 5 min | ~0,1 $ | Umbral numérico **fijado en el spec antes de lanzar**. Si falla → `DISCARD` y se salta S4 |
| S4 · Healing / KL-QAT | L40S / H100 | 2–5 $ | Solo si S3 pasó. Checkpoints en el Volume; `timeout` duro del job |
| S5 · Eval completo + edge | L40S + GTX 1050 | ~1 $ | Cifras reales de tok/s y VRAM en `sm_61` |
| Decisión | local | 0 $ | `decision.md` = `PUBLISH` o `DISCARD`, decidido por una persona |
| Publicación / postmortem | local | 0 $ | Resultado negativo medido = nota técnica (como la línea PTQ ternaria de `b3_2`) |

Un experimento descartado en S3 cuesta del orden de 1–3 $; uno completo, 4–10 $ según tamaño (referencia medida: B3.6 completo ≈ 8 $). Con 20 $ caben **2–3 pasos serios al mes**, no un pipeline de ocho fases cada semana.

## Reglas

1. Gates **numéricos y escritos antes** de gastar; si el resultado los incumple no se mueven después.
2. `timeout` y `max_usd` por job; peor caso = tarifa × `max_minutes` (ya lo calcula `modal_budget.py`).
3. Todo job que entrena guarda checkpoints en el Volume y pasa la prueba de reanudación en local (las GPU de Modal son interrumpibles).
4. Tras cada paso: anotar `actual_usd` real del panel en el ledger; tras un fallo, parar y anotarlo en `LECCIONES_GPU_DE_PAGO.md` antes de reintentar.
5. Cifras solo de ejecuciones reales (AGENTS.md §5.1). Los borradores de artículo se generan como esqueleto: las conclusiones las escribe una persona y las afirmaciones técnicas citan fuente (§5.8).
6. Sin CI de pago ni lanzamientos automáticos (§5.3). Producción sigue la frontera de `b3_6/PRODUCTION_CONTRACT.md`.
