# Traspaso al agente local: Fase 0 (Mes 0, 0 €)

Instrucciones para el agente (Claude Code, Codex…) que trabaja en el **PC local**: Windows con Git Bash/WSL2, GTX 1050 (`sm_61`, 2 GB),
CPU con 16 GB o más de RAM y disco `D:`. La sesión cloud que preparó este boilerplate no tenía GPU ni disco para el espejo del 35B,
así que **nada de esto se ha ejecutado todavía**.

## Antes de empezar

1. Lee [`AGENTS.md`](../AGENTS.md) (sobre todo §2, §3.1, §5 y §9), [`PLAN.md`](PLAN.md) y [`gates.json`](gates.json).
2. **No toques los umbrales de `gates.json`.** Si uno es inaplicable, para y pregunta. Cualquier cambio va en un commit propio,
   con motivo y **antes** del dato que afecta.
3. Nada de pago. La Fase 1 (Modal) necesita `infra/modal-train/preflight_modal.py` en verde **y** un OK explícito del usuario.
4. Redirige `HF_HOME`, `TMP`, `TEMP` y `TMPDIR` a `D:`. Para correr en CPU usa `CUDA_VISIBLE_DEVICES=-1` (`-ngl 0` no basta).
5. `./run.sh --smoke-test` en verde antes y después de cada cambio de código.

## Tareas en orden (cada una en su propio commit convencional)

| # | Tarea | Hecho cuando |
| :-- | :-- | :-- |
| 1 | **Datos:** fijar `revision` en cada dataset de entrenamiento de `datasets_manifest.json`, comprobar la licencia en esa revisión (`license_verified: true`), descargar el subconjunto y rellenar `sha256`. Auditar `data_heal` de v3 y quitar lo derivado de Wikipedia/WikiText. Verificar BOE, EUR-Lex y los términos de uso de salidas de Gemma (`fact-answers`) | `./run.sh --check` en verde |
| 2 | **JSONL normalizados** (formato en `ladder/splits.py`): datos propios del gateway (`npm run build:sft` en `topology-moe-gateway`), familias reservadas de `data/benchmark-v2` como hold-out forzado, prompts de ESCRITURA como hold-out forzado y subconjuntos públicos filtrados por dominio | `scripts/build_8domain_splits.py` escribe `report.json` |
| 3 | **Control de contaminación con tokenizador:** repetir el control de ventanas de 32 tokens con el tokenizador de Qwen4 y `npm run check:contamination` | 0 ventanas compartidas, registrado en `artifacts/` |
| 4 | **Parametrizar b3_4 sin romper su reproducción:** `extract_ple_v2.py` (`--base`, `--tau`; por defecto 74000 → idéntico a `contract_audit.json`), `e1_select_v2.py` (`--k`, criterio `C5` importado de `ladder/select_c5.py`), `stream_stats_v2.py` (8 dominios + `clean_syntax_backbone`, con `<think>` en CIENCIA, CODIFICACION y FINANZAS) y el escritor de checkpoints (K variable) | Tests de regresión: los valores por defecto reproducen b3_4 bit a bit |
| 5 | **G0:** PPL base8 del 35B con el harness de b3_4 (`eval_9b_local.py` / `eval_35b_stream.py`) → `measurements.json` → `scripts/eval_gates.py --gate G0` | Veredicto `continue`. Si no, **parar** |
| 6 | **Caché de logits top-64 del 35B** sobre `eval_holdout` (reutilizar el esquema de `b3_8_gemma4_26b_moe_prune/heal_gemma4_moe.py`) | Fichero con sha256 en `artifacts/` (los logits van a `.tmp/`) |
| 7 | **Barrido PLE (1a):** 5 bases por cabeza × τ ∈ {1, 2, 3}; Exact Hit, Zero Miss, Poisoning y `kl.1a.ple_b{base}_t{tau}` → G-PLE | Veredicto G-PLE |
| 8 | **1b:** estadísticas de `router_cal`, C5 con α ∈ {0,15; 0,25}, máscara −inf con K ∈ {128, 144, 96, 80}; `kl.1b_k*` y `macro_mc.*` → G-K; materializar el ganador (y el mejor de 96/80 para la 3A) | Veredicto G-K y checkpoint BF16 en `D:` |
| 9 | **Carril analítico de 0, 1a y 1b:** PPL, KL y GPQA-MC (`layer_stream` en la 1050) | Entradas en `artifacts/ablation_ladder.json` que pasan `ladder.ladder.validate` |
| 10 | **GGUF Q4_K_M de 1b** con el fork (`conversion/qwen4exp.py`, paridad S2 de las claves `ple.*`) y su columna de delta Q4 | Delta Q4 registrado |
| 11 | Documentación: filas en `INFORME_RESULTADOS.md` con artefactos reales y estado de esta práctica en el `README.md` raíz | Enlaces válidos (`tests/test_offline_study.py`) |

Al terminar la tarea 11, entrega al usuario el resumen de veredictos (G0, G-PLE, G-K), el espacio en disco usado y el presupuesto previsto del
Mes 1. **No lances Modal.**

## Qué no hacer

- No inventar ni rellenar cifras a mano en `measurements.json`, `ablation_ladder.json` ni en los README.
- No subir pesos, datos ni logits al repositorio (`.gitignore` de esta carpeta).
- No usar Wikipedia ni CC-BY-SA/NC en conjuntos de entrenamiento: el test de manifiesto falla.
- No repetir más de 3 épocas los datos propios en ES (`ladder.splits.es_mix`).
