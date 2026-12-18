# Handover B3.5 · Escalera Qwen4 (estado a 2026-12-17 ~07:45)

Documento para el agente que continúe. Léelo entero antes de tocar nada. Complementa (no sustituye) a [`PLAN.md`](PLAN.md),
[`gates.json`](gates.json), [`HANDOFF_LOCAL.md`](HANDOFF_LOCAL.md), [`README.md`](README.md) y [`../AGENTS.md`](../AGENTS.md).

---

## 0. Resumen en 10 líneas

- **Rama de trabajo:** `feat/qwen-modal-serving` de `AI-infra-study` (clon en `D:\qwen\AI-infra-study`), todo subido a `origin`. Sin PR.
- **Fase 0 (local):** tareas 1–5 hechas; **G0 superado** (PPL base8 del 35B = 6,922). Datos, 15 tablas PLE, pasada A y E1/C5 hechos.
  **Pendiente: 1a (→ G-PLE) y 1b (→ G-K)**. La noche se detuvo a petición del usuario en 1a (tanda 0, capa 0). Se reanuda con
  `run_night.py` (ver §5).
- **Modal (Mes 1):** M0 ✅, **S0-probe**: vLLM ✅ / **SGLang cerrado** (no compila en L40S). Ningún otro paso de pago lanzado.
- **9B v3 republicado en HF** en formato oficial (`Theunixroot/Qwen4-9B-A3B@c2a3241`, etiqueta `v3-causallm-format` = versión anterior).
- **Paquete del carril generativo** construido (2.195 ítems); falta el harness que lo ejecuta en Modal (`gen_eval.py`) y el scorer.
- **El otro repo (`topology-moe-gateway`) es de OTRO agente**: no editar ni commitear allí.
- **Nunca borrar el espejo del 35B** (`b3_4_qwen4_9b_surgery/mirror35`, 64 GB).
- **Disco D: ~14 GB libres; RAM 16 GB compartida con trabajo del usuario** → lanzar trabajos largos como proceso independiente y vigilar RAM.

---

## 1. Entorno y accesos

| Cosa | Valor |
| :-- | :-- |
| Repo | `D:\qwen\AI-infra-study`, rama `feat/qwen-modal-serving`, base `main@7557f9e` |
| Repos hermanos | `D:\qwen\topology-moe-gateway` (otro agente, rama `feat/qwen-modal-serving`), `D:\qwen\llama.cpp` (fork, sin tocar) |
| Python | **`D:\apps\ai-infra-study\.venv\Scripts\python.exe`** (torch 2.14.1+cu126, transformers 5.26.0 con qwen4_moe, datasets 5.2, modal). `python` del PATH es otro (3.11/3.13 sin deps) |
| Tests | `PYTHON_BIN=<venv python> bash b3_5_qwen4_ladder/run.sh --smoke-test`; `python -m unittest tests.test_b3_5_ladder tests.test_b3_5_b3_4_params tests.test_modal_train` |
| Datos de b3_4 | **junctions** en `b3_4_qwen4_9b_surgery/{data,data_v2,data_heal,models,out,stats_v2,bin-qwen4}` → `D:\apps\ai-infra-study\b3_4_qwen4_9b_surgery\...` (solo lectura; `out/Qwen4-9B-BF16` es el v1 local, NO el v3 publicado) |
| Tokenizer Qwen4 | `D:\apps\ai-infra-study\b3_4_qwen4_9b_surgery\models\qwen4_35b_meta` (offline, `trust_remote_code`) |
| HF | `HF_TOKEN` en el entorno del usuario (escritura al repo `Theunixroot/*`) |
| Modal | perfil `theunixroot` en `~/.modal.toml` (activo). Volume `qwen4-ladder`. **El usuario pegó el token en el chat: recomendar rotarlo.** |
| GPU local | GTX 1050 2 GB (no se usa en Fase 0: todo CPU) |

### Permisos permanentes del usuario (también en la memoria de Claude)

- Modal: **OK permanente para jobs ≤ 5 $ cada uno** (la cuenta está capada); siempre con preflight. **> 5 $ (p. ej. H200 ~8 $): pedir OK.**
- Lanzar procesos largos locales como **proceso independiente de Windows** (`Start-Process`), para que el *reaper* de memoria de
  Claude Code no los mate (ya mató G0, la cadena de shards y un dry-run).
- Descargas públicas: sí, **de una en una** y no en paralelo a otra transferencia grande (~7 MB/s de bajada).
- Push libre a la rama; **sin PR** salvo petición.
- **Prohibido borrar el espejo del 35B.** `D:\qwen\hf_publish` ya se borró (lo pidió el usuario).
- `topology-moe-gateway`: **no tocar** (otro agente).

---

## 2. Qué se ha hecho (con commits)

### 2.1 Parametrización de b3_4 sin romper su reproducción (`5c6fe50`, `1c39eb3`, `b3e22f2`, `b8e0c23`)
- `extract_ple_v2.py`: `--base` (por cabeza), `--tau`; `CORPUS_F/CALIB_F/EVAL_FILES/SHARD_DIR` configurables; caché de tokenización;
  rutas `_l_b{B}_t{τ}` separadas de b3_4; finalize por bloques. **τ = count(slot, fila ganadora del 35B) ≥ τ** (no la suma del slot),
  desempate por fila menor, τ=1 = b3_4 (definición aprobada por el usuario). Informe: % llenos, pureza del ganador.
- `e1_select_v2.py`: `--k --alpha --eval-meta --keep-dir --out`; criterio **C5** (de `ladder/select_c5.py`) si hay `clean_syntax_backbone`.
- `stream_stats_v2.py`: `--domains --calib-ids --calib-meta --stats-dir --minimap --eval-ids --eval-meta --art-out`.
- `stream_surgery_bf16.py`: `--k --keep-json --ple-base --ple-bin --ple-minimap --out-dir`. `surgery_sensors.py`: sensor 3 con K variable.
- Regresión: `tests/test_b3_5_b3_4_params.py` compara con `7557f9e` (bit a bit con valores por defecto). **Mantener en verde.**

### 2.2 Datos (tareas 1–3)
- Manifiesto con revisiones fijadas y licencias verificadas (`scripts/pin_manifest.py`, `./run.sh --check` en verde).
  - Auditoría `data_heal` v3: fuera `eswiki_tech` (Wikipedia CC-BY-SA) y `codeparrot` (sin licencia, GitHub mixto).
  - **BOE**: verificado apto (licencia tipo AEBOE 2024, comercial y obras derivadas, con atribución y aviso de "texto consolidado
    informativo"); en manifiesto como `boe-reutilizacion-2024`, aún `excluded` hasta descargarlo con fecha de corte. **EUR-Lex**: no
    verificado (el aviso legal no se pudo leer), excluido.
  - Espejos solo-eval: `EleutherAI/headqa` y `bevaya/FinQA` (los originales usan scripts de carga que `datasets` 5 no ejecuta).
- Datos propios: `scripts/build_own_jsonl.py` → `data/raw/` (synthetic-pilot-a, backlog-sft, fact-answers **sin las 409 con hueco
  verificado**). 182 variantes sintéticas son de familias reservadas de benchmark-v2 → hold-out forzado.
- Splits `data/splits_own/`: 739 hold-out / 2.128 pares. Contaminación: 0 ventanas de 32 palabras y **0 de 32 tokens Qwen4**
  (`scripts/check_token_windows.py`; se retiró 1 fila sintética de CODIFICACION con derivación de plantilla compartida).
- `scripts/build_ladder_data.py` → `data/ladder/` (`artifacts/ladder_data_report.json`):
  - `eval_ids.npy` [32,256]: **8 dominios × {es,en} × 2 trozos** (hold-out propio + Global-MMLU es/en por asignatura + léxico del
    router `src/routing-keywords.ts` para DEPORTE/ESCRITURA sobre fineweb-edu/fineweb-2, reservados).
  - `calib_ids.npy` [264,512] + `calib_meta.json`: router_cal 8×28 + 40 `clean_syntax_backbone` (15 %), con `<think>` (OpenR1-Math,
    OpenCodeReasoning).
  - `ple_corpus.txt`: ~61 M caracteres (~16 M tokens): fineweb-2 ES, fineweb-edu, finepdfs ES/EN, 1,5 M propios. **peS2o y
    financial-reports-sec omitidos** (script de carga).

### 2.3 G0 (`c713229`)
- Pasada completa del 35B en CPU sobre el espejo: **PPL base8 = 6,922** (b3_4: 6,922), all16 7,444 → `G0 = continue`.

### 2.4 Barrido PLE: extracción (`ple_extract.done`)
- `scripts/ple_sweep_extract.py`: planes de las 15 (B,τ) y **un solo paso** por la tabla PLE del 35B (unión 25,8 M filas, 6,15 GiB,
  shards en `b3_4_qwen4_9b_surgery/.tmp/ple_sweep_shards`, 6,5 GB). Resumen: `artifacts/ple_sweep_extract.json`.
- Tablas: `b3_4_qwen4_9b_surgery/.tmp/ple_compact_v2_l_b{B}_t{τ}_bf16.bin` + minimapas `ple_calib_minimap_v2_l_b{B}_t{τ}.pt`
  (filas EXACTAS del teacher para calib+eval; iguales en las 15).

| B por cabeza | pureza | llenado τ=1 / τ=2 / τ=3 | BF16 |
| :-- | --: | :-- | --: |
| 74k | 0,600 | 100 / 100 / 99,9 % | 0,30 GB |
| 250k | 0,679 | 100 / 97,8 / 88,2 % | 1,02 GB |
| 500k | 0,729 | 99,5 / 85,5 / 65,7 % | 2,05 GB |
| 1M | 0,782 | 94,8 / 62,2 / 41,4 % | 4,10 GB |
| 1,5M | 0,815 | 88,0 / 47,8 / 30,0 % | 6,14 GB |

### 2.5 Pasada A + E1/C5 (`pass_a.done`, `e1*.done`)
- Estadísticas por capa en `b3_4_qwen4_9b_surgery/.tmp/stats_ladder/layer_XX.npz` (con `domains`).
- PPL del teacher en el eval nuevo: **6,591** global (`artifacts/pass_a/teacher_eval_v2.json`; NLL/H `.npy` ignorados por git).
- E1 para K∈{128,144,96,80} × α∈{0,15; 0,25}: `artifacts/e1_ladder_k*_a*.json`; keeps en `data/keeps/keep_C5_k{K}_a{α}.json`.
  **C5 es el mejor criterio en retención LODO en todos los K** (K=128: C5 87,8 % vs C3b 86,2 / C4b 83,4 / C0 77,2).
- **α = 0,15** (`artifacts/c5_alpha_choice.json`): elegido por retención top-8 LODO **sobre la calibración** (no el hold-out) antes de
  medir KL, decisión del usuario. 87,79 vs 87,65 → α apenas importa.

### 2.6 Modal (Mes 1)
- `infra/modal-train/`: `modal_app.py` (runners L4/L40S/H100/H200, `run_cpu`, y **motor solo si `LADDER_ENGINE=vllm|sglang`**),
  `preflight_modal.py`, `modal_budget.py`, `s0_probe.py`, `verify_served.py`, `watch_job.sh` (monitor que lee logs del Volume).
- **M0** ✅ (preemption simulada + reanudación). **S0-probe** (sobre el **9B v3**, no el 20B):
  - vLLM ✅: PLE compacta carga (tabla en **BF16**, no se cuantiza; `ple.kv_proj` sí FP8), **KV 27,3 GiB** FP8 L40S, LoRA aplicado en
    attn / expertos (por experto) / shared; **`mlp.gate` ignorado**.
  - SGLang ❌: `qwen_sparse_attn_backend` llama a FlashAttention CuTe, que no compila en sm_89 (con cualquier `--attention-backend`).
  - Gates: `G-S0-vllm=vllm_ok`, `G-S0-sglang=all_domains_vllm`, `G-S0-exps=attn+exps`, `G-S0-gate=mlp_gate_only_in_3B_concentration_pass`,
    **G-B2.2 no se ejecuta** (presupuesto reasignado en PLAN: +2 $ a 0+, 1 $ reserva).
  - Pendientes anotados en `artifacts/s0_context.json`: **KV-20B** (medir ≥ 8 GiB con el 20B en el 1er arranque de `gen_eval_1b`),
    **PLE-RAM** (`EngramConfig cpu_offload=True`: ¿la tabla vive en RAM del host?), **VISION** (vLLM instancia la torre de visión sin
    pesos; probar `--limit-mm-per-prompt '{"image":0,"video":0}'`).
- **Formato de servido:** los checkpoints de la cirugía (`qwen4_moe_text`/`Qwen4MoeForCausalLM`, `model.*`) no los carga vLLM.
  `s0_probe.py::export_served` → formato oficial (`qwen4_moe`/`ConditionalGeneration`, `text_config` propio,
  `language_model_only:true`, `model.language_model.*`, ficheros del procesador oficial). **Úsalo para el 20B.**
- Gasto: `ledger.jsonl` solo tiene peores casos (suma ~7 $); **`actual_usd` sin anotar** (pedir al usuario el importe del panel).

### 2.7 9B v3 en HF
- Commit `c2a3241`: formato oficial + `MODIFICATIONS.md` + card con *Data Provenance & Licensing Note* (Wikipedia CC-BY-SA ~0,4 %,
  codeparrot ~10 % de la mezcla de curado). Etiqueta `v3-causallm-format` → `3cec23b` (formato anterior).
- Verificación: 975/975 tensores bit a bit (`artifacts/verify_served.json`), `AutoModelForCausalLM` carga el formato nuevo (prueba
  con modelo reducido), sha256 de los ficheros en HF = los verificados. Copias de card en `b3_4_qwen4_9b_surgery/hf_cards/*_v3.md`.

### 2.8 Carril generativo (parcial, `1634a95`)
- `scripts/build_gen_pack.py` → `data/gen_pack.jsonl` (2.195 ítems; `artifacts/gen_pack_header.json`, sha `b3aa135c…`):
  headqa_es 400, medmcqa 400, mmlu_prox_es 400, finqa 300, humaneval 164, mbpp 257, benchmark_v2 226 (rúbrica), escritura 48.
  Muestreo fijado en la cabecera (greedy sin `<think>`; ESCRITURA T=0,7 top_p 0,95, 512 tokens). LegalBench: vacío hasta fijar
  tareas sin NC.

---

## 3. Estado de los gates (`artifacts/gate_verdicts.json`, `artifacts/measurements.json`)

| Gate | Estado |
| :-- | :-- |
| G0 | ✅ continue (6,922) |
| G-PLE | ⏳ falta `kl.1a.ple_b{B}_t{τ}` (1a) |
| G-K | ⏳ falta `kl.1b_k128`, `kl.1b_k144` (1b) y `macro_mc.*` (necesita carril MC; quedará incompleto tras 1b) |
| G-S0-* | ✅ decididos (ver §2.6) |
| G-B2.2 | bloqueado / no se ejecuta |
| G-1c, G-2, G-3A, G-3B | sin datos |

`measurements.json` se escribe SOLO con scripts (`s0_measurements.py`, `g0_measurements.py`, `ladder_eval.py --measure-prefix`). Nunca a mano.

---

## 4. Dónde se quedó exactamente

- Orquestador `scripts/run_night.py`: etapas con marca `.tmp/night/<etapa>.done`. Hechas: `data`, `ple_extract`, `pass_a`, `e1*`.
- **Detenido por el usuario** (~07:40) en `eval_1a_p0` (capa 0 hecha, sin checkpoint) para liberar RAM para su propia evaluación.
  Matados: `run_night.py` y `ladder_eval.py`. **No relanzar hasta que el usuario diga que su evaluación terminó.**
- Observación sin resolver: tras L00 (07:13) la tanda 0 no llegó a L01 en ~25 min. La capa 1 es la única que lee las tablas PLE por
  `memmap`; probablemente el sistema estaba sin RAM y paginando (otro proceso del usuario de 3,7 GB). **Antes de relanzar: dry-run de
  2 capas** con el spec `data/specs/1a_p2.json` (contiene la base 1,5 M) y medir el tiempo de L01; si es lento, cargar las filas
  necesarias del eval en un array (solo ~131 k filas × 16 cabezas) en vez de indexar el memmap en cada forward.

---

## 5. Cómo reanudar la Fase 0

```powershell
# 1) comprobar RAM libre (>= ~8 GB) y que no hay otro ladder_eval vivo
$wd='D:\qwen\AI-infra-study\b3_5_qwen4_ladder'
Remove-Item "$wd\.tmp\night\STOPPED" -ErrorAction SilentlyContinue
$env:HF_HUB_DISABLE_SYMLINKS_WARNING='1'; $env:PYTHONIOENCODING='utf-8'
Start-Process -FilePath 'D:\apps\ai-infra-study\.venv\Scripts\python.exe' -ArgumentList 'scripts\run_night.py' `
  -WorkingDirectory $wd -RedirectStandardOutput "$wd\.tmp\night\stdout5.log" -RedirectStandardError "$wd\.tmp\night\stderr5.log" `
  -WindowStyle Minimized -PassThru
```
- Etapas que quedan: `eval_1a_p0..p2` (3 tandas de 5 corrientes, ~1,5–2 h cada una; la p0 escribe `.tmp/logits_top64_35b.npz`)
  → `gates_1a` (G-PLE; si no decide, `STOPPED`) → `eval_1b` (6 corrientes: C5 α=0,15 en K 128/144/96/80 + α=0,25 en 128/144, con la
  PLE ganadora) → `gates_1b` → `.tmp/night/COMPLETE`.
- Logs: `.tmp/night/night.log` (etapas) y `.tmp/night/<etapa>.log`. Monitorizar con `tail -f ... | grep` (un `Monitor` caduca a 30 min).
- Tras G-K: **materializar el 20B en Modal** (`cpu_surgery`, CPU, < 5 $): adaptar `stream_surgery_bf16.py --k <ganador> --keep-json
  data/keeps/keep_C5_k<K>_a015.json --ple-base <B> --ple-bin ... --ple-minimap ...` para correr en Modal leyendo el 35B de HF; luego
  `export_served` + `verify_served.py`. **En local no cabe** (disco) y el espejo no se puede borrar.

---

## 6. Cola de trabajo pendiente (por prioridad)

1. **Reanudar 1a/1b** (§5) cuando el usuario lo autorice → G-PLE, G-K (KL). Anotar resultados en README e `INFORME_RESULTADOS.md`.
2. **Harness generativo** `infra/modal-train/gen_eval.py` (imagen vLLM, `LADDER_ENGINE=vllm`):
   - vLLM offline (`LLM.chat`) sobre `data/gen_pack.jsonl` subido al Volume; muestreo por `kind` de la cabecera; salidas crudas a
     `$JOB_DIR/gen_<peldaño>.jsonl`. Modelo servido en formato oficial. Flags: `--quantization fp8`, `--trust-remote-code`,
     y probar `--limit-mm-per-prompt`.
   - `scripts/score_gen.py` (local): mc → letra; numeric (FinQA) → tolerancia relativa 1 %; humaneval/mbpp → ejecución en
     subproceso con timeout; benchmark_v2 → rúbrica (juez), escritura → juez pareado + `ladder/text_metrics.py`; macro y bootstrap
     con `ladder/paired_stats.py`.
   - `synth_qa.py`: Q&A/CoT del 35B desde documentos planos (para `lora_train_d` y `healing_train`), dedup + contaminación.
   - Completar `jobs/gen_eval_0_synth.json` (H200, **~8 $ → pedir OK**) y `jobs/gen_eval_1b.json` (L40S, con precheck KV-20B).
3. **Pipeline LoRA Paso 2** (`b3_5_qwen4_ladder/train/`): `heal_lib` LoRA r=16/32 α=2r, loss enmascarada, `router_aux_loss=0`,
   módulos attn + expertos **sin `mlp.gate`**; export PEFT con nombres oficiales (`base_model.model.model.language_model.layers.N…`,
   expertos `mlp.experts.{e}.{gate,up,down}_proj`) + GGUF (`convert_lora_to_gguf.py`); paridad LoRA vs fusionado; tests con `tiny_model.py`.
4. G-K `macro_mc`: carril MC analítico (logits sobre opciones de Global-MMLU/MMLU-ProX) o aceptar G-K solo por KL (decisión del usuario).
5. Documentación: filas en `INFORME_RESULTADOS.md` y estado en `README.md` raíz (tarea 11 del HANDOFF_LOCAL).
6. BOE: descargar con fecha de corte y activar en `ple_corpus`/`lora_train` LEGAL (atribución en model cards).
7. Pedir al usuario el gasto real de Modal y anotar `actual_usd` en `ledger.jsonl`.

---

## 7. Lecciones / trampas (importante)

- **RAM 16 GB**: el reaper de Claude Code mata procesos en segundo plano por presión de memoria; usa `Start-Process`. Aun así, OOM
  real si conviven procesos grandes: 1a se partió en tandas (`BATCH=5` en `run_night.py`) y las tablas PLE se leen por memmap.
- **Disco**: ~14 GB libres. Ocupan: espejo 64 GB (intocable), tablas PLE ~40 GB + minimapas 15×0,39 GB, shards del barrido 6,5 GB
  (prescindibles tras el finalize, pero re-descargarlos cuesta ~1,5 h: pedir OK antes de borrar). El auto-mode bloquea `rm -rf` grandes:
  pide al usuario `! rm -rf <ruta>`.
- **`modal volume get` de ficheros de ~4 GB corrompe bytes** desde este equipo (3 descargas distintas, hashes distintos). Verificar
  siempre por sha256; para modelos, reconstruir desde HF o subir directamente desde Modal.
- **Preflight de Modal hashea el bundle** (`infra/modal-train/`): no escribas logs ahí (invalida `preflight_ok.json`).
- `modal_app.py` se importa también en el contenedor (`/root/`): nada de rutas del repo a nivel de módulo sin guarda.
- Imágenes de motor: necesitan alias `python→python3`; **una sola imagen de motor por `modal run`** (`LADDER_ENGINE`), si no Modal
  construye SGLang (decenas de GB) y lo corta. Runners de motor con `retries=0` (un fallo no se repite a ciegas).
- Los scripts de sonda deben salir con rc≠0 si el motor no arranca; el monitor debe leer los logs del Volume (`watch_job.sh`).
- **Heredocs en Bash**: `\n`, `\x1e` y comillas dentro de `python - <<'EOF'` con reemplazos de texto fallan a menudo; usa la herramienta
  Edit o ficheros .py.
- Consola Windows cp1252: usa `PYTHONIOENCODING=utf-8` al imprimir JSON con tildes/Δ.
- `datasets` 5 no ejecuta scripts de carga: usa parquet (`hf_hub_download`) o espejos parquet (anotarlos en el manifiesto).
- No inventar cifras: todo número de README/artefactos sale de un script (AGENTS.md §5.1). `gates.json` no se toca.
