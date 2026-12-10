# ESTADO DEL PROGRAMA + PROMPT MAESTRO (para un agente sin contexto)

Escrito el 2026-12-09 ~22:00 (hora local, Windows, `D:\APPS\AI-infra-study`). Todo lo de aquí es real y medido; lo que no se sabe está marcado como "NO SE SABE".

## 0. TL;DR (leer primero)
> **CERRADO / ABANDONADO (2026-12-10):** Pasos (a) y (b) completados a `0 EUR` (verificación `67` objetos / `32,12 GiB`, servidor/volúmenes/IPs destruidos `0/0/0`, evaluación independiente de `K37 Q4_0` en `llama.cpp b13098` con **`wiki` PPL `26.226,50 ± 2.241,52` y `mix` PPL `14.485,31 ± 1.624,06`**). El usuario decidió **abandonar aquí el experimento** sin gastar GPU en diagnóstico (`moe_gemma4_diag`) ni Tanda 1. Documentación final en [`README.md`](README.md) e [`../INFORME_RESULTADOS.md`](../INFORME_RESULTADOS.md); ver sección 9 y sección 10 abajo.
> **ACTUALIZACIÓN 2026-12-10 00:20 → leer la sección 9 al final (descarga hecha, Tanda 0 destruida 0/0/0, resultado del diagnóstico llama.cpp de K37). Los pasos (a) y (b) del prompt maestro YA ESTÁN HECHOS.**

1. Programa: comprimir/podar modelos para edge. Línea activa: **poda de expertos de Gemma 4 26B-A4B (MoE)** en `b3_8_gemma4_26b_moe_prune/`, con healing KL en H100 de Scaleway.
2. **Tanda 0 (poda, 1 H100, ~0,5 EUR de GPU) se ejecutó hoy y terminó bien en lo operativo (rc=0 en todas las fases, 31 min)... PERO el profesor sin podar sale con PPL 9.686 en WikiText-2 (debería ser ~15-30). El forward del 26B en mi harness está ROTO.** Por tanto la caché del profesor, las KL, la elección del criterio y los modelos podados K37/K24 son **INVÁLIDOS** hasta arreglarlo. Un validador independiente por API (Fable/Opus, veredicto REJECT) lo confirma.
3. **La Tanda 1 (healing) NO se debe lanzar.** No hay GPU ni servidor vivo. No se está gastando GPU.
4. Gasto API (validador/orquestador, tope duro 40 EUR): **23,800 EUR gastados, 49 llamadas, quedan 16,2 EUR** (soft-stop 36, kill 38,8 = 97 %).
5. Mientras tanto se descarga el bucket (32,1 GiB) a `D:` (~5 MiB/s, estimado acabar ~22:50-23:30).

## 1. Reglas permanentes (del usuario y de AGENTS.md)

- **`C:` PROHIBIDO** para escribir (tiene ~3,6 GiB libres). Todo en `D:`; `PYTHONUTF8=1`, `HF_HOME`/`TMP`/`TEMP`/`TMPDIR` en `D:` (se usa `D:\APPS\AI-infra-study\b3_1_hadamard_bonsai\.tmp`).
- **Nunca imprimir ni loguear claves** (HF_TOKEN, SCW_*, ANTHROPIC key). Las credenciales de Scaleway viven en un `chk.ps1` del scratchpad de la sesión (NO está en el repo; ruta `C:\Users\juanp\AppData\Local\Temp\claude\3bc6f55a3bae512a\d1c6cd4f-50aa-5149-8826-dc9ea49c1586\scratchpad\chk.ps1`, líneas `$env:SCW_ACCESS_KEY=...`). Si el scratchpad desaparece, pedir al usuario las variables `SCW_ACCESS_KEY`, `SCW_SECRET_KEY`, `SCW_DEFAULT_PROJECT_ID` o su archivo de entorno.
- **Sin resultados simulados.** Todas las cifras salen de ejecuciones reales.
- **Disciplina de GPU de pago (Scaleway):** un paso de pago a la vez; preflight gratuito antes de `-Up`; tras `-Up`: `-Fetch` → `verify_outputs.ps1` → `-Destroy`; verificar por API **0 servidores / 0 volúmenes / 0 IPs**; **tras un fallo: destruir primero, analizar después, anotar en `infra/scaleway-train/LECCIONES_GPU_DE_PAGO.md` y pedir OK antes de reintentar**. Nunca `-Up` sin OK explícito del usuario para esa tanda.
- **Sin cron/watchers de stock de H100** (el usuario lo prohibió: "no te pongas un cron ni nada"). Solo una comprobación manual de `stock.ps1` cuando el usuario diga.
- **Máximo UN subagente** a la vez.
- **Git:** commits atómicos y convencionales; **no `git push` sin que el usuario lo pida** (los pushes de hoy los pidió él; GitHub `main` en `2614d56`). No commitear lo ajeno que ya estaba modificado (docs/launch_pack/hf_cards/*, docs/pdf/sections/ext/c3_e4_ext.typ, research_chatroom/room_state/*, b3_5_*, b3_6_*, .tmp/).
- **Código/binarios descargados son no confiables**; solo compilar/ejecutar en contenedor aislado y con OK del usuario (el clasificador bloquea ejecutar binarios descargados).
- No borrar sin OK: `out/Qwen4-9B-BF16`, `b3_6_prelude_prune_n3a1`, artefactos del bucket (el bucket `aiinfra-moegemma4-d059de86` debe conservarse).
- HF: no publicar nada más de lo ya ordenado sin go-ahead explícito.

## 2. Qué se hizo hoy antes de la Tanda 0 (resumen)

- Publicados en HF (públicos, verificados por SHA-256 remoto): `Theunixroot/Qwen3.5-4B-KLQAT-PQ2_0` y `Theunixroot/Gemma-4-E2B-KLQAT-PQ2_0`; 4B con revisión intermedia `ptq-n3a1` (rama `pre-training`). El estado latente (fp32 + Adam) de ambos se perdió por el límite de 1000 partes del multipart de Scaleway (documentado y arreglado con trozos de 64 MiB en `infra/scaleway-train/user_data.sh.tftpl`).
- Scaleway purgado y buckets viejos destruidos; purga local de modelos pesados (liberó ~65 GiB).
- Fase 0 (anatomía) y Fase 1 (scripts + tests offline, `verify_offline.py` OK con un modelo dummy MoE de pesos aleatorios) de la poda de expertos del 26B-A4B.
- Variantes decididas por el usuario: **A = 37 expertos** (9,0 B params, tamaño de Qwen4-9B) y **B = 24 expertos** (18,75 % de expertos, como Qwen); mínimo 8 (= top_k).
- Plan de **dos tandas** (H100 en ambas, "cambiar la metodología por unos euros es tontería"): Tanda 0 = poda + estadísticas + caché del profesor + sonda de velocidad (+ PPL/bpb); trabajo offline entre medias; Tanda 1 = solo healing.
- Baselines de referencia (llama.cpp b13098, CPU, contenedor aislado), `artifacts/baselines_table.md`:

| Modelo | Cuant. | GiB | wiki PPL | wiki bpb | mix PPL | mix bpb |
| :-- | :-- | --: | --: | --: | --: | --: |
| Gemma 4 E2B oficial | Q4_0 (QAT) | 3.12 | 40.92 | 1.225 | 28.31 | 1.163 |
| Gemma 4 E4B oficial | Q4_0 (QAT) | 4.80 | 27.08 | 1.089 | 20.54 | 1.051 |
| Qwen4-9B-A3B v3 (nuestro) | Q4_K_M | 5.23 | 17.32 | 0.947 | 16.87 | 0.946 |

## 3. La Tanda 0 (hecha hoy 2026-12-09)

- Lanzada con `run_job.ps1 -Op Up -Tanda moe_gemma4_t0` a las 20:07 (hora local) cuando `stock.ps1` mostró H100-1-80G fr-par-2 en `scarce`. Servidor `train-moegemma4`, H100-1-80G en **fr-par-2**, bundle `58af16bb9fe0`, peor caso 6,21 EUR (`max_eur` 6,3, `max_minutes` 120). Terminó sola a los **31 min de ejecución** (`summary.json`: rc=0, uptime_min 31) y el servidor se autodestruyó. Coste GPU real ≈ 0,05 EUR/min × ~35-40 min ≈ **~1,7-2 EUR** (NO se ha calculado exacto: facturación por minuto, 0,047775 EUR/min; verificar en la consola de Scaleway si se quiere la cifra exacta).
- Fases (`stages.jsonl`): setup 16 s, download 107 s, teacher 1175 s, plans 13 s, mask_eval 215 s, prune_37 14 s, prune_24 11 s, probe 242 s.
- Velocidad medida del healing (`plan_t1.json`): **1141,7 tok/s con micro_rows 4**, pico VRAM 25,3 GiB, 16 filas/paso (mr1 550 tok/s, mr2 818 tok/s). Con 8 M tokens por variante ≈ 2 h por variante; hay que recalibrar steps/ventana de la Tanda 1 con esto.
- Criterio elegido: `count` (ganó a `reap` en KL de mask-eval para todo K). **Esta elección no es fiable (ver 4).**
- mask_eval (KL profesor→modelo con router enmascarado, nats): count_64 4,12 / 48 4,86 / 40 5,37 / 37 5,58 / 24 6,87; reap_64 5,04 / 48 6,21 / 40 6,15 / 37 6,31 / 24 6,97; `teacher_self_kl` 0,0367.
- bpb_eval (PPL, bpb; ctx 512, esquema llama-perplexity): **profesor sin podar: wiki PPL 9686 (bpb 3,03), mix PPL 1675 (bpb 2,59)**; reap_24 wiki 3296, reap_64 wiki 4311 (¡mejores que el profesor!), count_24 17681, count_64 21067...
- Salidas en el bucket `aiinfra-moegemma4-d059de86` (fr-par): 67 objetos, 32,1 GiB (K37: 5 shards ≈ 16,8 GiB, K24: 4 shards ≈ 12,4 GiB, `cache/` ≈ 2,9 GiB top-64 del profesor, `expert_stats.json`, planes, `run.log`...). Copias de los ficheros pequeños en `b3_8.../artifacts/tanda0/` (mask_eval, bpb_eval, plan_t1, stages, timings, run.log, informes de poda).

## 4. EL PROBLEMA: el profesor sale roto (PPL 9686)

Evidencia: PPL esperado del 26B ~15-30; el E4B oficial da 27. Modelos podados al 75 % puntuando MEJOR que el profesor y PPL no monótona en K ⇒ el forward se comporta como ruido ⇒ toda la Tanda 0 es inválida (caché, KL, criterio, K37/K24).

Ya descartado a 0 EUR (local, CPU):
- Carga de pesos estricta (falla si falta/sobra un tensor o cambia una forma). Config HF correcta: `Gemma4TextConfig.from_dict` no guarda `global_head_dim`/`num_global_key_value_heads` como atributos pero `config.per_layer_config` los resuelve bien (globales: head_dim 512, 2 KV; sliding: 256, 8); `rope_parameters`, `layer_types`, `sliding_window=1024`, `final_logit_softcapping=30` correctos.
- `lm_head` atado al embedding (data_ptr igual). `inv_freq` fp32 idéntico con construcción fp32 (el default dtype bf16 no lo afecta).
- Menor: `embed_scale` queda 53,0 (bf16) en vez de 53,066 (error 0,12 %; no explica PPL 1e4, pero conviene construir el modelo en fp32/cargar con `from_pretrained` para no tener esa diferencia).
- `grouped_mm` vs `eager` vs `batched_mm` en CPU fp32 con pesos aleatorios: diferencia 2e-6. (En la H100, bf16 y pesos reales NUNCA se probó; localmente la GTX 1050 es sm_61 y cae a eager.)
- El evaluador `text_nll` (BOS, mitad final, softcap, cabeza atada fp32) parece correcto según el validador; se validó contra llama-perplexity **solo con un modelo dummy de pesos aleatorios** (0,013 %).

NO SE SABE la causa. Hipótesis vivas (por orden): (a) divergencia `grouped_mm` bf16 en H100 con pesos reales (la `teacher_self_kl`=0,037 debería ser ~1e-4: la caché de las primeras filas sale del camino eager del `ExpertRecorder` y el resto del nativo); (b) diferencia entre el forward de `Gemma4ForCausalLM` de texto solo y el modelo real multimodal (`Gemma4ForConditionalGeneration`) — p. ej. algo que depende de `mm_token_type_ids`/máscara de atención/KV compartido; (c) bug de transformers 5.26 / torch 2.14+cu126 para Gemma 4; (d) que el 26B-A4B real necesite un formato de prompt distinto (poco plausible con PPL 1e4).

Validación independiente: `research_chatroom/room_state/validations/20261209_213638_moe_t0_teacher_anomaly.json` (veredicto **REJECT**, 0,1844 EUR). Pide: (1) cargar el MISMO checkpoint con `AutoModelForCausalLM.from_pretrained` por defecto en la H100 y comparar PPL e hidden states en 1-2 bloques de 512 tokens contra mi harness; (2) comparar capa a capa `eager` vs `grouped_mm` vs `batched_mm` en bf16 con pesos reales; (3) `generate` con la plantilla de chat; (4) alternativa a 0 EUR: convertir el 26B sin podar (o un GGUF comunitario si existe) y medir PPL con `llama-perplexity`.

## 5. Plan inmediato (en orden) — TODO esto a 0 EUR salvo el punto 4

1. Esperar a que acabe el FetchAll (`aws` PID 2824; log `b3_1_hadamard_bonsai/.tmp/fetch_t0.log`; ficheros finales en `infra/scaleway-train/results/moegemma4/klqat/K24|K37/pruned/`, los parciales llevan sufijo aleatorio tipo `.F6F8a48b`; D: tenía 53,4 GiB libres a las 21:50, partiendo de 68,9). **Un `send_later` está armado (trigger `trig_01EyvBiExKrUajf3r4W6dG5x`, ~22:00 local) para revisarlo.**
2. Cuando acabe: `ops\run_job.ps1 -Tanda moe_gemma4_t0 -Op Verify` (`verify_outputs.ps1`), luego `-Op DestroyKeep` (destruye servidor/IP/IAM pero conserva el bucket), luego auditoría por API: 0 servidores/volúmenes/IPs (`-Op Servers` ya dijo "ningún servidor train-* vivo" a las ~21:50).
3. **Diagnóstico offline del teacher (a 0 EUR):** convertir K37 (o K24) a GGUF con el conversor *upstream* de llama.cpp (en `b3_8.../.build/src_b13098`, contenedor aislado; el fork Prism NO tiene Gemma4), cuantizar (Q4_0 / Q4_K_M) con `llama-quantize` oficial y medir PPL con `ppl_eval.py` (llama.cpp CPU, contenedor). Interpretación: si llama.cpp da PPL ≈ 20.000 en K37 → coincide con mi harness (el modelo podado sin curar es de verdad muy malo y el problema está en el profesor/modelo, no en el evaluador); si da algo sano → bug de mi harness HF. OJO: no se puede medir el profesor 26B en local (2 GB VRAM, 15,9 GiB RAM, prohibido bajar los 48 GiB).
4. **Mini-tanda de diagnóstico en H100 (≤15–20 min, tope 1,50 EUR) PREPARADA SIN LANZAR (SOLO CON OK EXPLÍCITO DEL USUARIO):** `b3_8.../diag_26b_h100.py` + `infra/scaleway-train/klqat/run_moe_diag.sh` + `infra/scaleway-train/tandas/moe_gemma4_diag.tfvars` (`preflight_paid_moe_gemma4.py --tanda moe_gemma4_diag` OK, bundle `53fed412b9f2`, 27/27 tests OK; probado en CUDA local sobre dummy MoE). Comparará `AutoModelForCausalLM.from_pretrained` oficial (`Gemma4ForConditionalGeneration`) vs `load_text_causal_lm`, `eager`/`grouped_mm`/`batched_mm`, `use_cache=True/False` y `generate`. Necesita stock de H100 (no garantizado).
5. Arreglar el harness, **regenerar la caché del profesor y repetir la Tanda 0 (poda)** si la caché/criterio resultan inválidos (probable). Ajustar `moe_gemma4_t1.tfvars` (steps/ventana/MICRO_SWEEP) con el tok/s medido (1142 con mr4) antes de la Tanda 1. `promote_moe.ps1 -Tanda moe_gemma4_t1`, preflight, y Tanda 1 solo con OK explícito y stock.
6. Después: publicación en HF (BF16 + Q4, tarjetas honestas marcando "experimental" si da mal) solo con el go-ahead del usuario.

## 6. Dinero y topes (todo)

**API (Anthropic, validador/orquestador; ledger `research_chatroom/room_state/session_budget.json`):**
- Tope total de la sesión: **40,00 EUR**; soft-stop 36,00; **kill duro 38,80 (97 %)**; tipo de cambio 1,05 USD/EUR.
- Gastado: **23,8003 EUR (24,99 USD), 49 llamadas**; restan **16,20 EUR** antes del tope (15,0 antes del kill).
- Desglose reciente: validador de hoy 0,1844 EUR; cada chequeo de salud ≈ 0,00007 EUR (llamada "ok"); las 5 validaciones anteriores del 2026-12-08 sumaron decenas de céntimos hasta ~1 EUR cada una (ver `room_state/validations/*.json`, campo `cost_eur`). El grueso de los ~23,4 EUR previos viene del trabajo de workers/orquestador de días anteriores.
- Regla: si el ledger llega al 97 % NO llamar más a la API y avisar al usuario. Cada llamada al validador tiene tope propio (`--max-call-eur`, 1 EUR por defecto).
- `research_chatroom/api_validator.py` tiene un cambio local sin commitear: `timeout=900.0` en `client.messages.create` (el SDK nuevo exigía streaming por el max_tokens). Sin esto el validador falla con "Streaming is required...".

**Scaleway (GPU de pago):** H100-1-80G ≈ **0,047775 EUR/min (2,8665 EUR/h)**, facturación por minuto, solo fr-par-2 (fr-par-1 "not offered"; pl-waw-2 shortage). Cuota GPU 2. L40S solo en pl-waw-2 (no sirve: bundle/bucket en fr-par y L40S 48 GB no cabe el plan). Hoy: Tanda 0 ≈ 35-40 min de instancia (≈1,7-2 EUR; peor caso permitido 6,21). Tanda 1 prevista (peor caso 10,51 EUR) — hay que recalcularla. Bucket `aiinfra-moegemma4-d059de86` vivo con 32,1 GiB (coste de almacenamiento despreciable). Programa total de GPU de pago es un presupuesto aparte del de API; no hay un tope global declarado por el usuario para GPU más allá de los `max_eur` por tanda.

**Temporizador del usuario:** llegan mensajes "[TEMPORIZADOR 2 h] Eres el manager del programa offline..." cada 2 h: no son peticiones del usuario sino chequeos de salud: ejecutar `.venv\Scripts\python.exe research_chatroom\health_check.py` con `PYTHONUTF8=1`, TMP/TEMP en `D:\APPS\AI-infra-study\b3_1_hadamard_bonsai\.tmp` y `SCW_ENV_FILE=<chk.ps1>`; si OK, informar en 3-4 líneas (gasto API de 40 EUR, disco D:/C:, fase, tanda Scaleway); si WARN/FAIL, UN solo subagente Opus con 0 EUR de GPU nuevo, sin push, sin imprimir claves, destruir servidores vivos >150 min.

## 7. Estado exacto de infraestructura y disco (al escribir esto)

- Scaleway: 0 servidores vivos (comprobado por `run.ps1 -Verify` ~21:50). **Recursos de Terraform de la Tanda 0 aún en el state `moegemma4`** (IP, IAM app/policy/api key, grupo de seguridad, objeto bundle, proyecto, bucket) hasta que se ejecute `-DestroyKeep` tras Fetch+Verify. Importante: no destruir con `-Destroy` a secas ni `-PurgeBucket` (borraría las salidas).
- Disco `D:` ≈ 40,3 GiB libres a las 22:35 y bajando (descarga en curso; `K24/pruned` completo y `K37/pruned` 3/5 shards). `C:` 3,6 GiB (estable; no escribir).
- Docker sin contenedores corriendo. RAM 15,9 GiB.
- Local (`transformers 5.26.0`, 0 EUR): también verificados diff `{}` de `Gemma4TextConfig` vs `Gemma4Config.get_text_config()`, `rotary_emb` proporcional (diff `0,0`), equivalencia `create_masks_for_generate` vs `create_causal_mask`/`create_sliding_window_causal_mask`, y `K24/pruned` shard 4 (`0` no finitos).
- Informes actualizados en `b3_8_gemma4_26b_moe_prune/README.md`, `INFORME_RESULTADOS.md` (§16), `README.md`, `mkdocs.yml` y `PRUNING_BLUEPRINT.md`.

## 8. Mapa de ficheros clave

- `b3_8_gemma4_26b_moe_prune/`: `PRUNING_BLUEPRINT.md` (anatomía, tablas de tamaños, variantes A/B, plan de dos tandas, comparación), `phase0_anatomy.py`, `moe_common.py` (`load_text_causal_lm`, `to_text_name`), `calibrate_and_prune_gemma4_moe.py` (ExpertRecorder, planes, poda, mask-eval, `router_mask`, `text_nll`, bpb), `heal_gemma4_moe.py` (LoRA de expertos, caché del profesor `make_cache`, `topk_kd_loss`, minute-2 gate, train/merge), `calib_tokens.py`, `build_moe_corpus.py`, `stage_moe.py`, `dummy_moe.py`, `verify_offline.py`, `ppl_eval.py`, `artifacts/` (baselines, `tanda0/`), `ops/` (scripts de operación sin secretos + diagnósticos locales + informe enviado al validador).
- `infra/scaleway-train/`: `run.ps1` (`-Job klqat -Stage|-Plan|-Up|-Status|-Logs|-Fetch [-All]|-Destroy [-KeepBucket|-PurgeBucket] -Tanda moe_gemma4_t0 [-Zone fr-par-2] [-Yes]`), `preflight_paid_moe_gemma4.py`, `verify_outputs.ps1`, `promote_moe.ps1`, `families/moe_gemma4.json`, `tandas/moe_gemma4_t0.tfvars` / `moe_gemma4_t1.tfvars`, `klqat/run_moe_gemma4.sh` (PHASE=prune|heal), `LECCIONES_GPU_DE_PAGO.md`.
- `ops/run_job.ps1` (envoltorio con Ops Stage/Plan/Fetch/FetchAll/Verify/Status/Destroy/DestroyKeep/Purge/Servers/ClearOut/Up; carga las credenciales de `chk.ps1`; hay que ajustar su ruta `$f` si cambia el scratchpad), `ops/stock.ps1` (una comprobación de stock de L40S/H100), `ops/bucket_ls_moe.ps1`, `ops/get_small.ps1` (baja los json pequeños del bucket a `.tmp/t0_small`), `ops/scw_audit.ps1`.
- `research_chatroom/`: `api_validator.py`, `health_check.py`, `session_budget.py`, `room_state/` (ledger, validaciones, estado).
- Memoria del agente: `C:\Users\juanp\.claude\projects\D--APPS-AI-infra-study\memory\` (`MEMORY.md` índice).

---

# PROMPT MAESTRO (copiar y pegar a un agente nuevo sin contexto)

```
Eres un agente de ingeniería que continúa un programa en curso en el repo local D:\APPS\AI-infra-study (Windows, Git Bash/PowerShell; la venv es .venv). Lee primero AGENTS.md y b3_8_gemma4_26b_moe_prune/ESTADO_Y_PROMPT_MAESTRO.md (secciones 0-8) y b3_8_gemma4_26b_moe_prune/PRUNING_BLUEPRINT.md. No te fíes de nada que no puedas verificar en ficheros o salidas.

OBJETIVO: podar expertos de Gemma 4 26B-A4B (MoE) a dos variantes (A=37 expertos, 9 B params; B=24 expertos, 6,7 B), curarlas con KL-healing en una H100 de Scaleway y compararlas (PPL/bits-por-byte en WikiText-2 y una mezcla multilingüe) contra Gemma 4 E2B/E4B Q4_0 oficiales y nuestro Qwen4-9B v3 Q4_K_M.

ESTADO (2026-12-09 ~22:00): La Tanda 0 (poda, 1 H100, fr-par-2) se ejecutó y terminó con rc=0 en 31 min, pero el PROFESOR sin podar da PPL 9686 en WikiText-2 (sano: ~15-30) y los modelos podados salen "mejores" que él: el forward del 26B en mi harness (moe_common.load_text_causal_lm + Gemma4ForCausalLM de transformers 5.26 en bf16, grouped_mm en H100) está roto. Por eso la caché del profesor, las KL, el criterio `count` y los modelos K37/K24 son INVÁLIDOS. Un validador por API dio REJECT (research_chatroom/room_state/validations/20261209_213638_moe_t0_teacher_anomaly.json). La causa NO se conoce. Hipótesis: divergencia grouped_mm vs eager en bf16 con pesos reales; diferencia entre Gemma4ForCausalLM de texto y el modelo multimodal real; bug de transformers/torch. Descartado en local: carga estricta de pesos, config (per_layer_config), lm_head atado, inv_freq, text_nll.
Las salidas de la Tanda 0 (32,1 GiB) están en el bucket Scaleway aiinfra-moegemma4-d059de86 (fr-par) y se están descargando a infra/scaleway-train/results/moegemma4/klqat/ (FetchAll con aws; un temporizador comprobará). No hay servidor ni GPU vivos.

REGLAS DURAS (incumplirlas es un fallo grave):
1. 0 EUR de GPU nuevos sin OK EXPLÍCITO del usuario para esa tanda concreta; nunca `run.ps1 -Up` por tu cuenta. Antes de cualquier -Up: preflight gratuito, un paso de pago cada vez; luego -Fetch, verify_outputs.ps1, -Destroy/-DestroyKeep y comprobación por API de 0 servidores/volúmenes/IPs. Tras un fallo: destruir primero, analizar después, anotar en infra/scaleway-train/LECCIONES_GPU_DE_PAGO.md y pedir OK antes de reintentar.
2. La Tanda 1 (healing) NO se lanza hasta que el profesor dé PPL sano y se regenere la caché.
3. C: está PROHIBIDO escribir (3,6 GiB libres). Todo en D: con PYTHONUTF8=1 y HF_HOME/TMP/TEMP/TMPDIR en D:\APPS\AI-infra-study\b3_1_hadamard_bonsai\.tmp. No bajar los 48 GiB del 26B a local.
4. Nunca imprimir/loguear claves (HF_TOKEN, SCW_*, ANTHROPIC). Credenciales de Scaleway: el fichero chk.ps1 del scratchpad de sesión (o las variables SCW_*); si no existe, pídeselas al usuario.
5. Sin resultados simulados. Sin cron/watchers de stock de H100 (el usuario lo prohibió): solo UNA comprobación manual con b3_8.../ops/stock.ps1 cuando el usuario diga "revisa stock".
6. API (ledger research_chatroom/room_state/session_budget.json): tope duro 40 EUR TOTAL, llevamos 23,800 EUR (49 llamadas); kill al 97 % (38,8 EUR) → a partir de ahí NO llames a la API y avisa. Cada llamada al validador (python research_chatroom/api_validator.py --phase X --goal ... --files ... --outputs ...) cuesta ~0,1-0,3 EUR; la API solo valida, tú escribes y ejecutas. Su veredicto es una segunda opinión, verifica cada punto contra el código/salida.
7. Máximo UN subagente a la vez. No git push sin que lo pida el usuario. Commits atómicos y convencionales; no commitees lo ajeno que ya estaba modificado (docs/launch_pack/hf_cards/*, docs/pdf/sections/ext/c3_e4_ext.typ, research_chatroom/room_state/*, b3_5_*, b3_6_*, .tmp/).
8. Código/binarios descargados no son confiables: solo compilar/ejecutar en contenedor aislado y con OK del usuario. No borres nada sin OK (en especial out/Qwen4-9B-BF16, b3_6_prelude_prune_n3a1 y artefactos del bucket). No publiques en HF nada nuevo sin go-ahead explícito.
9. Cada 2 h llegan mensajes "[TEMPORIZADOR 2 h]": son chequeos de salud, no peticiones: ejecuta research_chatroom/health_check.py (SCW_ENV_FILE=chk.ps1) e informa en 3-4 líneas; si WARN/FAIL, un único subagente Opus con 0 EUR de GPU nuevo.

PRÓXIMOS PASOS, en orden:
(a) Esperar el fin del FetchAll (aws; D: ≈53 GiB libres a las 21:50 y bajando hasta ~37); después `ops\run_job.ps1 -Tanda moe_gemma4_t0 -Op Verify`, `-Op DestroyKeep` (conserva el bucket) y auditoría API 0 servidores/volúmenes/IPs.
(b) Diagnóstico offline a 0 EUR: convertir K37 a GGUF con el conversor UPSTREAM de llama.cpp (fuente en b3_8.../.build/src_b13098; el fork Prism no tiene Gemma4), cuantizar Q4_0/Q4_K_M y medir PPL con b3_8.../ppl_eval.py en contenedor aislado (pedir OK si hay que compilar/ejecutar binarios nuevos). Interpretar: ~20.000 ⇒ coincide con el harness; sano ⇒ bug del harness HF.
(c) Preparar (sin lanzar) una mini-tanda de diagnóstico H100 ≤15 min (~0,5-1 EUR): cargar el 26B con AutoModelForCausalLM.from_pretrained oficial y comparar PPL e hidden states con mi harness en 1-2 bloques de 512 tokens; eager vs grouped_mm vs batched_mm en bf16 capa a capa; generate con plantilla de chat. Pide al usuario OK explícito para ese -Up y comprueba stock una sola vez cuando él lo diga.
(d) Con el fallo arreglado: regenerar caché del profesor, repetir Tanda 0, recalibrar moe_gemma4_t1.tfvars con el tok/s medido (1142 tok/s con micro_rows 4, 25,3 GiB VRAM), preflight, y Tanda 1 solo con OK y stock. Luego fetch/verify/destroy y, con permiso, HF con tarjetas honestas (marcar experimental si es malo).

Informa siempre con honestidad: si algo falla o no se sabe, dilo con la salida real. Responde en español, conciso.
```

---

## 9. ACTUALIZACIÓN 2026-12-10 ~00:20 (después del prompt maestro)

Hecho desde el punto (a) y (b) del plan:
- **Fetch completo** (32,12 GiB) en `infra/scaleway-train/results/moegemma4/klqat/` (K24, K37, cache, planes, json). `verify_outputs.ps1` OK (67 objetos, tamaños coinciden). Tuvo un fallo previo: 4 subidas multipart colgadas de los shards 1-4 de K37 (iniciadas 19:40:17Z); se comprobó la integridad de TODOS los shards (cabecera safetensors = tamaño, 657 tensores = índice, K37 y K24), se abortaron solo esas subidas y `Verify` pasó. Anotado en `infra/scaleway-train/LECCIONES_GPU_DE_PAGO.md`.
- **`-Op DestroyKeep` hecho:** 6 recursos destruidos; verificado por API **0 servidores, 0 volúmenes, 0 IPs** (fr-par-2). Bucket `aiinfra-moegemma4-d059de86` + proyecto + `input/` CONSERVADOS (centimos/mes). No hay nada de pago vivo.
- **Diagnóstico offline K37 (0 EUR):** conversor upstream (`.tmp/llama_upstream/llama.cpp-ca123ba/convert_hf_to_gguf.py`, ejecutado SIN `-I` porque necesita su paquete `conversion`) → GGUF BF16 18,0 GB → `llama-quantize` Q4_0 (bin-upstream, Docker) → 5,0 GiB (4,68 bpw; router F32). Script reutilizable: `ops/convert_eval_k.sh <K>`. PPL con `ppl_eval.py` (llama.cpp b13098 CPU, Docker sin red, ctx 512): **wiki 26.226 ± 2.241 (bpb 3,358); mix 14.485 ± 1.624 (bpb 3,333)**. Artefacto: `artifacts/ppl_gemma4_26b_pruned_k37_unhealed_q4_0.json`. GGUF Q4_0 en `models/gguf_t0/k37_q4_0.gguf` (git-ignorado); el BF16 se borró (regenerable, 30 min).
- **Interpretación:** llama.cpp (implementación independiente de transformers, y tokenizador propio del GGUF) ve K37 sin curar también como basura (PPL ~2-3·10^4), del mismo orden que mi harness HF con `count_37` (wiki 21.690, mix 8.638; la diferencia es Q4_0 sobre un modelo ya roto). ⇒ **el evaluador/forward de HF no es la única causa**; hay algo COMPARTIDO por ambas implementaciones. Sigue sin explicarse que el profesor (HF, 9.686) puntúe peor que planes podados al 75 % (reap_24: 3.296). Posibilidades que quedan: (1) K37 podado ~71 % sin curar está de verdad destruido (plausible) y el número del profesor es un artefacto aislado de HF/bf16/grouped_mm en H100; (2) algo común mal entendido de la arquitectura del 26B en ambas implementaciones; (3) el texto crudo (sin plantilla de chat) no es la distribución del 26B-A4B (el E4B oficial da 27 con el mismo pipeline, así que no parece). **No se puede decidir sin medir el profesor 26B SIN PODAR con una implementación independiente**: en local es inviable (RAM 15,9 GiB, 2 GB VRAM, prohibido bajar los 48 GiB). `llama-cli` sobre K37 no da texto (error "peggemma4 format"; además sin `-c` pide contexto 262144 y se queda sin RAM): no se usa.
- **Recomendación (NO ejecutada, requiere OK del usuario y stock):** mini-tanda de diagnóstico H100 de ≤15 min (~0,5-1 EUR, tanda nueva `moe_gemma4_diag`): (i) 26B con `AutoModelForCausalLM.from_pretrained` oficial por defecto vs mi harness en 1-2 bloques; (ii) eager vs grouped_mm vs batched_mm en bf16 con pesos reales, capa a capa; (iii) PPL en un par de bloques y `generate` con la plantilla de chat; (iv) idealmente convertir el 26B sin podar a GGUF en la instancia y medir con llama-perplexity (ambas implementaciones sobre el MISMO modelo sano). Hay que preparar script, bundle, preflight y que el runner aborte con rc≠0 si el PPL del profesor > umbral (lección ya anotada).
- **Estado de infraestructura/dinero a las 00:20:** API 23,800 EUR de 40 (49 llamadas, sin llamadas nuevas desde el validador de las 21:36; los chequeos de salud suman ~0,00007 EUR cada uno), D: ~32 GiB libres tras borrar el BF16, C: 3,6 GiB. Git: lo nuevo de hoy sigue sin commitear (staged: este doc, ops/, artifacts/tanda0, validación, api_validator timeout; sin staged: `LECCIONES_GPU_DE_PAGO.md`, `artifacts/ppl_gemma4_26b_pruned_k37_unhealed_q4_0.json`, `ops/convert_eval_k.sh`).
- Mensajes "[TEMPORIZADOR 2 h]" siguen llegando; no hay watchers de stock ni crons de H100 (como pidió el usuario). `send_later` internos de esta sesión ya consumidos o a consumir.

## 10. Cierre definitivo (2026-12-10)

- **Decisión:** el usuario cerró aquí el experimento (`2026-12-10`). Quedan canceladas la mini-tanda diagnóstica [`moe_gemma4_diag`](../infra/scaleway-train/tandas/moe_gemma4_diag.tfvars) (preparada a 0 EUR en el repo, no lanzada) y la Tanda 1 (`moe_gemma4_t1`).
- **Infraestructura y disco:** purgado completo en Scaleway (`-Destroy -PurgeBucket -Force` con auditoría API `projects_aiinfra: 0`, `0` servidores, `0` volúmenes, `0` IPs, `0` buckets) y borrados los ficheros pesados locales en `infra/scaleway-train/results/moegemma4/` (`32,12 GiB`) y `b3_8_gemma4_26b_moe_prune/models/` (`39,74 GiB`).
- **Documentación final:** [`README.md`](README.md) · [`../INFORME_RESULTADOS.md`](../INFORME_RESULTADOS.md) · [`../infra/scaleway-train/LECCIONES_GPU_DE_PAGO.md`](../infra/scaleway-train/LECCIONES_GPU_DE_PAGO.md).
