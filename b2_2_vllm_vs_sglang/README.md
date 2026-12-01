# B2.2 — vLLM (V1) vs SGLang con FlashInfer

Comparativa reproducible de `Qwen/Qwen2.5-Coder-7B-Instruct` (BF16) en **1× L40S (sm_89)** o **1× H100 (sm_90)**.
Estado: `[PREP]` completo (0 €); `[CLD]` pendiente. La GTX 1050 local no puede ejecutarlo (AGENTS.md §2).

| Fichero | Función |
| :--- | :--- |
| `run_compare.sh` | `--dry-run` (CPU, ~2 s) o modo real: arranca un motor, espera `/health`, mide B = 1, 8, 32, 64 (1024 in / 256 out), lo para y libera VRAM antes del siguiente |
| `bench_client.py` | Cliente asyncio (aiohttp): warmup, TTFT/TPOT/ITL p50/p95/p99, tok/s, scrapeo de `/metrics` (KV-cache %, preemptions) |
| `cloud_bootstrap.sh` | Plantilla de la VM: `sudo shutdown -h +90`, `nvidia-smi`, dos venvs (vLLM, SGLang), descarga del modelo |

```bash
bash b2_2_vllm_vs_sglang/run_compare.sh --dry-run          # local, sin GPU (alias: --smoke-test)
# En Cloud-2:
bash b2_2_vllm_vs_sglang/cloud_bootstrap.sh
bash b2_2_vllm_vs_sglang/run_compare.sh [--engines vllm] [--force]
```

Salidas reales: `artifacts/b2_2_raw_<motor>.json`, `artifacts/b2_2_results.json`, `artifacts/b2_2_summary.md`.
El dry-run escribe **solo** en `artifacts/b2_2_dryrun/`, marcado `synthetic: true` (AGENTS.md §5.1); nunca se citan esas cifras.

## Decisiones de diseño (revisar en cloud)
- Prompts como **IDs de token aleatorios únicos** por petición: sin reutilización de prefijo, para no favorecer a RadixAttention ni al APC de vLLM. `--prefix-share 0.5` mide el caso favorable por separado.
- `ignore_eos` + `min_tokens` fuerzan 256 tokens de salida. TPOT por petición = (e2e − TTFT)/(n − 1); ITL = huecos entre chunks SSE.
- Nombres de métricas Prometheus probados: `vllm:kv_cache_usage_perc`/`gpu_cache_usage_perc`, `vllm:num_preemptions(_total)`, `sglang:token_usage`. SGLang puede no exponer preemptions (`n/d`). **Verifica los nombres con `curl :8000/metrics` en la primera ejecución**; no se han podido comprobar sin GPU.
- Flags (`VLLM_ATTENTION_BACKEND=FLASHINFER`, `--attention-backend flashinfer`, `--enable-metrics`, `--disable-log-requests`) dependen de la versión instalada; si un motor rechaza alguno, el log queda en `artifacts/b2_2_logs/`.

## Kit cloud con observabilidad (Practicum · una tarde en 1× L40S/A100/H100)

Amplía esta práctica con el kit del Bootcamp (asignatura **A2** del [Plan de Estudios](https://theunixroot.github.io/AI-infra-study/docs/temario/04-plan-de-estudios-master/)):
servidor vLLM con *prefix caching*, Prometheus + Grafana con dashboard listo y una suite de carga con `vllm bench serve`
cuyo informe sirve de pieza de portfolio. Teoría: [ficha 01 · LLM Serving internals](https://theunixroot.github.io/AI-infra-study/ai_infra_bootcamp/00_study_guides_mobile/01_llm_serving_internals/).

| Fichero | Función |
| :--- | :--- |
| `bootstrap_vllm.sh` | Auto-apagado, comprueba GPU/VRAM, venv con vLLM, arranca `vllm serve` con `--enable-prefix-caching` y espera `/health`. Perfiles `PROFILE=7b\|14b\|32b` (Qwen2.5 Instruct; ≥ 24/40/80 GB) o `MODEL=...` |
| `observability/docker-compose.observability.yml` | Prometheus + Grafana (solo en `127.0.0.1`, por túnel SSH) y, con `--profile gpu`, dcgm-exporter |
| `observability/make_dashboard.py` → `grafana/dashboards/vllm-serving.json` | Dashboard como código: TTFT/TPOT/ITL p50-p95-p99, KV-cache %, running vs waiting, prefix hit rate, tok/s y GPU |
| `run_load_suite.py` | Matriz concurrencia {1, 4, 16, 32, 64} × prefijo {único, compartido} con `vllm bench serve`; mide el hit rate del prefix cache con los contadores de `/metrics`; informe Markdown + gráficas |
| `TEARDOWN_CHECKLIST.md` | Qué descargar y cómo destruir la instancia para no seguir pagando |

```bash
# [PREP] local, sin GPU
bash b2_2_vllm_vs_sglang/bootstrap_vllm.sh --dry-run
python3 b2_2_vllm_vs_sglang/run_load_suite.py --dry-run          # informe de ejemplo SINTÉTICO en artifacts/b2_2_dryrun/suite/
python3 -m unittest discover -s b2_2_vllm_vs_sglang/tests

# [CLD] en la VM
PROFILE=7b bash b2_2_vllm_vs_sglang/bootstrap_vllm.sh
docker compose -f b2_2_vllm_vs_sglang/observability/docker-compose.observability.yml up -d
python3 b2_2_vllm_vs_sglang/run_load_suite.py --model Qwen/Qwen2.5-7B-Instruct
```

Notas verificadas en la documentación (29-nov-2026): las métricas del dashboard son las de la documentación de métricas de vLLM
(los contadores se exponen con sufijo `_total`); `vllm bench serve` admite `--random-prefix-len`, `--max-concurrency`,
`--percentile-metrics` y `--metric-percentiles`; dcgm-exporter 4.9.0 renombró sus métricas por defecto (p. ej.
`DCGM_FI_DEV_GPU_UTIL_RATIO`, ratio 0-1) y el panel de GPU acepta el nombre nuevo y el antiguo. El tag de la imagen de
dcgm-exporter se elige en el catálogo NGC según el driver de la VM (`DCGM_EXPORTER_IMAGE`). **Sin GPU no se ha podido ejecutar
nada de esto**: en la primera ejecución, comprueba los nombres con `curl localhost:8000/metrics`.
