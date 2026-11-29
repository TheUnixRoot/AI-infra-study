#!/usr/bin/env python3
"""Genera grafana/dashboards/vllm-serving.json (dashboard como código: edita aquí, no el JSON).

Métricas de vLLM (docs de vLLM: «Production Metrics» / diseño de métricas): histogramas `vllm:time_to_first_token_seconds`,
`vllm:request_time_per_output_token_seconds` (TPOT por petición) e `vllm:inter_token_latency_seconds`; gauges
`vllm:kv_cache_usage_perc` (0-1), `vllm:num_requests_running` / `vllm:num_requests_waiting`; contadores
`vllm:prefix_cache_hits_total` / `vllm:prefix_cache_queries_total` (tokens) y `vllm:generation_tokens_total` / `vllm:prompt_tokens_total`.
GPU: dcgm-exporter >= 4.9 publica `DCGM_FI_DEV_GPU_UTIL_RATIO` (0-1); versiones anteriores `DCGM_FI_DEV_GPU_UTIL` (%).
"""
import json
from pathlib import Path

DS = {"type": "prometheus", "uid": "prometheus"}


def q(expr: str, legend: str, ref: str) -> dict:
    return {"datasource": DS, "expr": expr, "legendFormat": legend, "refId": ref}


def hq(metric: str, p: float, ref: str) -> dict:
    return q(f"histogram_quantile({p}, sum by (le) (rate({metric}_bucket[1m])))", f"p{int(p * 100)}", ref)


def panel(pid, title, targets, x, y, unit, w=12, h=8, kind="timeseries", desc=""):
    return {"id": pid, "type": kind, "title": title, "description": desc, "datasource": DS,
            "gridPos": {"x": x, "y": y, "w": w, "h": h}, "targets": targets,
            "fieldConfig": {"defaults": {"unit": unit}, "overrides": []},
            "options": {"legend": {"displayMode": "list", "placement": "bottom"}} if kind == "timeseries" else {}}


def build() -> dict:
    lat = lambda m: [hq(m, 0.5, "A"), hq(m, 0.95, "B"), hq(m, 0.99, "C")]  # noqa: E731
    panels = [
        panel(1, "TTFT p50 / p95 / p99", lat("vllm:time_to_first_token_seconds"), 0, 0, "s",
              desc="Tiempo hasta el primer token: cola + prefill. Sube con la cola y con prompts largos."),
        panel(2, "TPOT p50 / p95 / p99 (por petición)", lat("vllm:request_time_per_output_token_seconds"), 12, 0, "s",
              desc="(e2e - TTFT) / (tokens de salida - 1). Lo que percibe el usuario durante el streaming."),
        panel(3, "ITL p50 / p95 / p99", lat("vllm:inter_token_latency_seconds"), 0, 8, "s",
              desc="Hueco entre tokens consecutivos; los picos delatan prefills que interrumpen el decode."),
        panel(4, "KV-cache en uso", [q("vllm:kv_cache_usage_perc", "KV usage", "A")], 12, 8, "percentunit",
              desc="Cerca del 100 % → preemptions y cola. Dimensiona max-num-seqs / memoria con esto."),
        panel(5, "Peticiones: running vs waiting",
              [q("sum(vllm:num_requests_running)", "running", "A"), q("sum(vllm:num_requests_waiting)", "waiting", "B")],
              0, 16, "short", desc="waiting > 0 de forma sostenida = saturado (Little: L = λ·W)."),
        panel(6, "Prefix cache hit rate (tokens)",
              [q("sum(rate(vllm:prefix_cache_hits_total[5m])) / sum(rate(vllm:prefix_cache_queries_total[5m]))", "hit rate", "A")],
              12, 16, "percentunit", desc="Fracción de tokens de prompt servidos desde caché de prefijos."),
        panel(7, "Throughput de tokens",
              [q("sum(rate(vllm:generation_tokens_total[1m]))", "salida tok/s", "A"),
               q("sum(rate(vllm:prompt_tokens_total[1m]))", "prompt tok/s", "B")], 0, 24, "short"),
        panel(8, "Utilización de GPU (DCGM)",
              [q("DCGM_FI_DEV_GPU_UTIL_RATIO or (DCGM_FI_DEV_GPU_UTIL / 100)", "GPU {{gpu}}", "A")], 12, 24, "percentunit",
              desc="dcgm-exporter >= 4.9: *_UTIL_RATIO (0-1); anteriores: GPU_UTIL en %. 'Ocupada' no es 'eficiente': ver guía 03."),
    ]
    return {"uid": "b2-2-vllm-serving", "title": "B2.2 · vLLM serving (TTFT, TPOT, KV-cache, prefix cache, GPU)",
            "tags": ["vllm", "ai-infra-study"], "timezone": "browser", "schemaVersion": 39, "version": 1,
            "refresh": "5s", "time": {"from": "now-30m", "to": "now"}, "panels": panels, "templating": {"list": []},
            "annotations": {"list": []}, "editable": True}


if __name__ == "__main__":
    out = Path(__file__).resolve().parent / "grafana" / "dashboards" / "vllm-serving.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(build(), indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"✅ {out}")
