#!/usr/bin/env python3
"""Suite de carga de B2.2 (kit cloud del Practicum) con `vllm bench serve`.

Matriz: concurrencia {1, 4, 16, 32, 64} × prefijo {único, compartido}. Para cada punto lanza `vllm bench serve` contra un
servidor vLLM ya arrancado (bootstrap_vllm.sh), guarda su JSON de resultados y mide la tasa de aciertos del prefix cache
con los contadores `vllm:prefix_cache_hits_total` / `vllm:prefix_cache_queries_total` de /metrics (antes/después).
Al final genera un informe Markdown y gráficas para el portfolio.

  python3 run_load_suite.py --model Qwen/Qwen2.5-7B-Instruct          # en la VM (≈ 30-60 min)
  python3 run_load_suite.py --dry-run                                  # local: plan + informe de ejemplo SINTÉTICO
  python3 run_load_suite.py --report-only artifacts/b2_2_suite         # regenerar informe de una ejecución real

Salidas reales en artifacts/b2_2_suite/: raw/<modo>_c<N>.json (de vllm bench), runs.json, report.md, *.png.
El dry-run escribe SOLO en artifacts/b2_2_dryrun/suite/ y marca todo como synthetic (AGENTS.md §5.1).
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE.parent / "artifacts"  # artifacts/ raíz del repo, como run_compare.sh (b2_2_dryrun/ y b2_2_logs/ ignorados)
LEVELS = [1, 4, 16, 32, 64]
KEY = re.compile(r"^(?P<stat>p\d+(?:\.\d+)?|median|mean)_(?P<metric>ttft|tpot|itl|e2el)_ms$")


def bench_cmd(a, mode: str, conc: int) -> list[str]:
    prefix = a.prefix_len if mode == "shared" else 0
    n = max(a.min_prompts, conc * a.prompts_per_slot)
    seed = 1000 + 2 * conc + (1 if mode == "shared" else 0)  # semilla distinta por punto: los prompts "únicos" no se repiten entre niveles
    return ["vllm", "bench", "serve", "--backend", "vllm", "--base-url", a.base_url, "--model", a.model,
            "--dataset-name", "random", "--random-input-len", str(a.input_len - prefix), "--random-output-len", str(a.output_len),
            "--random-prefix-len", str(prefix), "--num-prompts", str(n), "--max-concurrency", str(conc),
            "--request-rate", "inf", "--ignore-eos", "--percentile-metrics", "ttft,tpot,itl,e2el",
            "--metric-percentiles", "50,95,99", "--seed", str(seed), "--save-result",
            "--result-dir", str(a.out / "raw"), "--result-filename", f"{mode}_c{conc}.json"]


def scrape_prefix(base_url: str) -> dict | None:
    """Contadores de prefix cache (en tokens) de /metrics; None si no están."""
    try:
        text = urllib.request.urlopen(base_url.rstrip("/") + "/metrics", timeout=5).read().decode()
    except Exception:  # noqa: BLE001
        return None
    vals = {}
    for name in ("hits", "queries"):
        m = [float(l.rsplit(" ", 1)[1]) for l in text.splitlines() if l.startswith(f"vllm:prefix_cache_{name}_total")]
        vals[name] = sum(m) if m else None
    return vals if None not in vals.values() else None


def extract(result: dict) -> dict:
    """Normaliza el JSON de `vllm bench serve` (tolerante a claves nuevas: p50/p95/p99/median/mean de ttft/tpot/itl/e2el)."""
    row = {k: result.get(k) for k in ("completed", "duration", "request_throughput", "output_throughput", "total_token_throughput")}
    for k, v in result.items():
        m = KEY.match(k)
        if m and isinstance(v, (int, float)):
            stat = "p50" if m["stat"] == "median" else m["stat"].split(".")[0]
            row.setdefault(f"{m['metric']}_{stat}_ms", v)
    return row


def run_suite(a) -> list[dict]:
    if not shutil.which("vllm"):
        sys.exit("❌ no encuentro `vllm` en el PATH: activa .venv-vllm (bootstrap_vllm.sh la crea)")
    try:
        urllib.request.urlopen(a.base_url.rstrip("/") + "/health", timeout=5)
    except Exception:  # noqa: BLE001
        sys.exit(f"❌ {a.base_url}/health no responde: arranca antes el servidor (bootstrap_vllm.sh)")
    (a.out / "raw").mkdir(parents=True, exist_ok=True)
    runs = []
    for mode in ("unique", "shared"):
        for conc in a.concurrency:
            cmd = bench_cmd(a, mode, conc)
            print(f"\n=== {mode} · concurrencia {conc} ===\n$ {' '.join(cmd)}", flush=True)
            before = scrape_prefix(a.base_url)
            t0 = time.time()
            rc = subprocess.run(cmd).returncode
            after = scrape_prefix(a.base_url)
            res_path = a.out / "raw" / f"{mode}_c{conc}.json"
            if rc != 0 or not res_path.exists():
                print(f"⚠️  vllm bench terminó con código {rc}; se continúa con el siguiente punto")
                runs.append({"mode": mode, "concurrency": conc, "error": rc})
                continue
            row = {"mode": mode, "concurrency": conc, "wall_s": round(time.time() - t0, 1),
                   **extract(json.loads(res_path.read_text()))}
            if before and after and after["queries"] > before["queries"]:
                row["prefix_hit_rate"] = round((after["hits"] - before["hits"]) / (after["queries"] - before["queries"]), 4)
            runs.append(row)
            (a.out / "runs.json").write_text(json.dumps({"config": config(a), "runs": runs}, indent=1))
    return runs


def config(a) -> dict:
    return {"model": a.model, "base_url": a.base_url, "input_len": a.input_len, "output_len": a.output_len,
            "prefix_len_shared": a.prefix_len, "concurrency": a.concurrency}


def fmt(x, nd=0):
    return "—" if x is None else f"{x:.{nd}f}"


def render(runs: list[dict], cfg: dict, synthetic: bool) -> str:
    lines = ["# B2.2 · Suite de carga vLLM (`vllm bench serve`)", ""]
    if synthetic:
        lines += ["> ⚠️ **SINTÉTICO**: generado por `--dry-run` para probar el informe. **No son mediciones.**", ""]
    lines += [f"Modelo `{cfg.get('model')}` · entrada {cfg.get('input_len')} tokens (prefijo compartido {cfg.get('prefix_len_shared')} en el modo "
              f"*shared*) · salida {cfg.get('output_len')} tokens · `--request-rate inf` con `--max-concurrency` = concurrencia.", ""]
    for mode, title in (("unique", "Prompts únicos"), ("shared", "Prefijo compartido")):
        rows = sorted((r for r in runs if r.get("mode") == mode and "error" not in r), key=lambda r: r["concurrency"])
        if not rows:
            continue
        lines += [f"## {title}", "", "| Conc. | req/s | tok/s salida | TTFT p50 / p95 / p99 (ms) | TPOT p50 / p99 (ms) | ITL p99 (ms) | prefix hit |",
                  "| --: | --: | --: | :-- | :-- | --: | --: |"]
        for r in rows:
            hit = r.get("prefix_hit_rate")
            lines.append(f"| {r['concurrency']} | {fmt(r.get('request_throughput'), 2)} | {fmt(r.get('output_throughput'))} | "
                         f"{fmt(r.get('ttft_p50_ms'))} / {fmt(r.get('ttft_p95_ms'))} / {fmt(r.get('ttft_p99_ms'))} | "
                         f"{fmt(r.get('tpot_p50_ms'), 1)} / {fmt(r.get('tpot_p99_ms'), 1)} | {fmt(r.get('itl_p99_ms'), 1)} | "
                         f"{'—' if hit is None else f'{hit:.0%}'} |")
        lines.append("")
    lines += ["## Cómo leerlo", "",
              "- **Throughput vs latencia**: al subir la concurrencia, `tok/s` crece (batching) hasta saturar; TTFT y TPOT empeoran. "
              "El punto de operación es la mayor concurrencia que cumple tu SLA (p. ej. TTFT p95 < 1 s y TPOT p95 < 50 ms).",
              "- **Prefix caching**: con prefijo compartido, el prefill de esos tokens se reutiliza (hit rate alto) → TTFT menor a igual carga.",
              "- Fuente de las métricas: JSON de `vllm bench serve` (cliente) y contadores `vllm:prefix_cache_*` de `/metrics` (servidor).", ""]
    return "\n".join(lines)


def plots(runs: list[dict], out: Path) -> list[str]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []
    made = []
    for key, ylabel, fname in (("output_throughput", "tokens de salida / s", "throughput.png"),
                               ("ttft_p99_ms", "TTFT p99 (ms)", "ttft_p99.png"),
                               ("tpot_p99_ms", "TPOT p99 (ms)", "tpot_p99.png")):
        fig, ax = plt.subplots(figsize=(6, 3.6))
        for mode, style in (("unique", "-o"), ("shared", "--s")):
            rows = sorted((r for r in runs if r.get("mode") == mode and r.get(key) is not None), key=lambda r: r["concurrency"])
            if rows:
                ax.plot([r["concurrency"] for r in rows], [r[key] for r in rows], style, label=mode)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("concurrencia")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / fname, dpi=150)
        plt.close(fig)
        made.append(fname)
    return made


def write_report(out: Path, runs: list[dict], cfg: dict, synthetic: bool = False) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "runs.json").write_text(json.dumps({"config": cfg, "runs": runs, "synthetic": synthetic}, indent=1))
    imgs = plots(runs, out)
    md = render(runs, cfg, synthetic) + "".join(f"\n![{i}]({i})\n" for i in imgs)
    (out / "report.md").write_text(md, encoding="utf-8")
    print(f"✅ informe: {out / 'report.md'}" + (f" (+ {', '.join(imgs)})" if imgs else " (sin gráficas: falta matplotlib)"))


def synthetic_runs() -> list[dict]:
    """Datos INVENTADOS solo para ejercitar el informe en --dry-run (marcados synthetic)."""
    runs = []
    for mode in ("unique", "shared"):
        for c in LEVELS:
            ttft = (60 + 9 * c) * (0.45 if mode == "shared" else 1.0)
            runs.append({"mode": mode, "concurrency": c, "request_throughput": 0.25 * c ** 0.8, "output_throughput": 40 * c ** 0.85,
                         "ttft_p50_ms": ttft, "ttft_p95_ms": ttft * 1.6, "ttft_p99_ms": ttft * 2.0, "tpot_p50_ms": 12 + 0.4 * c,
                         "tpot_p99_ms": 15 + 0.6 * c, "itl_p99_ms": 18 + 0.7 * c, "prefix_hit_rate": 0.48 if mode == "shared" else 0.0})
    return runs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default="http://localhost:8000")
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--concurrency", type=int, nargs="+", default=LEVELS)
    ap.add_argument("--input-len", type=int, default=1024)
    ap.add_argument("--output-len", type=int, default=256)
    ap.add_argument("--prefix-len", type=int, default=512, help="tokens de prefijo compartido en el modo shared")
    ap.add_argument("--prompts-per-slot", type=int, default=8, help="peticiones = max(min, concurrencia × esto)")
    ap.add_argument("--min-prompts", type=int, default=32)
    ap.add_argument("--out", type=Path, default=ARTIFACTS / "b2_2_suite")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--report-only", type=Path)
    a = ap.parse_args(argv)
    if a.prefix_len >= a.input_len:
        ap.error("--prefix-len debe ser menor que --input-len")
    if a.dry_run:
        a.out = ARTIFACTS / "b2_2_dryrun" / "suite"
        print("== [PREP] plan (no se ejecuta nada) ==")
        for mode in ("unique", "shared"):
            for c in a.concurrency:
                print("$ " + " ".join(bench_cmd(a, mode, c)))
        write_report(a.out, synthetic_runs(), config(a), synthetic=True)
        return 0
    if a.report_only:
        data = json.loads((a.report_only / "runs.json").read_text())
        write_report(a.report_only, data["runs"], data["config"], data.get("synthetic", False))
        return 0
    runs = run_suite(a)
    write_report(a.out, runs, config(a))
    return 0 if any("error" not in r for r in runs) else 1


if __name__ == "__main__":
    sys.exit(main())
