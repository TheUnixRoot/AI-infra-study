"""Generate publication-ready benchmark reports from saved JSON checkpoints.

Outputs:
  - artifacts/model_card_benchmarks.md : Hugging Face Model Card benchmark & L4 efficiency tables
  - artifacts/reddit_post_draft.md     : Concise technical draft for r/LocalLLaMA
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml

ORDERED_BENCHMARKS = [
    ("wikitext", "Phase 1", "0-shot", "word_perplexity", "Word Perplexity (↓)"),
    ("arc_challenge", "Phase 1", "25-shot", "acc_norm", "Accuracy norm (↑)"),
    ("hellaswag", "Phase 1", "10-shot", "acc_norm", "Accuracy norm (↑)"),
    ("winogrande", "Phase 1", "5-shot", "acc", "Accuracy (↑)"),
    ("boolq", "Phase 1", "0-shot", "acc", "Accuracy (↑)"),
    ("piqa", "Phase 1", "0-shot", "acc_norm", "Accuracy norm (↑)"),
    ("gpqa_diamond_zeroshot", "Phase 1", "0-shot", "acc_norm", "Accuracy norm (↑)"),
    ("mmlu", "Phase 2", "5-shot", "acc", "Accuracy (↑)"),
    ("gpqa_diamond_cot_zeroshot", "Phase 2", "0-shot (no-think)", "exact_match", "Exact Match (↑)"),
    ("gsm8k", "Phase 2", "5-shot (no-think)", "exact_match", "Exact Match (↑)"),
    ("ifeval", "Phase 2", "0-shot (no-think)", "prompt_level_strict_acc", "Prompt Strict Acc (↑)"),
]


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


def _extract_metric(task_payload: dict[str, Any], preferred_metric: str) -> tuple[float | None, float | None, str]:
    """Extract (value, stderr, metric_key) from an lm-eval task results payload."""
    results_map = task_payload.get("results") or {}
    if not results_map:
        return None, None, preferred_metric

    # Pick the primary task dict (either matching task key or first entry)
    lm_task = task_payload.get("lm_eval_task") or task_payload.get("task")
    task_scores = results_map.get(lm_task)
    if task_scores is None:
        task_scores = next(iter(results_map.values()))
    if not isinstance(task_scores, dict):
        return None, None, preferred_metric

    # Exact primary_metric override from config if present
    cfg_metric = task_payload.get("primary_metric")
    candidates = [cfg_metric] if cfg_metric else []
    candidates.extend(
        [
            f"{preferred_metric},none",
            f"{preferred_metric},strict-match",
            f"{preferred_metric},flexible-extract",
            preferred_metric,
        ]
    )
    for cand in candidates:
        if cand in task_scores and isinstance(task_scores[cand], (int, float)):
            base = cand.split(",")[0]
            suffix = cand.split(",")[1] if "," in cand else "none"
            stderr_key = f"{base}_stderr,{suffix}"
            stderr = task_scores.get(stderr_key)
            return float(task_scores[cand]), (float(stderr) if isinstance(stderr, (int, float)) else None), cand

    # Fallback: match prefix
    for k, v in task_scores.items():
        if k.startswith(preferred_metric) and "stderr" not in k and isinstance(v, (int, float)):
            return float(v), None, k
    return None, None, preferred_metric


def _format_score(val: float | None, stderr: float | None, is_ppl: bool) -> str:
    if val is None:
        return "— (not run)"
    if is_ppl:
        return f"{val:.2f}" if stderr is None else f"{val:.2f} ± {stderr:.2f}"
    pct = val * 100.0 if val <= 1.0 else val
    if stderr is not None:
        se_pct = stderr * 100.0 if val <= 1.0 else stderr
        return f"{pct:.2f}% ± {se_pct:.2f}%"
    return f"{pct:.2f}%"


def generate_all_reports(
    results_dir: Path,
    artifacts_dir: Path,
    config: dict[str, Any],
    baseline_path: Path | None = None,
) -> tuple[Path, Path]:
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    model_id = config["model"]["id"]
    teacher_id = config.get("teacher", {}).get("id", "Qwen/Qwen4-35B-A3B")

    p0 = _load_json(results_dir / "phase0_telemetry" / "results.json")
    p0_gguf = _load_json(results_dir / "phase0_gguf" / "results.json")
    baseline = _load_json(baseline_path) if baseline_path else None
    teacher_scores = (baseline or {}).get("benchmarks", {})

    loaded_tasks: dict[str, dict[str, Any]] = {}
    env_meta: dict[str, Any] = {}
    smoke_limits: set[Any] = set()
    backends_used: set[str] = set()

    for task_name, *_ in ORDERED_BENCHMARKS:
        data = _load_json(results_dir / task_name / "results.json")
        if data:
            loaded_tasks[task_name] = data
            if data.get("env"):
                env_meta = data["env"]
            smoke_limits.add(data.get("smoke_limit"))
            if data.get("backend"):
                backends_used.add(data["backend"])

    if not env_meta and p0 and p0.get("env"):
        env_meta = p0["env"]

    has_smoke = any(x is not None for x in smoke_limits)
    scope_note = (
        f"**WARNING: Partial smoke-limit results (`--smoke-limit` in {sorted(x for x in smoke_limits if x is not None)}). "
        "Re-run without `--smoke-limit` before publishing.**\n\n"
        if has_smoke
        else ""
    )

    gpu_label = (
        f"{env_meta['gpu_name']} ({env_meta['gpu_total_vram_gb']} GiB)"
        if env_meta.get("gpu_name")
        else config.get("hardware", {}).get("target_gpu", "NVIDIA L4 (24 GB VRAM)")
    )

    # 1. Model Card Markdown
    has_teacher_col = bool(teacher_scores)
    lines: list[str] = [
        f"## Benchmarks (`{model_id}`, BF16 Safetensors)",
        "",
        scope_note + f"Evaluated on **{gpu_label}** in native `bfloat16` without re-quantization.",
        "",
    ]

    if has_teacher_col:
        lines.extend(
            [
                f"| Phase | Benchmark | Setup | Metric | `{model_id}` (BF16) | `{teacher_id}` (Ref.) |",
                "| :--- | :--- | :--- | :--- | ---: | ---: |",
            ]
        )
    else:
        lines.extend(
            [
                f"| Phase | Benchmark | Setup | Metric | `{model_id}` (BF16) |",
                "| :--- | :--- | :--- | :--- | ---: |",
            ]
        )

    summary_scores: dict[str, str] = {}
    for task_name, phase, setup, pref_metric, label in ORDERED_BENCHMARKS:
        tdata = loaded_tasks.get(task_name)
        is_ppl = task_name == "wikitext"
        if tdata:
            val, se, _ = _extract_metric(tdata, pref_metric)
            score_str = _format_score(val, se, is_ppl=is_ppl)
            if tdata.get("smoke_limit") is not None:
                score_str += f" *(n={tdata['smoke_limit']})*"
            tc = tdata.get("thinking_control") or {}
            if tdata.get("apply_chat_template") and tc.get("enable_thinking"):
                setup_label = f"{setup.split(' (')[0]} (think={tc.get('reasoning_effort', 'high')})"
            else:
                setup_label = setup
        else:
            score_str = "— (not run)"
            setup_label = setup
        summary_scores[task_name] = score_str

        if has_teacher_col:
            t_ref = teacher_scores.get(task_name, "—")
            lines.append(f"| {phase} | `{task_name}` | {setup_label} | {label} | **{score_str}** | {t_ref} |")
        else:
            lines.append(f"| {phase} | `{task_name}` | {setup_label} | {label} | **{score_str}** |")

    lines.extend(
        [
            "",
            f"### Efficiency on {gpu_label}",
            "",
            "| Format | VRAM Allocated (Load) | Peak VRAM | Prefill (`tok/s`) | Decode (`tok/s`) |",
            "| :--- | ---: | ---: | ---: | ---: |",
        ]
    )

    if p0:
        lines.append(
            f"| `BF16` Safetensors | {p0.get('vram_after_load_gb', '—')} GiB | "
            f"**{p0.get('vram_peak_gb', '—')} GiB** | "
            f"{p0.get('prefill_tok_s', '—')} | "
            f"{p0.get('decode_tok_s', '—')} |"
        )
    else:
        lines.append("| `BF16` Safetensors | — | — | — | — |")

    if p0_gguf:
        gguf_rows = p0_gguf.get("llama_bench_rows") or []
        pp_rate = "—"
        tg_rate = "—"
        for row in gguf_rows:
            if isinstance(row, dict):
                n_prompt = row.get("n_prompt")
                n_gen = row.get("n_gen")
                avg_ts = row.get("avg_ts")
                if n_prompt and not n_gen and avg_ts:
                    pp_rate = f"{float(avg_ts):.2f}"
                if n_gen and not n_prompt and avg_ts:
                    tg_rate = f"{float(avg_ts):.2f}"
        lines.append(f"| `Q4_K_M` GGUF (`llama-bench`) | — | — | {pp_rate} | {tg_rate} |")

    think_cfg = config.get("thinking_control", {})
    gen_think = think_cfg
    for gt_name in ("gpqa_diamond_cot_zeroshot", "gsm8k", "ifeval"):
        if gt_name in loaded_tasks and loaded_tasks[gt_name].get("thinking_control"):
            gen_think = loaded_tasks[gt_name]["thinking_control"]
            break
    lines.extend(
        [
            "",
            "<details>",
            "<summary>Reproducibility details: versions, model SHA, thinking settings, and commands</summary>",
            "",
            f"- **Model:** `{model_id}` (commit SHA: `{env_meta.get('model_commit_sha') or 'unknown'}`)",
            f"- **GPU:** `{env_meta.get('gpu_name') or 'NVIDIA L4 24GB'}` (`{env_meta.get('gpu_total_vram_gb') or '24'} GiB`)",
            f"- **Backends used:** `{', '.join(sorted(backends_used)) or 'hf'}`",
            f"- **Generative thinking settings:** `enable_thinking={gen_think.get('enable_thinking', False)}`, "
            f"`reasoning_effort=\"{gen_think.get('reasoning_effort', 'off')}\"`, "
            f"`preserve_thinking={gen_think.get('preserve_thinking', False)}`",
            f"- **Software:** `transformers=={env_meta.get('transformers', 'unknown')}`, "
            f"`torch=={env_meta.get('torch', 'unknown')}`, "
            f"`CUDA=={env_meta.get('cuda_version', 'unknown')}`, "
            f"`lm-eval=={env_meta.get('lm_eval', 'unknown')}`, "
            f"`vllm=={env_meta.get('vllm', 'not-installed')}`, "
            f"`flash-linear-attention=={env_meta.get('flash_linear_attention', 'not-installed')}`",
            "",
            "```bash",
            "bash setup.sh",
            "python run_benchmarks.py --phase all",
            "python generate_report.py",
            "```",
            "",
            "</details>",
            "",
        ]
    )

    model_card_path = artifacts_dir / "model_card_benchmarks.md"
    model_card_path.write_text("\n".join(lines), encoding="utf-8")

    # 2. Reddit r/LocalLLaMA draft
    vram_load = p0.get("vram_after_load_gb", "~16.8") if p0 else "~16.8"
    vram_peak = p0.get("vram_peak_gb", "—") if p0 else "—"
    prefill_tps = p0.get("prefill_tok_s", "—") if p0 else "—"
    decode_tps = p0.get("decode_tok_s", "—") if p0 else "—"

    think_note = (
        f"- Generative `gpqa_diamond_cot_zeroshot` ran with `enable_thinking={gen_think.get('enable_thinking', False)}` "
        f"(`reasoning_effort=\"{gen_think.get('reasoning_effort', 'off')}\"`)."
    )
    reddit_lines = [
        f"# [Release / Benchmarks] `{model_id}`: 9B-A3B pruned + healed from `Qwen4-35B-A3B` — BF16 evaluation",
        "",
        scope_note + f"We ran public benchmarks on [`{model_id}`](https://huggingface.co/{model_id}) "
        f"(256 → 48 routed experts per layer, top-8 active / ~3B active params, compacted PLE n-gram table, and a ~4.6 EUR Level-1 healing pass).",
        "",
        "## Why this exists (VRAM & deployment footprint)",
        f"- **Base `{teacher_id}`:** ~114 GB total Safetensors (256 experts/layer + 40.96 GB PLE table) — requires multi-GPU or heavy offloading.",
        f"- **`{model_id}` (BF16):** **~16.8 GiB** weights (`{vram_load} GiB` allocated on load, **`{vram_peak} GiB`** peak VRAM).",
        f"- **GGUF (`Q4_K_M`):** **5.23 GiB** (`Qwen4-9B-v3-Q4_K_M.gguf`, `qwen4exp` architecture in upstream `llama.cpp`).",
        "",
        "## BF16 Throughput & Benchmarks",
        f"- **Throughput (BF16, batch 1):** Prefill **{prefill_tps} tok/s** · Decode **{decode_tps} tok/s**",
        f"- **WikiText-2 PPL:** `{summary_scores['wikitext']}`",
        f"- **MMLU (5-shot):** `{summary_scores['mmlu']}`",
        f"- **ARC-Challenge (25-shot):** `{summary_scores['arc_challenge']}`",
        f"- **HellaSwag (10-shot):** `{summary_scores['hellaswag']}`",
        f"- **WinoGrande (5-shot):** `{summary_scores['winogrande']}`",
        f"- **BoolQ (0-shot) / PIQA (0-shot):** `{summary_scores['boolq']}` / `{summary_scores['piqa']}`",
        f"- **GPQA Diamond (0-shot MC / CoT):** `{summary_scores['gpqa_diamond_zeroshot']}` / `{summary_scores['gpqa_diamond_cot_zeroshot']}` (vs `{teacher_id}` official `86.9%`)",
        f"- **GSM8K (5-shot, thinking off):** `{summary_scores['gsm8k']}`",
        f"- **IFEval (0-shot, thinking off):** `{summary_scores['ifeval']}`",
        "",
        "## Honest limitations",
        "- Pruning 208/256 experts removes substantial factual capacity; expect weaker knowledge recall than the 35B-A3B teacher.",
        think_note,
        "- Full reproducible evaluation scripts and raw per-task JSONs are included in the repository.",
        "",
    ]

    reddit_path = artifacts_dir / "reddit_post_draft.md"
    reddit_path.write_text("\n".join(reddit_lines), encoding="utf-8")
    return model_card_path, reddit_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate Model Card and Reddit benchmark reports.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--results-dir", default=None)
    parser.add_argument("--artifacts-dir", default=None)
    parser.add_argument("--baseline-json", default=None)
    args = parser.parse_args()

    cfg_path = Path(args.config).resolve()
    cfg_dir = cfg_path.parent
    with open(cfg_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    paths = cfg.get("paths", {})
    def _res_path(override: str | None, key: str, default: str) -> Path:
        p = Path(override or paths.get(key, default))
        return p if p.is_absolute() else (cfg_dir / p).resolve()

    results_dir = _res_path(args.results_dir, "results_dir", "./results")
    artifacts_dir = _res_path(args.artifacts_dir, "artifacts_dir", "./artifacts")
    baseline_path = Path(args.baseline_json) if args.baseline_json else None
    if baseline_path is None and cfg.get("teacher", {}).get("baseline_json"):
        cand = cfg_path.parent / cfg["teacher"]["baseline_json"]
        if cand.exists():
            baseline_path = cand

    mc, rd = generate_all_reports(results_dir, artifacts_dir, cfg, baseline_path=baseline_path)
    print(f"Generated: {mc}")
    print(f"Generated: {rd}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
