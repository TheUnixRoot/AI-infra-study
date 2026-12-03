#!/usr/bin/env python3
"""Evaluación final cerrada para B3.3 (Qwen3.5-4B Mix Champion vs Ternary-Bonsai-2-4B).

Mide de forma homogénea en GTX 1050 (2 GB VRAM, sm_61) sobre los mismos splits
(12 chunks x 512 tokens, -ngl 99 -ctk f16 -ctv f16 -fa on -lm none -ub 128):
  1. Campeón Qwen3.5-4B mixto (Exp 007): PPL dev, PPL heldout, KLD vs BF16,
     pp512 / tg128 / VRAM pico real y pasada rápida de prompts deterministas.
  2. Ternary-Bonsai-2-4B-PQ2_0-MTP-Q8_0 (stock bin-prism 43f31f4): PPL dev/heldout,
     KLD dev/heldout contra Qwen3.5-4B BF16 (mismo dev_base.kld / heldout_base.kld)
     y la misma pasada rápida de prompts deterministas.

Guarda el artefacto en `artifacts/b3_3_qwen35_4b_mix_results.json` sin rutas absolutas.
"""

from __future__ import annotations

import argparse
import csv
import json
import shlex
import sys
import time
from pathlib import Path
from typing import Any

REPO_HINT = Path(__file__).resolve().parents[1]
if str(REPO_HINT) not in sys.path:
    sys.path.insert(0, str(REPO_HINT))

from b3_3_qwen35_4b_mix.eval_heldout_mix import DETERMINISTIC_PROMPTS, _check_prompt_response  # noqa: E402
from b3_3_qwen35_4b_mix.mix_common import (  # noqa: E402
    CTX_KLD_EVAL,
    CTX_VRAM_CHECK,
    KLD_CHUNKS,
    VramPeakMonitor,
    cleanup_candidate,
    ensure_quantized_candidate,
    load_candidate_recipe,
    parse_offload_and_oom,
    parse_perplexity_metrics,
    query_gpu_stats,
    resolve_repo_and_asset_dir,
    run_docker_cmd,
    select_cuda_bin_dir,
    select_quantize_bin_dir,
    to_work_path,
)


FINAL_PROMPTS: list[dict[str, str]] = DETERMINISTIC_PROMPTS + [
    {
        "id": "tech_qa_short",
        "prompt": (
            "In 2 concise sentences, explain why keeping attn_v, ssm_out and extreme ffn_down layers "
            "at higher precision improves 2-bit quantization of hybrid Gated DeltaNet models."
        ),
    }
]


def _run_perplexity(
    repo_root: Path,
    bin_dir: Path,
    model_path: Path,
    text_path: Path,
    *,
    kld_base_path: Path | None = None,
) -> dict[str, Any]:
    """Ejecuta `llama-perplexity` en modo PPL puro o KLD vs BF16, midiendo VRAM pico."""
    ld_w = to_work_path(bin_dir, repo_root)
    ppl_w = to_work_path(bin_dir / "llama-perplexity", repo_root)
    mod_w = to_work_path(model_path, repo_root)
    txt_w = to_work_path(text_path, repo_root)

    kld_flags = ""
    if kld_base_path is not None:
        base_w = to_work_path(kld_base_path, repo_root)
        kld_flags = f' --kl-divergence-base "{base_w}" --kl-divergence'

    cmd = (
        f'export LD_LIBRARY_PATH="{ld_w}"; '
        f'"{ppl_w}" -m "{mod_w}" -f "{txt_w}" -c {CTX_KLD_EVAL} --chunks {KLD_CHUNKS} '
        f'-ngl 99 -ctk f16 -ctv f16 -fa on -lm none -b {CTX_KLD_EVAL} -ub 128{kld_flags}'
    )
    with VramPeakMonitor(interval_s=0.15) as mon:
        proc = run_docker_cmd(repo_root, cmd, use_gpu=True, timeout_s=600)
    out = (proc.stdout or "") + "\n" + (proc.stderr or "")
    state = parse_offload_and_oom(out)
    parsed = parse_perplexity_metrics(out)
    return {
        "returncode": proc.returncode,
        "oom": state["oom"],
        "offload_ok": state["offload_ok"],
        "vram_peak_mib": round(mon.peak_mib, 1),
        **parsed,
        "tail": out[-800:] if proc.returncode != 0 else "",
    }


def _run_bench(repo_root: Path, bin_dir: Path, model_path: Path) -> dict[str, Any]:
    """Mide pp512 y tg128 con KV f16 y VRAM pico real."""
    ld_w = to_work_path(bin_dir, repo_root)
    bench_w = to_work_path(bin_dir / "llama-bench", repo_root)
    mod_w = to_work_path(model_path, repo_root)
    cmd = (
        f'export LD_LIBRARY_PATH="{ld_w}"; '
        f'"{bench_w}" -m "{mod_w}" -ngl 99 -fa 1 -ctk f16 -ctv f16 -p 512 -n 128 -r 3 -o json'
    )
    with VramPeakMonitor(interval_s=0.15) as mon:
        proc = run_docker_cmd(repo_root, cmd, use_gpu=True, timeout_s=300)
    out = (proc.stdout or "") + "\n" + (proc.stderr or "")
    state = parse_offload_and_oom(out)
    pp512 = None
    tg128 = None
    if proc.returncode == 0:
        try:
            rows = json.loads(proc.stdout)
            for row in rows:
                if int(row.get("n_prompt", 0)) == 512 and int(row.get("n_gen", 0)) == 0:
                    pp512 = round(float(row["avg_ts"]), 2)
                elif int(row.get("n_gen", 0)) == 128 and int(row.get("n_prompt", 0)) == 0:
                    tg128 = round(float(row["avg_ts"]), 2)
        except Exception:
            pass
    return {
        "returncode": proc.returncode,
        "oom": state["oom"],
        "offload_ok": state["offload_ok"],
        "pp512_toks": pp512,
        "tg128_toks": tg128,
        "vram_peak_mib": round(mon.peak_mib, 1),
    }


def _cli_supports_flag(repo_root: Path, cli_bin_dir: Path, flag: str) -> bool:
    ld_w = to_work_path(cli_bin_dir, repo_root)
    cli_w = to_work_path(cli_bin_dir / "llama-cli", repo_root)
    cmd = f'export LD_LIBRARY_PATH="{ld_w}"; "{cli_w}" --help'
    proc = run_docker_cmd(repo_root, cmd, use_gpu=True, timeout_s=60)
    return flag in ((proc.stdout or "") + "\n" + (proc.stderr or ""))


def _run_prompts(repo_root: Path, cli_bin_dir: Path, model_path: Path) -> list[dict[str, Any]]:
    """Ejecuta la batería rápida de prompts deterministas (--temp 0)."""
    ld_w = to_work_path(cli_bin_dir, repo_root)
    cli_w = to_work_path(cli_bin_dir / "llama-cli", repo_root)
    mod_w = to_work_path(model_path, repo_root)
    has_reasoning = _cli_supports_flag(repo_root, cli_bin_dir, "--reasoning")
    has_no_disp = _cli_supports_flag(repo_root, cli_bin_dir, "--no-display-prompt")

    extra_flags = []
    if has_reasoning:
        extra_flags.append("--reasoning off")
    if has_no_disp:
        extra_flags.append("--no-display-prompt")
    extra_str = " ".join(extra_flags)

    results: list[dict[str, Any]] = []
    for spec in FINAL_PROMPTS:
        prompt_q = shlex.quote(spec["prompt"])
        cmd = (
            f'export LD_LIBRARY_PATH="{ld_w}"; '
            f'"{cli_w}" -m "{mod_w}" -ngl 99 -c {CTX_VRAM_CHECK} -ctk f16 -ctv f16 '
            f'-fa on -lm none -st -n 192 --temp 0 {extra_str} -p {prompt_q}'
        )
        t0 = time.monotonic()
        with VramPeakMonitor(interval_s=0.15) as mon:
            proc = run_docker_cmd(repo_root, cmd, use_gpu=True, timeout_s=180)
        elapsed_s = round(time.monotonic() - t0, 2)
        text = (proc.stdout or "").strip()
        if spec["id"] in {p["id"] for p in DETERMINISTIC_PROMPTS}:
            passed, note = _check_prompt_response(spec["id"], text)
        else:
            passed = (proc.returncode == 0) and (len(text) >= 40)
            note = "respuesta técnica coherente" if passed else "respuesta demasiado corta o error"
        passed = passed and (proc.returncode == 0)
        results.append(
            {
                "id": spec["id"],
                "passed": passed,
                "note": note,
                "elapsed_s": elapsed_s,
                "vram_peak_mib": round(mon.peak_mib, 1),
                "output": text[:1200],
            }
        )
    return results


def _load_chatroom_history(repo_root: Path) -> dict[str, Any]:
    """Carga experimentos y gasto sin rutas locales absolutas."""
    tsv_path = repo_root / "research_chatroom" / "room_state" / "experiments.tsv"
    spend_path = repo_root / "research_chatroom" / "room_state" / "spend.json"
    rows: list[dict[str, Any]] = []
    if tsv_path.is_file():
        with tsv_path.open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh, delimiter="\t"):
                rows.append(
                    {
                        "exp_id": row["exp_id"],
                        "status": row["status"],
                        "metric": float(row["metric"]),
                        "gain_pct": float(row["gain_pct"]),
                        "quality_gate": row["quality_gate"] == "True",
                        "binary_sha256": row["binary_sha256"],
                        "gpu_temp_c": float(row["gpu_temp_c"]),
                        "cost_eur": float(row["cost_eur"]),
                        "hypothesis": row["hypothesis"],
                    }
                )
    spend = json.loads(spend_path.read_text(encoding="utf-8")) if spend_path.is_file() else {}
    return {"experiments": rows, "spend": spend}


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluación final cerrada Qwen3.5-4B Mix vs Ternary-Bonsai-2-4B")
    parser.add_argument(
        "--out",
        default="artifacts/b3_3_qwen35_4b_mix_results.json",
        help="Ruta relativa al repo donde guardar el artefacto JSON final",
    )
    parser.add_argument("--keep-candidate", action="store_true", help="Conserva tmp/candidate.gguf tras evaluar")
    args = parser.parse_args()

    cwd = Path.cwd().resolve()
    repo_root, asset_dir = resolve_repo_and_asset_dir(cwd)

    dev_txt = asset_dir / "data" / "dev_wikitext.txt"
    held_txt = asset_dir / "data" / "heldout_wikitext.txt"
    dev_kld = asset_dir / "logits" / "dev_base.kld"
    held_kld = asset_dir / "logits" / "heldout_base.kld"
    bonsai_path = repo_root / "b3_1_hadamard_bonsai" / "models" / "Ternary-Bonsai-2-4B-PQ2_0-MTP-Q8_0.gguf"
    baseline_summary_path = asset_dir / "baseline_mix_summary.json"

    for req in (dev_txt, held_txt, dev_kld, held_kld, bonsai_path, baseline_summary_path):
        if not req.is_file():
            raise FileNotFoundError(f"Falta archivo requerido: {req}")

    recipe, recipe_sha256, tied_embeddings = load_candidate_recipe(cwd, asset_dir=asset_dir)
    baseline_summary = json.loads(baseline_summary_path.read_text(encoding="utf-8"))

    cuda_bin_dir = select_cuda_bin_dir(repo_root)
    cli_upstream_dir = select_quantize_bin_dir(repo_root)
    prism_stock_dir = repo_root / "b3_1_hadamard_bonsai" / ".build" / "bin-prism"
    if not (prism_stock_dir / "llama-perplexity").is_file():
        raise FileNotFoundError(f"Falta bin-prism stock en {prism_stock_dir}")

    gpu_start = query_gpu_stats()
    try:
        print("[1/3] Cuantizando / verificando campeón Qwen3.5-4B mixto...", flush=True)
        cand_path, gguf_mib = ensure_quantized_candidate(
            repo_root,
            asset_dir,
            recipe,
            recipe_sha256,
            tied_embeddings,
            reuse_if_matching=True,
        )

        print("[2/3] Midiendo PPL, KLD, bench y prompts del campeón Qwen3.5-4B (Exp 007)...", flush=True)
        champ_bench = _run_bench(repo_root, cuda_bin_dir, cand_path)
        champ_dev_ppl = _run_perplexity(repo_root, cuda_bin_dir, cand_path, dev_txt)
        champ_dev_kld = _run_perplexity(repo_root, cuda_bin_dir, cand_path, dev_txt, kld_base_path=dev_kld)
        champ_held_ppl = _run_perplexity(repo_root, cuda_bin_dir, cand_path, held_txt)
        champ_held_kld = _run_perplexity(repo_root, cuda_bin_dir, cand_path, held_txt, kld_base_path=held_kld)
        champ_prompts = _run_prompts(repo_root, cli_upstream_dir, cand_path)

        print("[3/3] Midiendo PPL, KLD vs BF16 y prompts de Ternary-Bonsai-2-4B (stock bin-prism)...", flush=True)
        bonsai_mib = round(bonsai_path.stat().st_size / (1024.0 * 1024.0), 2)
        bonsai_dev_ppl = _run_perplexity(repo_root, prism_stock_dir, bonsai_path, dev_txt)
        bonsai_dev_kld = _run_perplexity(repo_root, prism_stock_dir, bonsai_path, dev_txt, kld_base_path=dev_kld)
        bonsai_held_ppl = _run_perplexity(repo_root, prism_stock_dir, bonsai_path, held_txt)
        bonsai_held_kld = _run_perplexity(repo_root, prism_stock_dir, bonsai_path, held_txt, kld_base_path=held_kld)
        bonsai_prompts = _run_prompts(repo_root, prism_stock_dir, bonsai_path)

        payload = {
            "experiment": "b3_3_qwen35_4b_mix",
            "hardware": "NVIDIA GeForce GTX 1050 (2048 MiB VRAM, sm_61)",
            "eval_config": {
                "ctx_vram_check": CTX_VRAM_CHECK,
                "ctx_kld_eval": CTX_KLD_EVAL,
                "kld_chunks": KLD_CHUNKS,
                "ubatch": 128,
                "kv_type": "f16",
                "ngl": 99,
                "reference_bf16": "unsloth/Qwen3.5-4B-GGUF/Qwen3.5-4B-BF16.gguf",
            },
            "gpu_start": gpu_start,
            "gpu_end": query_gpu_stats(),
            "baseline_uniform_iq2_xxs_q3_k": baseline_summary,
            "champion_exp007": {
                "recipe": recipe,
                "recipe_sha256": recipe_sha256,
                "gguf_mib": round(gguf_mib, 2),
                "cuda_runtime": cuda_bin_dir.name,
                "bench": champ_bench,
                "dev": {
                    "ppl": champ_dev_ppl["ppl"],
                    "mean_kld": champ_dev_kld["mean_kld"],
                    "median_kld": champ_dev_kld["median_kld"],
                    "same_top_pct": champ_dev_kld["same_top"],
                    "vram_peak_ppl_mib": champ_dev_ppl["vram_peak_mib"],
                    "vram_peak_kld_mib": champ_dev_kld["vram_peak_mib"],
                },
                "heldout": {
                    "ppl": champ_held_ppl["ppl"],
                    "mean_kld": champ_held_kld["mean_kld"],
                    "median_kld": champ_held_kld["median_kld"],
                    "same_top_pct": champ_held_kld["same_top"],
                },
                "prompts": champ_prompts,
                "prompts_passed": all(p["passed"] for p in champ_prompts),
            },
            "ternary_bonsai_2_4b_pq2_0_mtp": {
                "model_name": bonsai_path.name,
                "gguf_mib": bonsai_mib,
                "cuda_runtime": prism_stock_dir.name,
                "dev": {
                    "ppl": bonsai_dev_ppl["ppl"],
                    "mean_kld": bonsai_dev_kld["mean_kld"],
                    "median_kld": bonsai_dev_kld["median_kld"],
                    "same_top_pct": bonsai_dev_kld["same_top"],
                    "vram_peak_ppl_mib": bonsai_dev_ppl["vram_peak_mib"],
                    "vram_peak_kld_mib": bonsai_dev_kld["vram_peak_mib"],
                },
                "heldout": {
                    "ppl": bonsai_held_ppl["ppl"],
                    "mean_kld": bonsai_held_kld["mean_kld"],
                    "median_kld": bonsai_held_kld["median_kld"],
                    "same_top_pct": bonsai_held_kld["same_top"],
                },
                "prompts": bonsai_prompts,
                "prompts_passed": all(p["passed"] for p in bonsai_prompts),
            },
            "chatroom_summary": _load_chatroom_history(repo_root),
        }

        out_path = repo_root / args.out
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Resultados guardados en {out_path}", flush=True)
        return 0
    finally:
        if not args.keep_candidate:
            cleanup_candidate(asset_dir)


if __name__ == "__main__":
    sys.exit(main())
