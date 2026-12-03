#!/usr/bin/env python3
"""Oráculo sellado (dev) para optimización de precisión mixta de Qwen3.5-4B en GTX 1050 (2 GB VRAM).

Compatible con `research_chatroom/orchestrator.py` (`higher_is_better: false`).
Tras validar, marcar como solo lectura (`chmod 444`).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_HINT = Path(__file__).resolve().parents[1]
if str(REPO_HINT) not in sys.path:
    sys.path.insert(0, str(REPO_HINT))

from b3_3_qwen35_4b_mix.mix_common import (  # noqa: E402
    CTX_KLD_EVAL,
    CTX_VRAM_CHECK,
    KLD_CHUNKS,
    MAX_START_TEMP_C,
    VramPeakMonitor,
    cleanup_candidate,
    compute_quality_gate,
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
    wait_gpu_cooldown,
)


def _fail_payload(recipe_sha256: str, temp_c: float | None, reason: str, **extra: object) -> dict:
    details = {"reason": reason, "ppl": None, "mean_kld": None, "median_kld": None, "same_top": None, "gguf_mib": 0.0, "vram_peak_mib": 0.0, "tg128": 0.0}
    details.update(extra)
    return {
        "metric": 999.0,
        "higher_is_better": False,
        "quality_gate": False,
        "binary_sha256": recipe_sha256,
        "gpu_temp_c": temp_c,
        "details": details,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluador sellado dev Qwen3.5-4B precisión mixta (GTX 1050 2GB)")
    parser.add_argument("--keep-on-pass", action="store_true", help="Conserva tmp/candidate.gguf si pasa quality_gate para --heldout-cmd")
    parser.add_argument("--max-gpu-temp", type=float, default=MAX_START_TEMP_C)
    args = parser.parse_args()

    cwd = Path.cwd().resolve()
    repo_root, asset_dir = resolve_repo_and_asset_dir(cwd)

    try:
        recipe, recipe_sha256, tied_embeddings = load_candidate_recipe(cwd, asset_dir=asset_dir)
    except Exception as exc:
        st = query_gpu_stats()
        print(json.dumps(_fail_payload("", None if st is None else st["temp_c"], f"receta inválida: {exc}"), ensure_ascii=False))
        return 1

    dev_txt = asset_dir / "data" / "dev_wikitext.txt"
    dev_kld = asset_dir / "logits" / "dev_base.kld"
    if not dev_txt.is_file() or not dev_kld.is_file():
        st = query_gpu_stats()
        print(json.dumps(_fail_payload(recipe_sha256, None if st is None else st["temp_c"], "falta dev_wikitext.txt o dev_base.kld (ejecuta prepare_baseline.py)"), ensure_ascii=False))
        return 1

    start_temp = wait_gpu_cooldown(args.max_gpu_temp)
    if start_temp is not None and start_temp > args.max_gpu_temp:
        print(json.dumps(_fail_payload(recipe_sha256, start_temp, f"temperatura GPU inicial alta: {start_temp} C > {args.max_gpu_temp} C"), ensure_ascii=False))
        return 1

    keep_file = False
    try:
        cand_path, gguf_mib = ensure_quantized_candidate(
            repo_root,
            asset_dir,
            recipe,
            recipe_sha256,
            tied_embeddings,
            reuse_if_matching=False,
        )
        cuda_bin_dir = select_cuda_bin_dir(repo_root)
        cli_bin_dir = select_quantize_bin_dir(repo_root)

        cand_w = to_work_path(cand_path, repo_root)
        cuda_ld = to_work_path(cuda_bin_dir, repo_root)
        cli_ld = to_work_path(cli_bin_dir, repo_root)
        bench_bin = to_work_path(cuda_bin_dir / "llama-bench", repo_root)
        ppl_bin = to_work_path(cuda_bin_dir / "llama-perplexity", repo_root)
        cli_bin = to_work_path(cli_bin_dir / "llama-cli", repo_root)
        dev_txt_w = to_work_path(dev_txt, repo_root)
        dev_kld_w = to_work_path(dev_kld, repo_root)

        oom = False
        offload_ok = True
        tg128 = 0.0
        ppl_metrics = {"ppl": None, "mean_kld": None, "median_kld": None, "same_top": None}

        with VramPeakMonitor(interval_s=0.15) as mon:
            # 1) Verificación física de -ngl 99 -c 2048 y KV f16 (sin OOM ni offload parcial)
            vram_cmd = (
                f'export LD_LIBRARY_PATH="{cli_ld}"; '
                f'"{cli_bin}" -m "{cand_w}" -ngl 99 -c {CTX_VRAM_CHECK} -ctk f16 -ctv f16 '
                f'-fa on -lm none -st -n 8 --temp 0 -p "VRAM allocation check at 2048 context."'
            )
            v_proc = run_docker_cmd(repo_root, vram_cmd, use_gpu=True, timeout_s=180)
            v_out = (v_proc.stdout or "") + "\n" + (v_proc.stderr or "")
            v_state = parse_offload_and_oom(v_out)
            oom = oom or v_state["oom"] or (v_proc.returncode != 0)
            offload_ok = offload_ok and v_state["offload_ok"]

            # 2) Throughput real tg128 (-p 128 -n 128 -ngl 99, KV f16)
            if not oom and offload_ok:
                b_cmd = (
                    f'export LD_LIBRARY_PATH="{cuda_ld}"; '
                    f'"{bench_bin}" -m "{cand_w}" -ngl 99 -fa 1 -ctk f16 -ctv f16 -p 128 -n 128 -r 3 -o json'
                )
                b_proc = run_docker_cmd(repo_root, b_cmd, use_gpu=True, timeout_s=240)
                b_out = (b_proc.stdout or "") + "\n" + (b_proc.stderr or "")
                b_state = parse_offload_and_oom(b_out)
                oom = oom or b_state["oom"] or (b_proc.returncode != 0)
                offload_ok = offload_ok and b_state["offload_ok"]
                if b_proc.returncode == 0:
                    try:
                        rows = json.loads(b_proc.stdout)
                        tg_rows = [r for r in rows if int(r.get("n_gen", 0)) == 128]
                        if tg_rows:
                            tg128 = float(tg_rows[-1].get("avg_ts", 0.0))
                    except Exception:
                        pass

            # 3) KLD y PPL sobre dev (12 chunks x 512)
            if not oom and offload_ok:
                k_cmd = (
                    f'export LD_LIBRARY_PATH="{cuda_ld}"; '
                    f'"{ppl_bin}" -m "{cand_w}" -f "{dev_txt_w}" -c {CTX_KLD_EVAL} --chunks {KLD_CHUNKS} '
                    f'-ngl 99 -ctk f16 -ctv f16 -fa on -lm none -b {CTX_KLD_EVAL} -ub 128 '
                    f'--kl-divergence-base "{dev_kld_w}" --kl-divergence'
                )
                k_proc = run_docker_cmd(repo_root, k_cmd, use_gpu=True, timeout_s=420)
                k_out = (k_proc.stdout or "") + "\n" + (k_proc.stderr or "")
                k_state = parse_offload_and_oom(k_out)
                oom = oom or k_state["oom"] or (k_proc.returncode != 0)
                offload_ok = offload_ok and k_state["offload_ok"]
                ppl_metrics = parse_perplexity_metrics(k_out)

        vram_peak_mib = round(mon.peak_mib, 1)
        end_stats = query_gpu_stats()
        gpu_temp_after = start_temp if end_stats is None else end_stats["temp_c"]

        quality_gate = compute_quality_gate(
            vram_peak_mib=vram_peak_mib,
            tg128=tg128,
            mean_kld=ppl_metrics["mean_kld"],
            same_top=ppl_metrics["same_top"],
            oom=oom,
            offload_ok=offload_ok,
        )
        keep_file = bool(args.keep_on_pass and quality_gate)
        metric_val = round(float(ppl_metrics["mean_kld"]), 6) if (ppl_metrics["mean_kld"] is not None) else 999.0

        payload = {
            "metric": metric_val,
            "higher_is_better": False,
            "quality_gate": quality_gate,
            "binary_sha256": recipe_sha256,
            "gpu_temp_c": gpu_temp_after,
            "details": {
                "ppl": ppl_metrics["ppl"],
                "mean_kld": ppl_metrics["mean_kld"],
                "median_kld": ppl_metrics["median_kld"],
                "same_top": ppl_metrics["same_top"],
                "gguf_mib": round(gguf_mib, 2),
                "vram_peak_mib": vram_peak_mib,
                "tg128": round(tg128, 2),
                "oom": oom,
                "offload_ok": offload_ok,
            },
        }
        print(json.dumps(payload, ensure_ascii=False))
        return 0 if quality_gate else 1
    except Exception as exc:
        st = query_gpu_stats()
        print(json.dumps(_fail_payload(recipe_sha256, None if st is None else st["temp_c"], str(exc)), ensure_ascii=False))
        return 1
    finally:
        if not keep_file:
            cleanup_candidate(asset_dir)


if __name__ == "__main__":
    sys.exit(main())
