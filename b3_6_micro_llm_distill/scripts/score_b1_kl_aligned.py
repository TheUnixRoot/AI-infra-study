#!/usr/bin/env python3
"""Score Block 1 `lora_finanzas_kl_aligned` via read-only score_gen.py and evaluate Gate G-B-KL-vs-SFT."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(r"d:\qwen\AI-infra-study")
B35_ARTIFACTS = ROOT / "b3_5_qwen4_ladder" / "artifacts"
B35_DATA = ROOT / "b3_5_qwen4_ladder" / "data"
SCORE_GEN = ROOT / "b3_5_qwen4_ladder" / "scripts" / "score_gen.py"
B36 = ROOT / "b3_6_micro_llm_distill"
ART = B36 / "artifacts"


def run_score(pred: Path, compare_to: Path | None, out: Path) -> dict:
    cmd = [
        sys.executable,
        str(SCORE_GEN),
        "--pack",
        str(B35_DATA / "gen_pack.jsonl"),
        "--pred",
        str(pred),
        "--out",
        str(out),
    ]
    if compare_to is not None and compare_to.is_file():
        cmd.extend(["--compare-to", str(compare_to)])
    res = subprocess.run(cmd, cwd=str(ROOT / "b3_5_qwen4_ladder"), capture_output=True, text=True, check=True)
    if res.stdout.strip():
        print(f"[{out.name}] {res.stdout.strip()}")
    return json.loads(out.read_text(encoding="utf-8"))


def main() -> int:
    pred_kl = ART / "gen_lora_finanzas_kl_aligned.jsonl"
    pred_sft = ART / "gen_lora_finanzas_sft.jsonl"
    pred_virgin = ART / "gen_b_virgin.jsonl"
    pred_0 = B35_ARTIFACTS / "gen_0.jsonl"

    assert pred_kl.is_file(), f"Missing prediction file: {pred_kl}"
    assert pred_sft.is_file(), f"Missing prediction file: {pred_sft}"
    assert pred_virgin.is_file(), f"Missing prediction file: {pred_virgin}"

    s_vs_sft = run_score(pred_kl, pred_sft, ART / "score_fin_kl_aligned_vs_sft.json")
    s_vs_virgin = run_score(pred_kl, pred_virgin, ART / "score_fin_kl_aligned_vs_virgin.json")
    s_vs_0 = run_score(pred_kl, pred_0 if pred_0.is_file() else None, ART / "score_fin_kl_aligned_vs_0.json")

    kl_fin = float(s_vs_sft["by_domain_macro_qa"]["FINANZAS"])
    sft_fin = float(s_vs_sft["ref"]["by_domain_macro_qa"]["FINANZAS"])
    fin_paired = s_vs_sft["paired"]["by_domain_paired"]["finanzas"]
    delta_fin = float(fin_paired["delta"])
    ci95_low_fin = float(fin_paired["ci_low"])
    ci95_high_fin = float(fin_paired["ci_high"])
    finqa_mcnemar_p = float(s_vs_sft["paired"]["mcnemar"]["finqa"]["p"])

    kl_finqa = float(s_vs_sft["suites_pct"]["finqa"])
    sft_finqa = float(s_vs_sft["ref"]["suites_pct"]["finqa"])
    kl_mmlu = float(s_vs_sft["suites_pct"]["mmlu_prox_es"])
    sft_mmlu = float(s_vs_sft["ref"]["suites_pct"]["mmlu_prox_es"])
    kl_he = float(s_vs_sft["suites_pct"]["humaneval"])
    sft_he = float(s_vs_sft["ref"]["suites_pct"]["humaneval"])
    virgin_he = float(s_vs_virgin["ref"]["suites_pct"]["humaneval"])

    loops_kl = int(s_vs_sft["writing_auto"]["loops_gt_02"])
    loops_sft = int(s_vs_sft["ref"]["writing_auto"]["loops_gt_02"])
    rep4_max_kl = float(s_vs_sft["writing_auto"]["repetition_rate_4_max"])
    rep4_mean_kl = float(s_vs_sft["writing_auto"]["repetition_rate_4_mean"])

    cond_gain_2pp = delta_fin >= 2.0
    cond_stat_sig = (finqa_mcnemar_p < 0.05) or (ci95_low_fin > 0.0)
    cond_loops = loops_kl <= 1
    cond_ood_he_vs_sft = (kl_he - sft_he) >= -2.0

    selected_scaling_method = (
        "kl_aligned"
        if (cond_gain_2pp and cond_stat_sig and cond_loops and cond_ood_he_vs_sft)
        else "sft"
    )

    # Best FINANZAS adapter for Phase 3 B1-gated-v2:
    # Prefer kl_aligned if it strictly improves FINANZAS over sft without breaking loops or OOD HE (> 2 pp drop vs sft).
    if delta_fin > 0.0 and cond_loops and cond_ood_he_vs_sft:
        best_fin_adapter = "lora_finanzas_kl_aligned"
    else:
        best_fin_adapter = "lora_finanzas_sft"

    verdict = {
        "schema": "b3_6.kl_vs_sft_clean_verdict.v1",
        "gate": "G-B-KL-vs-SFT",
        "selected_scaling_method": selected_scaling_method,
        "best_finanzas_adapter": best_fin_adapter,
        "criteria": {
            "delta_finanzas_ge_2_0pp": {"passed": cond_gain_2pp, "value": round(delta_fin, 3), "threshold": 2.0},
            "stat_sig_finqa_p_lt_0_05_or_fin_ci95_low_gt_0": {
                "passed": cond_stat_sig,
                "finqa_mcnemar_p": finqa_mcnemar_p,
                "finanzas_ci95_low": round(ci95_low_fin, 3),
                "finanzas_ci95_high": round(ci95_high_fin, 3),
            },
            "escritura_loops_gt_02_le_1": {"passed": cond_loops, "kl_aligned_loops": loops_kl, "sft_loops": loops_sft},
            "humaneval_ood_drop_vs_sft_le_2_0pp": {
                "passed": cond_ood_he_vs_sft,
                "delta_he_vs_sft": round(kl_he - sft_he, 2),
                "delta_he_vs_virgin": round(kl_he - virgin_he, 2),
            },
        },
        "metrics": {
            "lora_finanzas_kl_aligned": {
                "finqa": kl_finqa,
                "mmlu_prox_es": kl_mmlu,
                "FINANZAS_macro_qa": kl_fin,
                "humaneval": kl_he,
                "writing_loops_gt_02": loops_kl,
                "writing_rep4_mean": rep4_mean_kl,
                "writing_rep4_max": rep4_max_kl,
            },
            "lora_finanzas_sft": {
                "finqa": sft_finqa,
                "mmlu_prox_es": sft_mmlu,
                "FINANZAS_macro_qa": sft_fin,
                "humaneval": sft_he,
                "writing_loops_gt_02": loops_sft,
            },
            "virgin": {
                "finqa": float(s_vs_virgin["ref"]["suites_pct"]["finqa"]),
                "mmlu_prox_es": float(s_vs_virgin["ref"]["suites_pct"]["mmlu_prox_es"]),
                "FINANZAS_macro_qa": float(s_vs_virgin["ref"]["by_domain_macro_qa"]["FINANZAS"]),
                "humaneval": virgin_he,
            },
            "teacher_35b_0": (
                {
                    "finqa": float(s_vs_0["ref"]["suites_pct"]["finqa"]),
                    "mmlu_prox_es": float(s_vs_0["ref"]["suites_pct"]["mmlu_prox_es"]),
                    "FINANZAS_macro_qa": float(s_vs_0["ref"]["by_domain_macro_qa"]["FINANZAS"]),
                    "humaneval": float(s_vs_0["ref"]["suites_pct"]["humaneval"]),
                }
                if "ref" in s_vs_0
                else None
            ),
        },
    }

    out_path = ART / "kl_vs_sft_clean_verdict.json"
    out_path.write_text(json.dumps(verdict, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(verdict, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
