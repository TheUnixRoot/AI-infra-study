#!/usr/bin/env python3
"""Score Block 4A isolated per-LoRA screening outputs against B-virgin and produce strict B1-gated-v2 routing."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(r"d:\qwen\AI-infra-study")
B35 = ROOT / "b3_5_qwen4_ladder"
B35_DATA = B35 / "data"
SCORE_GEN = B35 / "scripts" / "score_gen.py"
B36 = ROOT / "b3_6_micro_llm_distill"
ART = B36 / "artifacts"

sys.path.insert(0, str(B35 / "scripts"))
import _path  # noqa: E402, F401
from ladder import text_metrics  # noqa: E402


def load_preds(path: Path) -> dict[str, dict[str, Any]]:
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            out[r["id"]] = r
    return out


def compute_text_stats(texts: list[str]) -> dict[str, Any]:
    if not texts:
        return {"n": 0, "distinct_1": None, "distinct_2": None, "rep_4_mean": None, "rep_4_max": None, "loops_gt_02": 0}
    rep_rates = [text_metrics.repetition_rate(t, 4) for t in texts]
    return {
        "n": len(texts),
        "distinct_1": round(text_metrics.distinct_n(texts, 1), 4),
        "distinct_2": round(text_metrics.distinct_n(texts, 2), 4),
        "rep_4_mean": round(float(np.mean(rep_rates)), 4),
        "rep_4_max": round(float(np.max(rep_rates)), 4),
        "loops_gt_02": int(sum(r > 0.2 for r in rep_rates)),
    }


def has_cot_or_exam_header(text: str) -> bool:
    import re
    t = text.strip()
    pats = (
        r"(?i)^\s*razonamiento paso a paso",
        r"(?i)^\s*paso\s*1\b",
        r"(?i)^\s*step\s*1\b",
        r"(?i)^\s*\*\*razonamiento\*\*",
        r"(?i)<think>",
    )
    return any(re.search(p, t) for p in pats)


def run_score(pred: Path, compare_to: Path, out: Path) -> dict[str, Any]:
    cmd = [
        sys.executable,
        str(SCORE_GEN),
        "--pack",
        str(B35_DATA / "gen_pack.jsonl"),
        "--pred",
        str(pred),
        "--compare-to",
        str(compare_to),
        "--out",
        str(out),
    ]
    subprocess.run(cmd, cwd=str(B35), capture_output=True, text=True, check=True)
    return json.loads(out.read_text(encoding="utf-8"))


def main() -> int:
    pack = [json.loads(x) for x in (B35_DATA / "gen_pack.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    virgin_rows = load_preds(ART / "gen_b_virgin.jsonl")
    virgin_texts_by_dom_bmv2 = {}
    for dom in ("CIENCIA", "LEGAL", "LONGEVIDAD", "NUTRICION", "DEPORTE", "ESCRITURA"):
        bmv2_ids = [it["id"] for it in pack if it["domain"] == dom and it["suite"] == "benchmark_v2"]
        virgin_texts_by_dom_bmv2[dom] = compute_text_stats([virgin_rows[iid]["text"] for iid in bmv2_ids])

    fin_verdict_path = ART / "kl_vs_sft_clean_verdict.json"
    fin_verdict = json.loads(fin_verdict_path.read_text(encoding="utf-8"))
    best_fin_adapter = fin_verdict["best_finanzas_adapter"]

    routing: dict[str, str] = {
        "FINANZAS": best_fin_adapter,
        "CODIFICACION": "base",  # Phase 2 strict gate verdict: virgin 72.07% vs SFT 70.10%
    }
    screening_report: dict[str, Any] = {
        "schema": "b3_6.b4_gating_decision.v1",
        "phase2_anchors": {
            "FINANZAS": {"adapter": best_fin_adapter, "reason": "Blocks 1/Phase 2 verified (+27.14 pp over B-virgin)"},
            "CODIFICACION": {"adapter": "base", "reason": "Phase 2 strict gate: virgin 72.07% > SFT 70.10%"},
        },
        "candidates": {},
    }

    virgin_pred_path = ART / "gen_b_virgin.jsonl"
    virgin_esc_ids = [it["id"] for it in pack if it["suite"] == "escritura"]
    virgin_esc_stats = compute_text_stats([virgin_rows[iid]["text"] for iid in virgin_esc_ids])

    # Load score_gen module helper functions to inspect per-domain sub-suites cleanly
    import score_gen as sg  # noqa: E402

    for dom in ("CIENCIA", "LEGAL", "LONGEVIDAD", "NUTRICION", "DEPORTE", "ESCRITURA"):
        scr_path = ART / f"screen_{dom.lower()}.jsonl"
        assert scr_path.is_file(), f"Missing screening file: {scr_path}"
        scr_rows = load_preds(scr_path)

        # Build patched full-2195 prediction file substituting target domain + escritura
        patched_path = ART / f"_tmp_patched_{dom.lower()}.jsonl"
        with patched_path.open("w", encoding="utf-8", newline="\n") as fh:
            for it in pack:
                iid = it["id"]
                row = dict(scr_rows[iid]) if iid in scr_rows else dict(virgin_rows[iid])
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

        s_vs_v = run_score(patched_path, virgin_pred_path, ART / f"score_screen_{dom.lower()}_vs_virgin.json")
        patched_path.unlink(missing_ok=True)

        # Also inspect target-domain-specific sub-suite accuracy directly from score_single
        pred_map_dom = {it["id"]: scr_rows[it["id"]]["text"] for it in pack if it["domain"] == dom and it["id"] in scr_rows}
        virg_map_dom = {it["id"]: virgin_rows[it["id"]]["text"] for it in pack if it["domain"] == dom}
        pack_dom = [it for it in pack if it["domain"] == dom]
        sub_lora = sg.score_single(pack_dom, pred_map_dom)
        sub_virg = sg.score_single(pack_dom, virg_map_dom)

        esc_stats = s_vs_v["writing_auto"]
        bmv2_ids = [it["id"] for it in pack if it["domain"] == dom and it["suite"] == "benchmark_v2"]
        bmv2_texts = [scr_rows[iid]["text"] for iid in bmv2_ids if iid in scr_rows]
        bmv2_stats = compute_text_stats(bmv2_texts)

        if dom in ("CIENCIA", "LEGAL", "LONGEVIDAD"):
            lora_dom_qa = float(s_vs_v["by_domain_macro_qa"][dom])
            virg_dom_qa = float(s_vs_v["ref"]["by_domain_macro_qa"][dom])
            paired_d = s_vs_v["paired"]["by_domain_paired"][dom.lower()]
            delta_dom = round(lora_dom_qa - virg_dom_qa, 3)

            cond_beats_virgin = lora_dom_qa > virg_dom_qa
            cond_loops_esc = int(esc_stats["loops_gt_02"]) == 0
            cond_loops_bmv2 = int(bmv2_stats["loops_gt_02"]) == 0
            cond_medmcqa = True
            med_delta = None
            med_mcnemar_p = None
            if dom == "LONGEVIDAD":
                med_lora = float(sub_lora["suites_pct"]["medmcqa"])
                med_virg = float(sub_virg["suites_pct"]["medmcqa"])
                med_delta = round(med_lora - med_virg, 2)
                cond_medmcqa = med_delta >= -2.0
                med_mcnemar_p = float(s_vs_v["paired"]["mcnemar"]["medmcqa"]["p"])

            passed = cond_beats_virgin and cond_loops_esc and cond_loops_bmv2 and cond_medmcqa
            routing[dom] = f"lora_{dom.lower()}" if passed else "base"
            screening_report["candidates"][dom] = {
                "activated": passed,
                "routed_to": routing[dom],
                "dom_macro_qa_lora": lora_dom_qa,
                "dom_macro_qa_virgin": virg_dom_qa,
                "delta_pp": delta_dom,
                "ci95": [round(paired_d["ci_low"], 3), round(paired_d["ci_high"], 3)],
                "dom_subsuites_lora": sub_lora["suites_pct"],
                "dom_subsuites_virgin": sub_virg["suites_pct"],
                "medmcqa_delta_pp": med_delta,
                "medmcqa_mcnemar_p": med_mcnemar_p,
                "escritura_auto": esc_stats,
                "benchmark_v2_text": bmv2_stats,
                "virgin_benchmark_v2_text": virgin_texts_by_dom_bmv2[dom],
            }
        else:
            # ESCRITURA, NUTRICION, DEPORTE: pending LLM judge on benchmark_v2; gate purely on non-degradation/cleanliness
            cot_headers_n = sum(1 for txt in bmv2_texts + [scr_rows[i]["text"] for i in virgin_esc_ids if i in scr_rows] if has_cot_or_exam_header(txt)) if dom == "ESCRITURA" else 0
            cond_esc_loops = int(esc_stats["loops_gt_02"]) == 0 and float(esc_stats["repetition_rate_4_max"]) <= 0.05
            cond_bmv2_loops = int(bmv2_stats["loops_gt_02"]) == 0 and float(bmv2_stats["rep_4_max"] or 0.0) <= 0.05
            cond_d1_healthy = float(esc_stats["distinct_1"]) >= 0.90 * float(virgin_esc_stats["distinct_1"])
            cond_d2_healthy = float(esc_stats["distinct_2"]) >= 0.90 * float(virgin_esc_stats["distinct_2"])
            cond_no_cot = (cot_headers_n == 0)
            passed = cond_esc_loops and cond_bmv2_loops and cond_d1_healthy and cond_d2_healthy and cond_no_cot
            routing[dom] = f"lora_{dom.lower()}" if passed else "base"
            screening_report["candidates"][dom] = {
                "activated": passed,
                "routed_to": routing[dom],
                "pending_judge_benchmark_v2": True,
                "checks": {
                    "escritura_clean_le_0_05": cond_esc_loops,
                    "benchmark_v2_clean_le_0_05": cond_bmv2_loops,
                    "distinct_1_ge_90pct_virgin": cond_d1_healthy,
                    "distinct_2_ge_90pct_virgin": cond_d2_healthy,
                    "no_cot_headers_if_escritura": cond_no_cot,
                },
                "escritura_auto": esc_stats,
                "virgin_escritura_auto": virgin_esc_stats,
                "benchmark_v2_text": bmv2_stats,
                "virgin_benchmark_v2_text": virgin_texts_by_dom_bmv2[dom],
            }

    screening_report["final_routing_v2"] = routing
    (ART / "b4_routing_v2.json").write_text(json.dumps(routing, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (ART / "b4_gating_decision.json").write_text(
        json.dumps(screening_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(screening_report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
