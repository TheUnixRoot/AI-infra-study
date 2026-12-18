#!/usr/bin/env python3
"""Score Block 4B live composite B1-gated-v2 & B1-domain-v2 runs via read-only score_gen.py."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(r"d:\qwen\AI-infra-study")
B35 = ROOT / "b3_5_qwen4_ladder"
B35_ART = B35 / "artifacts"
B35_DATA = B35 / "data"
SCORE_GEN = B35 / "scripts" / "score_gen.py"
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
    res = subprocess.run(cmd, cwd=str(B35), capture_output=True, text=True, check=True)
    if res.stdout.strip():
        print(f"[{out.name}] {res.stdout.strip()}")
    return json.loads(out.read_text(encoding="utf-8"))


def build_pilot_gated_ref(out_path: Path) -> Path:
    virg = {r["id"]: r for r in (json.loads(x) for x in (ART / "gen_b_virgin.jsonl").read_text(encoding="utf-8").splitlines() if x.strip())}
    pilot = {r["id"]: r for r in (json.loads(x) for x in (ART / "gen_b1_pilot.jsonl").read_text(encoding="utf-8").splitlines() if x.strip())}
    pack = [json.loads(x) for x in (B35_DATA / "gen_pack.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    with out_path.open("w", encoding="utf-8", newline="\n") as fh:
        for it in pack:
            iid = it["id"]
            row = pilot[iid] if (it["domain"] == "FINANZAS" and iid in pilot) else virg[iid]
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return out_path


def main() -> int:
    pred_strict = ART / "gen_b1_gated_v2.jsonl"
    pred_domain = ART / "gen_b1_domain_v2.jsonl"
    pred_virgin = ART / "gen_b_virgin.jsonl"
    pred_0 = B35_ART / "gen_0.jsonl"
    pred_1b = B35_ART / "gen_1b.jsonl"
    tmp_pilot = build_pilot_gated_ref(ART / "_tmp_b1_gated_pilot.jsonl")

    try:
        assert pred_strict.is_file(), f"Missing {pred_strict}"
        run_score(pred_strict, pred_0 if pred_0.is_file() else None, ART / "score_b1_gated_v2_vs_0.json")
        run_score(pred_strict, pred_1b if pred_1b.is_file() else None, ART / "score_b1_gated_v2_vs_1b.json")
        run_score(pred_strict, pred_virgin, ART / "score_b1_gated_v2_vs_virgin.json")
        run_score(pred_strict, tmp_pilot, ART / "score_b1_gated_v2_vs_pilot.json")

        if pred_domain.is_file():
            run_score(pred_domain, pred_0 if pred_0.is_file() else None, ART / "score_b1_domain_v2_vs_0.json")
            run_score(pred_domain, pred_1b if pred_1b.is_file() else None, ART / "score_b1_domain_v2_vs_1b.json")
            run_score(pred_domain, pred_virgin, ART / "score_b1_domain_v2_vs_virgin.json")
            run_score(pred_domain, tmp_pilot, ART / "score_b1_domain_v2_vs_pilot.json")
            run_score(pred_domain, pred_strict, ART / "score_b1_domain_v2_vs_strict.json")
    finally:
        tmp_pilot.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
