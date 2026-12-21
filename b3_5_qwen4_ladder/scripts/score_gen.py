#!/usr/bin/env python3
"""Scorer local (0 EUR) del carril generativo (B3.5 PLAN §2 y eval/ESCRITURA_PROTOCOL.md).

Evalua un JSONL de salidas de `gen_eval.py` frente a `data/gen_pack.jsonl`:
  - mc (headqa_es, medmcqa, mmlu_prox_es): extraccion de letra A..J.
  - numeric (finqa): extraccion numerica con tolerancia relativa <= 1 %.
  - code_humaneval / code_mbpp: ejecucion en subproceso aislado con timeout (sin red).
  - benchmark_v2 (open): rubrica (core / must_not) via --judge-file o --judge-workers-ai; si no hay juez, queda pendiente.
  - escritura (writing): distinct-1/2 y repeticion de 4-gramas (ladder.text_metrics) + juez ciego pareado en ambos ordenes.
  - Comparacion pareada (--compare-to): McNemar por suite y bootstrap pareado estratificado (10.000 remuestreos, IC95).

  python scripts/score_gen.py --pack data/gen_pack.jsonl --pred artifacts/gen_1b.jsonl --out artifacts/score_1b.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

import numpy as np

import _path  # noqa: F401
from ladder import paired_stats, text_metrics

WORKERS_AI_MODEL = "@cf/openai/gpt-oss-120b"
MACRO_SUITES = ("headqa_es", "medmcqa", "finqa", "humaneval", "mbpp", "mmlu_prox_es", "benchmark_v2")


def strip_think(text: str) -> str:
    if "</think>" in text:
        return text.split("</think>", 1)[1].strip()
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


def extract_mc_letter(text: str, n_options: int = 10) -> str | None:
    s = strip_think(text).strip()
    if not s:
        return None
    valid = "ABCDEFGHIJ"[:n_options]
    m = re.match(rf"^\s*\**([{valid}])\**(?:\s*[\)\.\:]|\s*$)", s)
    if m:
        return m.group(1)
    for pat in (
        rf"(?:respuesta|answer|opci[oó]n|correcta?)\s*(?:es|is|:)?\s*\**([{valid}])\b",
        rf"\b([{valid}])\s*\)",
    ):
        ms = re.findall(pat, s, flags=re.I)
        if ms:
            cand = ms[-1].upper()
            if cand in valid:
                return cand
    lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
    if lines:
        m_last = re.search(rf"\b([{valid}])\b\.?\s*$", lines[-1])
        if m_last:
            return m_last.group(1)
    return None


def parse_number(raw: str) -> float | None:
    s = strip_think(raw).strip()
    if not s:
        return None
    lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
    tail = lines[-1] if lines else s
    for cand_str in (tail, s):
        m_paren = re.findall(r"\(\s*[-+]?[\d,]+(?:\.\d+)?\s*\)", cand_str)
        if m_paren and cand_str == tail:
            val = m_paren[-1].strip("() ").replace(",", "")
            try:
                v = float(val)
                return -abs(v) if v >= 0 else v
            except ValueError:
                pass
        nums = re.findall(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?", cand_str)
        if nums:
            tok = nums[-1].replace(",", "")
            is_pct = tok.endswith("%")
            tok = tok.rstrip("%")
            try:
                v = float(tok)
                return v / 100.0 if (is_pct and "%" not in raw and False) else v
            except ValueError:
                continue
    return None


def score_numeric(pred_text: str, gold_str: str, rel_tol: float = 0.01) -> bool:
    pred = parse_number(pred_text)
    if pred is None or not math.isfinite(pred):
        return False
    g_raw = str(gold_str).strip()
    is_g_pct = g_raw.endswith("%")
    g_val = parse_number(g_raw)
    if g_val is None or not math.isfinite(g_val):
        return False
    cands = [pred]
    if "%" in strip_think(pred_text) and not is_g_pct and abs(g_val) <= 1.0:
        cands.append(pred / 100.0)
    elif is_g_pct and "%" not in strip_think(pred_text):
        cands.append(pred * 100.0)
    return any(abs(c - g_val) <= rel_tol * max(abs(g_val), 1e-12) for c in cands)


def extract_python_code(text: str) -> str:
    s = strip_think(text)
    m = re.findall(r"```(?:python)?\s*\n(.*?)```", s, flags=re.S | re.I)
    if m:
        return m[-1].strip()
    return s.strip()


def run_python_code(script: str, timeout_s: float = 5.0) -> tuple[bool, str]:
    with tempfile.TemporaryDirectory() as td:
        fp = Path(td) / "sol.py"
        fp.write_text(script, encoding="utf-8")
        env = {"PATH": os.environ.get("PATH", ""), "PYTHONDONTWRITEBYTECODE": "1", "PYTHONIOENCODING": "utf-8"}
        try:
            r = subprocess.run([sys.executable, "-I", str(fp)], cwd=td, env=env, capture_output=True,
                               text=True, timeout=timeout_s, encoding="utf-8", errors="replace")
            return r.returncode == 0, (r.stderr or r.stdout)[-300:]
        except subprocess.TimeoutExpired:
            return False, "timeout"


def score_code_item(item: dict, pred_text: str, timeout_s: float = 5.0) -> bool:
    code = extract_python_code(pred_text)
    if not code:
        return False
    ex = item.get("extra", {})
    if item["kind"] == "code_humaneval":
        ep = ex["entry_point"]
        if f"def {ep}" in code:
            imports = "\n".join(ln for ln in ex["prompt"].splitlines() if ln.startswith(("import ", "from ")))
            prog = f"{imports}\n\n{code}\n\n{ex['test']}\ncheck({ep})\n"
        else:
            prog = f"{ex['prompt']}{code}\n\n{ex['test']}\ncheck({ep})\n"
    elif item["kind"] == "code_mbpp":
        imps = "\n".join(ex.get("imports", []))
        tests = "\n".join(ex.get("tests", []))
        prog = f"{imps}\n\n{code}\n\n{tests}\n"
    else:
        raise ValueError(f"kind inesperado {item['kind']}")
    ok, _ = run_python_code(prog, timeout_s=timeout_s)
    return ok


def workers_ai_chat(messages: list[dict], account_id: str, api_token: str, model: str = WORKERS_AI_MODEL) -> str:
    url = f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/{model}"
    body = json.dumps({"messages": messages, "temperature": 0.0, "max_tokens": 256}).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Authorization": f"Bearer {api_token}", "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["result"]["response"]


def blind_pair_verdict(verdict_ab: str, verdict_ba: str) -> str:
    """Consolida dos ordenes (A/B y B/A): gana A, gana B o empate si discrepan."""
    va = verdict_ab.strip().upper()[:1]
    vb = verdict_ba.strip().upper()[:1]
    if va == "A" and vb == "B":
        return "A"
    if va == "B" and vb == "A":
        return "B"
    return "tie"


def score_single(
    pack_items: list[dict],
    pred_by_id: dict[str, str],
    code_timeout: float = 5.0,
    judge_open: dict[str, bool] | None = None,
) -> dict:
    by_suite_vec: dict[str, list[float]] = {}
    by_domain_vec: dict[str, dict[str, list[float]]] = {}
    writing_texts: list[str] = []
    missing_ids: list[str] = []

    for it in pack_items:
        iid = it["id"]
        suite = it["suite"]
        kind = it["kind"]
        dom = it["domain"]
        if iid not in pred_by_id:
            missing_ids.append(iid)
            continue
        txt = pred_by_id[iid]
        if kind == "writing":
            writing_texts.append(txt)
            continue
        if kind == "open":
            if judge_open is None or iid not in judge_open:
                continue
            ok = float(bool(judge_open[iid]))
        elif kind == "mc":
            n_opt = int(it.get("extra", {}).get("n_options", 10))
            pred = extract_mc_letter(txt, n_opt)
            ok = float(pred == str(it["gold"]).strip().upper())
        elif kind == "numeric":
            ok = float(score_numeric(txt, str(it["gold"])))
        elif kind in ("code_humaneval", "code_mbpp"):
            ok = float(score_code_item(it, txt, timeout_s=code_timeout))
        else:
            raise ValueError(f"kind desconocido: {kind}")
        by_suite_vec.setdefault(suite, []).append(ok)
        by_domain_vec.setdefault(dom, {}).setdefault(suite, []).append(ok)

    suites_np = {s: np.asarray(v, dtype=np.float64) for s, v in by_suite_vec.items()}
    suites_pct = {s: round(100.0 * float(arr.mean()), 2) for s, arr in sorted(suites_np.items())}
    macro_scores = {s: suites_np[s] for s in MACRO_SUITES if s in suites_np}
    macro_val = round(paired_stats.macro(macro_scores), 3) if macro_scores else None
    dom_macros = {
        d: round(paired_stats.macro({s: np.asarray(v, dtype=np.float64) for s, v in sv.items()}), 3)
        for d, sv in sorted(by_domain_vec.items())
    }
    rep_rates = [text_metrics.repetition_rate(t, 4) for t in writing_texts]
    writing_auto = {
        "n": len(writing_texts),
        "distinct_1": round(text_metrics.distinct_n(writing_texts, 1), 4),
        "distinct_2": round(text_metrics.distinct_n(writing_texts, 2), 4),
        "repetition_rate_4_mean": round(float(np.mean(rep_rates)), 4) if rep_rates else None,
        "repetition_rate_4_max": round(float(np.max(rep_rates)), 4) if rep_rates else None,
        "loops_gt_02": sum(r > 0.2 for r in rep_rates),
    }
    return {
        "items_in_pack": len(pack_items),
        "missing_predictions": len(missing_ids),
        "suites_pct": suites_pct,
        "suites_n": {s: int(arr.size) for s, arr in sorted(suites_np.items())},
        "macro_qa": macro_val,
        "macro_qa_suites": sorted(macro_scores),
        "benchmark_v2_pending_judge": "benchmark_v2" not in suites_np,
        "by_domain_macro_qa": dom_macros,
        "writing_auto": writing_auto,
        "_vectors": suites_np,
        "_domain_vectors": {d: {s: np.asarray(v, dtype=np.float64) for s, v in sv.items()} for d, sv in by_domain_vec.items()},
    }


def compare_paired(a_res: dict, b_res: dict, resamples: int = 10_000, seed: int = 1234) -> dict:
    va, vb = a_res["_vectors"], b_res["_vectors"]
    common = [s for s in MACRO_SUITES if s in va and s in vb]
    if not common:
        return {}
    mcnemar = {s: paired_stats.mcnemar_exact(va[s], vb[s]) for s in common}
    boot = paired_stats.paired_bootstrap_macro({s: va[s] for s in common}, {s: vb[s] for s in common},
                                               resamples=resamples, seed=seed)
    by_dom = {}
    da, db = a_res["_domain_vectors"], b_res["_domain_vectors"]
    for d in sorted(set(da) & set(db)):
        cd = sorted(set(da[d]) & set(db[d]))
        if cd:
            by_dom[d.lower()] = paired_stats.paired_bootstrap_macro({s: da[d][s] for s in cd},
                                                                    {s: db[d][s] for s in cd},
                                                                    resamples=resamples, seed=seed)
    return {"suites_compared": common, "mcnemar": mcnemar, "macro_qa_paired": boot, "by_domain_paired": by_dom}


def load_jsonl_preds(path: Path) -> dict[str, str]:
    out = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                out[r["id"]] = r["text"]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", type=Path, required=True)
    ap.add_argument("--pred", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--compare-to", type=Path, default=None)
    ap.add_argument("--judge-file", type=Path, default=None, help="JSON opcional {benchmark_v2: {id: bool}, escritura: {id: {ab, ba}}}")
    ap.add_argument("--code-timeout", type=float, default=5.0)
    ap.add_argument("--resamples", type=int, default=10_000)
    ap.add_argument("--rung", default="1b")
    ap.add_argument("--ref-rung", default="0")
    ap.add_argument("--measurements", type=Path, default=None)
    a = ap.parse_args()

    pack = [json.loads(x) for x in a.pack.read_text(encoding="utf-8").splitlines() if x.strip()]
    judge = json.loads(a.judge_file.read_text(encoding="utf-8")) if a.judge_file and a.judge_file.is_file() else {}
    res_a = score_single(pack, load_jsonl_preds(a.pred), code_timeout=a.code_timeout, judge_open=judge.get("benchmark_v2"))

    out = {k: v for k, v in res_a.items() if not k.startswith("_")}
    if a.compare_to:
        res_b = score_single(pack, load_jsonl_preds(a.compare_to), code_timeout=a.code_timeout, judge_open=judge.get("benchmark_v2"))
        out["ref"] = {k: v for k, v in res_b.items() if not k.startswith("_")}
        out["paired"] = compare_paired(res_a, res_b, resamples=a.resamples)
        if "escritura" in judge:
            wins = [
                {"A": 1.0, "B": 0.0, "tie": 0.5}[blind_pair_verdict(v["ab"], v["ba"])]
                for v in judge["escritura"].values()
            ]
            if wins:
                arr = np.asarray(wins, dtype=np.float64)
                rng = np.random.default_rng(1234)
                idx = rng.integers(0, arr.size, size=(a.resamples, arr.size))
                boot = 100.0 * arr[idx].mean(axis=1)
                lo, hi = np.quantile(boot, [0.025, 0.975])
                out["writing_paired"] = {"n": int(arr.size), "win_rate_pct": round(100.0 * float(arr.mean()), 2),
                                         "ci95_low": round(float(lo), 2), "ci95_high": round(float(hi), 2)}

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    if a.measurements:
        meas = json.loads(a.measurements.read_text(encoding="utf-8")) if a.measurements.is_file() else {}
        if out.get("macro_qa") is not None:
            meas[f"macro_qa.{a.rung}"] = out["macro_qa"]
        if out["writing_auto"].get("loops_gt_02") is not None:
            meas[f"loops.{a.rung}"] = float(out["writing_auto"]["loops_gt_02"])
        if "paired" in out and out["paired"].get("macro_qa_paired"):
            p = out["paired"]["macro_qa_paired"]
            meas[f"macro_qa.delta.{a.rung}-{a.ref_rung}"] = round(p["delta"], 3)
            meas[f"macro_qa.ci95_low.{a.rung}-{a.ref_rung}"] = round(p["ci_low"], 3)
            meas[f"macro_qa.ci95_high.{a.rung}-{a.ref_rung}"] = round(p["ci_high"], 3)
            for dom, dp in out["paired"].get("by_domain_paired", {}).items():
                meas[f"macro_qa_d.delta.{a.rung}-{a.ref_rung}.{dom}"] = round(dp["delta"], 3)
                meas[f"macro_qa_d.ci95_low.{a.rung}-{a.ref_rung}.{dom}"] = round(dp["ci_low"], 3)
        a.measurements.write_text(json.dumps(dict(sorted(meas.items())), indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: out[k] for k in ("suites_pct", "macro_qa", "benchmark_v2_pending_judge", "writing_auto")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
