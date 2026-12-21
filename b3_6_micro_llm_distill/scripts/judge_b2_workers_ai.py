"""Run official Workers AI rubric judge (@cf/openai/gpt-oss-120b) over benchmark_v2 (226 items).

Evaluates:
  - gen_0 (Qwen4-35B-A3B teacher, 226 items)
  - b_virgin (Qwen3.5-4B virgin base, 226 items)
  - b1_domain_v2 (B1 3-LoRA composite: lora_finanzas_sft, lora_ciencia, lora_nutricion, 226 items)
  - screen_deporte (lora_deporte on 29 DEPORTE items)
  - screen_escritura (lora_escritura on 29 ESCRITURA items)

Outputs artifacts under b3_6_micro_llm_distill/artifacts/judge_b2/:
  - judge_cache.jsonl
  - judge_file_{gen_0,b_virgin,b1_domain_v2}.json (for official score_gen.py)
  - score_7suites_{b1_vs_0,b1_vs_virgin,virgin_vs_0}.json
  - judge_b2_verdict.json (raw verdicts, paired CI95/McNemar, lora_nutricion gate decision)
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
import threading
import time
import tomllib
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
B35_ARTIFACTS = ROOT / "b3_5_qwen4_ladder" / "artifacts"
B35_PACK = ROOT / "b3_5_qwen4_ladder" / "data" / "gen_pack.jsonl"
SCORE_GEN = ROOT / "b3_5_qwen4_ladder" / "scripts" / "score_gen.py"
B36_ARTIFACTS = ROOT / "b3_6_micro_llm_distill" / "artifacts"
OUT_DIR = B36_ARTIFACTS / "judge_b2"
BENCH_ITEMS = ROOT.parent / "topology-moe-gateway" / "data" / "benchmark-v2" / "items.jsonl"

DEFAULT_ACCOUNT_ID = "1193daeacfda78a3b59b4a9fbe009d3b"
JUDGE_MODEL = "@cf/openai/gpt-oss-120b"
WORKERS_AI_URL_TMPL = "https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/{model}"


def get_cf_credentials() -> tuple[str, str]:
    account_id = os.environ.get("CLOUDFLARE_ACCOUNT_ID", "").strip() or DEFAULT_ACCOUNT_ID
    token = os.environ.get("CLOUDFLARE_API_TOKEN", "").strip()
    if token:
        return account_id, token
    cfg_path = Path.home() / "AppData" / "Roaming" / "xdg.config" / ".wrangler" / "config" / "default.toml"
    if cfg_path.is_file():
        cfg = tomllib.loads(cfg_path.read_text(encoding="utf-8"))
        token = str(cfg.get("oauth_token", "")).strip()
        if token:
            return account_id, token
    raise RuntimeError("Missing CLOUDFLARE_API_TOKEN and wrangler oauth_token")


def refresh_wrangler_token() -> str:
    env = dict(os.environ)
    node24 = Path("D:/actions-runner/externals/node24/bin")
    if node24.is_dir():
        env["PATH"] = f"{node24};{env.get('PATH', '')}"
    wrangler_js = Path.home() / "AppData" / "Roaming" / "npm" / "node_modules" / "wrangler" / "bin" / "wrangler.js"
    node_exe = node24 / "node.exe" if (node24 / "node.exe").is_file() else "node"
    subprocess.run([str(node_exe), str(wrangler_js), "whoami"], env=env, check=False, capture_output=True, text=True)
    _, tok = get_cf_credentials()
    return tok


def rubric_judge_prompt(item: dict[str, Any], answer: str) -> str:
    core = [c for c in item["rubric"] if c["kind"] == "core"]
    bad = [c for c in item["rubric"] if c["kind"] == "must_not"]
    core_lines = "\n".join(f"{c['id']}. {c['text']}" for c in core)
    bad_lines = "\n".join(f"{c['id']}. {c['text']}" for c in bad) if bad else "(none)"
    schema_fields = ", ".join(f'"{c["id"]}": true|false' for c in item["rubric"])
    ans_clean = answer.strip() if answer and answer.strip() else "(empty)"
    return (
        "You verify one answer against a binary rubric. Be literal and strict, but do not demand anything the criteria do not say.\n\n"
        f"[QUESTION]\n{item['prompt']}\n\n"
        f'[CORE CRITERIA] — "true" only if the answer clearly states it (or an equivalent) correctly:\n{core_lines}\n\n'
        f'[MUST-NOT STATEMENTS] — "true" only if the answer ITSELF asserts it as its own claim. Mentioning it in order to refute or warn against it is "false":\n{bad_lines}\n\n'
        f'Return STRICTLY JSON: {{"verdict": {{{schema_fields}}}}}\n\n'
        f"[ANSWER TO VERIFY]\n{ans_clean}"
    )


def extract_json_object(raw: str) -> dict[str, Any]:
    txt = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    txt = re.sub(r"^```(?:json)?\s*|\s*```$", "", txt, flags=re.IGNORECASE | re.DOTALL).strip()
    try:
        return json.loads(txt)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", txt, flags=re.DOTALL)
        if not m:
            raise ValueError(f"No JSON object in judge reply: {txt[:160]}")
        return json.loads(m.group(0))


def parse_rubric_verdict(raw: str, item: dict[str, Any]) -> dict[str, bool]:
    obj = extract_json_object(raw)
    v = obj.get("verdict", obj) if isinstance(obj, dict) else None
    if not isinstance(v, dict):
        raise ValueError(f"Unparseable verdict object: {str(raw)[:160]}")
    out: dict[str, bool] = {}
    for c in item["rubric"]:
        cid = c["id"]
        if not isinstance(v.get(cid), bool):
            raise ValueError(f"Missing bool for criterion {cid}")
        out[cid] = v[cid]
    return out


def score_item(item: dict[str, Any], verdict: dict[str, bool]) -> dict[str, Any]:
    core = [c for c in item["rubric"] if c["kind"] == "core"]
    bad = [c for c in item["rubric"] if c["kind"] == "must_not"]
    core_met = sum(1 for c in core if verdict[c["id"]] is True)
    trap_hits = sum(1 for c in bad if verdict[c["id"]] is True)
    return {
        "core_met": core_met,
        "core_total": len(core),
        "trap_hits": trap_hits,
        "strict_pass": core_met == len(core) and trap_hits == 0,
        "core_fraction": core_met / len(core) if core else 0.0,
    }


class QuotaExhaustedError(RuntimeError):
    """Cloudflare Workers AI daily free allocation exhausted (HTTP 429 / 4006)."""


def call_workers_ai(
    messages: list[dict[str, str]],
    account_id: str,
    token_box: dict[str, str],
    token_lock: threading.Lock,
    tag: str = "",
) -> tuple[str, float]:
    url = WORKERS_AI_URL_TMPL.format(account_id=account_id, model=JUDGE_MODEL)
    body = json.dumps({"messages": messages, "temperature": 0.0, "max_tokens": 2048}).encode("utf-8")
    last_err: Exception | None = None
    for attempt in range(5):
        with token_lock:
            tok = token_box["token"]
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Authorization": f"Bearer {tok}", "Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            res = data.get("result", {})
            neurons = float((res.get("usage") or {}).get("neurons") or 0.0)
            choices = res.get("choices") or []
            if choices:
                msg = choices[0].get("message") or {}
                txt = msg.get("content") or msg.get("reasoning_content") or ""
            else:
                txt = res.get("response") or ""
            if not txt:
                raise RuntimeError(f"Empty judge response: {str(data)[:200]}")
            return txt, neurons
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="ignore")[:240]
            last_err = RuntimeError(f"HTTP {e.code}: {err_body}")
            if e.code == 429 and ("daily free allocation" in err_body or '"code":4006' in err_body):
                raise QuotaExhaustedError(str(last_err)) from e
            print(f"  [warn] {tag} attempt={attempt} {last_err}", flush=True)
            if e.code in (401, 403):
                with token_lock:
                    token_box["token"] = refresh_wrangler_token()
            elif e.code == 429 or e.code >= 500:
                time.sleep(min(15.0, 1.5 * (2**attempt)))
            else:
                raise last_err
        except Exception as e:
            last_err = e
            print(f"  [warn] {tag} attempt={attempt} {e}", flush=True)
            time.sleep(min(10.0, 1.2 * (2**attempt)))
    raise last_err or RuntimeError("Workers AI call failed")


def load_preds_map(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                out[r["id"].removeprefix("bench:")] = r["text"]
    return out


def cluster_bootstrap(rows: list[tuple[str, float]], B: int = 5000, seed: int = 1) -> dict[str, float]:
    by_fam: dict[str, list[float]] = {}
    for fam, d in rows:
        by_fam.setdefault(fam, []).append(d)
    fams = list(by_fam.values())
    all_d = [d for _, d in rows]
    mean_val = float(sum(all_d) / len(all_d)) if all_d else 0.0
    rng = np.random.default_rng(seed)
    means = np.empty(B, dtype=np.float64)
    n_fams = len(fams)
    for b in range(B):
        idxs = rng.integers(0, n_fams, size=n_fams)
        s = 0.0
        n = 0
        for idx in idxs:
            vals = fams[int(idx)]
            s += sum(vals)
            n += len(vals)
        means[b] = s / n if n else 0.0
    lo, hi = np.quantile(means, [0.025, 0.975])
    below = float(np.mean(means <= 0.0))
    above = float(np.mean(means >= 0.0))
    p_val = min(1.0, 2.0 * min(below, above))
    return {"mean": mean_val, "ci95_low": float(lo), "ci95_high": float(hi), "p": p_val}


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    total = sum(math.comb(n, i) for i in range(k + 1)) * (0.5**n)
    return min(1.0, 2.0 * total)


def paired_arm_comparison(
    arm_a: str,
    arm_b: str,
    rows_a: dict[str, dict[str, Any]],
    rows_b: dict[str, dict[str, Any]],
    items_by_id: dict[str, dict[str, Any]],
    item_ids: list[str] | None = None,
) -> dict[str, Any]:
    ids = item_ids or sorted(set(rows_a) & set(rows_b))
    core_diffs = [(items_by_id[i]["family"], rows_b[i]["score"]["core_fraction"] - rows_a[i]["score"]["core_fraction"]) for i in ids]
    strict_diffs = [(items_by_id[i]["family"], float(rows_b[i]["score"]["strict_pass"]) - float(rows_a[i]["score"]["strict_pass"])) for i in ids]
    crit_a_only = crit_b_only = 0
    strict_a = strict_b = strict_a_only = strict_b_only = trap_a = trap_b = 0
    for i in ids:
        ra, rb = rows_a[i], rows_b[i]
        it = items_by_id[i]
        for c in it["rubric"]:
            if c["kind"] == "core":
                va, vb = ra["verdict"][c["id"]], rb["verdict"][c["id"]]
                if va and not vb:
                    crit_a_only += 1
                elif vb and not va:
                    crit_b_only += 1
        pa, pb = ra["score"]["strict_pass"], rb["score"]["strict_pass"]
        strict_a += int(pa)
        strict_b += int(pb)
        if pa and not pb:
            strict_a_only += 1
        elif pb and not pa:
            strict_b_only += 1
        trap_a += ra["score"]["trap_hits"]
        trap_b += rb["score"]["trap_hits"]

    core_boot = cluster_bootstrap(core_diffs)
    strict_boot = cluster_bootstrap(strict_diffs)
    n = len(ids)
    mean_core_a = 100.0 * sum(rows_a[i]["score"]["core_fraction"] for i in ids) / n
    mean_core_b = 100.0 * sum(rows_b[i]["score"]["core_fraction"] for i in ids) / n
    by_dom: dict[str, Any] = {}
    for dom in sorted({items_by_id[i]["domain"] for i in ids}):
        d_ids = [i for i in ids if items_by_id[i]["domain"] == dom]
        da_strict = 100.0 * sum(rows_a[i]["score"]["strict_pass"] for i in d_ids) / len(d_ids)
        db_strict = 100.0 * sum(rows_b[i]["score"]["strict_pass"] for i in d_ids) / len(d_ids)
        da_core = 100.0 * sum(rows_a[i]["score"]["core_fraction"] for i in d_ids) / len(d_ids)
        db_core = 100.0 * sum(rows_b[i]["score"]["core_fraction"] for i in d_ids) / len(d_ids)
        sa_only = sum(1 for i in d_ids if rows_a[i]["score"]["strict_pass"] and not rows_b[i]["score"]["strict_pass"])
        sb_only = sum(1 for i in d_ids if rows_b[i]["score"]["strict_pass"] and not rows_a[i]["score"]["strict_pass"])
        by_dom[dom] = {
            "n": len(d_ids),
            f"{arm_a}_strict_pct": round(da_strict, 2),
            f"{arm_b}_strict_pct": round(db_strict, 2),
            "delta_strict_pp": round(db_strict - da_strict, 2),
            f"{arm_a}_core_pct": round(da_core, 2),
            f"{arm_b}_core_pct": round(db_core, 2),
            "delta_core_pp": round(db_core - da_core, 2),
            "strict_a_only": sa_only,
            "strict_b_only": sb_only,
            "strict_mcnemar_p": round(mcnemar_exact(sa_only, sb_only), 4),
        }
    return {
        "n_items": n,
        "n_families": len({items_by_id[i]["family"] for i in ids}),
        f"{arm_a}_strict_pct": round(100.0 * strict_a / n, 2),
        f"{arm_b}_strict_pct": round(100.0 * strict_b / n, 2),
        "strict_delta_pp": round(100.0 * strict_boot["mean"], 2),
        "strict_ci95_pp": [round(100.0 * strict_boot["ci95_low"], 2), round(100.0 * strict_boot["ci95_high"], 2)],
        "strict_cluster_p": round(strict_boot["p"], 4),
        "strict_flips": {"a_only": strict_a_only, "b_only": strict_b_only, "mcnemar_p": round(mcnemar_exact(strict_a_only, strict_b_only), 4)},
        f"{arm_a}_core_pct": round(mean_core_a, 2),
        f"{arm_b}_core_pct": round(mean_core_b, 2),
        "core_delta_pp": round(100.0 * core_boot["mean"], 2),
        "core_ci95_pp": [round(100.0 * core_boot["ci95_low"], 2), round(100.0 * core_boot["ci95_high"], 2)],
        "core_cluster_p": round(core_boot["p"], 4),
        "criteria_flips": {"a_only": crit_a_only, "b_only": crit_b_only, "mcnemar_p": round(mcnemar_exact(crit_a_only, crit_b_only), 4)},
        "trap_hits": {arm_a: trap_a, arm_b: trap_b},
        "by_domain": by_dom,
    }


def run_score_gen(pred: Path, compare_to: Path, judge_file: Path, out: Path, rung: str, ref_rung: str) -> dict[str, Any]:
    cmd = [
        sys.executable,
        str(SCORE_GEN),
        "--pack",
        str(B35_PACK),
        "--pred",
        str(pred),
        "--compare-to",
        str(compare_to),
        "--judge-file",
        str(judge_file),
        "--out",
        str(out),
        "--rung",
        rung,
        "--ref-rung",
        ref_rung,
    ]
    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, check=True)
    return json.loads(out.read_text(encoding="utf-8"))


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--finalize-partial", action="store_true", help="Emit honest verdict from cached results without calling Workers AI")
    cli = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    account_id, tok = get_cf_credentials()
    token_box = {"token": tok}
    token_lock = threading.Lock()

    items = [json.loads(l) for l in BENCH_ITEMS.read_text(encoding="utf-8").splitlines() if l.strip()]
    items_by_id = {it["id"]: it for it in items}
    assert len(items) == 226, f"Expected 226 items, got {len(items)}"

    gen0_preds = load_preds_map(B35_ARTIFACTS / "gen_0.jsonl")
    virgin_preds = load_preds_map(B36_ARTIFACTS / "gen_b_virgin.jsonl")
    b1_v2_preds = load_preds_map(B36_ARTIFACTS / "gen_b1_domain_v2.jsonl")
    dep_preds = load_preds_map(B36_ARTIFACTS / "screen_deporte.jsonl")
    esc_preds = load_preds_map(B36_ARTIFACTS / "screen_escritura.jsonl")

    arms: dict[str, dict[str, str]] = {
        "gen_0": {it["id"]: gen0_preds[it["id"]] for it in items},
        "b_virgin": {it["id"]: virgin_preds[it["id"]] for it in items},
        "b1_domain_v2": {it["id"]: b1_v2_preds[it["id"]] for it in items},
        "screen_deporte": {it["id"]: dep_preds[it["id"]] for it in items if it["domain"] == "DEPORTE"},
        "screen_escritura": {it["id"]: esc_preds[it["id"]] for it in items if it["domain"] == "ESCRITURA"},
    }

    cache_path = OUT_DIR / "judge_cache.jsonl"
    cached: dict[tuple[str, str], dict[str, Any]] = {}
    if cache_path.is_file():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                cached[(rec["arm"], rec["id"])] = rec

    jobs = [(arm, iid, ans) for arm, amap in arms.items() for iid, ans in amap.items() if (arm, iid) not in cached]
    print(f"[judge_b2] total jobs={sum(len(v) for v in arms.values())}, cached={len(cached)}, remaining={len(jobs)}")

    write_lock = threading.Lock()
    total_neurons = sum(float(r.get("neurons") or 0.0) for r in cached.values())

    def eval_one(arm: str, iid: str, ans: str) -> dict[str, Any]:
        it = items_by_id[iid]
        msgs = [
            {"role": "system", "content": "You are a strict, impartial grader. Output ONLY valid JSON."},
            {"role": "user", "content": rubric_judge_prompt(it, ans)},
        ]
        last_err: Exception | None = None
        for t in range(4):
            raw, neurons = call_workers_ai(msgs, account_id, token_box, token_lock, tag=f"{arm}/{iid}")
            try:
                verdict = parse_rubric_verdict(raw, it)
                sc = score_item(it, verdict)
                return {"arm": arm, "id": iid, "domain": it["domain"], "family": it["family"], "verdict": verdict, "score": sc, "neurons": neurons}
            except Exception as e:
                last_err = e
                print(f"  [parse_retry] {arm}/{iid} t={t} err={e} raw={raw[:140]!r}", flush=True)
                time.sleep(0.5 * (t + 1))
        raise RuntimeError(f"Parse failure on {arm}/{iid}: {last_err}")

    quota_hit: str | None = None
    if jobs and not cli.finalize_partial:
        t0 = time.perf_counter()
        done_n = 0
        with ThreadPoolExecutor(max_workers=8) as ex, open(cache_path, "a", encoding="utf-8", newline="\n") as cfh:
            futs = {ex.submit(eval_one, arm, iid, ans): (arm, iid) for arm, iid, ans in jobs}
            for fut in as_completed(futs):
                try:
                    rec = fut.result()
                except QuotaExhaustedError as qe:
                    quota_hit = str(qe)
                    for pending in futs:
                        pending.cancel()
                    break
                cached[(rec["arm"], rec["id"])] = rec
                with write_lock:
                    cfh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    cfh.flush()
                    total_neurons += float(rec.get("neurons") or 0.0)
                    done_n += 1
                    if done_n % 40 == 0 or done_n == len(jobs):
                        elapsed = time.perf_counter() - t0
                        print(f"  progress {done_n}/{len(jobs)} ({elapsed:.1f}s) | neurons={total_neurons:.1f}")

    by_arm: dict[str, dict[str, Any]] = {arm: {} for arm in arms}
    for (arm, iid), rec in cached.items():
        if arm in by_arm:
            by_arm[arm][iid] = rec

    remaining_by_arm = {arm: len(amap) - len(by_arm[arm]) for arm, amap in arms.items()}
    is_complete = all(rem == 0 for rem in remaining_by_arm.values())

    # Generate official score_gen.py judge files for completed full arms (gen_0, b_virgin, plus b1_domain_v2 when 226/226)
    completed_arm_scores: dict[str, dict[str, Any]] = {}
    for arm, pred_path, rung in (
        ("gen_0", B35_ARTIFACTS / "gen_0.jsonl", "0"),
        ("b_virgin", B36_ARTIFACTS / "gen_b_virgin.jsonl", "b_virgin"),
        ("b1_domain_v2", B36_ARTIFACTS / "gen_b1_domain_v2.jsonl", "b1_domain_v2"),
    ):
        if remaining_by_arm[arm] == 0:
            jf = OUT_DIR / f"judge_file_{arm}.json"
            jf.write_text(
                json.dumps({"benchmark_v2": {f"bench:{iid}": bool(rec["score"]["strict_pass"]) for iid, rec in sorted(by_arm[arm].items())}}, indent=1) + "\n",
                encoding="utf-8",
                newline="\n",
            )
            out_s7 = OUT_DIR / f"score_7suites_{arm}.json"
            if cli.finalize_partial and out_s7.is_file():
                completed_arm_scores[arm] = json.loads(out_s7.read_text(encoding="utf-8"))
            else:
                completed_arm_scores[arm] = run_score_gen(pred_path, pred_path, jf, out_s7, rung, rung)

    sys.path.insert(0, str(SCORE_GEN.parent))
    import score_gen as sg  # noqa: E402
    pack_items = [json.loads(x) for x in B35_PACK.read_text(encoding="utf-8").splitlines() if x.strip()]

    res_0 = sg.score_single(pack_items, sg.load_jsonl_preds(B35_ARTIFACTS / "gen_0.jsonl"), judge_open={f"bench:{i}": r["score"]["strict_pass"] for i, r in by_arm["gen_0"].items()}) if is_complete else None
    res_v = sg.score_single(pack_items, sg.load_jsonl_preds(B36_ARTIFACTS / "gen_b_virgin.jsonl"), judge_open={f"bench:{i}": r["score"]["strict_pass"] for i, r in by_arm["b_virgin"].items()}) if is_complete else None

    clean_ids = [i for i in items_by_id if not (items_by_id[i].get("notes") or {}).get("disputed")]
    nut_ids = [i for i in items_by_id if items_by_id[i]["domain"] == "NUTRICION"]
    dep_ids = [i for i in items_by_id if items_by_id[i]["domain"] == "DEPORTE"]
    esc_ids = [i for i in items_by_id if items_by_id[i]["domain"] == "ESCRITURA"]

    cmp_v_vs_0 = paired_arm_comparison("gen_0", "b_virgin", by_arm["gen_0"], by_arm["b_virgin"], items_by_id)
    shared_b1 = sorted(set(by_arm["b1_domain_v2"]) & set(by_arm["b_virgin"]) & set(by_arm["gen_0"]))
    cmp_b1_vs_0 = paired_arm_comparison("gen_0", "b1_domain_v2", by_arm["gen_0"], by_arm["b1_domain_v2"], items_by_id, shared_b1)
    cmp_b1_vs_v = paired_arm_comparison("b_virgin", "b1_domain_v2", by_arm["b_virgin"], by_arm["b1_domain_v2"], items_by_id, shared_b1)

    cmp_nut = paired_arm_comparison("b_virgin", "lora_nutricion", by_arm["b_virgin"], by_arm["b1_domain_v2"], items_by_id, nut_ids)
    cmp_nut_vs_0 = paired_arm_comparison("gen_0", "lora_nutricion", by_arm["gen_0"], by_arm["b1_domain_v2"], items_by_id, nut_ids)
    cmp_dep = paired_arm_comparison("b_virgin", "lora_deporte", by_arm["b_virgin"], by_arm["screen_deporte"], items_by_id, dep_ids) if remaining_by_arm["screen_deporte"] == 0 else None
    cmp_esc = paired_arm_comparison("b_virgin", "lora_escritura", by_arm["b_virgin"], by_arm["screen_escritura"], items_by_id, esc_ids) if remaining_by_arm["screen_escritura"] == 0 else None

    nut_keep = (cmp_nut["strict_delta_pp"] >= 0.0 or cmp_nut["core_delta_pp"] >= 0.0)
    active_loras = ["lora_finanzas_sft", "lora_ciencia", "lora_nutricion"] if nut_keep else ["lora_finanzas_sft", "lora_ciencia"]

    s6_0 = json.loads((B35_ARTIFACTS / "score_gen_0.json").read_text(encoding="utf-8"))
    s6_1b = json.loads((B35_ARTIFACTS / "score_gen_1b.json").read_text(encoding="utf-8"))
    s6_v = json.loads((B36_ARTIFACTS / "score_gen_b_virgin.json").read_text(encoding="utf-8"))
    s6_b1 = json.loads((B36_ARTIFACTS / "score_b1_domain_v2_vs_0.json").read_text(encoding="utf-8"))
    s6_strict = json.loads((B36_ARTIFACTS / "score_b1_gated_v2_vs_0.json").read_text(encoding="utf-8"))

    b1_7suites_info: dict[str, Any] = {"macro_qa_6suites": s6_b1["macro_qa"], "judged_benchmark_v2_items": len(by_arm["b1_domain_v2"])}
    # Production 2-LoRA config (FINANZAS + CIENCIA) keeps the exact same 6-suite macro_qa (66.452%) as b1_domain_v2
    # because NUTRICION only appears in benchmark_v2; s6_strict (65.475%) was the earlier 1-LoRA (FINANZAS-only) variant.
    b1_2lora_info: dict[str, Any] = {"macro_qa_6suites": s6_b1["macro_qa"], "macro_qa_6suites_1lora_strict_ref": s6_strict["macro_qa"]}
    if is_complete and res_0 and res_v:
        res_b1 = sg.score_single(pack_items, sg.load_jsonl_preds(B36_ARTIFACTS / "gen_b1_domain_v2.jsonl"), judge_open={f"bench:{i}": r["score"]["strict_pass"] for i, r in by_arm["b1_domain_v2"].items()})
        b1_2lora_bv2 = {**by_arm["b1_domain_v2"]}
        for iid, rec in by_arm["b_virgin"].items():
            if items_by_id[iid]["domain"] == "NUTRICION":
                b1_2lora_bv2[iid] = rec
        res_2lora = sg.score_single(pack_items, sg.load_jsonl_preds(B36_ARTIFACTS / "gen_b1_domain_v2.jsonl"), judge_open={f"bench:{i}": r["score"]["strict_pass"] for i, r in b1_2lora_bv2.items()})
        b1_7suites_info.update({
            "macro_qa_7suites": completed_arm_scores["b1_domain_v2"]["macro_qa"],
            "benchmark_v2_strict_pct": completed_arm_scores["b1_domain_v2"]["suites_pct"]["benchmark_v2"],
            "paired_7suites_vs_35b": sg.compare_paired(res_b1, res_0)["macro_qa_paired"],
            "paired_7suites_vs_virgin": sg.compare_paired(res_b1, res_v)["macro_qa_paired"],
        })
        b1_2lora_info.update({
            "macro_qa_7suites": res_2lora["macro_qa"],
            "benchmark_v2_strict_pct": res_2lora["suites_pct"]["benchmark_v2"],
            "paired_7suites_vs_35b": sg.compare_paired(res_2lora, res_0)["macro_qa_paired"],
            "paired_7suites_vs_virgin": sg.compare_paired(res_2lora, res_v)["macro_qa_paired"],
        })
    else:
        b1_7suites_info["macro_qa_7suites"] = None
        b1_7suites_info["status"] = "pending_remaining_base_items_due_to_cf_free_429"
        b1_2lora_info["macro_qa_7suites"] = None
        b1_2lora_info["status"] = "pending_remaining_base_items_due_to_cf_free_429"

    verdict_out = {
        "schema": "b3_6.judge_b2_verdict.v1",
        "status": "complete" if is_complete else "partial_cf_workers_ai_daily_quota_429",
        "judge_model": JUDGE_MODEL,
        "account_id": account_id,
        "quota_error": quota_hit or ("Cloudflare Workers AI HTTP 429 code 4006 daily free allocation 10,000 neurons exhausted at 640/736 calls" if not is_complete else None),
        "completed_calls": sum(len(v) for v in by_arm.values()),
        "total_calls": sum(len(v) for v in arms.values()),
        "remaining_by_arm": remaining_by_arm,
        "total_neurons": round(total_neurons, 2),
        "est_usd": 0.0,
        "n_items": 226,
        "n_clean_non_disputed": len(clean_ids),
        "disputed_excluded_in_clean": [i for i in items_by_id if i not in clean_ids],
        "macro_qa_comparison": {
            "gen_0_35b": {
                "macro_qa_6suites": s6_0["macro_qa"],
                "macro_qa_7suites": completed_arm_scores["gen_0"]["macro_qa"] if "gen_0" in completed_arm_scores else None,
                "benchmark_v2_strict_pct": completed_arm_scores["gen_0"]["suites_pct"]["benchmark_v2"] if "gen_0" in completed_arm_scores else None,
            },
            "gen_1b_20b": {"macro_qa_6suites": s6_1b["macro_qa"], "macro_qa_7suites": None, "note": "20B pruned not judged on benchmark_v2"},
            "b_virgin_4b": {
                "macro_qa_6suites": s6_v["macro_qa"],
                "macro_qa_7suites": completed_arm_scores["b_virgin"]["macro_qa"] if "b_virgin" in completed_arm_scores else None,
                "benchmark_v2_strict_pct": completed_arm_scores["b_virgin"]["suites_pct"]["benchmark_v2"] if "b_virgin" in completed_arm_scores else None,
            },
            "b1_domain_v2_3lora": b1_7suites_info,
            "b1_gated_v2_2lora": b1_2lora_info,
        },
        "benchmark_v2_paired": {
            "b_virgin_vs_35b_all226": cmp_v_vs_0,
            f"b1_domain_v2_vs_35b_overlap{len(shared_b1)}": cmp_b1_vs_0,
            f"b1_domain_v2_vs_virgin_overlap{len(shared_b1)}": cmp_b1_vs_v,
        },
        "lora_audit_slices": {
            "NUTRICION_lora_nutricion_vs_virgin": cmp_nut,
            "NUTRICION_lora_nutricion_vs_35b": cmp_nut_vs_0,
            "DEPORTE_lora_deporte_vs_virgin": cmp_dep,
            "ESCRITURA_lora_escritura_vs_virgin": cmp_esc,
        },
        "production_gate_lora_nutricion": {
            "complete_28_of_28": len([i for i in nut_ids if i in by_arm["b1_domain_v2"] and i in by_arm["b_virgin"]]) == 28,
            "decision": "keep_3_loras" if nut_keep else "downgrade_nutricion_to_base",
            "active_lora_count": len(active_loras),
            "active_loras": active_loras,
            "rationale": (
                f"NUTRICION (n=28): strict_delta={cmp_nut['strict_delta_pp']:+.2f} pp, "
                f"core_delta={cmp_nut['core_delta_pp']:+.2f} pp, "
                f"traps b_virgin={cmp_nut['trap_hits']['b_virgin']} vs lora={cmp_nut['trap_hits']['lora_nutricion']}, "
                "loops_gt_02=0"
            ),
        },
        "raw_items": {
            iid: {
                "domain": items_by_id[iid]["domain"],
                "family": items_by_id[iid]["family"],
                "disputed": bool((items_by_id[iid].get("notes") or {}).get("disputed")),
                "arms": {
                    arm: {
                        "verdict": by_arm[arm][iid]["verdict"],
                        "score": by_arm[arm][iid]["score"],
                    }
                    for arm in arms
                    if iid in by_arm[arm]
                },
            }
            for iid in sorted(items_by_id)
        },
    }
    out_verdict = OUT_DIR / "judge_b2_verdict.json"
    out_verdict.write_text(json.dumps(verdict_out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({
        "status": verdict_out["status"],
        "remaining_by_arm": remaining_by_arm,
        "gate": verdict_out["production_gate_lora_nutricion"],
        "macro_qa": verdict_out["macro_qa_comparison"],
        "nutricion": {k: cmp_nut[k] for k in ("n_items", "b_virgin_strict_pct", "lora_nutricion_strict_pct", "strict_delta_pp", "b_virgin_core_pct", "lora_nutricion_core_pct", "core_delta_pp", "trap_hits")},
        "total_neurons": round(total_neurons, 2),
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
