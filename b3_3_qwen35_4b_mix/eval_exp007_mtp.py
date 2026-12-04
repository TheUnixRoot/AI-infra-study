#!/usr/bin/env python3
"""Prueba física de Exp 007 (Qwen3.5-4B mixto) con capa MTP blk.32.* en GTX 1050 (2 GB VRAM)."""

from __future__ import annotations

import argparse
import json
import re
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
    KLD_CHUNKS,
    VramPeakMonitor,
    parse_offload_and_oom,
    parse_perplexity_metrics,
    resolve_repo_and_asset_dir,
    run_docker_cmd,
    select_cuda_bin_dir,
    to_work_path,
    wait_gpu_cooldown,
)

SERVER_PROMPTS: list[dict[str, Any]] = DETERMINISTIC_PROMPTS + [
    {
        "id": "tech_qa_short",
        "max_tokens": 192,
        "prompt": (
            "In 2 concise sentences, explain why keeping attn_v, ssm_out and extreme ffn_down layers "
            "at higher precision improves 2-bit quantization of hybrid Gated DeltaNet models."
        ),
    },
    {
        "id": "mtp_systems_prose",
        "max_tokens": 256,
        "prompt": (
            "Explain step by step how Multi-Token Prediction (MTP) speculative decoding speeds up autoregressive "
            "LLM generation when prompt processing (pp512) is much faster than batch=1 token generation (tg128)."
        ),
    },
]


def run_kld_and_ppl(repo_root: Path, asset_dir: Path, bin_dir: Path, model_path: Path) -> dict[str, Any]:
    """Mide KLD dev y PPL dev (12x512, -ub 128, -ctk f16 -ctv f16) con pico de VRAM."""
    ld_w = to_work_path(bin_dir, repo_root)
    ppl_w = to_work_path(bin_dir / "llama-perplexity", repo_root)
    mod_w = to_work_path(model_path, repo_root)
    txt_w = to_work_path(asset_dir / "data" / "dev_wikitext.txt", repo_root)
    base_w = to_work_path(asset_dir / "logits" / "dev_base.kld", repo_root)

    res: dict[str, Any] = {}
    for mode, flags in (
        ("kld_dev", f' --kl-divergence-base "{base_w}" --kl-divergence'),
        ("ppl_dev", ""),
    ):
        cmd = (
            f'export LD_LIBRARY_PATH="{ld_w}"; '
            f'"{ppl_w}" -m "{mod_w}" -f "{txt_w}" -c {CTX_KLD_EVAL} --chunks {KLD_CHUNKS} '
            f'-ngl 99 -ctk f16 -ctv f16 -fa on -lm none -b {CTX_KLD_EVAL} -ub 128{flags}'
        )
        with VramPeakMonitor(interval_s=0.15) as mon:
            proc = run_docker_cmd(repo_root, cmd, use_gpu=True, timeout_s=600)
        out = (proc.stdout or "") + "\n" + (proc.stderr or "")
        st = parse_offload_and_oom(out)
        parsed = parse_perplexity_metrics(out)
        res[mode] = {
            "returncode": proc.returncode,
            "oom": st["oom"],
            "offload_ok": st["offload_ok"],
            "vram_peak_mib": round(mon.peak_mib, 1),
            **parsed,
        }
    return res


def run_server_eval(
    repo_root: Path,
    bin_dir: Path,
    model_path: Path,
    *,
    ctx: int,
    kv_type: str,
    mtp: bool,
    n_max: int = 3,
) -> dict[str, Any]:
    """Arranca llama-server y mide VRAM pico, offload, aceptación MTP y tok/s real."""
    ld_w = to_work_path(bin_dir, repo_root)
    srv_w = to_work_path(bin_dir / "llama-server", repo_root)
    mod_w = to_work_path(model_path, repo_root)
    mtp_flags = (
        f"--spec-type draft-mtp --spec-draft-n-max {int(n_max)} --spec-draft-n-min 0 --spec-draft-p-min 0"
        if mtp
        else ""
    )
    prompts_json = json.dumps(SERVER_PROMPTS, ensure_ascii=False)

    script = f"""set -euo pipefail
export LD_LIBRARY_PATH="{ld_w}"
"{srv_w}" --host 127.0.0.1 --port 8125 -m "{mod_w}" \\
  {mtp_flags} -c {int(ctx)} --parallel 1 -ngl 99 -ctk {kv_type} -ctv {kv_type} -fa on \\
  --jinja --reasoning off --cache-ram 0 >/tmp/exp007_mtp_srv.log 2>&1 &
SRV_PID=$!
cleanup() {{
  kill "$SRV_PID" 2>/dev/null || true
  wait "$SRV_PID" 2>/dev/null || true
  echo "=== SRV_LOG_TAIL ==="
  tail -n 60 /tmp/exp007_mtp_srv.log 2>/dev/null || true
}}
trap cleanup EXIT

python3 - <<'PYEOF'
import json, time, urllib.request
prompts = json.loads({prompts_json!r})
ok = False
for _ in range(90):
    try:
        urllib.request.urlopen("http://127.0.0.1:8125/health", timeout=2)
        ok = True
        break
    except Exception:
        time.sleep(1)
if not ok:
    raise RuntimeError("llama-server startup timeout or OOM")

def post_chat(prompt_text, max_tok):
    payload = {{
        "temperature": 0.0,
        "top_k": 1,
        "seed": 42,
        "max_tokens": max_tok,
        "cache_prompt": False,
        "messages": [{{"role": "user", "content": prompt_text}}],
    }}
    req = urllib.request.Request(
        "http://127.0.0.1:8125/v1/chat/completions",
        json.dumps(payload).encode("utf-8"),
        {{"Content-Type": "application/json"}},
    )
    with urllib.request.urlopen(req, timeout=240) as resp:
        return json.load(resp)

# 1 warmup
_ = post_chat("Count from 1 to 10 separated by spaces.", 32)

gen_tok = 0
gen_ms = 0.0
pp_tok = 0
pp_ms = 0.0
drafted = 0
accepted = 0
outputs = []
for spec in prompts:
    r = post_chat(spec["prompt"], int(spec.get("max_tokens", 192)))
    t = r.get("timings", {{}})
    gen_tok += int(t.get("predicted_n", 0))
    gen_ms += float(t.get("predicted_ms", 0.0))
    pp_tok += int(t.get("prompt_n", 0))
    pp_ms += float(t.get("prompt_ms", 0.0))
    drafted += int(t.get("draft_n") or 0)
    accepted += int(t.get("draft_n_accepted") or 0)
    outputs.append({{"id": spec["id"], "text": r["choices"][0]["message"]["content"]}})

print("SRV_METRICS:" + json.dumps({{
    "decode_tps": round(gen_tok / (gen_ms / 1000.0), 2) if gen_ms > 0 else 0.0,
    "prefill_tps": round(pp_tok / (pp_ms / 1000.0), 2) if pp_ms > 0 else 0.0,
    "gen_tokens": gen_tok,
    "draft_n": drafted,
    "draft_n_accepted": accepted,
    "accept_pct": round(100.0 * accepted / drafted, 2) if drafted > 0 else 0.0,
    "outputs": outputs,
}}, ensure_ascii=False))
PYEOF
"""
    with VramPeakMonitor(interval_s=0.15) as mon:
        proc = run_docker_cmd(repo_root, script, use_gpu=True, timeout_s=420)
    out = (proc.stdout or "") + "\n" + (proc.stderr or "")
    st = parse_offload_and_oom(out)

    m_off = re.search(r"offloaded\s+(\d+)/(\d+)\s+layers\s+to\s+GPU", out)
    offload_layers = f"{m_off.group(1)}/{m_off.group(2)}" if m_off else None

    srv_metrics: dict[str, Any] = {}
    for line in out.splitlines():
        if line.strip().startswith("SRV_METRICS:"):
            srv_metrics = json.loads(line.strip().split("SRV_METRICS:", 1)[1])

    prompt_checks = []
    det_ids = {p["id"] for p in DETERMINISTIC_PROMPTS}
    for item in srv_metrics.get("outputs", []):
        pid = item["id"]
        txt = item["text"]
        if pid in det_ids:
            ok, note = _check_prompt_response(pid, txt)
        else:
            ok = len(txt.strip()) >= 40
            note = "coherente" if ok else "respuesta corta"
        prompt_checks.append({"id": pid, "passed": ok, "note": note, "chars": len(txt)})

    return {
        "config": f"c{ctx}_{kv_type}_{'mtp_n'+str(n_max) if mtp else 'no_mtp'}",
        "returncode": proc.returncode,
        "oom": st["oom"] or ("out of memory" in out.lower()),
        "offload_ok": st["offload_ok"],
        "offload_layers": offload_layers,
        "vram_peak_mib": round(mon.peak_mib, 1),
        "decode_tps": srv_metrics.get("decode_tps"),
        "prefill_tps": srv_metrics.get("prefill_tps"),
        "gen_tokens": srv_metrics.get("gen_tokens"),
        "draft_n": srv_metrics.get("draft_n"),
        "draft_n_accepted": srv_metrics.get("draft_n_accepted"),
        "accept_pct": srv_metrics.get("accept_pct"),
        "prompts_passed": sum(1 for c in prompt_checks if c["passed"]),
        "prompts_total": len(prompt_checks),
        "prompt_checks": prompt_checks,
        "log_tail": out[-1200:] if (proc.returncode != 0 or st["oom"]) else "",
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="b3_3_qwen35_4b_mix/tmp/exp007_mtp_q4k.gguf")
    parser.add_argument("--skip-kld", action="store_true")
    parser.add_argument("--out-json", default="")
    args = parser.parse_args()

    cwd = Path.cwd().resolve()
    repo_root, asset_dir = resolve_repo_and_asset_dir(cwd)
    model_path = (repo_root / args.model).resolve()
    if not model_path.is_file():
        raise FileNotFoundError(model_path)

    bin_dir = select_cuda_bin_dir(repo_root)
    wait_gpu_cooldown(65.0)

    report: dict[str, Any] = {
        "model": model_path.name,
        "gguf_mib": round(model_path.stat().st_size / (1024 * 1024), 2),
        "runtime_bin_dir": bin_dir.name,
    }
    if not args.skip_kld:
        report["kld_and_ppl"] = run_kld_and_ppl(repo_root, asset_dir, bin_dir, model_path)

    configs = [
        {"ctx": 2048, "kv_type": "f16", "mtp": False, "n_max": 0},
        {"ctx": 1024, "kv_type": "f16", "mtp": True, "n_max": 3},
        {"ctx": 1024, "kv_type": "f16", "mtp": True, "n_max": 2},
        {"ctx": 2048, "kv_type": "f16", "mtp": True, "n_max": 3},
        {"ctx": 2048, "kv_type": "f16", "mtp": True, "n_max": 2},
        {"ctx": 2048, "kv_type": "q4_0", "mtp": True, "n_max": 3},
    ]
    runs = []
    for cfg in configs:
        wait_gpu_cooldown(68.0)
        res = run_server_eval(repo_root, bin_dir, model_path, **cfg)
        print(json.dumps({k: v for k, v in res.items() if k != "log_tail"}, ensure_ascii=False), flush=True)
        runs.append(res)
    report["server_runs"] = runs

    if args.out_json:
        out_p = (repo_root / args.out_json).resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    else:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
