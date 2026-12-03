#!/usr/bin/env python3
"""Oráculo sellado para optimización CUDA sm_61 de PQ2_0 + Q8_1 en ncols = 2, 3, 4 (MTP).

Tras validar, proteger con solo lectura (`chmod 444` / `attrib +R`).
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from pathlib import Path
from typing import Any

REPO_HINT = Path(__file__).resolve().parents[1]
if str(REPO_HINT) not in sys.path:
    sys.path.insert(0, str(REPO_HINT))

from b3_4_pq2_mtp_ncols24.mtp_common import (  # noqa: E402
    MAX_START_TEMP_C,
    check_gpu_exclusive,
    compute_mtp_quality_gate,
    has_cuda_or_numeric_error,
    query_gpu_temp_c,
    rebuild_mtp_binaries,
    resolve_repo_and_asset_dir,
    run_docker_cmd,
    to_work_path,
    wait_for_gpu_temp,
)

DEV_PROMPTS: list[dict[str, str]] = [
    {
        "id": "dev_architecture",
        "prompt": (
            "Summarize the key architectural differences between linear recurrent gated delta-net "
            "attention and full quadratic softmax attention in clear, structured bullet points."
        ),
    },
    {
        "id": "dev_prefix_sum",
        "prompt": (
            "Write a clean Python function that computes exclusive prefix sums of an integer list "
            "and state its time and space complexity concisely."
        ),
    },
]


def _fail_payload(
    reason: str,
    *,
    binary_sha256: str = "",
    gpu_temp_c: int | None = None,
    extra_details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    details: dict[str, Any] = {
        "reason": reason,
        "mtp_decode_tps": 0.0,
        "mtp_prefill_tps": 0.0,
        "mtp_accept_pct": 0.0,
        "tg128": 0.0,
        "pp512": 0.0,
        "kld_ub3": None,
        "same_top_ub3": None,
        "microbench_ncols2_gflops": 0.0,
        "microbench_ncols3_gflops": 0.0,
        "microbench_ncols4_gflops": 0.0,
        "ptxas_regs": 0,
        "ptxas_spills": 0,
    }
    if extra_details:
        details.update(extra_details)
    return {
        "metric": 0.0,
        "higher_is_better": True,
        "quality_gate": False,
        "binary_sha256": binary_sha256,
        "gpu_temp_c": gpu_temp_c,
        "details": details,
    }


def _build_mtp_server_script(
    bin_w: str,
    model_w: str,
    text_w: str,
    prompts_json: str,
    *,
    repeats: int,
    ctx: int = 4096,
    gen_max: int = 256,
) -> str:
    """Genera el script bash+python que corre llama-server MTP dentro del contenedor GPU."""
    return f"""set -euo pipefail
export LD_LIBRARY_PATH="{bin_w}"
"{bin_w}/llama-server" --host 127.0.0.1 --port 8099 -m "{model_w}" \\
  --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-n-min 0 --spec-draft-p-min 0 \\
  -c {ctx} --parallel 1 -ngl 999 -fa on --jinja --reasoning off --cache-ram 0 \\
  >/tmp/mtp_srv_sealed.log 2>&1 &
SRV_PID=$!
cleanup() {{
  kill "$SRV_PID" 2>/dev/null || true
  wait "$SRV_PID" 2>/dev/null || true
}}
trap cleanup EXIT

python3 - <<'PYEOF'
import json, statistics, time, urllib.request
from pathlib import Path

prompts = json.loads({prompts_json!r})
context = Path("{text_w}").read_text(encoding="utf-8")[:4000]
base = {{"temperature": 0.0, "top_k": 1, "seed": 42, "cache_prompt": True}}

for _ in range(120):
    try:
        urllib.request.urlopen("http://127.0.0.1:8099/health", timeout=2)
        break
    except Exception:
        time.sleep(1)
else:
    raise RuntimeError("llama-server health timeout")

def post_chat(content: str, max_tokens: int) -> dict:
    req = urllib.request.Request(
        "http://127.0.0.1:8099/v1/chat/completions",
        json.dumps({{**base, "max_tokens": max_tokens, "messages": [{{"role": "user", "content": content}}]}}).encode("utf-8"),
        {{"Content-Type": "application/json"}},
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        return json.load(resp)

# 1 warmup
post_chat(context + "\\n\\n" + prompts[0]["prompt"], 32)

decode_samples = []
prefill_samples = []
accept_samples = []
for _ in range({repeats}):
    gen_tok = 0
    gen_ms = 0.0
    pp_tok = 0
    pp_ms = 0.0
    drafted = 0
    accepted = 0
    for spec in prompts:
        r = post_chat(context + "\\n\\n" + spec["prompt"], {gen_max})
        t = r["timings"]
        gen_tok += int(t.get("predicted_n", 0))
        gen_ms += float(t.get("predicted_ms", 0.0))
        pp_tok += int(t.get("prompt_n", 0))
        pp_ms += float(t.get("prompt_ms", 0.0))
        drafted += int(t.get("draft_n") or 0)
        accepted += int(t.get("draft_n_accepted") or 0)
    decode_samples.append(gen_tok / (gen_ms / 1000.0) if gen_ms > 0 else 0.0)
    prefill_samples.append(pp_tok / (pp_ms / 1000.0) if pp_ms > 0 else 0.0)
    accept_samples.append((100.0 * accepted / drafted) if drafted > 0 else 0.0)

print("MTP_RESULT:" + json.dumps({{
    "mtp_decode_tps": round(statistics.median(decode_samples), 2),
    "mtp_prefill_tps": round(statistics.median(prefill_samples), 2),
    "mtp_accept_pct": round(statistics.median(accept_samples), 2),
    "decode_samples": [round(x, 2) for x in decode_samples],
}}))
PYEOF
"""


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluador sellado CUDA sm_61 para PQ2_0 MTP ncols=2..4")
    parser.add_argument("--target-file", default="b3_4_pq2_mtp_ncols24/pq2_0_mtp_pascal.cuh")
    parser.add_argument("--max-gpu-temp", type=float, default=MAX_START_TEMP_C)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()

    cwd = Path.cwd().resolve()
    repo_root, asset_dir = resolve_repo_and_asset_dir(cwd)
    target_path = (cwd / args.target_file).resolve()
    if not target_path.is_file():
        payload = _fail_payload(f"Falta --target-file: {target_path}", gpu_temp_c=query_gpu_temp_c())
        print(json.dumps(payload, ensure_ascii=False))
        return 1

    # 1) Guardia estricta de exclusividad de GPU antes de compilar/medir
    exclusive_ok, active_procs = check_gpu_exclusive()
    if not exclusive_ok:
        msg = f"GPU ocupada por proceso CUDA activo: {active_procs}"
        payload = _fail_payload(msg, gpu_temp_c=query_gpu_temp_c(), extra_details={"active_gpu_procs": active_procs})
        print(json.dumps(payload, ensure_ascii=False))
        return 1

    # 2) Guardia térmica inicial <= 65 °C
    start_temp = wait_for_gpu_temp(args.max_gpu_temp, timeout_s=240)
    if start_temp is not None and start_temp > args.max_gpu_temp:
        payload = _fail_payload(
            f"Temperatura GPU inicial demasiado alta: {start_temp} C > {args.max_gpu_temp} C",
            gpu_temp_c=start_temp,
        )
        print(json.dumps(payload, ensure_ascii=False))
        return 1

    model_path = repo_root / "b3_1_hadamard_bonsai" / "models" / "Ternary-Bonsai-2-4B-PQ2_0-MTP-Q8_0.gguf"
    text_path = repo_root / "b3_1_hadamard_bonsai" / "data" / "wikitext-2-raw" / "wiki.test.raw"
    ref_ub3_path = repo_root / "b3_1_hadamard_bonsai" / ".build" / "pascal_ref" / "ref-ub3.kld"
    for req in (model_path, text_path, ref_ub3_path):
        if not req.is_file():
            payload = _fail_payload(f"Falta recurso requerido: {req}", gpu_temp_c=start_temp)
            print(json.dumps(payload, ensure_ascii=False))
            return 1

    # 3) Compilación limpia + captura de ptxas y binary_sha256
    build_res = rebuild_mtp_binaries(repo_root, asset_dir, target_path.parent)
    if build_res["returncode"] != 0 or not build_res["binary_sha256"]:
        payload = _fail_payload(
            "Error de compilación CUDA / Ninja",
            binary_sha256=build_res.get("binary_sha256", ""),
            gpu_temp_c=query_gpu_temp_c(),
            extra_details={
                "ptxas_regs": build_res.get("ptxas_regs", 0),
                "ptxas_spills": build_res.get("ptxas_spills", 0),
                "build_tail": build_res.get("log_tail", "")[-600:],
            },
        )
        print(json.dumps(payload, ensure_ascii=False))
        return 1

    bin_w = to_work_path(build_res["bin_dir"], repo_root)
    model_w = to_work_path(model_path, repo_root)
    text_w = to_work_path(text_path, repo_root)
    ref_ub3_w = to_work_path(ref_ub3_path, repo_root)

    # 4) Guardia térmica tras compilación (espera <= 62 °C para evitar throttling en pp512 por heatpipe compartido)
    bench_temp_cap = min(float(args.max_gpu_temp), 62.0)
    post_build_temp = wait_for_gpu_temp(bench_temp_cap, timeout_s=300)
    if post_build_temp is not None and post_build_temp > bench_temp_cap:
        payload = _fail_payload(
            f"Temperatura GPU tras compilación demasiado alta: {post_build_temp} C > {bench_temp_cap} C",
            binary_sha256=build_res["binary_sha256"],
            gpu_temp_c=post_build_temp,
        )
        print(json.dumps(payload, ensure_ascii=False))
        return 1

    # 5) llama-bench (pp512 y tg128) + llama-perplexity KLD ub=3
    gate_cmd = f"""set -euo pipefail
export LD_LIBRARY_PATH="{bin_w}"
echo "BENCH_START"
"{bin_w}/llama-bench" -m "{model_w}" -ngl 99 -fa 1 -p 512 -n 128 -r 3 -o json
echo "BENCH_END"
"{bin_w}/llama-perplexity" -m "{model_w}" -f "{text_w}" -c 512 --chunks 4 -ngl 999 -fa on -lm none -b 512 -ub 3 --kl-divergence-base "{ref_ub3_w}" --kl-divergence
"""
    g_proc = run_docker_cmd(repo_root, target_path.parent, gate_cmd, use_gpu=True, timeout_s=420)
    g_out = (g_proc.stdout or "") + "\n" + (g_proc.stderr or "")

    pp512 = 0.0
    tg128 = 0.0
    m_bench = re.search(r"BENCH_START\s*(\[.*?\])\s*BENCH_END", g_proc.stdout or "", re.DOTALL)
    if m_bench:
        try:
            for row in json.loads(m_bench.group(1)):
                if int(row.get("n_prompt", 0)) == 512:
                    pp512 = round(float(row.get("avg_ts", 0.0)), 2)
                elif int(row.get("n_gen", 0)) == 128:
                    tg128 = round(float(row.get("avg_ts", 0.0)), 2)
        except Exception:
            pass

    kld_m = re.search(r"Mean\s+KLD:\s*([-+]?[0-9]+(?:\.[0-9]+)?(?:[eE][-+]?[0-9]+)?)", g_out)
    top_m = re.search(r"Same top p:\s*([0-9]+(?:\.[0-9]+)?)", g_out)
    kld_ub3 = float(kld_m.group(1)) if kld_m else None
    same_top_ub3 = float(top_m.group(1)) if top_m else None

    # 5) Medida MTP decode en llama-server (mediana de 3 pasadas sobre dev tras 1 warmup)
    srv_script = _build_mtp_server_script(
        bin_w,
        model_w,
        text_w,
        json.dumps(DEV_PROMPTS, ensure_ascii=False),
        repeats=max(1, args.repeats),
    )
    s_proc = run_docker_cmd(repo_root, target_path.parent, srv_script, use_gpu=True, timeout_s=600)
    s_out = (s_proc.stdout or "") + "\n" + (s_proc.stderr or "")
    mtp_res: dict[str, Any] = {}
    for line in s_out.splitlines():
        if line.strip().startswith("MTP_RESULT:"):
            mtp_res = json.loads(line.strip().split("MTP_RESULT:", 1)[1])

    mtp_decode_tps = float(mtp_res.get("mtp_decode_tps", 0.0))
    mtp_prefill_tps = float(mtp_res.get("mtp_prefill_tps", 0.0))
    mtp_accept_pct = float(mtp_res.get("mtp_accept_pct", 0.0))

    harness = build_res.get("harness") or {}
    harness_ok = bool(harness.get("quality_gate", False))
    err_detected = (
        (g_proc.returncode != 0)
        or (s_proc.returncode != 0)
        or has_cuda_or_numeric_error(g_out)
        or has_cuda_or_numeric_error(s_out)
    )
    quality_gate = compute_mtp_quality_gate(
        tg128=tg128,
        pp512=pp512,
        mtp_accept_pct=mtp_accept_pct,
        kld_ub3=kld_ub3,
        same_top_ub3=same_top_ub3,
        harness_ok=harness_ok,
        error_detected=err_detected,
    )

    gpu_temp_after = query_gpu_temp_c()
    payload = {
        "metric": round(mtp_decode_tps, 2),
        "higher_is_better": True,
        "quality_gate": quality_gate,
        "binary_sha256": build_res["binary_sha256"],
        "gpu_temp_c": gpu_temp_after if gpu_temp_after is not None else start_temp,
        "details": {
            "mtp_decode_tps": round(mtp_decode_tps, 2),
            "mtp_prefill_tps": round(mtp_prefill_tps, 2),
            "mtp_accept_pct": round(mtp_accept_pct, 2),
            "tg128": tg128,
            "pp512": pp512,
            "kld_ub3": kld_ub3,
            "same_top_ub3": same_top_ub3,
            "microbench_ncols2_gflops": round(float(harness.get("microbench_ncols2_gflops", 0.0)), 4),
            "microbench_ncols3_gflops": round(float(harness.get("microbench_ncols3_gflops", 0.0)), 4),
            "microbench_ncols4_gflops": round(float(harness.get("microbench_ncols4_gflops", 0.0)), 4),
            "ptxas_regs": int(build_res.get("ptxas_regs", 0)),
            "ptxas_spills": int(build_res.get("ptxas_spills", 0)),
            "ptxas_regs_by_ncols": build_res.get("ptxas_regs_by_ncols", {}),
        },
    }
    print(json.dumps(payload, ensure_ascii=False))
    return 0 if quality_gate else 1


if __name__ == "__main__":
    sys.exit(main())
