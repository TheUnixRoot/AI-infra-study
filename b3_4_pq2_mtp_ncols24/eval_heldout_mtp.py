#!/usr/bin/env python3
"""Validador adversarial independiente (`--heldout-cmd`) para B3.4 PQ2_0 MTP ncols=2..4."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

REPO_HINT = Path(__file__).resolve().parents[1]
if str(REPO_HINT) not in sys.path:
    sys.path.insert(0, str(REPO_HINT))

from b3_4_pq2_mtp_ncols24.mtp_common import (  # noqa: E402
    MAX_KLD_UB,
    MIN_SAME_TOP_PCT,
    check_gpu_exclusive,
    compute_sha256,
    has_cuda_or_numeric_error,
    parse_ptxas_stats,
    resolve_libggml_cuda_path,
    resolve_repo_and_asset_dir,
    run_docker_cmd,
    to_work_path,
)

UBATCHES_HELDOUT = (1, 2, 3, 4, 512)
# En prompts cortos sin contexto previo el baseline da 61.5% de aceptación MTP
MIN_HELDOUT_ACCEPT_PCT = 58.0

HELDOUT_MTP_PROMPTS: list[dict[str, str]] = [
    {
        "id": "heldout_python_lru",
        "prompt": (
            "Write a thread-safe Python LRUCache class using collections.OrderedDict and threading.Lock "
            "with get(key) and put(key, value) methods."
        ),
    },
    {
        "id": "heldout_json_telemetry",
        "prompt": (
            'Return a valid JSON object with keys "gpu", "sm_arch", "vram_ok", and "notes" '
            "describing a healthy GTX 1050 Pascal inference node."
        ),
    },
    {
        "id": "heldout_pascal_regs",
        "prompt": (
            "In 3 concise sentences, explain why excessive per-thread register usage and local memory spills "
            "severely hurt multi-column GEMV throughput on a 5-SM Pascal GP107 GPU."
        ),
    },
]


def check_text_coherence(text: str) -> tuple[bool, str]:
    """Comprueba que un texto greedy no esté vacío ni atrapado en un bucle repetitivo."""
    stripped = text.strip()
    if len(stripped) < 20:
        return False, "texto demasiado corto"
    if re.search(r"(\b\w+\b)(?:\s+\1){11,}", stripped, re.IGNORECASE):
        return False, "bucle repetitivo degenerado"
    return True, "ok"


def evaluate_heldout_ub_kld(ub_results: dict[str, dict[str, Any]]) -> bool:
    """Verifica que todos los ubatches exigidos cumplan KLD <= 5e-4 y SameTop >= 99.0%."""
    for ub in UBATCHES_HELDOUT:
        row = ub_results.get(f"ub{ub}")
        if not row:
            return False
        kld = row.get("mean_kld")
        top = row.get("same_top_pct")
        if kld is None or top is None:
            return False
        if float(kld) > MAX_KLD_UB or float(top) < MIN_SAME_TOP_PCT:
            return False
    return True


def _build_heldout_server_script(
    bin_w: str,
    model_w: str,
    text_w: str,
    prompts_json: str,
) -> str:
    return f"""set -euo pipefail
export LD_LIBRARY_PATH="{bin_w}"
"{bin_w}/llama-server" --host 127.0.0.1 --port 8100 -m "{model_w}" \\
  --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-n-min 0 --spec-draft-p-min 0 \\
  -c 4096 --parallel 1 -ngl 999 -fa on --jinja --reasoning off --cache-ram 0 \\
  >/tmp/mtp_srv_heldout.log 2>&1 &
SRV_PID=$!
cleanup() {{
  kill "$SRV_PID" 2>/dev/null || true
  wait "$SRV_PID" 2>/dev/null || true
}}
trap cleanup EXIT

python3 - <<'PYEOF'
import json, time, urllib.request
from pathlib import Path

prompts = json.loads({prompts_json!r})
context = Path("{text_w}").read_text(encoding="utf-8")[:5000]
base = {{"temperature": 0.0, "top_k": 1, "seed": 1, "cache_prompt": True}}

for _ in range(120):
    try:
        urllib.request.urlopen("http://127.0.0.1:8100/health", timeout=2)
        break
    except Exception:
        time.sleep(1)
else:
    raise RuntimeError("llama-server heldout timeout")

def post_chat(content: str, max_tokens: int) -> dict:
    req = urllib.request.Request(
        "http://127.0.0.1:8100/v1/chat/completions",
        json.dumps({{**base, "max_tokens": max_tokens, "messages": [{{"role": "user", "content": content}}]}}).encode("utf-8"),
        {{"Content-Type": "application/json"}},
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        return json.load(resp)

greedy_questions = [
    "Summarize the historical events described above in clear, structured bullet points.",
    "Write a Python function that counts unique capitalized entities in the passage above.",
    "Explain concisely what key themes connect the sections of the text above.",
]
greedy_texts = []
for q in greedy_questions:
    r = post_chat(context + "\\n\\n" + q, 256)
    greedy_texts.append(r["choices"][0]["message"]["content"])

gen_tok = 0
gen_ms = 0.0
drafted = 0
accepted = 0
heldout_texts = []
for spec in prompts:
    r = post_chat(spec["prompt"], 256)
    t = r["timings"]
    gen_tok += int(t.get("predicted_n", 0))
    gen_ms += float(t.get("predicted_ms", 0.0))
    drafted += int(t.get("draft_n") or 0)
    accepted += int(t.get("draft_n_accepted") or 0)
    heldout_texts.append({{"id": spec["id"], "text": r["choices"][0]["message"]["content"][:400]}})

print("HELDOUT_SRV:" + json.dumps({{
    "heldout_mtp_decode_tps": round(gen_tok / (gen_ms / 1000.0), 2) if gen_ms > 0 else 0.0,
    "heldout_accept_pct": round((100.0 * accepted / drafted), 2) if drafted > 0 else 0.0,
    "greedy_texts": greedy_texts,
    "heldout_samples": heldout_texts,
}}))
PYEOF
"""


def main() -> int:
    parser = argparse.ArgumentParser(description="Validador heldout adversarial B3.4 PQ2_0 MTP")
    parser.add_argument("--target-file", default="b3_4_pq2_mtp_ncols24/pq2_0_mtp_pascal.cuh")
    args = parser.parse_args()

    cwd = Path.cwd().resolve()
    repo_root, asset_dir = resolve_repo_and_asset_dir(cwd)
    target_path = (cwd / args.target_file).resolve()
    build_dir = asset_dir / ".build_mtp"
    cand_bin_dir = build_dir / "bin"
    stock_bin_dir = repo_root / "b3_1_hadamard_bonsai" / ".build" / "bin-prism"
    model_path = repo_root / "b3_1_hadamard_bonsai" / "models" / "Ternary-Bonsai-2-4B-PQ2_0-MTP-Q8_0.gguf"
    text_path = repo_root / "b3_1_hadamard_bonsai" / "data" / "wikitext-2-raw" / "wiki.test.raw"
    pascal_ref_dir = repo_root / "b3_1_hadamard_bonsai" / ".build" / "pascal_ref"

    exclusive_ok, active_procs = check_gpu_exclusive()
    if not exclusive_ok:
        print(json.dumps({"passed": False, "reason": f"GPU ocupada: {active_procs}"}))
        return 1

    try:
        lib_so = resolve_libggml_cuda_path(cand_bin_dir)
    except FileNotFoundError as exc:
        print(json.dumps({"passed": False, "reason": str(exc)}))
        return 1

    binary_sha256 = compute_sha256(lib_so)
    cand_bin_w = to_work_path(cand_bin_dir, repo_root)
    stock_bin_w = to_work_path(stock_bin_dir, repo_root)
    model_w = to_work_path(model_path, repo_root)
    text_w = to_work_path(text_path, repo_root)
    bld_w = to_work_path(build_dir, repo_root)
    ref_w = to_work_path(pascal_ref_dir, repo_root)

    # Captura ptxas fresco + calcula KLD en ub=1,2,3,4,512 (crea ref-ub2 y ref-ub4 stock una vez si faltan)
    kld_parts: list[str] = [
        f"nvcc -O3 -arch=sm_61 -Xptxas=-v -I/target /work/b3_4_pq2_mtp_ncols24/eval_pq2_mtp_harness.cu -o /tmp/pq2_mtp_bench_heldout 2>&1",
    ]
    for ub in UBATCHES_HELDOUT:
        if ub in (1, 3, 512) and (pascal_ref_dir / f"ref-ub{ub}.kld").is_file():
            ref_file_w = f"{ref_w}/ref-ub{ub}.kld"
        else:
            ref_file_w = f"{bld_w}/ref-ub{ub}.kld"
            kld_parts.append(
                f'if [ ! -f "{ref_file_w}" ]; then '
                f'LD_LIBRARY_PATH="{stock_bin_w}" "{stock_bin_w}/llama-perplexity" '
                f'-m "{model_w}" -f "{text_w}" -c 512 --chunks 4 -ngl 999 -fa on -lm none -b 512 -ub {ub} '
                f'--kl-divergence-base "{ref_file_w}"; fi'
            )
        kld_parts.append(
            f'echo "UB_START:{ub}" && '
            f'LD_LIBRARY_PATH="{cand_bin_w}" "{cand_bin_w}/llama-perplexity" '
            f'-m "{model_w}" -f "{text_w}" -c 512 --chunks 4 -ngl 999 -fa on -lm none -b 512 -ub {ub} '
            f'--kl-divergence-base "{ref_file_w}" --kl-divergence && echo "UB_END:{ub}"'
        )

    k_proc = run_docker_cmd(
        repo_root,
        target_path.parent,
        "set -euo pipefail\n" + "\n".join(kld_parts),
        use_gpu=True,
        timeout_s=900,
    )
    k_out = (k_proc.stdout or "") + "\n" + (k_proc.stderr or "")
    ptxas = parse_ptxas_stats(k_out, kernel_filter="mul_mat_vec_pq2_0_mtp")

    ub_results: dict[str, dict[str, Any]] = {}
    for ub in UBATCHES_HELDOUT:
        m_sec = re.search(rf"UB_START:{ub}\s*(.*?)\s*UB_END:{ub}", k_out, re.DOTALL)
        if not m_sec:
            continue
        block = m_sec.group(1)
        m_k = re.search(r"Mean\s+KLD:\s*([-+]?[0-9]+(?:\.[0-9]+)?(?:[eE][-+]?[0-9]+)?)", block)
        m_t = re.search(r"Same top p:\s*([0-9]+(?:\.[0-9]+)?)", block)
        ub_results[f"ub{ub}"] = {
            "mean_kld": float(m_k.group(1)) if m_k else None,
            "same_top_pct": float(m_t.group(1)) if m_t else None,
        }

    kld_ok = evaluate_heldout_ub_kld(ub_results)

    srv_script = _build_heldout_server_script(
        cand_bin_w, model_w, text_w, json.dumps(HELDOUT_MTP_PROMPTS, ensure_ascii=False)
    )
    s_proc = run_docker_cmd(repo_root, target_path.parent, srv_script, use_gpu=True, timeout_s=600)
    s_out = (s_proc.stdout or "") + "\n" + (s_proc.stderr or "")
    srv_json: dict[str, Any] = {}
    for line in s_out.splitlines():
        if line.strip().startswith("HELDOUT_SRV:"):
            srv_json = json.loads(line.strip().split("HELDOUT_SRV:", 1)[1])

    greedy_texts = srv_json.get("greedy_texts", [])
    greedy_coherent = bool(greedy_texts) and all(check_text_coherence(t)[0] for t in greedy_texts)
    greedy_exact_match = False
    base_summary = pascal_ref_dir / "chatroom_summary.json"
    if base_summary.is_file():
        try:
            ref_texts = json.loads(base_summary.read_text(encoding="utf-8"))["mtp_server"]["greedy_texts"]
            greedy_exact_match = (ref_texts == greedy_texts)
        except Exception:
            pass

    heldout_accept = float(srv_json.get("heldout_accept_pct", 0.0))
    heldout_tps = float(srv_json.get("heldout_mtp_decode_tps", 0.0))
    s_logs_only = "\n".join(
        line for line in s_out.splitlines() if not line.strip().startswith("HELDOUT_SRV:")
    )
    err_detected = (
        k_proc.returncode != 0
        or s_proc.returncode != 0
        or has_cuda_or_numeric_error(k_out)
        or has_cuda_or_numeric_error(s_logs_only)
    )

    passed = (
        (not err_detected)
        and kld_ok
        and greedy_coherent
        and (heldout_accept >= MIN_HELDOUT_ACCEPT_PCT)
        and (heldout_tps > 0.0)
    )

    payload = {
        "passed": passed,
        "err_detected": err_detected,
        "binary_sha256": binary_sha256,
        "ptxas_regs": ptxas["ptxas_regs"],
        "ptxas_spills": ptxas["ptxas_spills"],
        "heldout_mtp_decode_tps": heldout_tps,
        "heldout_accept_pct": heldout_accept,
        "greedy_coherent": greedy_coherent,
        "greedy_exact_match_chatroom_r2": greedy_exact_match,
        "kld_per_ubatch": ub_results,
        "kld_all_ub_passed": kld_ok,
    }
    print(json.dumps(payload, ensure_ascii=False))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
