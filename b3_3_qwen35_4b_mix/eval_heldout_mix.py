#!/usr/bin/env python3
"""Evaluador independiente held-out para `--heldout-cmd` del Auditor en Qwen3.5-4B."""

from __future__ import annotations

import argparse
import json
import re
import shlex
import sys
from pathlib import Path
from typing import Any

REPO_HINT = Path(__file__).resolve().parents[1]
if str(REPO_HINT) not in sys.path:
    sys.path.insert(0, str(REPO_HINT))

from b3_3_qwen35_4b_mix.mix_common import (  # noqa: E402
    CTX_KLD_EVAL,
    CTX_VRAM_CHECK,
    KLD_CHUNKS,
    cleanup_candidate,
    ensure_quantized_candidate,
    load_candidate_recipe,
    parse_offload_and_oom,
    parse_perplexity_metrics,
    resolve_repo_and_asset_dir,
    run_docker_cmd,
    select_cuda_bin_dir,
    select_quantize_bin_dir,
    to_work_path,
)

DETERMINISTIC_PROMPTS: list[dict[str, str]] = [
    {
        "id": "json_strict",
        "prompt": 'Return ONLY a valid JSON object with keys "status" and "value" where status is "ok" and value is 42. No markdown.',
    },
    {
        "id": "python_fn",
        "prompt": "Write a concise Python function is_prime(n: int) -> bool using trial division up to sqrt(n).",
    },
    {
        "id": "logic_short",
        "prompt": "If all GPUs in node A are Pascal (sm_61) and no Pascal GPU has Tensor Cores, does node A have Tensor Cores? Answer Yes or No and explain in one sentence.",
    },
]


def _check_prompt_response(prompt_id: str, output: str) -> tuple[bool, str]:
    """Comprueba que la respuesta determinista no sea vacía, repetitiva ni rompa formato."""
    text = output.strip()
    if len(text) < 4:
        return False, "respuesta vacía o demasiado corta"

    # Detección simple de bucle degenerado (misma palabra repetida >= 12 veces seguidas)
    if re.search(r"(\b\w+\b)(?:\s+\1){11,}", text, re.IGNORECASE):
        return False, "bucle repetitivo degenerado"

    if prompt_id == "json_strict":
        m = re.search(r"\{[^{}]*\}", text, re.DOTALL)
        if not m:
            return False, "no contiene objeto JSON"
        try:
            obj = json.loads(m.group(0))
            ok = obj.get("status") == "ok" and int(obj.get("value")) == 42
            return ok, "json válido" if ok else f"campos JSON inesperados: {obj}"
        except Exception as exc:
            return False, f"JSON inválido: {exc}"

    if prompt_id == "python_fn":
        ok = ("def is_prime" in text) and ("return" in text)
        return ok, "función Python presente" if ok else "falta `def is_prime` o `return`"

    if prompt_id == "logic_short":
        ok = bool(re.search(r"\bno\b", text, re.IGNORECASE))
        return ok, "respuesta lógica coherente" if ok else "no responde No"

    return True, "ok"


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluador held-out Qwen3.5-4B para el Auditor")
    parser.add_argument("--keep-candidate", action="store_true", help="No borra tmp/candidate.gguf al finalizar")
    args = parser.parse_args()

    cwd = Path.cwd().resolve()
    repo_root, asset_dir = resolve_repo_and_asset_dir(cwd)
    recipe, recipe_sha256, tied_embeddings = load_candidate_recipe(cwd, asset_dir=asset_dir)

    heldout_txt = asset_dir / "data" / "heldout_wikitext.txt"
    heldout_kld_base = asset_dir / "logits" / "heldout_base.kld"
    if not heldout_txt.is_file() or not heldout_kld_base.is_file():
        raise FileNotFoundError("Falta heldout_wikitext.txt o heldout_base.kld (ejecuta prepare_baseline.py)")

    try:
        cand_path, gguf_mib = ensure_quantized_candidate(
            repo_root,
            asset_dir,
            recipe,
            recipe_sha256,
            tied_embeddings,
            reuse_if_matching=True,
        )
        cuda_bin_dir = select_cuda_bin_dir(repo_root)
        cli_bin_dir = select_quantize_bin_dir(repo_root)
        cand_w = to_work_path(cand_path, repo_root)
        cuda_ld = to_work_path(cuda_bin_dir, repo_root)
        cli_ld = to_work_path(cli_bin_dir, repo_root)
        ppl_bin = to_work_path(cuda_bin_dir / "llama-perplexity", repo_root)
        cli_bin = to_work_path(cli_bin_dir / "llama-cli", repo_root)
        held_txt_w = to_work_path(heldout_txt, repo_root)
        held_kld_w = to_work_path(heldout_kld_base, repo_root)

        k_cmd = (
            f'export LD_LIBRARY_PATH="{cuda_ld}"; '
            f'"{ppl_bin}" -m "{cand_w}" -f "{held_txt_w}" -c {CTX_KLD_EVAL} --chunks {KLD_CHUNKS} '
            f'-ngl 99 -ctk f16 -ctv f16 -fa on -lm none -b {CTX_KLD_EVAL} -ub 128 '
            f'--kl-divergence-base "{held_kld_w}" --kl-divergence'
        )
        k_proc = run_docker_cmd(repo_root, k_cmd, use_gpu=True, timeout_s=420)
        k_out = (k_proc.stdout or "") + "\n" + (k_proc.stderr or "")
        k_state = parse_offload_and_oom(k_out)
        ppl_metrics = parse_perplexity_metrics(k_out)

        prompt_results: list[dict[str, Any]] = []
        all_prompts_ok = True
        for spec in DETERMINISTIC_PROMPTS:
            prompt_q = shlex.quote(spec["prompt"])
            p_cmd = (
                f'export LD_LIBRARY_PATH="{cli_ld}"; '
                f'"{cli_bin}" -m "{cand_w}" -ngl 99 -c {CTX_VRAM_CHECK} -ctk f16 -ctv f16 '
                f'-fa on -lm none -st -n 192 --reasoning off --temp 0 --no-display-prompt -p {prompt_q}'
            )
            p_proc = run_docker_cmd(repo_root, p_cmd, use_gpu=True, timeout_s=180)
            passed, note = _check_prompt_response(spec["id"], p_proc.stdout or "")
            passed = passed and (p_proc.returncode == 0)
            all_prompts_ok = all_prompts_ok and passed
            prompt_results.append({"id": spec["id"], "passed": passed, "note": note})

        ok_overall = (
            (k_proc.returncode == 0)
            and (not k_state["oom"])
            and k_state["offload_ok"]
            and (ppl_metrics["mean_kld"] is not None)
            and all_prompts_ok
        )
        payload = {
            "heldout_kld": ppl_metrics["mean_kld"],
            "heldout_ppl": ppl_metrics["ppl"],
            "heldout_same_top": ppl_metrics["same_top"],
            "prompt_checks_passed": all_prompts_ok,
            "gguf_mib": round(gguf_mib, 2),
            "recipe_sha256": recipe_sha256,
            "prompt_results": prompt_results,
        }
        print(json.dumps(payload, ensure_ascii=False))
        return 0 if ok_overall else 1
    finally:
        if not args.keep_candidate:
            cleanup_candidate(asset_dir)


if __name__ == "__main__":
    sys.exit(main())
