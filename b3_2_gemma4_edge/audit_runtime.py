#!/usr/bin/env python3
"""Fase 0: Audit PrismML-Eng/llama.cpp vs ggml-org/llama.cpp for Gemma 4 & Hadamard."""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
BUILD_B31 = ROOT_DIR / "b3_1_hadamard_bonsai" / ".build"


def run_docker_cmd(bash_cmd: str) -> str:
    cmd = [
        "docker", "run", "--rm", "--gpus", "all",
        "-v", f"{ROOT_DIR}:/work",
        "ai-infra-study:llama-cuda12.6",
        "bash", "-c", bash_cmd,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    return (res.stdout + "\n" + res.stderr).strip()


def probe_binary(bin_rel: str) -> dict[str, object]:
    rev_file = BUILD_B31 / bin_rel / "GIT_REV"
    rev = rev_file.read_text(encoding="utf-8").strip() if rev_file.is_file() else "unknown"

    cmd = (
        f"LD_LIBRARY_PATH=/work/b3_1_hadamard_bonsai/.build/{bin_rel} "
        f"/work/b3_1_hadamard_bonsai/.build/{bin_rel}/llama-quantize --help ; "
        f"echo '---SYMBOLS---' ; "
        f"strings /work/b3_1_hadamard_bonsai/.build/{bin_rel}/libllama.so | "
        f"grep -E '^(gemma4|gemma4-assistant|prism\\.hadamard|prism\\.hadamard\\..*|GGML_TYPE_PQ2_0)$' | sort -u"
    )
    out = run_docker_cmd(cmd)
    help_part, _, sym_part = out.partition("---SYMBOLS---")

    wanted_types = ("PQ2_0", "PTQ1_0", "PQ1_0", "TQ2_0", "TQ1_0", "Q2_0", "Q4_0", "Q4_K_M", "Q6_K")
    supported_quants: dict[str, str] = {}
    for line in help_part.splitlines():
        for qt in wanted_types:
            if re.search(rf"\bor\s+{re.escape(qt)}\b", line):
                supported_quants[qt] = line.strip()

    syms = sorted({s.strip() for s in sym_part.splitlines() if s.strip()})
    return {
        "git_rev": rev,
        "bin_dir": f"b3_1_hadamard_bonsai/.build/{bin_rel}",
        "supports_gemma4_arch": "gemma4" in syms,
        "supports_prism_hadamard_kv": "prism.hadamard" in syms or any(s.startswith("prism.hadamard") for s in syms),
        "supported_quants": supported_quants,
        "symbols_matched": syms,
    }


def inspect_prism_cpp_contract() -> dict[str, object]:
    src = BUILD_B31 / "tmp" / "prism-src" / "src"
    model_cpp = (src / "llama-model.cpp").read_text(encoding="utf-8", errors="replace")
    quant_cpp = (src / "llama-quant.cpp").read_text(encoding="utf-8", errors="replace")
    gemma4_cpp = (src / "models" / "gemma4.cpp").read_text(encoding="utf-8", errors="replace")

    hadamard_allows_gemma4 = "case LLM_ARCH_GEMMA4:" in model_cpp
    fold_block = re.search(r"static const char \* kinds\[\] = \{(.*?)\};", model_cpp, flags=re.S)
    fold_kinds = re.findall(r'"([^"]+)"', fold_block.group(1)) if fold_block else []

    ple_excluded_auto = 'name.find("per_layer_model_proj") == std::string::npos' in quant_cpp
    ple_embd_override = 'std::strcmp(tensor->name, "per_layer_token_embd.weight") == 0' in quant_cpp
    bf16_input_supported = "type != GGML_TYPE_BF16" in quant_cpp and "ggml_bf16_to_fp32_row" in quant_cpp
    uses_build_lora_mm_output = "build_lora_mm(model.output" in gemma4_cpp

    return {
        "hadamard_arch_allowlist_has_gemma4": hadamard_allows_gemma4,
        "is_foldable_weight_kinds": fold_kinds,
        "inverse_weight_names_only_token_embd": 'name != "token_embd.weight"' in model_cpp,
        "bf16_quant_input_supported": bf16_input_supported,
        "gemma4_uses_build_lora_mm_on_output": uses_build_lora_mm_output,
        "cpp_findings": [
            "PrismML-Eng/llama.cpp (rev 43f31f4) natively enables LLM_ARCH_GEMMA4 inside the prism.hadamard switch (llama-model.cpp:2175).",
            "is_foldable_weight only permits attn_q/k/v/qkv/gate/output, ffn_gate/up/down, ssm_out, and output.weight; PLE tensors blk.*.inp_gate.weight, blk.*.proj.weight and per_layer_token_embd.weight MUST stay outside weight_names/inverse_weight_names.",
            "llama-quant.cpp keeps per_layer_model_proj unquantized (F16/F32) and defaults per_layer_token_embd.weight to --token-embedding-type unless --tensor-type per_layer_token_embd=<type> is passed.",
            "WARNING: blk.*.inp_gate.weight and blk.*.proj.weight allow quantization by default in llama-quant.cpp, so PQ2_0 MUST explicitly override --tensor-type inp_gate=<protect> and --tensor-type proj=<protect> to prevent unrotated ternarization.",
        ],
    }


def main() -> int:
    prism = probe_binary("bin-prism")
    upstream = probe_binary("bin-upstream")
    cpp_contract = inspect_prism_cpp_contract()

    selected = {
        "priority": 1,
        "engine": "prism",
        "git_rev": prism["git_rev"],
        "bin_dir": prism["bin_dir"],
        "target_ternary_type": "PQ2_0",
        "ggml_type_id": 142,
        "group_size": 128,
        "bpw": 2.13,
        "fallback_block_multiple_warning": "Tensors with ne[0] % 128 != 0 auto-fallback to Q4_0 in llama-quantize.",
        "gate_passed": bool(
            prism["supports_gemma4_arch"]
            and prism["supports_prism_hadamard_kv"]
            and "PQ2_0" in prism["supported_quants"]
            and cpp_contract["hadamard_arch_allowlist_has_gemma4"]
        ),
    }

    payload = {
        "builds": {"prism": prism, "upstream": upstream},
        "cpp_contract": cpp_contract,
        "selected_runtime": selected,
    }
    out_path = SCRIPT_DIR / "runtime_audit.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[ok] Saved {out_path} (gate_passed={selected['gate_passed']}, target={selected['target_ternary_type']})")
    return 0 if selected["gate_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
