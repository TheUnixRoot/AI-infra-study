#!/usr/bin/env python3
"""Safe PQ2_0 quantization wrapper for Gemma 4 with strict post-quantization tensor layout assertions."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from collections import Counter
from pathlib import Path

from gguf_io import (
    FLOAT_ITEMSIZE,
    GGML_TYPE_NAMES,
    GGML_TYPE_PQ2_0,
    GGML_TYPE_Q4_0,
    GGML_TYPE_Q6_K,
    GGML_TYPE_Q8_0,
    is_gemma4_decoder_linear,
    read_gguf_header,
)

SCRIPT_DIR = Path(__file__).resolve().parent
REPO = SCRIPT_DIR.parent
DOCKER_IMAGE = os.environ.get("DOCKER_IMAGE", "ai-infra-study:llama-cuda12.6")

TYPE_CLI_TO_ID = {
    "q4_0": GGML_TYPE_Q4_0,
    "q6_k": GGML_TYPE_Q6_K,
    "q8_0": GGML_TYPE_Q8_0,
    "pq2_0": GGML_TYPE_PQ2_0,
}


def build_quantize_tensor_args(
    embd_type: str = "q6_k",
    ple_tok_type: str = "q6_k",
    ple_proj_type: str = "q6_k",
) -> list[str]:
    """Explicit regex overrides preventing llama-quantize from collapsing PLE weights to PQ2_0."""
    return [
        "--tensor-type",
        f"^token_embd\\.weight$={embd_type.lower()}",
        "--tensor-type",
        f"^per_layer_token_embd\\.weight$={ple_tok_type.lower()}",
        "--tensor-type",
        f"\\.inp_gate\\.weight$={ple_proj_type.lower()}",
        "--tensor-type",
        f"\\.proj\\.weight$={ple_proj_type.lower()}",
    ]


def assert_pq2_layout(
    gguf_path: Path,
    *,
    allow_ternarize_embd: bool = False,
    expected_embd_type: str = "q6_k",
    expected_ple_tok_type: str = "q6_k",
    expected_ple_proj_type: str = "q6_k",
) -> dict:
    """Inspect a quantized Gemma 4 GGUF and assert zero unintended PQ2_0 leakage."""
    hdr = read_gguf_header(gguf_path)
    tensors = hdr["tensors"]

    expected_embd_id = TYPE_CLI_TO_ID[expected_embd_type.lower()]
    expected_ple_tok_id = TYPE_CLI_TO_ID[expected_ple_tok_type.lower()]
    expected_ple_proj_id = TYPE_CLI_TO_ID[expected_ple_proj_type.lower()]

    leaked_pq2: list[dict] = []
    non_pq2_decoder: list[dict] = []
    mismatched_protected: list[dict] = []
    bucket_type_counts: dict[str, Counter] = {
        "DECODER_LINEAR": Counter(),
        "TOKEN_EMBD": Counter(),
        "PER_LAYER_TOKEN_EMBD": Counter(),
        "PLE_PROJECTIONS": Counter(),
        "CONTINUOUS_OR_OTHER": Counter(),
    }

    for t in tensors:
        name = t["name"]
        ttype = int(t["type"])
        tname = GGML_TYPE_NAMES.get(ttype, f"TYPE_{ttype}")

        if is_gemma4_decoder_linear(name):
            bucket_type_counts["DECODER_LINEAR"][tname] += 1
            if ttype != GGML_TYPE_PQ2_0:
                non_pq2_decoder.append({"name": name, "type": tname, "dims": t["dims"]})
        elif name == "token_embd.weight":
            bucket_type_counts["TOKEN_EMBD"][tname] += 1
            if ttype != expected_embd_id:
                mismatched_protected.append(
                    {"name": name, "expected": expected_embd_type.upper(), "actual": tname}
                )
            if ttype == GGML_TYPE_PQ2_0 and not allow_ternarize_embd:
                leaked_pq2.append({"name": name, "type": tname, "dims": t["dims"]})
        elif name == "per_layer_token_embd.weight":
            bucket_type_counts["PER_LAYER_TOKEN_EMBD"][tname] += 1
            if ttype == GGML_TYPE_PQ2_0:
                leaked_pq2.append({"name": name, "type": tname, "dims": t["dims"]})
            if ttype != expected_ple_tok_id:
                mismatched_protected.append(
                    {"name": name, "expected": expected_ple_tok_type.upper(), "actual": tname}
                )
        elif name.endswith(".inp_gate.weight") or name.endswith(".proj.weight"):
            bucket_type_counts["PLE_PROJECTIONS"][tname] += 1
            if ttype == GGML_TYPE_PQ2_0:
                leaked_pq2.append({"name": name, "type": tname, "dims": t["dims"]})
            if ttype != expected_ple_proj_id:
                mismatched_protected.append(
                    {"name": name, "expected": expected_ple_proj_type.upper(), "actual": tname}
                )
        else:
            bucket_type_counts["CONTINUOUS_OR_OTHER"][tname] += 1
            if ttype == GGML_TYPE_PQ2_0:
                leaked_pq2.append({"name": name, "type": tname, "dims": t["dims"]})

    assert not leaked_pq2, (
        f"PQ2_0 leaked onto protected non-decoder tensors in {gguf_path.name}: {leaked_pq2}"
    )
    assert not non_pq2_decoder, (
        f"Some DECODER_LINEAR tensors in {gguf_path.name} did not quantize to PQ2_0: {non_pq2_decoder}"
    )
    assert not mismatched_protected, (
        f"Protected tensor precision mismatch in {gguf_path.name}: {mismatched_protected}"
    )

    summary = {
        "gguf_file": gguf_path.name,
        "file_mib": round(gguf_path.stat().st_size / (1024 ** 2), 2),
        "n_tensors": len(tensors),
        "allow_ternarize_embd": allow_ternarize_embd,
        "leaked_non_decoder_pq2": 0,
        "non_pq2_decoder": 0,
        "mismatched_protected": 0,
        "bucket_types": {k: dict(v) for k, v in bucket_type_counts.items()},
    }
    return summary


def quantize_to_pq2(
    input_gguf: Path,
    output_gguf: Path,
    *,
    embd_type: str = "q6_k",
    ple_tok_type: str = "q6_k",
    ple_proj_type: str = "q6_k",
    threads: int = 4,
) -> dict:
    """Invoke bin-prism llama-quantize in Docker with explicit PLE protection + layout assert."""
    allow_ternarize_embd = embd_type.lower() == "pq2_0"
    prism_lib = "/work/b3_1_hadamard_bonsai/.build/bin-prism"
    in_c = f"/work/{input_gguf.relative_to(REPO).as_posix()}"
    out_c = f"/work/{output_gguf.relative_to(REPO).as_posix()}"
    output_gguf.parent.mkdir(parents=True, exist_ok=True)
    if output_gguf.exists():
        output_gguf.unlink()

    override_args = build_quantize_tensor_args(
        embd_type=embd_type,
        ple_tok_type=ple_tok_type,
        ple_proj_type=ple_proj_type,
    )
    cmd = [
        "docker",
        "run",
        "--rm",
        "--gpus",
        "all",  # libggml-cuda.so needs libcuda at load time; quantization itself is CPU-only
        "-v",
        f"{REPO}:/work",
        "-e",
        f"LD_LIBRARY_PATH={prism_lib}",
        "-e",
        "CUDA_VISIBLE_DEVICES=-1",
        DOCKER_IMAGE,
        f"{prism_lib}/llama-quantize",
        *override_args,
        in_c,
        out_c,
        "PQ2_0",
        str(threads),
    ]
    subprocess.run(cmd, check=True)
    audit = assert_pq2_layout(
        output_gguf,
        allow_ternarize_embd=allow_ternarize_embd,
        expected_embd_type=embd_type,
        expected_ple_tok_type=ple_tok_type,
        expected_ple_proj_type=ple_proj_type,
    )
    print(f"[ok] PQ2_0 guard passed: {json.dumps(audit)}")
    return audit


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_check = sub.add_parser("verify", help="Verify an existing PQ2_0 GGUF layout")
    p_check.add_argument("gguf", type=Path)
    p_check.add_argument("--embd-type", choices=tuple(TYPE_CLI_TO_ID), default="q6_k")
    p_check.add_argument("--ple-tok-type", choices=("q4_0", "q6_k", "q8_0"), default="q6_k")
    p_check.add_argument("--ple-proj-type", choices=("q4_0", "q6_k", "q8_0"), default="q6_k")
    p_check.add_argument("--allow-ternarize-embd", action="store_true")

    p_quant = sub.add_parser("quantize", help="Quantize Hadamard F16/BF16 GGUF to guarded PQ2_0")
    p_quant.add_argument("-i", "--input", type=Path, required=True)
    p_quant.add_argument("-o", "--output", type=Path, required=True)
    p_quant.add_argument("--embd-type", choices=tuple(TYPE_CLI_TO_ID), default="q6_k")
    p_quant.add_argument("--ple-tok-type", choices=("q4_0", "q6_k", "q8_0"), default="q6_k")
    p_quant.add_argument("--ple-proj-type", choices=("q4_0", "q6_k", "q8_0"), default="q6_k")
    p_quant.add_argument("--threads", type=int, default=4)

    args = parser.parse_args()
    if args.cmd == "verify":
        audit = assert_pq2_layout(
            args.gguf,
            allow_ternarize_embd=args.allow_ternarize_embd or (args.embd_type == "pq2_0"),
            expected_embd_type=args.embd_type,
            expected_ple_tok_type=args.ple_tok_type,
            expected_ple_proj_type=args.ple_proj_type,
        )
        print(json.dumps(audit, indent=2))
    else:
        quantize_to_pq2(
            args.input,
            args.output,
            embd_type=args.embd_type,
            ple_tok_type=args.ple_tok_type,
            ple_proj_type=args.ple_proj_type,
            threads=args.threads,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
