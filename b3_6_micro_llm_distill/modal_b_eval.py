"""Isolated Modal app for Option B Stage 1 (S0-B probe + B-virgin gen_eval).

Strict isolation rules:
- App name: b3-6-micro-llm-probe (independent from b3_5 Modal app).
- Volume mount: qwen4-ladder -> /vol, reading/writing ONLY /vol/b3_6/*.
- Read-only bundle inputs: gen_pack.jsonl and gen_pack_header.json mounted at /bundle/data/.
- Local outputs saved ONLY inside b3_6_micro_llm_distill/artifacts/ and ledger_b.jsonl.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import modal

APP_NAME = "b3-6-micro-llm-probe"
VOLUME_NAME = "qwen4-ladder"
MNT = "/vol"
B36_DIR = "/vol/b3_6"
HF_HOME = "/vol/b3_6/hf"
MODEL_LOCAL_DIR = "/vol/b3_6/models/Qwen3.5-4B"
OUT_DIR = "/vol/b3_6/out"
LORA_DIR = "/vol/b3_6/tmp_loras"
MODEL_ID = "Qwen/Qwen3.5-4B"

VLLM_IMAGE_TAG = (
    "vllm/vllm-openai@sha256:"
    "5db74326d369be645e368454e81e0fd46e5bc0b383996254838bd776ebcd88ae"
)

RATE_USD_H = {
    "L4": 0.74,
    "L40S": 1.99,
}

SCRIPT_DIR = Path(__file__).resolve().parent
LADDER_DATA_DIR = SCRIPT_DIR.parent / "b3_5_qwen4_ladder" / "data"
PACK_LOCAL = LADDER_DATA_DIR / "gen_pack.jsonl"
HEADER_LOCAL = LADDER_DATA_DIR / "gen_pack_header.json"
ARTIFACTS_LOCAL = SCRIPT_DIR / "artifacts"
LEDGER_LOCAL = SCRIPT_DIR / "ledger_b.jsonl"

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=False)

image = (
    modal.Image.from_registry(VLLM_IMAGE_TAG)
    .entrypoint([])
    .dockerfile_commands(
        [
            'RUN ln -sf "$(command -v python3)" /usr/local/bin/python && python --version'
        ]
    )
    .env(
        {
            "HF_HOME": HF_HOME,
            "HF_HUB_ENABLE_HF_TRANSFER": "0",
            "TOKENIZERS_PARALLELISM": "false",
            "PYTHONUNBUFFERED": "1",
        }
    )
    .add_local_file(str(PACK_LOCAL), remote_path="/bundle/data/gen_pack.jsonl")
    .add_local_file(str(HEADER_LOCAL), remote_path="/bundle/data/gen_pack_header.json")
)


# Self-contained worker executed in clean subprocesses inside the Modal GPU container
# so any CUDA/FP8/GDN LoRA crash leaves zero poisoned GPU state for fallbacks.
WORKER_PROBE_PY = r'''
import argparse
import inspect
import json
import math
import subprocess
import sys
import time
import traceback
from pathlib import Path

import torch


def nvidia_smi_mem() -> dict:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.free,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=10,
        ).strip()
        line = out.splitlines()[0]
        parts = [p.strip() for p in line.split(",")]
        return {
            "gpu_name": parts[0],
            "used_mib": int(parts[1]),
            "free_mib": int(parts[2]),
            "total_mib": int(parts[3]),
        }
    except Exception as exc:
        return {"error": repr(exc)}


def extract_top_logprobs(cand, max_k: int = 5) -> dict[str, float]:
    lps = getattr(cand, "logprobs", None)
    if not lps:
        return {}
    first = lps[0]
    if not isinstance(first, dict):
        return {}
    out: dict[str, float] = {}
    items = []
    for tok_id, entry in first.items():
        val = getattr(entry, "logprob", entry)
        try:
            items.append((str(int(tok_id)), float(val)))
        except Exception:
            items.append((str(tok_id), float(val)))
    items.sort(key=lambda x: x[1], reverse=True)
    for k, v in items[:max_k]:
        out[k] = round(v, 6)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--pack-path", required=True)
    ap.add_argument("--mode", choices=["base", "multi_lora"], required=True)
    ap.add_argument("--quantization", choices=["fp8", "bf16"], required=True)
    ap.add_argument("--enable-prefix-caching", choices=["true", "false"], required=True)
    ap.add_argument("--lora-a-dir", default="")
    ap.add_argument("--lora-b-dir", default="")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--max-model-len", type=int, default=8192)
    args = ap.parse_args()

    result = {
        "mode": args.mode,
        "quantization": args.quantization,
        "enable_prefix_caching": args.enable_prefix_caching == "true",
        "max_model_len": args.max_model_len,
        "ok": False,
        "vram_before": nvidia_smi_mem(),
    }

    try:
        import transformers
        import vllm
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams
        from vllm.lora.request import LoRARequest

        result["versions"] = {
            "vllm": getattr(vllm, "__version__", "unknown"),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "cuda_device": torch.cuda.get_device_name(0),
            "cuda_capability": ".".join(map(str, torch.cuda.get_device_capability(0))),
        }

        tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)

        # Pick 2 deterministic real prompts from gen_pack.jsonl (1 code, 1 Spanish/default)
        prompts_raw = {}
        with open(args.pack_path, "r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                it = json.loads(line)
                kind = it.get("kind")
                if "code" not in prompts_raw and (kind in ("code_humaneval", "code_mbpp") or it.get("suite") == "humaneval"):
                    prompts_raw["code"] = it["messages"]
                elif "es" not in prompts_raw and it.get("lang") == "es" and kind == "mc":
                    prompts_raw["es"] = it["messages"]
                if "code" in prompts_raw and "es" in prompts_raw:
                    break
        if "code" not in prompts_raw or "es" not in prompts_raw:
            raise RuntimeError(f"Could not find probe prompts in {args.pack_path}: found={list(prompts_raw.keys())}")

        rendered = {}
        for k, msgs in prompts_raw.items():
            try:
                rendered[k] = tok.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
            except TypeError:
                rendered[k] = tok.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True
                )

        llm_kwargs = dict(
            model=args.model_dir,
            tokenizer=args.model_dir,
            trust_remote_code=True,
            max_model_len=args.max_model_len,
            gpu_memory_utilization=0.90,
            enable_prefix_caching=(args.enable_prefix_caching == "true"),
        )
        if args.quantization == "fp8":
            llm_kwargs["quantization"] = "fp8"
        else:
            llm_kwargs["dtype"] = "bfloat16"

        if args.mode == "multi_lora":
            llm_kwargs["enable_lora"] = True
            llm_kwargs["max_loras"] = 4
            llm_kwargs["max_lora_rank"] = 32

        # Match gen_eval.py multimodal disablement when supported by vLLM signature
        sig_init = inspect.signature(LLM.__init__)
        if "limit_mm_per_prompt" in sig_init.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_init.parameters.values()
        ):
            llm_kwargs["limit_mm_per_prompt"] = {"image": 0, "video": 0}

        t0 = time.perf_counter()
        llm = LLM(**llm_kwargs)
        load_s = round(time.perf_counter() - t0, 3)
        result["load_s"] = load_s
        result["vram_after_load"] = nvidia_smi_mem()

        # Warmup (not timed)
        sp_warm = SamplingParams(temperature=0.0, max_tokens=16)
        _ = llm.generate([rendered["code"], rendered["es"]], sampling_params=sp_warm, use_tqdm=False)

        if args.mode == "base":
            # 1) bs=1 latency & decode tok/s
            sp_1 = SamplingParams(temperature=0.0, max_tokens=256)
            t1 = time.perf_counter()
            out_1 = llm.generate([rendered["code"]], sampling_params=sp_1, use_tqdm=False)
            dt_1 = time.perf_counter() - t1
            ntok_1 = len(out_1[0].outputs[0].token_ids)
            result["bs1"] = {
                "elapsed_s": round(dt_1, 3),
                "completion_tokens": ntok_1,
                "tok_per_s": round(ntok_1 / max(dt_1, 1e-6), 2),
                "finish_reason": out_1[0].outputs[0].finish_reason,
            }

            # 2) Batched 32 prompts throughput (unique small prefix IDs so prefix cache doesn't shortcut all 32)
            batch_prompts = []
            for i in range(32):
                msgs = list(prompts_raw["code" if i % 2 == 0 else "es"])
                msgs[-1] = {"role": msgs[-1]["role"], "content": f"[probe={i}] " + msgs[-1]["content"]}
                batch_prompts.append(
                    tok.apply_chat_template(
                        msgs,
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=False,
                    )
                )
            sp_b = SamplingParams(temperature=0.0, max_tokens=256)
            tb = time.perf_counter()
            out_b = llm.generate(batch_prompts, sampling_params=sp_b, use_tqdm=False)
            dt_b = time.perf_counter() - tb
            tot_prompt = sum(len(o.prompt_token_ids or []) for o in out_b)
            tot_comp = sum(len(o.outputs[0].token_ids or []) for o in out_b)
            result["batched_32"] = {
                "n_requests": len(batch_prompts),
                "elapsed_s": round(dt_b, 3),
                "prompt_tokens": tot_prompt,
                "completion_tokens": tot_comp,
                "agg_tok_per_s": round(tot_comp / max(dt_b, 1e-6), 2),
            }

        else:
            lora_a = LoRARequest("lora_a", 1, args.lora_a_dir)
            lora_b = LoRARequest("lora_b", 2, args.lora_b_dir)

            # 1) Logit & token shift verification on exact same prompt across Base, LoRA A, LoRA B, and repeat LoRA A
            sp_lp = SamplingParams(temperature=0.0, max_tokens=32, logprobs=5)
            probe_prompts = [rendered["code"], rendered["es"]]
            conds = {}
            for cname, req in [
                ("base", None),
                ("lora_a", lora_a),
                ("lora_b", lora_b),
                ("lora_a_repeat", lora_a),
            ]:
                outs = llm.generate(probe_prompts, sampling_params=sp_lp, lora_request=req, use_tqdm=False)
                cond_list = []
                for idx, o in enumerate(outs):
                    c = o.outputs[0]
                    cond_list.append(
                        {
                            "prompt_key": "code" if idx == 0 else "es",
                            "token_ids": list(c.token_ids),
                            "text": c.text,
                            "top_logprobs_step0": extract_top_logprobs(c, max_k=5),
                        }
                    )
                conds[cname] = cond_list

            def compare_pair(c1_list, c2_list):
                diffs = []
                tok_diff_counts = []
                nan_found = False
                for p1, p2 in zip(c1_list, c2_list):
                    lp1 = p1["top_logprobs_step0"]
                    lp2 = p2["top_logprobs_step0"]
                    for v in list(lp1.values()) + list(lp2.values()):
                        if math.isnan(v) or math.isinf(v):
                            nan_found = True
                    common = set(lp1.keys()) & set(lp2.keys())
                    max_lp_diff = max([abs(lp1[k] - lp2[k]) for k in common], default=None)
                    top1_1 = max(lp1.items(), key=lambda kv: kv[1])[0] if lp1 else None
                    top1_2 = max(lp2.items(), key=lambda kv: kv[1])[0] if lp2 else None
                    t1, t2 = p1["token_ids"], p2["token_ids"]
                    min_len = min(len(t1), len(t2))
                    n_tok_diff = sum(1 for a, b in zip(t1[:min_len], t2[:min_len]) if a != b) + abs(len(t1) - len(t2))
                    diffs.append(
                        {
                            "prompt_key": p1["prompt_key"],
                            "common_top5_tokens": len(common),
                            "max_abs_top5_logprob_diff_step0": round(max_lp_diff, 6) if max_lp_diff is not None else None,
                            "top1_token_changed_step0": (top1_1 != top1_2),
                            "token_ids_differ_count": n_tok_diff,
                            "nan_found": nan_found,
                        }
                    )
                    tok_diff_counts.append(n_tok_diff)
                return diffs

            result["logit_check"] = {
                "conditions": conds,
                "a_vs_base": compare_pair(conds["lora_a"], conds["base"]),
                "b_vs_base": compare_pair(conds["lora_b"], conds["base"]),
                "a_vs_b": compare_pair(conds["lora_a"], conds["lora_b"]),
                "a_vs_a_repeat": compare_pair(conds["lora_a"], conds["lora_a_repeat"]),
            }

            # 2) Interleaved Multi-LoRA batch (32 prompts: alternating LoRA A and LoRA B in SAME batch!)
            batch_prompts = []
            for i in range(32):
                msgs = list(prompts_raw["code" if i % 2 == 0 else "es"])
                msgs[-1] = {"role": msgs[-1]["role"], "content": f"[lora-probe={i}] " + msgs[-1]["content"]}
                batch_prompts.append(
                    tok.apply_chat_template(
                        msgs,
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=False,
                    )
                )
            lora_reqs = [lora_a if i % 2 == 0 else lora_b for i in range(32)]
            sp_b = SamplingParams(temperature=0.0, max_tokens=256)
            tb = time.perf_counter()
            list_supported = True
            try:
                out_b = llm.generate(batch_prompts, sampling_params=sp_b, lora_request=lora_reqs, use_tqdm=False)
            except TypeError:
                # Fallback if older signature disallows list lora_request: split A/B sequentially
                list_supported = False
                out_b = (
                    llm.generate(batch_prompts[0::2], sampling_params=sp_b, lora_request=lora_a, use_tqdm=False)
                    + llm.generate(batch_prompts[1::2], sampling_params=sp_b, lora_request=lora_b, use_tqdm=False)
                )
            dt_b = time.perf_counter() - tb
            tot_prompt = sum(len(o.prompt_token_ids or []) for o in out_b)
            tot_comp = sum(len(o.outputs[0].token_ids or []) for o in out_b)
            result["multi_lora_batched_32"] = {
                "n_requests": len(batch_prompts),
                "list_lora_request_in_same_batch": list_supported,
                "elapsed_s": round(dt_b, 3),
                "prompt_tokens": tot_prompt,
                "completion_tokens": tot_comp,
                "agg_tok_per_s": round(tot_comp / max(dt_b, 1e-6), 2),
            }

            # 3) Prefix cache + Multi-LoRA repeated shared-prefix test (ensure prefix cache doesn't crash)
            shared_prompts = [rendered["code"]] * 4 + [rendered["es"]] * 4
            shared_reqs = [lora_a, lora_b, lora_a, lora_b, lora_a, lora_b, lora_a, lora_b]
            sp_pc = SamplingParams(temperature=0.0, max_tokens=32, logprobs=5)
            out_pc = llm.generate(
                shared_prompts,
                sampling_params=sp_pc,
                lora_request=(shared_reqs if list_supported else lora_a),
                use_tqdm=False,
            )
            pc_consistent = True
            if list_supported and len(out_pc) == 8:
                if (
                    out_pc[0].outputs[0].token_ids == out_pc[1].outputs[0].token_ids
                    and out_pc[0].outputs[0].logprobs[0] == out_pc[1].outputs[0].logprobs[0]
                ):
                    # LoRA A and LoRA B produced identical output on same shared prefix -> prefix cache bleed!
                    pc_consistent = False
            result["prefix_cache_multi_lora_check"] = {
                "completed": True,
                "no_prefix_bleed_between_a_and_b": pc_consistent,
            }

        result["vram_after_run"] = nvidia_smi_mem()
        result["ok"] = True
    except Exception as exc:
        result["ok"] = False
        result["error"] = repr(exc)
        result["traceback"] = traceback.format_exc()

    Path(args.out_json).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
'''


def _parse_vllm_logs(log_text: str) -> dict[str, Any]:
    parsed: dict[str, Any] = {}
    m = re.search(r"Model loading took ([0-9.]+) GiB(?: memory)?", log_text)
    if m:
        parsed["model_loading_gib"] = float(m.group(1))
    m = re.search(r"Available KV cache memory:\s*([0-9.]+)\s*GiB", log_text)
    if m:
        parsed["kv_cache_gib"] = float(m.group(1))
    m = re.search(r"GPU KV cache size:\s*([0-9,]+)\s*tokens", log_text)
    if m:
        parsed["kv_cache_tokens"] = int(m.group(1).replace(",", ""))
    m = re.search(r"Maximum concurrency for [0-9,]+ tokens per request:\s*([0-9.]+)x", log_text)
    if m:
        parsed["max_concurrency_at_8192"] = float(m.group(1))
    m = re.search(r"torch\.compile takes ([0-9.]+) s", log_text)
    if m:
        parsed["torch_compile_s"] = float(m.group(1))
    if "Using Triton LoRA backend" in log_text or "LoRA" in log_text:
        lora_lines = [ln.strip() for ln in log_text.splitlines() if "lora" in ln.lower() or "packed" in ln.lower()][-20:]
        parsed["lora_log_excerpt"] = lora_lines
    return parsed


def _ensure_model_downloaded() -> dict[str, Any]:
    t0 = time.perf_counter()
    model_dir = Path(MODEL_LOCAL_DIR)
    cfg_path = model_dir / "config.json"
    already_cached = cfg_path.exists() and any(model_dir.glob("*.safetensors"))
    if not already_cached:
        from huggingface_hub import snapshot_download

        model_dir.mkdir(parents=True, exist_ok=True)
        snapshot_download(
            repo_id=MODEL_ID,
            local_dir=str(model_dir),
            allow_patterns=["*.json", "*.safetensors", "tokenizer*", "*.py", "vocab*", "merges*"],
        )
    dt = round(time.perf_counter() - t0, 3)
    return {"already_cached": already_cached, "download_s": dt, "model_dir": str(model_dir)}


def _inspect_model_and_build_loras() -> dict[str, Any]:
    """Inspect exact on-disk checkpoint keys & vLLM Qwen3.5 LoRA mappings, then create 4 synthetic LoRAs."""
    import inspect
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    model_dir = Path(MODEL_LOCAL_DIR)
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))

    # Inspect vLLM Qwen3_5 LoRA definitions
    vllm_info: dict[str, Any] = {}
    try:
        import vllm.model_executor.models.qwen3_5 as q35_mod

        vllm_info["qwen3_5_module_attrs"] = [a for a in dir(q35_mod) if "Qwen3_5" in a]
        for cls_name in ["Qwen3_5ForConditionalGeneration", "Qwen3_5ForCausalLM"]:
            cls = getattr(q35_mod, cls_name, None)
            if cls is not None:
                vllm_info[cls_name] = {
                    "packed_modules_mapping": getattr(cls, "packed_modules_mapping", None),
                    "hf_to_vllm_mapper": repr(getattr(cls, "hf_to_vllm_mapper", None)),
                    "supports_lora": getattr(cls, "supports_lora", None),
                }
        try:
            import vllm.lora.lora_model as lora_model_mod

            vllm_info["lora_from_local_ckpt_src"] = inspect.getsource(
                lora_model_mod.LoRAModel.from_local_checkpoint
            )[:2500]
        except Exception as exc:
            vllm_info["lora_models_err"] = repr(exc)
    except Exception as exc:
        vllm_info["inspect_err"] = repr(exc)

    # Read 2D projection shapes directly from safetensors headers (zero weight copy into RAM!)
    st_files = sorted(model_dir.glob("*.safetensors"))
    layer0_keys: list[dict[str, Any]] = []
    attn_keys: list[tuple[str, tuple[int, int]]] = []
    gdn_keys: list[tuple[str, tuple[int, int]]] = []
    mlp_keys: list[tuple[str, tuple[int, int]]] = []
    all_2d_layer_keys: list[str] = []

    for sf in st_files:
        with safe_open(str(sf), framework="pt", device="cpu") as f:
            for k in f.keys():
                if not k.endswith(".weight"):
                    continue
                if not (k.startswith("model.language_model.layers.") or k.startswith("model.layers.")):
                    continue
                sl = f.get_slice(k)
                shape = tuple(sl.get_shape())
                if len(shape) != 2:
                    continue
                all_2d_layer_keys.append(k)
                if ".layers.0." in k or ".layers.3." in k:
                    layer0_keys.append({"key": k, "shape": list(shape)})
                if ".self_attn." in k:
                    attn_keys.append((k, shape))
                elif ".linear_attn." in k:
                    gdn_keys.append((k, shape))
                elif ".mlp." in k:
                    mlp_keys.append((k, shape))

    # Extract leaf projection names for Config 1 vs Config 2
    attn_modules = sorted({k.rsplit(".", 2)[-2] for k, _ in attn_keys})
    gdn_modules = sorted({k.rsplit(".", 2)[-2] for k, _ in gdn_keys})
    mlp_modules = sorted({k.rsplit(".", 2)[-2] for k, _ in mlp_keys})

    # Inspect how vLLM LoRAModel.from_local_checkpoint parses LoRA module names
    def write_synthetic_lora(out_dir: Path, seed: int, include_gdn: bool) -> dict[str, Any]:
        out_dir.mkdir(parents=True, exist_ok=True)
        r = 32
        alpha = 32
        targets = sorted(set(attn_modules + mlp_modules + (gdn_modules if include_gdn else [])))
        pairs = attn_keys + mlp_keys + (gdn_keys if include_gdn else [])

        # Determine PEFT key prefix: safetensors keys start with e.g. "model.language_model.layers..."
        # Wait: check whether vLLM applies hf_to_vllm_mapper to LoRA weights by testing vLLM mapper if available!
        sample_k = pairs[0][0] if pairs else ""
        g = torch.Generator(device="cpu").manual_seed(seed)
        tensors: dict[str, torch.Tensor] = {}
        for k, (out_f, in_f) in pairs:
            # Standard PEFT format from HF checkpoint key: base_model.model.<key_without_.weight>.lora_{A,B}.weight
            base_name = f"base_model.model.{k[:-7]}"
            a = torch.randn((r, in_f), generator=g, dtype=torch.bfloat16) * 0.01
            b = torch.randn((out_f, r), generator=g, dtype=torch.bfloat16) * 0.02
            tensors[f"{base_name}.lora_A.weight"] = a
            tensors[f"{base_name}.lora_B.weight"] = b

        save_file(tensors, str(out_dir / "adapter_model.safetensors"))
        adapter_cfg = {
            "peft_type": "LORA",
            "task_type": "CAUSAL_LM",
            "r": r,
            "lora_alpha": alpha,
            "lora_dropout": 0.0,
            "bias": "none",
            "fan_in_fan_out": False,
            "target_modules": targets,
            "base_model_name_or_path": str(model_dir),
        }
        (out_dir / "adapter_config.json").write_text(json.dumps(adapter_cfg, indent=2), encoding="utf-8")
        total_bytes = (out_dir / "adapter_model.safetensors").stat().st_size
        return {
            "dir": str(out_dir),
            "seed": seed,
            "include_gdn": include_gdn,
            "r": r,
            "lora_alpha": alpha,
            "target_modules": targets,
            "n_target_linears": len(pairs),
            "n_tensors": len(tensors),
            "size_mib": round(total_bytes / (1024 * 1024), 2),
            "sample_lora_key": next(iter(tensors.keys()), ""),
            "sample_ckpt_key": sample_k,
        }

    cfg1_a = write_synthetic_lora(Path(LORA_DIR) / "cfg1_a", seed=101, include_gdn=True)
    cfg1_b = write_synthetic_lora(Path(LORA_DIR) / "cfg1_b", seed=202, include_gdn=True)
    cfg2_a = write_synthetic_lora(Path(LORA_DIR) / "cfg2_a", seed=101, include_gdn=False)
    cfg2_b = write_synthetic_lora(Path(LORA_DIR) / "cfg2_b", seed=202, include_gdn=False)

    return {
        "model_config_summary": {
            "architectures": cfg.get("architectures"),
            "text_config_keys": list((cfg.get("text_config") or cfg).keys()),
            "num_hidden_layers": (cfg.get("text_config") or cfg).get("num_hidden_layers"),
            "layer_types": (cfg.get("text_config") or cfg).get("layer_types"),
            "vocab_size": (cfg.get("text_config") or cfg).get("vocab_size"),
        },
        "vllm_qwen3_5_info": vllm_info,
        "checkpoint_2d_summary": {
            "attn_modules": attn_modules,
            "attn_count": len(attn_keys),
            "gdn_modules": gdn_modules,
            "gdn_count": len(gdn_keys),
            "mlp_modules": mlp_modules,
            "mlp_count": len(mlp_keys),
            "sample_layer0_3": layer0_keys,
        },
        "synthetic_loras": {
            "cfg1_a": cfg1_a,
            "cfg1_b": cfg1_b,
            "cfg2_a": cfg2_a,
            "cfg2_b": cfg2_b,
        },
    }


def _run_probe_worker(
    mode: str,
    quantization: str,
    enable_prefix_caching: bool,
    lora_a_dir: str = "",
    lora_b_dir: str = "",
    sub_timeout: int = 360,
) -> dict[str, Any]:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as wf:
        wf.write(WORKER_PROBE_PY)
        worker_py = wf.name
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as jf:
        out_json = jf.name

    cmd = [
        sys.executable,
        worker_py,
        "--model-dir",
        MODEL_LOCAL_DIR,
        "--pack-path",
        "/bundle/data/gen_pack.jsonl",
        "--mode",
        mode,
        "--quantization",
        quantization,
        "--enable-prefix-caching",
        "true" if enable_prefix_caching else "false",
        "--out-json",
        out_json,
        "--max-model-len",
        "8192",
    ]
    if lora_a_dir and lora_b_dir:
        cmd.extend(["--lora-a-dir", lora_a_dir, "--lora-b-dir", lora_b_dir])

    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=sub_timeout,
        )
        wall_s = round(time.perf_counter() - t0, 3)
        raw_log = proc.stdout or ""
        returncode = proc.returncode
    except subprocess.TimeoutExpired as exc:
        wall_s = round(time.perf_counter() - t0, 3)
        raw_log = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
        returncode = -999

    parsed_worker = {}
    if Path(out_json).exists() and Path(out_json).stat().st_size > 0:
        try:
            parsed_worker = json.loads(Path(out_json).read_text(encoding="utf-8"))
        except Exception as exc:
            parsed_worker = {"json_parse_err": repr(exc)}

    for p in (worker_py, out_json):
        try:
            os.remove(p)
        except OSError:
            pass

    log_tail = raw_log[-8000:] if len(raw_log) > 8000 else raw_log
    return {
        "returncode": returncode,
        "wall_s": wall_s,
        "vllm_log_metrics": _parse_vllm_logs(raw_log),
        "worker": parsed_worker,
        "log_tail": log_tail,
    }


@app.function(
    image=image,
    volumes={MNT: vol},
    gpu="L4",
    timeout=900,
    retries=0,
    max_containers=1,
)
def s0_b_probe() -> dict[str, Any]:
    """Block 2 S0-B probe on 1x L4: FP8/BF16 load, Config 1 (attn+GDN+MLP) vs Config 2 (attn+MLP) Multi-LoRA."""
    t_start = time.perf_counter()
    os.environ["VLLM_CACHE_ROOT"] = "/vol/b3_6/vllm_cache"
    for d in [B36_DIR, HF_HOME, MODEL_LOCAL_DIR, OUT_DIR, LORA_DIR, "/vol/b3_6/vllm_cache"]:
        Path(d).mkdir(parents=True, exist_ok=True)

    dl_info = _ensure_model_downloaded()
    anatomy = _inspect_model_and_build_loras()
    loras = anatomy["synthetic_loras"]

    probe_runs: dict[str, Any] = {}

    # 1) Base model (no LoRA): try fp8 + prefix_caching=True first
    base_fp8 = _run_probe_worker(
        mode="base",
        quantization="fp8",
        enable_prefix_caching=True,
        sub_timeout=360,
    )
    probe_runs["base_fp8_pc"] = base_fp8
    base_pc_ok = True
    working_quant = "fp8"

    if not base_fp8["worker"].get("ok"):
        # Check if prefix caching alone caused FP8/GDN failure, or if FP8 itself failed on L4/GDN
        base_fp8_nopc = _run_probe_worker(
            mode="base",
            quantization="fp8",
            enable_prefix_caching=False,
            sub_timeout=240,
        )
        probe_runs["base_fp8_nopc"] = base_fp8_nopc
        if base_fp8_nopc["worker"].get("ok"):
            working_quant = "fp8"
            base_pc_ok = False
        else:
            # Fallback to BF16 as specified in Block 2
            base_bf16 = _run_probe_worker(
                mode="base",
                quantization="bf16",
                enable_prefix_caching=True,
                sub_timeout=240,
            )
            probe_runs["base_bf16_pc"] = base_bf16
            if base_bf16["worker"].get("ok"):
                working_quant = "bf16"
                base_pc_ok = True
            else:
                base_bf16_nopc = _run_probe_worker(
                    mode="base",
                    quantization="bf16",
                    enable_prefix_caching=False,
                    sub_timeout=240,
                )
                probe_runs["base_bf16_nopc"] = base_bf16_nopc
                working_quant = "bf16" if base_bf16_nopc["worker"].get("ok") else "failed"
                base_pc_ok = False

    # Identify active base result
    active_base = None
    for key in ["base_fp8_pc", "base_fp8_nopc", "base_bf16_pc", "base_bf16_nopc"]:
        if key in probe_runs and probe_runs[key]["worker"].get("ok"):
            active_base = (key, probe_runs[key])
            break

    # 2) Multi-LoRA Config 1 (attn + GDN + MLP)
    cfg1_key = None
    cfg2_key = None
    active_lora = None
    config_selected = "none"

    if active_base is not None:
        cfg1_res = _run_probe_worker(
            mode="multi_lora",
            quantization=working_quant,
            enable_prefix_caching=True,
            lora_a_dir=loras["cfg1_a"]["dir"],
            lora_b_dir=loras["cfg1_b"]["dir"],
            sub_timeout=360,
        )
        cfg1_key = f"cfg1_full_gdn_{working_quant}_pc"
        probe_runs[cfg1_key] = cfg1_res

        if not cfg1_res["worker"].get("ok") and not base_pc_ok:
            cfg1_nopc = _run_probe_worker(
                mode="multi_lora",
                quantization=working_quant,
                enable_prefix_caching=False,
                lora_a_dir=loras["cfg1_a"]["dir"],
                lora_b_dir=loras["cfg1_b"]["dir"],
                sub_timeout=240,
            )
            cfg1_key = f"cfg1_full_gdn_{working_quant}_nopc"
            probe_runs[cfg1_key] = cfg1_nopc

        if probe_runs[cfg1_key]["worker"].get("ok"):
            config_selected = "config1_attn_gdn_mlp"
            active_lora = probe_runs[cfg1_key]
        else:
            # If Config 1 failed under FP8, also test Config 1 under BF16 to isolate FP8-LoRA vs GDN-LoRA incompatibility
            if working_quant == "fp8":
                cfg1_bf16 = _run_probe_worker(
                    mode="multi_lora",
                    quantization="bf16",
                    enable_prefix_caching=True if base_pc_ok else False,
                    lora_a_dir=loras["cfg1_a"]["dir"],
                    lora_b_dir=loras["cfg1_b"]["dir"],
                    sub_timeout=240,
                )
                cfg1_bf16_key = f"cfg1_full_gdn_bf16_{'pc' if base_pc_ok else 'nopc'}"
                probe_runs[cfg1_bf16_key] = cfg1_bf16
                if cfg1_bf16["worker"].get("ok"):
                    config_selected = "config1_attn_gdn_mlp"
                    active_lora = cfg1_bf16

            if active_lora is None:
                # Automatic fallback to Config 2 (attn + MLP, leaving GDN frozen)
                cfg2_res = _run_probe_worker(
                    mode="multi_lora",
                    quantization=working_quant,
                    enable_prefix_caching=True if base_pc_ok else False,
                    lora_a_dir=loras["cfg2_a"]["dir"],
                    lora_b_dir=loras["cfg2_b"]["dir"],
                    sub_timeout=240,
                )
                cfg2_key = f"cfg2_attn_mlp_{working_quant}_{'pc' if base_pc_ok else 'nopc'}"
                probe_runs[cfg2_key] = cfg2_res

                if not cfg2_res["worker"].get("ok") and working_quant == "fp8":
                    cfg2_bf16 = _run_probe_worker(
                        mode="multi_lora",
                        quantization="bf16",
                        enable_prefix_caching=base_pc_ok,
                        lora_a_dir=loras["cfg2_a"]["dir"],
                        lora_b_dir=loras["cfg2_b"]["dir"],
                        sub_timeout=240,
                    )
                    cfg2_key = f"cfg2_attn_mlp_bf16_{'pc' if base_pc_ok else 'nopc'}"
                    probe_runs[cfg2_key] = cfg2_bf16

                if probe_runs[cfg2_key]["worker"].get("ok"):
                    config_selected = "config2_attn_mlp"
                    active_lora = probe_runs[cfg2_key]

    # Verify logit shift in active_lora
    logit_shift_ok = False
    max_lp_diff_a_base = 0.0
    max_lp_diff_b_base = 0.0
    max_lp_diff_a_b = 0.0
    any_token_changed = False
    no_nan = True
    if active_lora is not None:
        lc = active_lora["worker"].get("logit_check", {})
        for entry in lc.get("a_vs_base", []):
            d = entry.get("max_abs_top5_logprob_diff_step0")
            if d is not None:
                max_lp_diff_a_base = max(max_lp_diff_a_base, d)
            if entry.get("token_ids_differ_count", 0) > 0 or entry.get("top1_token_changed_step0"):
                any_token_changed = True
            if entry.get("nan_found"):
                no_nan = False
        for entry in lc.get("b_vs_base", []):
            d = entry.get("max_abs_top5_logprob_diff_step0")
            if d is not None:
                max_lp_diff_b_base = max(max_lp_diff_b_base, d)
            if entry.get("token_ids_differ_count", 0) > 0 or entry.get("top1_token_changed_step0"):
                any_token_changed = True
            if entry.get("nan_found"):
                no_nan = False
        for entry in lc.get("a_vs_b", []):
            d = entry.get("max_abs_top5_logprob_diff_step0")
            if d is not None:
                max_lp_diff_a_b = max(max_lp_diff_a_b, d)
            if entry.get("token_ids_differ_count", 0) > 0 or entry.get("top1_token_changed_step0"):
                any_token_changed = True
        logit_shift_ok = (
            no_nan
            and max_lp_diff_a_base > 1e-3
            and max_lp_diff_b_base > 1e-3
            and max_lp_diff_a_b > 1e-3
        )

    kv_lora_gib = None
    if active_lora is not None:
        kv_lora_gib = active_lora.get("vllm_log_metrics", {}).get("kv_cache_gib")

    if config_selected == "config1_attn_gdn_mlp" and logit_shift_ok and (kv_lora_gib is None or kv_lora_gib >= 2.0):
        verdict = "full_gdn_lora"
    elif config_selected == "config2_attn_mlp" and logit_shift_ok and (kv_lora_gib is None or kv_lora_gib >= 2.0):
        verdict = "attn_mlp_fallback"
    else:
        verdict = "fail_use_B2_3"

    wall_total_s = round(time.perf_counter() - t_start, 3)
    gpu_time_s = round(sum(r.get("wall_s", 0.0) for r in probe_runs.values()), 3)
    est_usd = round((wall_total_s / 3600.0) * RATE_USD_H["L4"], 4)

    summary = {
        "verdict_G_B_S0": verdict,
        "base_loaded_cleanly": active_base is not None,
        "base_working_profile": active_base[0] if active_base else None,
        "working_quantization": working_quant,
        "prefix_caching_ok_on_base": base_pc_ok,
        "lora_config_selected": config_selected,
        "logit_shift_verified": logit_shift_ok,
        "any_output_token_changed": any_token_changed,
        "max_abs_logprob_diff_a_vs_base": max_lp_diff_a_base,
        "max_abs_logprob_diff_b_vs_base": max_lp_diff_b_base,
        "max_abs_logprob_diff_a_vs_b": max_lp_diff_a_b,
        "base_vram_after_load_mib": active_base[1]["worker"].get("vram_after_load", {}) if active_base else None,
        "base_kv_cache_gib": active_base[1]["vllm_log_metrics"].get("kv_cache_gib") if active_base else None,
        "base_kv_cache_tokens": active_base[1]["vllm_log_metrics"].get("kv_cache_tokens") if active_base else None,
        "base_bs1_tok_s": active_base[1]["worker"].get("bs1", {}).get("tok_per_s") if active_base else None,
        "base_batched_32_tok_s": active_base[1]["worker"].get("batched_32", {}).get("agg_tok_per_s") if active_base else None,
        "lora_vram_after_load_mib": active_lora["worker"].get("vram_after_load", {}) if active_lora else None,
        "lora_kv_cache_gib": kv_lora_gib,
        "lora_kv_cache_tokens": active_lora["vllm_log_metrics"].get("kv_cache_tokens") if active_lora else None,
        "lora_batched_32_tok_s": active_lora["worker"].get("multi_lora_batched_32", {}).get("agg_tok_per_s") if active_lora else None,
        "list_lora_request_in_same_batch": active_lora["worker"].get("multi_lora_batched_32", {}).get("list_lora_request_in_same_batch") if active_lora else None,
        "container_wall_s": wall_total_s,
        "probe_subprocesses_s": gpu_time_s,
        "est_usd_l4": est_usd,
    }

    report = {
        "schema": "b3_6.s0_b_probe.v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": MODEL_ID,
        "vllm_image": VLLM_IMAGE_TAG,
        "download_info": dl_info,
        "anatomy": anatomy,
        "summary": summary,
        "runs": probe_runs,
    }

    out_path = Path(OUT_DIR) / "s0_b_probe.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    vol.commit()
    return report


def _run_virgin_eval_impl(
    gpu_name: str,
    quantization: str,
    enable_prefix_caching: bool,
    batch_size: int,
) -> tuple[dict[str, Any], bytes]:
    """Run full 2,195-item gen_pack evaluation on Qwen/Qwen3.5-4B (virgin, no LoRA)."""
    import inspect
    import torch
    import transformers
    import vllm
    from vllm import LLM, SamplingParams

    t_total = time.perf_counter()
    os.environ["VLLM_CACHE_ROOT"] = "/vol/b3_6/vllm_cache"
    for d in [B36_DIR, HF_HOME, MODEL_LOCAL_DIR, OUT_DIR, "/vol/b3_6/vllm_cache"]:
        Path(d).mkdir(parents=True, exist_ok=True)

    dl_info = _ensure_model_downloaded()
    header = json.loads(Path("/bundle/data/gen_pack_header.json").read_text(encoding="utf-8"))
    items = [
        json.loads(line)
        for line in Path("/bundle/data/gen_pack.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    llm_kwargs: dict[str, Any] = dict(
        model=MODEL_LOCAL_DIR,
        tokenizer=MODEL_LOCAL_DIR,
        trust_remote_code=True,
        max_model_len=8192,
        gpu_memory_utilization=0.90,
        enable_prefix_caching=enable_prefix_caching,
    )
    if quantization == "fp8":
        llm_kwargs["quantization"] = "fp8"
    else:
        llm_kwargs["dtype"] = "bfloat16"

    sig_init = inspect.signature(LLM.__init__)
    if "limit_mm_per_prompt" in sig_init.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_init.parameters.values()
    ):
        llm_kwargs["limit_mm_per_prompt"] = {"image": 0, "video": 0}

    t_load = time.perf_counter()
    llm = LLM(**llm_kwargs)
    load_s = round(time.perf_counter() - t_load, 3)

    # Read free/used VRAM via nvidia-smi
    try:
        smi = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.free,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=10,
        ).strip().splitlines()[0]
        parts = [p.strip() for p in smi.split(",")]
        vram_info = {
            "gpu_name": parts[0],
            "used_mib": int(parts[1]),
            "free_mib": int(parts[2]),
            "total_mib": int(parts[3]),
        }
    except Exception as exc:
        vram_info = {"error": repr(exc)}

    sampling_cfgs = header.get("sampling", {})
    sampling_by_kind = header.get("sampling_by_kind", {})
    by_prof: dict[str, list[dict[str, Any]]] = {}
    for it in items:
        prof = it.get("profile") or sampling_by_kind.get(it["kind"], "default")
        by_prof.setdefault(prof, []).append(it)

    pred_rows: list[dict[str, Any]] = []
    t_gen = time.perf_counter()
    tot_prompt_tokens = 0
    tot_completion_tokens = 0

    for prof, plist in by_prof.items():
        scfg = sampling_cfgs.get(prof) or sampling_cfgs["default"]
        sp = SamplingParams(
            temperature=float(scfg["temperature"]),
            top_p=float(scfg["top_p"]),
            seed=int(scfg["seed"]),
            max_tokens=int(scfg["max_tokens"]),
        )
        en_think = bool(scfg.get("enable_thinking", False))

        for start in range(0, len(plist), batch_size):
            batch = plist[start : start + batch_size]
            tb = time.perf_counter()
            outs = llm.chat(
                [it["messages"] for it in batch],
                sampling_params=sp,
                chat_template_kwargs={"enable_thinking": en_think},
                use_tqdm=False,
            )
            dt = round(time.perf_counter() - tb, 3)
            for it, o in zip(batch, outs):
                cand = o.outputs[0]
                ptok = len(o.prompt_token_ids or [])
                ctok = len(cand.token_ids or [])
                tot_prompt_tokens += ptok
                tot_completion_tokens += ctok
                pred_rows.append(
                    {
                        "id": it["id"],
                        "suite": it["suite"],
                        "kind": it["kind"],
                        "lang": it["lang"],
                        "domain": it["domain"],
                        "rung": "b_virgin",
                        "profile": prof,
                        "text": cand.text,
                        "finish_reason": cand.finish_reason,
                        "prompt_tokens": ptok,
                        "completion_tokens": ctok,
                        "batch_s": dt,
                    }
                )
            print(
                f"[b_virgin] profile={prof} done={min(start + batch_size, len(plist))}/{len(plist)} "
                f"batch_s={dt} cum_comp_tok={tot_completion_tokens}",
                flush=True,
            )

    gen_s = round(time.perf_counter() - t_gen, 3)
    # Sort back into exact gen_pack.jsonl id order for clean inspection
    order_idx = {it["id"]: idx for idx, it in enumerate(items)}
    pred_rows.sort(key=lambda r: order_idx.get(r["id"], 999999))

    jsonl_text = "\n".join(json.dumps(r, ensure_ascii=False) for r in pred_rows) + "\n"
    jsonl_bytes = jsonl_text.encode("utf-8")
    pred_sha256 = hashlib.sha256(jsonl_bytes).hexdigest()
    gz_bytes = gzip.compress(jsonl_bytes, compresslevel=6)

    wall_s = round(time.perf_counter() - t_total, 3)
    rate = RATE_USD_H[gpu_name]
    est_usd = round((wall_s / 3600.0) * rate, 4)

    meta = {
        "schema": "b3_6.gen_meta.v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "rung": "b_virgin",
        "model_id": MODEL_ID,
        "model_dir": MODEL_LOCAL_DIR,
        "gpu": gpu_name,
        "rate_usd_h": rate,
        "quantization": quantization,
        "enable_prefix_caching": enable_prefix_caching,
        "batch_size": batch_size,
        "vllm_version": getattr(vllm, "__version__", "unknown"),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "vllm_image": VLLM_IMAGE_TAG,
        "pack_sha256": header.get("pack_sha256"),
        "items": len(pred_rows),
        "pred_sha256": pred_sha256,
        "download_info": dl_info,
        "load_s": load_s,
        "gen_s": gen_s,
        "container_wall_s": wall_s,
        "est_usd": est_usd,
        "prompt_tokens_total": tot_prompt_tokens,
        "completion_tokens_total": tot_completion_tokens,
        "agg_gen_tok_per_s": round(tot_completion_tokens / max(gen_s, 1e-6), 2),
        "vram_after_load": vram_info,
    }

    (Path(OUT_DIR) / "gen_b_virgin.jsonl").write_bytes(jsonl_bytes)
    (Path(OUT_DIR) / "gen_b_virgin_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    vol.commit()
    return meta, gz_bytes


@app.function(
    image=image,
    volumes={MNT: vol},
    gpu="L4",
    timeout=2400,
    retries=0,
    max_containers=1,
)
def b_virgin_eval_l4(
    quantization: str = "bf16",
    enable_prefix_caching: bool = False,
    batch_size: int = 256,
) -> tuple[dict[str, Any], bytes]:
    return _run_virgin_eval_impl("L4", quantization, enable_prefix_caching, batch_size)


@app.function(
    image=image,
    volumes={MNT: vol},
    gpu="L40S",
    timeout=1500,
    retries=0,
    max_containers=1,
)
def b_virgin_eval_l40s(
    quantization: str = "bf16",
    enable_prefix_caching: bool = False,
    batch_size: int = 256,
) -> tuple[dict[str, Any], bytes]:
    return _run_virgin_eval_impl("L40S", quantization, enable_prefix_caching, batch_size)


def _append_ledger(entry: dict[str, Any]) -> None:
    LEDGER_LOCAL.parent.mkdir(parents=True, exist_ok=True)
    cum = 0.0
    if LEDGER_LOCAL.exists():
        for line in LEDGER_LOCAL.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    cum += float(json.loads(line).get("est_usd", 0.0))
                except Exception:
                    pass
    entry["cum_usd"] = round(cum + float(entry.get("est_usd", 0.0)), 4)
    with LEDGER_LOCAL.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")


@app.local_entrypoint()
def main(
    mode: str = "s0-b",
    gpu: str = "L4",
    quantization: str = "auto",
    enable_prefix_caching: str = "auto",
    batch_size: int = 256,
) -> None:
    ARTIFACTS_LOCAL.mkdir(parents=True, exist_ok=True)

    if mode == "s0-b":
        report = s0_b_probe.remote()
        out_path = ARTIFACTS_LOCAL / "s0_b_probe.json"
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        s = report["summary"]
        _append_ledger(
            {
                "ts_utc": report["timestamp_utc"],
                "phase": "s0_b_probe",
                "gpu": "L4",
                "rate_usd_h": RATE_USD_H["L4"],
                "wall_s": s["container_wall_s"],
                "est_usd": s["est_usd_l4"],
                "status": s["verdict_G_B_S0"],
                "notes": (
                    f"base_ok={s['base_loaded_cleanly']}, quant={s['working_quantization']}, "
                    f"pc_ok={s['prefix_caching_ok_on_base']}, lora={s['lora_config_selected']}"
                ),
            }
        )
        print(json.dumps(s, indent=2, ensure_ascii=False))
        return

    if mode == "eval-virgin":
        probe_path = ARTIFACTS_LOCAL / "s0_b_probe.json"
        probe_summary = {}
        if probe_path.exists():
            probe_summary = json.loads(probe_path.read_text(encoding="utf-8")).get("summary", {})
            if not probe_summary.get("base_loaded_cleanly", False):
                raise RuntimeError("S0-B showed base Qwen3.5-4B failed to load cleanly; aborting Block 3.")

        q = quantization
        if q == "auto":
            q = probe_summary.get("working_quantization", "bf16")
            if q not in ("fp8", "bf16"):
                q = "bf16"

        if enable_prefix_caching == "auto":
            pc = bool(probe_summary.get("prefix_caching_ok_on_base", False))
        else:
            pc = enable_prefix_caching.lower() == "true"

        gpu_u = gpu.upper()
        if gpu_u == "L4":
            meta, gz_bytes = b_virgin_eval_l4.remote(
                quantization=q, enable_prefix_caching=pc, batch_size=batch_size
            )
        elif gpu_u == "L40S":
            meta, gz_bytes = b_virgin_eval_l40s.remote(
                quantization=q, enable_prefix_caching=pc, batch_size=batch_size
            )
        else:
            raise ValueError(f"Unsupported gpu={gpu}; choose L4 or L40S")

        raw_bytes = gzip.decompress(gz_bytes)
        actual_sha = hashlib.sha256(raw_bytes).hexdigest()
        if actual_sha != meta["pred_sha256"]:
            raise RuntimeError(
                f"SHA-256 mismatch transferring gen_b_virgin.jsonl: {actual_sha} != {meta['pred_sha256']}"
            )

        pred_path = ARTIFACTS_LOCAL / "gen_b_virgin.jsonl"
        meta_path = ARTIFACTS_LOCAL / "gen_b_virgin_meta.json"
        pred_path.write_bytes(raw_bytes)
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

        _append_ledger(
            {
                "ts_utc": meta["timestamp_utc"],
                "phase": "b_virgin_eval",
                "gpu": gpu_u,
                "rate_usd_h": meta["rate_usd_h"],
                "wall_s": meta["container_wall_s"],
                "est_usd": meta["est_usd"],
                "status": "ok",
                "notes": (
                    f"items={meta['items']}, quant={q}, pc={pc}, "
                    f"comp_tok={meta['completion_tokens_total']}, tok_s={meta['agg_gen_tok_per_s']}"
                ),
            }
        )
        print(json.dumps(meta, indent=2, ensure_ascii=False))
        return

    raise ValueError(f"Unknown mode={mode}")
