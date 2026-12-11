"""Isolated single-task execution worker for Qwen4-9B-A3B benchmarking.

Runs inside a dedicated subprocess per task so CUDA VRAM is completely released
after each benchmark. Supports:
  - phase0_telemetry : BF16 load, 3 sanity prompts, VRAM & prefill/decode tok/s
  - phase0_gguf      : optional Q4_K_M GGUF download + llama-bench timing
  - lm_eval_task     : isolated lm-evaluation-harness run with L4 24GB guards
                       and automatic vLLM vs HuggingFace backend selection
"""
from __future__ import annotations

import argparse
import functools
import importlib.metadata
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Set memory/kernel guards BEFORE importing torch or transformers
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("USE_HUB_KERNELS", "NO")
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def _pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def collect_env_metadata(model_id: str, revision: str = "main") -> dict[str, Any]:
    import torch

    meta: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_version": getattr(torch.version, "cuda", None),
        "transformers": _pkg_version("transformers"),
        "lm_eval": _pkg_version("lm-eval"),
        "vllm": _pkg_version("vllm"),
        "accelerate": _pkg_version("accelerate"),
        "safetensors": _pkg_version("safetensors"),
        "flash_linear_attention": _pkg_version("flash-linear-attention"),
        "flash_attn": _pkg_version("flash-attn"),
        "causal_conv1d": _pkg_version("causal-conv1d"),
        "tiktoken": _pkg_version("tiktoken"),
        "model_id": model_id,
        "model_revision": revision,
        "model_commit_sha": None,
        "gpu_name": None,
        "gpu_total_vram_gb": None,
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        meta["gpu_name"] = props.name
        meta["gpu_total_vram_gb"] = round(props.total_memory / (1024**3), 3)

    try:
        from huggingface_hub import HfApi

        info = HfApi(token=os.environ.get("HF_TOKEN") or None).model_info(model_id, revision=revision)
        meta["model_commit_sha"] = info.sha
    except Exception:  # noqa: BLE001
        pass
    return meta


def check_vllm_supports_qwen4() -> tuple[bool, str]:
    """Detect whether installed vLLM supports `qwen4_moe_text` / `Qwen4MoeForCausalLM` / `Qwen4ExpForCausalLM`."""
    try:
        import vllm  # noqa: F401
        from vllm.model_executor.models import ModelRegistry

        supported = set(ModelRegistry.get_supported_archs())
        matched = [a for a in ("Qwen4MoeForCausalLM", "Qwen4ExpForCausalLM") if a in supported]
        if matched:
            return True, f"vLLM {getattr(vllm, '__version__', '?')} supports {matched[0]}"
        return False, (
            f"vLLM {getattr(vllm, '__version__', '?')} lacks Qwen4MoeForCausalLM / Qwen4ExpForCausalLM "
            "(falling back to HF backend)"
        )
    except Exception as exc:  # noqa: BLE001
        return False, f"vLLM unavailable or incompatible ({exc}); falling back to HF backend"


def prepare_vllm_model_dir(model_id: str, revision: str, cache_dir: Path) -> str:
    """Return a local/HF model path compatible with vLLM's Qwen4ExpForCausalLM registration."""
    if Path(model_id).is_dir():
        src_dir = Path(model_id)
    else:
        from huggingface_hub import snapshot_download
        from transformers.models.auto.configuration_auto import CONFIG_MAPPING

        try:
            from vllm.model_executor.models import ModelRegistry

            supported = set(ModelRegistry.get_supported_archs())
        except Exception:  # noqa: BLE001
            supported = set()

        if "qwen4_moe_text" in CONFIG_MAPPING and "Qwen4MoeForCausalLM" in supported:
            return model_id

        src_dir = Path(
            snapshot_download(
                repo_id=model_id,
                revision=revision,
                token=os.environ.get("HF_TOKEN") or None,
                ignore_patterns=["*.gguf", "*.md", "*.txt"],
            )
        )

    from transformers.models.auto.configuration_auto import CONFIG_MAPPING

    safe_slug = Path(model_id).name if Path(model_id).is_dir() else re.sub(r"[\\/:]+", "__", model_id)
    adapted_dir = cache_dir / "vllm_adapted" / safe_slug
    if adapted_dir.resolve() == src_dir.resolve():
        adapted_dir = cache_dir / "vllm_adapted" / f"{safe_slug}_adapted"
    adapted_dir.mkdir(parents=True, exist_ok=True)
    for item in src_dir.iterdir():
        if item.name == "config.json":
            continue
        dst = adapted_dir / item.name
        if dst.exists() or dst.is_symlink():
            if dst.is_dir() and not dst.is_symlink():
                shutil.rmtree(dst)
            else:
                dst.unlink()
        try:
            os.symlink(item, dst, target_is_directory=item.is_dir())
        except OSError:
            if item.is_dir():
                shutil.copytree(item, dst)
            else:
                shutil.copy2(item, dst)

    orig = json.loads((src_dir / "config.json").read_text(encoding="utf-8"))
    if "qwen4_exp_text" in CONFIG_MAPPING:
        adapted = dict(orig)
        adapted["model_type"] = "qwen4_exp_text"
        adapted["architectures"] = ["Qwen4ExpForCausalLM"]
    elif "qwen4_exp" in CONFIG_MAPPING:
        text_cfg = dict(orig)
        text_cfg["model_type"] = "qwen4_exp_text"
        adapted = {
            "model_type": "qwen4_exp",
            "architectures": ["Qwen4ExpForCausalLM"],
            "tie_word_embeddings": orig.get("tie_word_embeddings", False),
            "eos_token_id": orig.get("eos_token_id"),
            "bos_token_id": orig.get("bos_token_id"),
            "text_config": text_cfg,
            "vision_config": {"model_type": "qwen4_exp_vision"},
        }
    else:
        text_cfg = dict(orig)
        text_cfg["model_type"] = "qwen4_moe_text"
        adapted = {
            "model_type": "qwen4_moe",
            "architectures": ["Qwen4ExpForCausalLM"],
            "tie_word_embeddings": orig.get("tie_word_embeddings", False),
            "eos_token_id": orig.get("eos_token_id"),
            "bos_token_id": orig.get("bos_token_id"),
            "text_config": text_cfg,
            "vision_config": {"model_type": "qwen4_moe_vision"},
        }
    (adapted_dir / "config.json").write_text(json.dumps(adapted, indent=2), encoding="utf-8")
    return str(adapted_dir)


def build_vllm_model_args(
    hw_cfg: dict[str, Any],
    task_cfg: dict[str, Any],
    pretrained_path: str,
    tokenizer_id: str,
    revision: str,
    trust_remote_code: bool,
    enable_thinking: bool,
    reasoning_effort: str,
    preserve_thinking: bool,
) -> dict[str, Any]:
    """Build vLLM model_args for lm-eval without max_length/max_model_len collisions or batch=2 throttling."""
    args: dict[str, Any] = {
        "pretrained": pretrained_path,
        "tokenizer": tokenizer_id,
        "revision": revision,
        "dtype": "bfloat16",
        "trust_remote_code": trust_remote_code,
        "gpu_memory_utilization": float(hw_cfg.get("vllm_gpu_memory_utilization", 0.88)),
        "max_model_len": int(task_cfg.get("vllm_max_model_len") or hw_cfg.get("vllm_max_model_len", 4096)),
        "max_num_seqs": int(task_cfg.get("vllm_max_num_seqs") or hw_cfg.get("vllm_max_num_seqs", 256)),
        "enable_prefix_caching": bool(hw_cfg.get("vllm_enable_prefix_caching", True)),
    }
    if task_cfg.get("apply_chat_template"):
        args["enable_thinking"] = enable_thinking
        if enable_thinking:
            args["think_end_token"] = "</think>"
        args["chat_template_args"] = {
            "reasoning_effort": reasoning_effort,
            "preserve_thinking": preserve_thinking,
        }
    return args


def _patch_tokenizer_thinking(tokenizer: Any, enable_thinking: bool, reasoning_effort: str, preserve_thinking: bool) -> None:
    """Wrap tokenizer.apply_chat_template so lm-eval enforces Qwen4 thinking settings uniformly."""
    if getattr(tokenizer, "_qwen4_thinking_patched", False):
        return
    orig_fn = tokenizer.apply_chat_template

    @functools.wraps(orig_fn)
    def wrapped_apply_chat_template(*args, **kwargs):
        kwargs.setdefault("enable_thinking", enable_thinking)
        kwargs.setdefault("reasoning_effort", reasoning_effort)
        kwargs.setdefault("preserve_thinking", preserve_thinking)
        return orig_fn(*args, **kwargs)

    tokenizer.apply_chat_template = wrapped_apply_chat_template
    tokenizer._qwen4_thinking_patched = True


def _detect_repetition_loop(text: str, min_ngram: int = 8, min_repeats: int = 4) -> bool:
    tokens = text.split()
    if len(tokens) < min_ngram * min_repeats:
        return False
    seen: dict[tuple[str, ...], int] = {}
    for i in range(len(tokens) - min_ngram + 1):
        ng = tuple(tokens[i : i + min_ngram])
        seen[ng] = seen.get(ng, 0) + 1
        if seen[ng] >= min_repeats:
            return True
    return False


def run_phase0_telemetry(cfg: dict[str, Any], out_dir: Path) -> None:
    import torch
    from transformers import AutoTokenizer
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING

    out_dir.mkdir(parents=True, exist_ok=True)
    model_cfg = cfg["model"]
    hw_cfg = cfg["hardware"]
    p0_cfg = cfg["phase0"]
    think_cfg = cfg["thinking_control"]

    model_id = model_cfg["id"]
    revision = model_cfg.get("revision", "main")
    trust = bool(model_cfg.get("trust_remote_code", True))

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for Phase 0 BF16 telemetry.")

    env_meta = collect_env_metadata(model_id, revision)
    vllm_ok, vllm_msg = check_vllm_supports_qwen4()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()

    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, trust_remote_code=trust)

    if vllm_ok:
        from vllm import LLM, SamplingParams

        cache_dir = Path(os.environ.get("HF_HOME") or "./.cache")
        vllm_path = prepare_vllm_model_dir(model_id, revision, cache_dir)
        llm = LLM(
            model=vllm_path,
            tokenizer=model_id,
            revision=revision,
            dtype="bfloat16",
            trust_remote_code=trust,
            gpu_memory_utilization=float(hw_cfg.get("vllm_gpu_memory_utilization", 0.88)),
            max_model_len=int(hw_cfg.get("vllm_max_model_len", 4096)),
            max_num_seqs=int(hw_cfg.get("vllm_max_num_seqs", 256)),
            enable_prefix_caching=bool(hw_cfg.get("vllm_enable_prefix_caching", True)),
        )
        load_seconds = round(time.perf_counter() - t0, 2)
        vram_after_load_gb = round(torch.cuda.memory_allocated() / (1024**3), 3)
        num_params = 0

        sanity_prompts_txt = []
        for item in p0_cfg["sanity_prompts"]:
            msgs = [{"role": "user", "content": item["prompt"]}]
            rendered = tokenizer.apply_chat_template(
                msgs,
                add_generation_prompt=True,
                tokenize=False,
                enable_thinking=bool(think_cfg.get("enable_thinking", False)),
                reasoning_effort=str(think_cfg.get("reasoning_effort", "off")),
                preserve_thinking=bool(think_cfg.get("preserve_thinking", False)),
            )
            sanity_prompts_txt.append((item, rendered))

        sanity_outputs: list[dict[str, Any]] = []
        for item, rendered in sanity_prompts_txt:
            prompt_len = len(tokenizer.encode(rendered, add_special_tokens=False))
            g0 = time.perf_counter()
            outs = llm.generate(
                [rendered],
                SamplingParams(temperature=0.0, max_tokens=int(item.get("max_new_tokens", 128))),
                use_tqdm=False,
            )
            dt = time.perf_counter() - g0
            out0 = outs[0].outputs[0]
            decoded = out0.text
            gen_toks = len(out0.token_ids)
            sanity_outputs.append(
                {
                    "name": item["name"],
                    "language": item.get("language"),
                    "prompt": item["prompt"],
                    "prompt_tokens": prompt_len,
                    "generated_tokens": gen_toks,
                    "elapsed_s": round(dt, 3),
                    "tok_per_s": round(gen_toks / max(dt, 1e-6), 2),
                    "repetition_loop_detected": _detect_repetition_loop(decoded),
                    "response": decoded,
                }
            )

        prefill_len = int(p0_cfg.get("prefill_tokens", 512))
        decode_len = int(p0_cfg.get("decode_tokens", 128))
        base_unit = tokenizer.encode("The mixture-of-experts architecture routes tokens dynamically across sparse feed-forward blocks. ", add_special_tokens=False)
        reps = (prefill_len // max(len(base_unit), 1)) + 2
        synth_ids = (base_unit * reps)[:prefill_len]
        synth_prompt = tokenizer.decode(synth_ids, skip_special_tokens=False)

        # Single-stream prefill + decode + 64-way continuous batching aggregate throughput
        t_dec0 = time.perf_counter()
        llm.generate([synth_prompt], SamplingParams(temperature=0.0, max_tokens=decode_len, ignore_eos=True), use_tqdm=False)
        t_decode = time.perf_counter() - t_dec0
        decode_tok_s = round(decode_len / max(t_decode, 1e-6), 2)

        batch_n = 64
        t_b0 = time.perf_counter()
        b_outs = llm.generate([synth_prompt] * batch_n, SamplingParams(temperature=0.0, max_tokens=decode_len, ignore_eos=True), use_tqdm=False)
        t_batch = time.perf_counter() - t_b0
        t_prefill = t_batch
        batch_gen_toks = sum(len(o.outputs[0].token_ids) for o in b_outs)
        prefill_tok_s = round((batch_n * prefill_len) / max(t_batch, 1e-6), 2)
        vram_peak_gb = round(torch.cuda.max_memory_reserved() / (1024**3), 3)
        vram_reserved_gb = vram_peak_gb
        # Record continuous batching aggregate decode tok/s cleanly
        vllm_batch_tok_s = round(batch_gen_toks / max(t_batch, 1e-6), 2)
        del llm
        torch.cuda.empty_cache()
    else:
        from transformers import AutoModelForCausalLM

        if "qwen4_moe_text" not in CONFIG_MAPPING:
            raise RuntimeError("Neither vLLM Qwen4 support nor transformers qwen4_moe_text found.")
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            revision=revision,
            dtype=torch.bfloat16,
            trust_remote_code=trust,
            device_map="cuda:0",
        )
        model.eval()
        torch.cuda.synchronize()
        load_seconds = round(time.perf_counter() - t0, 2)

        vram_after_load_gb = round(torch.cuda.memory_allocated() / (1024**3), 3)
        num_params = sum(p.numel() for p in model.parameters())

        sanity_outputs = []
        for item in p0_cfg["sanity_prompts"]:
            msgs = [{"role": "user", "content": item["prompt"]}]
            rendered = tokenizer.apply_chat_template(
                msgs,
                add_generation_prompt=True,
                tokenize=False,
                enable_thinking=bool(think_cfg.get("enable_thinking", False)),
                reasoning_effort=str(think_cfg.get("reasoning_effort", "off")),
                preserve_thinking=bool(think_cfg.get("preserve_thinking", False)),
            )
            inputs = tokenizer(rendered, return_tensors="pt").to("cuda:0")
            prompt_len = int(inputs["input_ids"].shape[1])
            torch.cuda.synchronize()
            g0 = time.perf_counter()
            with torch.inference_mode():
                out_ids = model.generate(
                    **inputs,
                    max_new_tokens=int(item.get("max_new_tokens", 128)),
                    do_sample=False,
                    use_cache=True,
                )
            torch.cuda.synchronize()
            dt = time.perf_counter() - g0
            gen_ids = out_ids[0][prompt_len:]
            decoded = tokenizer.decode(gen_ids, skip_special_tokens=True)
            has_loop = _detect_repetition_loop(decoded)
            sanity_outputs.append(
                {
                    "name": item["name"],
                    "language": item.get("language"),
                    "prompt": item["prompt"],
                    "prompt_tokens": prompt_len,
                    "generated_tokens": int(gen_ids.shape[0]),
                    "elapsed_s": round(dt, 3),
                    "tok_per_s": round(int(gen_ids.shape[0]) / max(dt, 1e-6), 2),
                    "repetition_loop_detected": has_loop,
                    "response": decoded,
                }
            )

        prefill_len = int(p0_cfg.get("prefill_tokens", 512))
        decode_len = int(p0_cfg.get("decode_tokens", 128))
        base_unit = tokenizer.encode("The mixture-of-experts architecture routes tokens dynamically across sparse feed-forward blocks. ", add_special_tokens=False)
        reps = (prefill_len // max(len(base_unit), 1)) + 2
        synth_ids = (base_unit * reps)[:prefill_len]
        input_ids = torch.tensor([synth_ids], dtype=torch.long, device="cuda:0")

        with torch.inference_mode():
            _ = model(input_ids[:, :32], use_cache=True)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        t_pre0 = time.perf_counter()
        with torch.inference_mode():
            out = model(input_ids=input_ids, use_cache=True)
            past_kv = out.past_key_values
            next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        torch.cuda.synchronize()
        t_prefill = time.perf_counter() - t_pre0
        prefill_tok_s = round(prefill_len / max(t_prefill, 1e-6), 2)

        t_dec0 = time.perf_counter()
        cur_tok = next_tok
        with torch.inference_mode():
            for _ in range(decode_len):
                step_out = model(input_ids=cur_tok, past_key_values=past_kv, use_cache=True)
                past_kv = step_out.past_key_values
                cur_tok = step_out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        torch.cuda.synchronize()
        t_decode = time.perf_counter() - t_dec0
        decode_tok_s = round(decode_len / max(t_decode, 1e-6), 2)
        vllm_batch_tok_s = None

        vram_peak_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 3)
        vram_reserved_gb = round(torch.cuda.max_memory_reserved() / (1024**3), 3)

    with open(out_dir / "sanity_prompts.json", "w", encoding="utf-8") as f:
        json.dump(sanity_outputs, f, indent=2, ensure_ascii=False)

    payload = {
        "task": "phase0_telemetry",
        "status": "completed",
        "model_id": model_id,
        "dtype": "bfloat16",
        "num_parameters": num_params,
        "load_seconds": load_seconds,
        "vram_after_load_gb": vram_after_load_gb,
        "vram_peak_gb": vram_peak_gb,
        "vram_reserved_gb": vram_reserved_gb,
        "prefill_tokens": prefill_len,
        "prefill_seconds": round(t_prefill, 4),
        "prefill_tok_s": prefill_tok_s,
        "decode_tokens": decode_len,
        "decode_seconds": round(t_decode, 4),
        "decode_tok_s": decode_tok_s,
        "vllm_batch64_tok_s": vllm_batch_tok_s,
        "vllm_supported": vllm_ok,
        "vllm_status": vllm_msg,
        "sanity_all_non_empty": all(bool(x["response"].strip()) for x in sanity_outputs),
        "sanity_any_loop": any(x["repetition_loop_detected"] for x in sanity_outputs),
        "thinking_control": think_cfg,
        "env": env_meta,
    }
    with open(out_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def parse_llama_bench_output(raw: str) -> list[dict[str, Any]]:
    """Parse JSON or markdown table output from llama-bench."""
    stripped = raw.strip()
    if stripped.startswith("[") or stripped.startswith("{"):
        data = json.loads(stripped)
        return data if isinstance(data, list) else [data]
    rows: list[dict[str, Any]] = []
    for line in stripped.splitlines():
        if line.startswith("|") and not re.match(r"^\|\s*[-:]+", line) and "model" not in line.lower():
            parts = [p.strip() for p in line.strip("|").split("|")]
            if len(parts) >= 6:
                rows.append({"raw_cols": parts})
    return rows


def run_phase0_gguf(cfg: dict[str, Any], out_dir: Path) -> None:
    from huggingface_hub import hf_hub_download

    out_dir.mkdir(parents=True, exist_ok=True)
    gguf_cfg = cfg["gguf"]
    bench_bin = shutil.which(gguf_cfg.get("llama_bench_bin", "llama-bench"))
    if not bench_bin:
        raise RuntimeError(
            "llama-bench binary not found in PATH. Install a llama.cpp build supporting "
            "qwen4exp (e.g. ggml-org/llama.cpp >= fda623a) to run --bench-gguf."
        )

    cache_dir = Path(cfg["paths"].get("cache_dir", "./.cache")) / "gguf"
    cache_dir.mkdir(parents=True, exist_ok=True)
    local_gguf = hf_hub_download(
        repo_id=gguf_cfg["repo_id"],
        filename=gguf_cfg["filename"],
        local_dir=str(cache_dir),
        token=os.environ.get("HF_TOKEN") or None,
    )

    p_tok = int(gguf_cfg.get("prompt_tokens", 512))
    n_tok = int(gguf_cfg.get("gen_tokens", 128))
    cmd = [
        bench_bin,
        "-m",
        local_gguf,
        "-p",
        str(p_tok),
        "-n",
        str(n_tok),
        "-o",
        "json",
    ]
    res = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"llama-bench failed (rc={res.returncode}): {res.stderr.strip()}")

    parsed = parse_llama_bench_output(res.stdout)
    payload = {
        "task": "phase0_gguf",
        "status": "completed",
        "gguf_file": gguf_cfg["filename"],
        "prompt_tokens": p_tok,
        "gen_tokens": n_tok,
        "llama_bench_rows": parsed,
        "raw_stdout": res.stdout,
    }
    with open(out_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def run_lm_eval_task(cfg: dict[str, Any], task_cfg: dict[str, Any], out_dir: Path, backend: str, smoke_limit: int | None) -> None:
    import lm_eval
    import torch
    from transformers import AutoTokenizer

    out_dir.mkdir(parents=True, exist_ok=True)
    model_cfg = cfg["model"]
    hw_cfg = cfg["hardware"]
    think_cfg = cfg["thinking_control"]

    model_id = model_cfg["id"]
    revision = model_cfg.get("revision", "main")
    trust = bool(model_cfg.get("trust_remote_code", True))
    max_length = int(hw_cfg.get("max_length", 2048))

    chosen_backend = backend
    vllm_ok, vllm_msg = check_vllm_supports_qwen4()
    if chosen_backend == "auto":
        chosen_backend = "vllm" if vllm_ok else "hf"
    elif chosen_backend == "vllm" and not vllm_ok:
        raise RuntimeError(f"Requested --backend vllm, but: {vllm_msg}")

    apply_chat = bool(task_cfg.get("apply_chat_template", False))
    disable_thinking = bool(task_cfg.get("disable_thinking", False))
    enable_thinking = bool(think_cfg.get("enable_thinking", False)) if disable_thinking else True
    reasoning_effort = str(think_cfg.get("reasoning_effort", "off")) if disable_thinking else str(task_cfg.get("reasoning_effort") or "high")
    preserve_thinking = bool(think_cfg.get("preserve_thinking", False)) if disable_thinking else bool(task_cfg.get("preserve_thinking", True))

    batch_size = task_cfg.get("batch_size", "auto")
    max_batch_size = None if chosen_backend == "vllm" else int(task_cfg.get("max_batch_size", 8))

    lm_obj: Any = None
    if chosen_backend == "layer_stream":
        from layer_stream_lm import LayerStreamLM

        lm_obj = LayerStreamLM(
            pretrained=model_id,
            revision=revision,
            trust_remote_code=trust,
            max_length=max_length,
            micro_batch_size=int(hw_cfg.get("layer_stream_micro_batch", 4)),
            chunk_token_budget=int(hw_cfg.get("layer_stream_chunk_tokens", 98304)),
            gen_batch_size=int(hw_cfg.get("layer_stream_gen_batch", 66)),
            gen_ckpt_every=int(hw_cfg.get("layer_stream_gen_ckpt_every", 50)),
            device="cuda:0" if torch.cuda.is_available() else "cpu",
            dtype="bfloat16",
            checkpoint_path=out_dir / "layer_stream_cache",
        )
        if apply_chat and disable_thinking:
            _patch_tokenizer_thinking(
                lm_obj.tokenizer,
                enable_thinking=False,
                reasoning_effort=reasoning_effort,
                preserve_thinking=preserve_thinking,
            )
        lm_model = lm_obj
        model_args = {}
    elif chosen_backend == "vllm":
        lm_model = "vllm"
        cache_dir = Path(os.environ.get("HF_HOME") or "./.cache")
        vllm_path = prepare_vllm_model_dir(model_id, revision, cache_dir)
        model_args = build_vllm_model_args(
            hw_cfg=hw_cfg,
            task_cfg=task_cfg,
            pretrained_path=vllm_path,
            tokenizer_id=model_id,
            revision=revision,
            trust_remote_code=trust,
            enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort,
            preserve_thinking=preserve_thinking,
        )
    else:
        lm_model = "hf"
        model_args = {
            "pretrained": model_id,
            "revision": revision,
            "dtype": "bfloat16",
            "trust_remote_code": trust,
            "max_length": max_length,
            "device": "cuda:0" if torch.cuda.is_available() else "cpu",
        }

    # Wrap AutoTokenizer.from_pretrained temporarily if thinking needs disabling on chat template
    orig_from_pretrained = AutoTokenizer.from_pretrained
    rendered_sample: str | None = None
    if apply_chat and disable_thinking:
        def wrapped_from_pretrained(*args, **kwargs):
            tok = orig_from_pretrained(*args, **kwargs)
            _patch_tokenizer_thinking(tok, enable_thinking=False, reasoning_effort=reasoning_effort, preserve_thinking=preserve_thinking)
            return tok

        AutoTokenizer.from_pretrained = wrapped_from_pretrained  # type: ignore[assignment]
        preview_tok = orig_from_pretrained(model_id, revision=revision, trust_remote_code=trust)
        rendered_sample = preview_tok.apply_chat_template(
            [{"role": "user", "content": "Solve 2 + 2."}],
            add_generation_prompt=True,
            tokenize=False,
            enable_thinking=False,
            reasoning_effort=reasoning_effort,
            preserve_thinking=preserve_thinking,
        )

    gen_kwargs: dict[str, Any] | None = None
    raw_gen_kwargs = dict(task_cfg.get("gen_kwargs") or {})
    if task_cfg.get("max_gen_toks"):
        raw_gen_kwargs.setdefault("max_gen_toks", int(task_cfg["max_gen_toks"]))
    if raw_gen_kwargs:
        raw_gen_kwargs.setdefault("do_sample", False)
        gen_kwargs = raw_gen_kwargs

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    try:
        eval_kwargs: dict[str, Any] = {
            "model": lm_model,
            "model_args": model_args,
            "tasks": [task_cfg["task"]],
            "num_fewshot": int(task_cfg.get("num_fewshot", 0)),
            "batch_size": batch_size,
            "max_batch_size": max_batch_size,
            "limit": smoke_limit,
            "apply_chat_template": apply_chat,
            "confirm_run_unsafe_code": False,
            "log_samples": True,
        }
        if gen_kwargs:
            eval_kwargs["gen_kwargs"] = gen_kwargs

        results = lm_eval.simple_evaluate(**eval_kwargs)
    finally:
        AutoTokenizer.from_pretrained = orig_from_pretrained  # type: ignore[assignment]

    elapsed_s = round(time.perf_counter() - t0, 2)
    peak_vram_gb = (
        lm_obj.peak_vram_gb
        if lm_obj is not None and lm_obj.peak_vram_gb > 0
        else (round(torch.cuda.max_memory_allocated() / (1024**3), 3) if torch.cuda.is_available() else None)
    )

    samples = results.pop("samples", None)
    if samples is not None:
        with open(out_dir / "samples.json", "w", encoding="utf-8") as f:
            json.dump(samples, f, indent=2, ensure_ascii=False, default=str)

    # Strip non-serializable objects (configs/git hashes) cleanly
    env_meta = collect_env_metadata(model_id, revision)
    payload = {
        "task": task_cfg["name"],
        "lm_eval_task": task_cfg["task"],
        "status": "completed",
        "smoke_limit": smoke_limit,
        "backend": chosen_backend,
        "vllm_check": vllm_msg,
        "num_fewshot": int(task_cfg.get("num_fewshot", 0)),
        "apply_chat_template": apply_chat,
        "thinking_control": {
            "disable_thinking": disable_thinking,
            "enable_thinking": enable_thinking,
            "reasoning_effort": reasoning_effort,
            "preserve_thinking": preserve_thinking,
            "rendered_prompt_preview": rendered_sample,
        },
        "max_length": max_length,
        "max_gen_toks": task_cfg.get("max_gen_toks"),
        "gen_kwargs": gen_kwargs,
        "elapsed_seconds": elapsed_s,
        "vram_peak_gb": peak_vram_gb,
        "primary_metric": task_cfg.get("primary_metric"),
        "results": results.get("results", {}),
        "versions": results.get("versions", {}),
        "n-samples": results.get("n-samples", {}),
        "env": env_meta,
    }
    with open(out_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False, default=str)


def main() -> int:
    import yaml

    parser = argparse.ArgumentParser(description="Single-task evaluation worker.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--mode", required=True, choices=["phase0_telemetry", "phase0_gguf", "lm_eval"])
    parser.add_argument("--task-name", default="")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--backend", default="auto", choices=["auto", "vllm", "hf", "layer_stream"])
    parser.add_argument("--smoke-limit", type=int, default=None)
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # Ensure HF_HOME stays on the configured disk (e.g. D: instead of C:) if not explicitly set
    cfg_dir = Path(args.config).resolve().parent
    raw_cache = Path(cfg.get("paths", {}).get("cache_dir", "./.cache"))
    resolved_cache = raw_cache if raw_cache.is_absolute() else (cfg_dir / raw_cache).resolve()
    os.environ.setdefault("HF_HOME", str(resolved_cache / "hf"))

    out_dir = Path(args.out_dir)
    if args.mode == "phase0_telemetry":
        run_phase0_telemetry(cfg, out_dir)
        return 0
    if args.mode == "phase0_gguf":
        run_phase0_gguf(cfg, out_dir)
        return 0

    all_tasks = cfg["phases"]["phase1"] + cfg["phases"]["phase2"]
    task_map = {t["name"]: t for t in all_tasks}
    if args.task_name not in task_map:
        raise KeyError(f"Unknown task {args.task_name!r}; available: {sorted(task_map)}")
    run_lm_eval_task(cfg, task_map[args.task_name], out_dir, args.backend, args.smoke_limit)
    return 0


if __name__ == "__main__":
    sys.exit(main())
