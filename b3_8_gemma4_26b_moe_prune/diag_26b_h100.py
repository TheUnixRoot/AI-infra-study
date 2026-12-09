#!/usr/bin/env python3
"""Diagnostico comparativo del forward de Gemma 4 26B-A4B: camino oficial (`AutoModelForCausalLM.from_pretrained`) vs harness (`moe_common.load_text_causal_lm`),
y comparativa capa a capa de `experts_implementation` (`grouped_mm`, `eager`, `batched_mm`) en bf16 + `generate` de prueba. Se prueba offline en dummy (0 EUR).

    python diag_26b_h100.py --model-dir CKPT --wiki eval_wiki.txt --out diag_report.json [--ctx 512] [--chunks 2] [--device cuda] [--dtype bf16]
"""
from __future__ import annotations

import os

os.environ.setdefault("USE_HUB_KERNELS", "NO")
os.environ.setdefault("PYTHONUTF8", "1")

import argparse  # noqa: E402
import gc  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import calibrate_and_prune_gemma4_moe as CP  # noqa: E402
from moe_common import load_text_causal_lm, read_config  # noqa: E402


def _set_experts_impl(model, impl: str) -> str:
    model.set_experts_implementation(impl)
    lm = model.model.language_model if hasattr(model.model, "language_model") else model.model
    for l in lm.layers:
        if hasattr(l, "experts"):
            l.experts.config._experts_implementation = impl
            return str(l.experts.config._experts_implementation)
    return impl


def _lm_backbone(model):
    return model.model.language_model if hasattr(model.model, "language_model") else model.model


def _model_inspect(model, ckpt: Path) -> dict:
    from transformers.models.gemma4.configuration_gemma4 import Gemma4Config, Gemma4TextConfig
    lm = _lm_backbone(model)
    tied = bool(model.lm_head.weight.data_ptr() == lm.embed_tokens.weight.data_ptr())
    cfg_full, tc = read_config(ckpt)
    cfg_diff = {}
    if "text_config" in cfg_full:
        d1 = Gemma4TextConfig.from_dict(dict(tc)).to_dict()
        d2 = Gemma4Config.from_dict(cfg_full).get_text_config().to_dict()
        cfg_diff = {k: [d1.get(k), d2.get(k)] for k in sorted(set(d1) | set(d2)) if d1.get(k) != d2.get(k)}
    rot = lm.rotary_emb
    inv_info = {}
    for lt in sorted(set(lm.config.layer_types)):
        buf = getattr(rot, f"{lt}_inv_freq", None)
        if buf is not None:
            inv_info[lt] = {"dtype": str(buf.dtype), "shape": list(buf.shape), "nonzero": int((buf != 0).sum()), "max": float(buf.abs().max())}
    emb_s = getattr(lm.embed_tokens, "embed_scale", None)
    ls0 = getattr(lm.layers[0], "layer_scalar", None)
    return {
        "class": type(model).__name__,
        "attn_impl": str(getattr(lm.config, "_attn_implementation", None)),
        "experts_impl": str(getattr(lm.config, "_experts_implementation", None)),
        "tied_lm_head": tied,
        "embed_scale": None if emb_s is None else {"dtype": str(emb_s.dtype), "val": float(emb_s.item())},
        "layer0_scalar": None if ls0 is None else {"dtype": str(ls0.dtype), "val": float(ls0.item())},
        "inv_freq": inv_info,
        "text_config_diff_vs_Gemma4Config": cfg_diff,
    }


@torch.no_grad()
def _eval_chunks_direct(model, tokens: list[int], ctx: int, chunks: int, device: str, use_cache: bool = False) -> dict:
    """Evalua PPL usando `model(input_ids=...).logits` directamente (incluye el softcap del propio modelo) con el esquema de llama-perplexity."""
    first = ctx // 2
    n_chunk = min(chunks, len(tokens) // ctx)
    nll, count = 0.0, 0
    for c in range(n_chunk):
        ids = torch.tensor(tokens[c * ctx:(c + 1) * ctx], dtype=torch.long)
        ids[0] = CP.BOS_ID
        logits = model(input_ids=ids[None].to(device), use_cache=use_cache).logits[0].float()
        lp = F.log_softmax(logits[first:ctx - 1], dim=-1)
        tgt = ids[first + 1:ctx].to(device)
        nll += float(-lp.gather(-1, tgt[:, None]).sum())
        count += int(tgt.numel())
    return {"ppl": math.exp(nll / count), "nll": nll, "scored_tokens": count, "chunks": n_chunk}


@torch.no_grad()
def _eval_chunks_backbone(model, tokens: list[int], ctx: int, chunks: int, device: str, use_cache: bool = False) -> dict:
    """Evalua PPL replicando `CP.text_nll`: backbone `language_model` + `lm_head.weight.float()` + softcap."""
    lm = _lm_backbone(model)
    first = ctx // 2
    n_chunk = min(chunks, len(tokens) // ctx)
    softcap = getattr(lm.config, "final_logit_softcapping", None)
    Wf = model.lm_head.weight.float()
    nll, count = 0.0, 0
    for c in range(n_chunk):
        ids = torch.tensor(tokens[c * ctx:(c + 1) * ctx], dtype=torch.long)
        ids[0] = CP.BOS_ID
        h = lm(input_ids=ids[None].to(device), use_cache=use_cache).last_hidden_state[0]
        lg = h[first:ctx - 1].float() @ Wf.t()
        if softcap:
            lg = torch.tanh(lg / softcap) * softcap
        lp = F.log_softmax(lg, dim=-1)
        tgt = ids[first + 1:ctx].to(device)
        nll += float(-lp.gather(-1, tgt[:, None]).sum())
        count += int(tgt.numel())
    return {"ppl": math.exp(nll / count), "nll": nll, "scored_tokens": count, "chunks": n_chunk}


@torch.no_grad()
def _capture_layers(model, ids: torch.Tensor, use_cache: bool = False) -> list[torch.Tensor]:
    lm = _lm_backbone(model)
    out = lm(input_ids=ids, use_cache=use_cache, output_hidden_states=True)
    return [h[0].detach().float().cpu() for h in out.hidden_states]


def _diff_layers(a: list[torch.Tensor], b: list[torch.Tensor]) -> dict:
    per_layer = []
    for i, (xa, xb) in enumerate(zip(a, b)):
        d = (xa - xb).abs()
        cos = F.cosine_similarity(xa, xb, dim=-1).min().item()
        per_layer.append({
            "layer": i,
            "max_abs": round(float(d.max()), 6),
            "mean_abs": round(float(d.mean()), 6),
            "min_cos": round(float(cos), 6),
        })
    return {
        "max_abs_all": max(x["max_abs"] for x in per_layer),
        "last_layer": per_layer[-1],
        "first_div_gt_0_1": next((x for x in per_layer if x["max_abs"] > 0.1), None),
        "per_layer": per_layer,
    }


@torch.no_grad()
def _run_generate(model, tok, device: str) -> dict:
    res = {}
    prompts = {"raw": "The capital of France is"}
    try:
        chat_ids = tok.apply_chat_template(
            [{"role": "user", "content": "What is the capital of France? Reply in one short sentence."}],
            tokenize=True, add_generation_prompt=True, return_tensors="pt",
        )
        ids = chat_ids["input_ids"] if hasattr(chat_ids, "keys") else chat_ids
        prompts["chat"] = ids
    except Exception as e:  # noqa: BLE001
        res["chat_template_error"] = f"{type(e).__name__}: {e}"[:200]
    for k, p in prompts.items():
        if isinstance(p, str):
            enc = tok(p, return_tensors="pt")
            ids = enc["input_ids"]
        else:
            ids = p
        ids = ids.to(device)
        out = model.generate(ids, max_new_tokens=32, do_sample=False)
        gen_ids = out[0, ids.shape[1]:].tolist()
        res[k] = {"prompt_tokens": int(ids.shape[1]), "gen_tokens": len(gen_ids), "text": tok.decode(gen_ids, skip_special_tokens=False)}
    return res


def _run_suite(model, label: str, ckpt: Path, tokens: list[int], ctx: int, chunks: int, device: str, impls: tuple[str, ...], tok, ref_layers: dict) -> dict:
    info = _model_inspect(model, ckpt)
    probe_ids = torch.tensor(tokens[:ctx], dtype=torch.long)
    probe_ids[0] = CP.BOS_ID
    probe_ids_dev = probe_ids[None].to(device)
    ppl_by_impl = {}
    layers_by_impl = {}
    for impl in impls:
        try:
            active = _set_experts_impl(model, impl)
            t0 = time.time()
            direct = _eval_chunks_direct(model, tokens, ctx, chunks, device, use_cache=False)
            back = _eval_chunks_backbone(model, tokens, ctx, chunks, device, use_cache=False)
            hs = _capture_layers(model, probe_ids_dev, use_cache=False)
            layers_by_impl[impl] = hs
            ppl_by_impl[impl] = {"active_impl": active, "direct": direct, "backbone": back, "seconds": round(time.time() - t0, 1)}
        except Exception as e:  # noqa: BLE001
            ppl_by_impl[impl] = {"error": f"{type(e).__name__}: {e}"[:300]}
    use_cache_check = {}
    try:
        _set_experts_impl(model, impls[0])
        hs_uc = _capture_layers(model, probe_ids_dev, use_cache=True)
        d_uc = _diff_layers(layers_by_impl[impls[0]], hs_uc)
        ppl_uc = _eval_chunks_direct(model, tokens, ctx, chunks, device, use_cache=True)
        use_cache_check = {"ppl": ppl_uc["ppl"], "max_abs_vs_nocache": d_uc["max_abs_all"], "last_layer": d_uc["last_layer"]}
    except Exception as e:  # noqa: BLE001
        use_cache_check = {"error": f"{type(e).__name__}: {e}"[:200]}
    diffs = {}
    if "eager" in layers_by_impl:
        for impl, hs in layers_by_impl.items():
            if impl != "eager":
                diffs[f"{impl}_vs_self_eager"] = _diff_layers(layers_by_impl["eager"], hs)
    for rname, rhs in ref_layers.items():
        for impl, hs in layers_by_impl.items():
            diffs[f"{impl}_vs_{rname}"] = _diff_layers(rhs, hs)
    _set_experts_impl(model, impls[0])
    gen = _run_generate(model, tok, device)
    return {"label": label, "inspect": info, "impls": ppl_by_impl, "use_cache_true": use_cache_check, "diffs": diffs, "generate": gen}, layers_by_impl


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--wiki", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--chunks", type=int, default=2)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", choices=("bf16", "fp32"), default="bf16")
    ap.add_argument("--impls", nargs="+", default=["grouped_mm", "eager", "batched_mm"])
    a = ap.parse_args(argv)

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.utils import is_accelerate_available
    dt = torch.bfloat16 if a.dtype == "bf16" else torch.float32
    tok = AutoTokenizer.from_pretrained(str(a.model_dir), local_files_only=True)
    tokens = CP.tokenize_text(a.model_dir / "tokenizer.json", a.wiki.read_text(encoding="utf-8"))
    impls = tuple(a.impls)

    report = {"model_dir": str(a.model_dir), "device": a.device, "dtype": a.dtype, "ctx": a.ctx, "chunks": a.chunks, "torch": torch.__version__}
    t0 = time.time()
    kw = {"dtype": dt, "local_files_only": True}
    if a.device != "cpu" and is_accelerate_available():
        kw["device_map"] = a.device
    off = AutoModelForCausalLM.from_pretrained(str(a.model_dir), **kw)
    if "device_map" not in kw:
        off = off.to(a.device)
    off.eval()
    report["official"], off_layers = _run_suite(off, "official_from_pretrained", a.model_dir, tokens, a.ctx, a.chunks, a.device, impls, tok, {})
    ref = {f"official_{k}": v for k, v in off_layers.items() if k in ("eager", "grouped_mm")}
    del off
    gc.collect()
    if a.device.startswith("cuda"):
        torch.cuda.empty_cache()

    har = load_text_causal_lm(a.model_dir, dtype=dt, device=a.device)
    report["harness"], _ = _run_suite(har, "harness_load_text_causal_lm", a.model_dir, tokens, a.ctx, a.chunks, a.device, impls, tok, ref)
    del har
    gc.collect()
    if a.device.startswith("cuda"):
        torch.cuda.empty_cache()

    report["total_seconds"] = round(time.time() - t0, 1)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8", newline="\n")

    for side in ("official", "harness"):
        print(f"=== {side} ({report[side]['inspect']['class']}) ===")
        for impl, v in report[side]["impls"].items():
            if "error" in v:
                print(f"  {impl}: ERROR {v['error']}")
            else:
                print(f"  {impl}: direct_ppl={v['direct']['ppl']:.3f} backbone_ppl={v['backbone']['ppl']:.3f} ({v['seconds']}s)")
        for dk, dv in report[side]["diffs"].items():
            print(f"  diff {dk}: max_abs={dv['max_abs_all']:.6f} last_cos={dv['last_layer']['min_cos']:.6f} first_gt_0.1={dv['first_div_gt_0_1']}")
        print(f"  generate: {report[side]['generate']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
