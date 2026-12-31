#!/usr/bin/env python
"""Checks before trusting run.py, on real layer 0 weights of the 35B:

1. score_block returns the same MoE output as transformers' own Qwen4 block;
2. its REAP / RCS-LOO / RAZOR scores equal nick7nlp/Razor's SaliencyCollector (dense, all 256 experts);
3. greedy() and local_error() agree with a brute-force computation.

  python validate.py --work DIR --razor /path/to/Razor
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from transformers.models.qwen4_moe import modeling_qwen4_moe as M
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import io35  # noqa: E402
import scoring as S  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--razor", type=Path, required=True)
    ap.add_argument("--tokens", type=int, default=384)
    a = ap.parse_args()
    sys.path.insert(0, str(a.razor))
    from razor.adapters.base import register
    from razor.adapters.qwen import QwenMoEAdapter
    from razor.collect import SaliencyCollector

    @register("qwen4moe_probe")
    class Qwen4MoeText(QwenMoEAdapter):
        MODEL_TYPES = ("qwen4_moe_text",)
        BLOCK_CLASSES = ("Qwen4MoeTextSparseMoeBlock",)

    tc = json.loads((a.work / "text_config.json").read_text())
    cfg = Qwen4MoeTextConfig(**tc)
    repo = io35.Repo("Qwen/Qwen4-35B-A3B", a.work)
    pre = "model.language_model.layers.0.mlp."
    sd = {k[len(pre):]: v.float() for k, v in repo.fetch(repo.names(pre)).items()}
    with torch.device("meta"):
        block = M.Qwen4MoeTextSparseMoeBlock(cfg)
    block.load_state_dict(sd, strict=True, assign=True)
    block.eval().requires_grad_(False)

    # realistic MoE inputs are not needed for an identity check; scale mimics the RMS-normalised stream
    torch.manual_seed(0)
    x = torch.randn(a.tokens, cfg.hidden_size) * 0.9
    act = block.experts.act_fn
    stats = S.new_stats()
    with torch.no_grad():
        shared = block.shared_expert(x) * torch.sigmoid(block.shared_expert_gate(x))
        mine = S.score_block(x, sd["gate.weight"], sd["experts.gate_up_proj"], sd["experts.down_proj"], act, stats, 0)
        ref = block(x.unsqueeze(0))[0]
    err = float((mine + shared - ref).abs().max() / ref.abs().max())
    print(f"1. output vs transformers: max rel diff {err:.2e}")
    assert err < 1e-4

    adapter = Qwen4MoeText(cfg)
    col = SaliencyCollector(adapter, expert_chunk=16)
    with col.layer_context("main_0", block):
        with torch.no_grad():
            block(x.unsqueeze(0))
        official = col.finalize()["main_0"]
    ours = S.criteria(stats)
    pairs = {"reapmean": "reap", "razor": "rcs_refill_rms", "rcsloo": "counterfactual_delta_rms"}
    for k, theirs in pairs.items():
        u, v = ours[k].float(), official[theirs].float()
        d = float(((u - v).abs() / v.abs().clamp_min(1e-9))[v > 0].max())
        same = int(np.intersect1d(S.top(u, 48).numpy(), S.top(v, 48).numpy()).size)
        print(f"2. {k:9s} vs official {theirs:24s}: max rel diff {d:.2e}, top-48 overlap {same}/48")
        assert d < 1e-3 and same >= 47

    with torch.no_grad():
        G, p = S.all_expert_gram(x[:48], sd["gate.weight"], sd["experts.gate_up_proj"], sd["experts.down_proj"], act)
        w, h, cc = S.teacher_target(G, p)
        keep = S.greedy(G, p, h, cc, 12)
        # brute force of the same forward greedy
        chosen: list[int] = []
        for _ in range(12):
            errs = []
            for e in range(S.E):
                if e in chosen:
                    errs.append(float("inf"))
                    continue
                m = S.mask_of(torch.tensor(chosen + [e]))
                q = p * m
                val, idx = q.topk(S.K, -1)
                ww = torch.zeros_like(p).scatter_(1, idx, val / val.sum(-1, keepdim=True))
                sq = torch.einsum("ti,tij,tj->t", ww, G, ww)
                errs.append(float(((sq - 2 * (ww * h).sum(-1) + cc) / cc).sum()))
            chosen.append(int(np.argmin(errs)))
        overlap = len(set(chosen) & set(keep.tolist()))
        print(f"3. greedy vs brute force: {overlap}/12 experts identical")
        assert overlap >= 11
        full = S.local_error(G, p, h, cc, torch.ones(S.E, dtype=torch.bool))
        print(f"3. local_error with all 256 experts: {full:.2e} (must be ~0)")
        assert abs(full) < 1e-4
    print("VALIDATION OK")


if __name__ == "__main__":
    main()
