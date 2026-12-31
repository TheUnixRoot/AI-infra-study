#!/usr/bin/env python
"""Held-out pass of the 35B keeping FP32 between layers, as b3_4 did (run.py stores BF16).

  python check_fp32.py --work DIR      (after data.py) -> artifacts/fp32_check.json
It shows how much of the per-token gap with b3_4's eval_nll_teacher_v2.npy is storage rounding.
"""
import argparse, json, math, gc, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, torch
import data as D, io35, run
from transformers.models.qwen4_moe import modeling_qwen4_moe as M
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

ap = argparse.ArgumentParser()
ap.add_argument("--work", type=Path, required=True)
ap.add_argument("--out", type=Path, default=run.HERE / "artifacts")
a = ap.parse_args()
torch.set_grad_enabled(False)
log = run.log
W = a.work
tc = json.loads((W / "text_config.json").read_text())
cfg = Qwen4MoeTextConfig(**tc)
cfg._attn_implementation, cfg._experts_implementation = "sdpa", "eager"
rot = M.Qwen4MoeTextRotaryEmbedding(cfg).eval()
repo = io35.Repo(D.SRC35, W)
ple = run.Ple(W, tc)
ids = ple.ids["heldout"]
emb_w = repo.fetch([run.T35 + "embed_tokens.weight"])[run.T35 + "embed_tokens.weight"]
x = emb_w[ids].float().repeat(1, 1, cfg.hc_count); del emb_w; gc.collect()
ple_emb = ple.get("heldout", "exact")

def fetch(l):
    pre = f"{run.T35}layers.{l}."
    sd = repo.fetch([n for n in repo.names(pre) if ".ple_embedding." not in n])
    return {k[len(pre):]: v for k, v in sd.items()}

with ThreadPoolExecutor(1) as ex:
    nxt = ex.submit(fetch, 0)
    for l in range(cfg.num_hidden_layers):
        sd = nxt.result()
        nxt = ex.submit(fetch, l + 1) if l + 1 < cfg.num_hidden_layers else None
        layer = run.build_layer(cfg, l, sd); del sd
        masked = run.MaskedMoE(layer.mlp)
        layer.mlp.forward = masked
        out = torch.empty_like(x)
        for i0 in range(0, x.shape[0], 8):
            pe, im, lm = run.layer_aux(cfg, rot, min(8, x.shape[0] - i0), x.shape[1])
            if layer.ple is not None:
                layer.ple.ple_embedding.emb = ple_emb[i0:i0 + 8]
            out[i0:i0 + 8] = layer(x[i0:i0 + 8], position_embeddings=pe, attention_mask=im, conv_mask=lm,
                                   ple_input_ids=ids[i0:i0 + 8])
        x = out
        del layer, masked; gc.collect()
        log(f"L{l:02d}")

pre = run.T35 + "hyper_connection_mixer."
mix = M.Qwen4MoeTextGatedResidual(cfg, use_combine=False)
sd = repo.fetch([pre + k for k in mix.state_dict()])
mix.load_state_dict({k: sd[pre + k].float() for k in mix.state_dict()}, strict=True); mix.eval()
head = repo.fetch(["lm_head.weight"])["lm_head.weight"].float()
H = mix(x)
nll = torch.zeros(16, ids.shape[1] - 1)
for i in range(16):
    nll[i] = -torch.log_softmax(H[i, :-1] @ head.T, -1).gather(-1, ids[i, 1:, None])[:, 0]
known = torch.from_numpy(np.load(D.ART / "eval_nll_teacher_v2.npy"))
d = nll - known
res = {"mean_abs_diff": float(d.abs().mean()), "median_abs_diff": float(d.abs().median()), "mean_diff": float(d.mean()),
       "p99": float(d.abs().quantile(0.99)), "ppl_all16": math.exp(float(nll.mean())), "ppl_base8": math.exp(float(nll[:8].mean())),
       "chunk_nll": nll.mean(1).tolist()}
(a.out / "fp32_check.json").write_text(json.dumps(res, indent=1))
log("done", json.dumps({k: v for k, v in res.items() if k != "chunk_nll"}))
