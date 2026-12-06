#!/usr/bin/env python
"""One pass over out/Qwen4-9B-BF16 (layer-by-layer, CPU, 0 network) with three parallel streams:
  en_extra : 8 extra EN held-out chunks, compact PLE (as shipped)      -> separates sampling noise from EN bias
  zero_ple : base 8 held-out chunks, PLE injection of layers.1 zeroed  -> is the compact PLE helping or adding noise?
  oracle   : base chunks [0,2,4,6] with the teacher's EXACT PLE vectors -> upper bound of what fixing PLE could give
Baseline (compact PLE, base chunks) comes from artifacts/eval_9b_local.json (same fp32 harness, deterministic).
Writes artifacts/ablation_ple_9b.json."""
from __future__ import annotations

import gc
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_9b_local as E  # noqa: E402
import extract_ple_bf16 as P  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from transformers.models.qwen4_moe.modeling_qwen4_moe import create_compression_mask, create_recurrent_attention_mask  # noqa: E402

ROOT, ART, TMP, log = E.ROOT, E.ART, E.TMP, E.log
DT = torch.float32


class ZeroPLE(torch.nn.Module):
    def forward(self, hidden_states, input_ids=None, cache=None, **kw):
        return torch.zeros_like(hidden_states)


class FixedEmb(torch.nn.Module):
    def __init__(self, emb):
        super().__init__()
        self.emb = emb

    def forward(self, input_ids, cache=None, **kw):
        return self.emb


def teacher_ple(ids_np: np.ndarray) -> torch.Tensor:
    z = np.load(TMP / "eval35" / "ple_rows.npz")
    uniq, vecs = z["rows"], z["vecs"]
    a = json.loads((TMP / "i64_audit.json").read_text())
    out = []
    for b in range(ids_np.shape[0]):
        m2, m3 = P.mixed_ids(ids_np[b], a["layer_multipliers"])
        rows = P.head_ids(m2, m3, a["ngram_heads_vocab_sizes"], a["ngram_heads_offsets"])
        idx = np.searchsorted(uniq, rows)
        assert (uniq[idx] == rows).all(), "fila del profesor no cacheada"
        out.append(vecs[idx].reshape(rows.shape[0], -1))
    t = torch.from_numpy(np.stack(out).view(np.int16)).view(torch.bfloat16)
    return t.to(DT)


def main() -> int:
    torch.set_num_threads(4)
    m9 = ROOT / "out" / "Qwen4-9B-BF16"
    ck, cfg = E.Ckpt(m9), E.load_cfg(m9)
    ctx = E.Ctx(ck, cfg, DT, 0, need_head=False)
    base_ids = np.load(ART / "eval_35b_heldout_ids.npy").astype(np.int64)
    meta = json.loads((ART / "eval_heldout_meta.json").read_text(encoding="utf-8"))
    doms8 = [c["domain"] for c in meta["chunks"]]
    en_ids = np.load(ART / "eval_en_extra_ids.npy").astype(np.int64)
    orc_idx = [0, 2, 4, 6]
    streams = {
        "en_extra": {"ids": en_ids, "mode": "compact", "doms": ["en"] * len(en_ids)},
        "zero_ple": {"ids": base_ids, "mode": "zero", "doms": doms8},
        "oracle": {"ids": base_ids[orc_idx], "mode": "oracle", "doms": [doms8[i] for i in orc_idx],
                   "emb": teacher_ple(base_ids[orc_idx])},
    }
    for s in streams.values():
        ids = torch.from_numpy(s["ids"]); s["t"] = ids
        emb = ctx.embed[ids].to(DT)
        B, T = ids.shape
        s["pe"] = ctx.rot(emb, torch.arange(T).view(1, 1, -1).expand(3, B, -1))
        mk = {"config": cfg, "inputs_embeds": emb, "attention_mask": None, "cache": None}
        s["im"], s["lm"] = create_compression_mask(**mk), create_recurrent_attention_mask(**mk)
        s["x"] = emb.repeat(1, 1, cfg.hc_count)
    log("streams:", {k: tuple(v["t"].shape) for k, v in streams.items()})
    t_all = time.perf_counter()
    with torch.no_grad():
        for l in range(cfg.num_hidden_layers):
            t0 = time.perf_counter()
            layer = E.build_layer(ck, cfg, l, DT)
            for name, s in streams.items():
                restore = None
                if l == 1 and s["mode"] == "zero":
                    restore = ("ple", layer.ple); layer.ple = ZeroPLE()
                elif l == 1 and s["mode"] == "oracle":
                    restore = ("emb", layer.ple.ple_embedding); layer.ple.ple_embedding = FixedEmb(s["emb"])
                s["x"] = layer(s["x"], position_embeddings=s["pe"], attention_mask=s["im"], conv_mask=s["lm"], ple_input_ids=s["t"])
                if restore:
                    if restore[0] == "ple":
                        layer.ple = restore[1]
                    else:
                        layer.ple.ple_embedding = restore[1]
            del layer; gc.collect()
            log(f"L{l:02d} {time.perf_counter() - t0:.0f}s")
    log(f"capas en {time.perf_counter() - t_all:.0f}s")

    W = ck.get("lm_head.weight").float()
    res = {}
    for name, s in streams.items():
        h = ctx.mixer(s["x"])
        N, T, _ = h.shape
        nll = torch.zeros(N, T - 1)
        for i in range(N):
            for a in range(0, T - 1, 64):
                e = min(a + 64, T - 1)
                lp = torch.log_softmax(h[i, a:e] @ W.T, dim=-1)
                nll[i, a:e] = -lp.gather(1, s["t"][i, a + 1:e + 1].unsqueeze(1)).squeeze(1)
        by = {}
        for d in dict.fromkeys(s["doms"]):
            idx = [i for i, x in enumerate(s["doms"]) if x == d]
            by[d] = round(math.exp(float(nll[idx].mean())), 2)
        res[name] = {"mode": s["mode"], "global_ppl": round(math.exp(float(nll.mean())), 2), "by_domain": by,
                     "per_chunk_ppl": [round(math.exp(float(nll[i].mean())), 1) for i in range(N)]}
    base = json.loads((ART / "eval_9b_local.json").read_text(encoding="utf-8"))["ppl"]
    res["baseline_compact_base8"] = {"global_ppl": base["global_ppl"], "by_domain": {k: v["ppl"] for k, v in base["by_domain"].items()},
                                     "per_chunk_ppl": base["per_chunk_ppl"]}
    (ART / "ablation_ple_9b.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    log("RESULT", json.dumps(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
