#!/usr/bin/env python
"""Arms that separate the cost of the PLE table from the cost of pruning experts.

  python ple_arms.py --work DIR        (after run.py; reuses its data, keep sets and 35B activations)

full_compact      256 experts, published 74k compact table (v2)     -> PLE compaction alone
full_t600k        256 experts, table with ngram_vocab_size_base=600,000 per head (9.6M rows, ~2.3 GiB),
                  each slot holding the 35B row of its most frequent n-gram
full_nople        256 experts, no n-gram vectors at all
reapsum48_compact recalibrated 48 experts with the published table  -> what a re-sliced 9B would ship
reapsum128_compact  the same with 128 experts
Writes artifacts/razor_probe_ple.json.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

import data as D
import io35
import run
import scoring as S
from transformers.models.qwen4_moe import modeling_qwen4_moe as M
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

ARMS = {  # name: (keep set of run.py, PLE source)
    "full_compact": ("all", "compact_v2"),
    "full_t600k": ("all", "t600k"),
    "full_nople": ("all", "none"),
    "reapsum48_compact": ("reapsum48", "compact_v2"),
    "reapsum128_compact": ("reapsum128", "compact_v2"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=run.HERE / "artifacts")
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    work = a.work
    tc = json.loads((work / "text_config.json").read_text(encoding="utf-8"))
    cfg = Qwen4MoeTextConfig(**tc)
    cfg._attn_implementation, cfg._experts_implementation = "sdpa", "eager"
    rot = M.Qwen4MoeTextRotaryEmbedding(cfg).eval()
    repo = io35.Repo(D.SRC35, work)
    ple = run.Ple(work, tc)
    meta = json.loads((work / "state" / "meta.json").read_text(encoding="utf-8"))
    n_layers = cfg.num_hidden_layers
    assert meta["done"] == n_layers, "run.py has not finished"

    emb_name = run.T35 + "embed_tokens.weight"
    emb = repo.fetch([emb_name])[emb_name]
    acts = {(g, s): emb[ple.ids[g]].repeat(1, 1, cfg.hc_count) for g in run.GROUPS for s in ARMS}
    del emb
    ckpt = work / "ple_arms.pt"
    start = 0
    if ckpt.is_file():
        saved = torch.load(ckpt)
        start, acts = saved["done"], saved["acts"]
        run.log(f"resuming after layer {start - 1}")

    def fetch(l):
        pre = f"{run.T35}layers.{l}."
        sd = repo.fetch([n for n in repo.names(pre) if ".ple_embedding." not in n])
        return {k[len(pre):]: v for k, v in sd.items()}

    with ThreadPoolExecutor(1) as ex:
        nxt = ex.submit(fetch, start) if start < n_layers else None
        for l in range(start, n_layers):
            sd = nxt.result()
            nxt = ex.submit(fetch, l + 1) if l + 1 < n_layers else None
            layer = run.build_layer(cfg, l, sd)
            del sd
            masked = run.MaskedMoE(layer.mlp)
            layer.mlp.forward = masked
            rec = meta["layers"][l]
            for (g, name), x in acts.items():
                rule, source = ARMS[name]
                masked.allowed = S.mask_of(torch.arange(S.E) if rule == "all" else torch.tensor(rec["keep"][rule]))
                ids = ple.ids[g]
                vec = None
                if layer.ple is not None:
                    vec = ple.get(g, "compact_v2" if source == "none" else source)
                    if source == "none":
                        vec = torch.zeros_like(vec)

                def hook(i0, i1):
                    if vec is not None:
                        layer.ple.ple_embedding.emb = vec[i0:i1]

                acts[g, name] = run.run_layer(cfg, rot, layer, x, ids, 8 if ids.shape[1] > 64 else 100, hook)
            del layer, masked
            gc.collect()
            if (l + 1) % 4 == 0 or l + 1 == n_layers:
                torch.save({"done": l + 1, "acts": acts}, ckpt)
            run.log(f"L{l:02d} done")

    # ---- same scoring as run.finish, against the stored 35B activations
    pre = run.T35 + "hyper_connection_mixer."
    mixer = M.Qwen4MoeTextGatedResidual(cfg, use_combine=False)
    sd = repo.fetch([pre + k for k in mixer.state_dict()])
    mixer.load_state_dict({k: sd[pre + k].float() for k in mixer.state_dict()}, strict=True)
    mixer.eval()
    head = repo.fetch(["lm_head.weight"])["lm_head.weight"].float()
    probe_meta = json.loads((work / "probe_meta.json").read_text(encoding="utf-8"))
    hm = json.loads((D.ART / "eval_heldout_meta.json").read_text(encoding="utf-8"))["chunks"]
    om = json.loads((D.ART / "ood" / "ood_meta.json").read_text(encoding="utf-8"))["chunks"]
    domains = {"heldout": [c["domain"] for c in hm] + ["en_extra"] * 8, "ood": [c["domain"] for c in om]}
    res = {s: {} for s in ARMS}
    for g in run.GROUPS:
        ids = ple.ids[g]
        n, t = ids.shape
        teacher = torch.load(work / "state" / f"L{n_layers}" / f"{g}__teacher.pt", mmap=True)
        nll = {s: torch.zeros(n, t - 1) for s in ARMS}
        kl, klr = ({s: torch.zeros(n, t - 1) for s in ARMS} for _ in range(2))
        top, same = ({s: torch.zeros(n, t - 1, dtype=torch.bool) for s in ARMS} for _ in range(2))
        step = 1 if t > 64 else 8
        for i0 in range(0, n, step):
            i1 = min(n, i0 + step)
            tgt = ids[i0:i1, 1:]
            ref = torch.log_softmax(mixer(teacher[i0:i1].float())[:, :-1] @ head.T, -1)
            for s in ARMS:
                lp = torch.log_softmax(mixer(acts[g, s][i0:i1].float())[:, :-1] @ head.T, -1)
                nll[s][i0:i1] = -lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
                am = lp.argmax(-1)
                top[s][i0:i1], same[s][i0:i1] = am == tgt, am == ref.argmax(-1)
                kl[s][i0:i1] = (ref.exp() * (ref - lp)).sum(-1)
                klr[s][i0:i1] = (lp.exp() * (lp - ref)).sum(-1)
        for s in ARMS:
            if g == "probe":
                items = []
                for i, m in enumerate(probe_meta):
                    i_a, i_b = m["ans_start"] - 1, m["len"] - 1
                    items.append({"ok": bool(top[s][i, i_a:i_b].all()), "first_ok": bool(top[s][i, i_a]),
                                  "nll": float(nll[s][i, i_a:i_b].sum()), "first_nll": float(nll[s][i, i_a])})
                res[s]["probes"] = items
                continue

            def ppl(sel):
                return math.exp(float(nll[s][sel].mean()))

            dom = domains[g]
            r = {"ppl": {d: ppl([i for i, x in enumerate(dom) if x == d]) for d in dict.fromkeys(dom)},
                 "chunk_nll": nll[s].mean(1).tolist(), "chunk_kl": kl[s].mean(1).tolist(),
                 "chunk_klr": klr[s].mean(1).tolist(), "kl_teacher": float(kl[s].mean()),
                 "kl_reverse": float(klr[s].mean()), "same_top1": float(same[s].float().mean())}
            r["ppl"]["all"] = ppl(list(range(n)))
            if g == "heldout":
                r["ppl"]["base8"], r["ppl"]["all16"] = ppl(list(range(8))), r["ppl"]["all"]
                res[s].update(r)
            else:
                res[s]["ood"] = r
        run.log(f"scored {g}")
    a.out.mkdir(parents=True, exist_ok=True)
    out = a.out / "razor_probe_ple.json"
    out.write_text(json.dumps({"arms": {k: list(v) for k, v in ARMS.items()}, "results": res}), encoding="utf-8")
    ckpt.unlink(missing_ok=True)
    run.log("written", out)


if __name__ == "__main__":
    main()
