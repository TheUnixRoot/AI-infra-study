#!/usr/bin/env python
"""Feasibility test: how much of a pruned layer's error does a closed-form refit of the kept down
projections recover? Teacher inputs (no propagation), one layer at a time, CPU only.

  python run.py --work DIR --snap-layers 4 16 28      (keeps the inputs this needs)
  python refit_test.py --work DIR                     -> artifacts/refit_test.json
"""
import argparse, gc, json, time
from pathlib import Path
import numpy as np, torch
import run, data as D, io35, refit as R, scoring as S
from transformers.models.qwen4_moe import modeling_qwen4_moe as M
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

ap = argparse.ArgumentParser()
ap.add_argument("--work", type=Path, required=True)
ap.add_argument("--snap", type=Path, help="default: WORK/snap")
ap.add_argument("--layers", type=int, nargs="+", default=[4, 16, 28])
ap.add_argument("--rules", nargs="+", default=["v2", "reapsum48"])
ap.add_argument("--out", type=Path, default=run.HERE / "artifacts" / "refit_test.json")
a = ap.parse_args()
a.snap = a.snap or a.work / "snap"
torch.set_grad_enabled(False)
log = lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True)

tc = json.loads((a.work / "text_config.json").read_text())
cfg = Qwen4MoeTextConfig(**tc)
cfg._attn_implementation, cfg._experts_implementation = "sdpa", "eager"
rot = M.Qwen4MoeTextRotaryEmbedding(cfg).eval()
repo = io35.Repo(D.SRC35, a.work)
meta = json.loads((a.work / "state" / "meta.json").read_text())
results = json.loads(a.out.read_text()) if a.out.is_file() else {}

for l in a.layers:
    rec = meta["layers"][l]
    assert rec["layer"] == l
    pre = f"{run.T35}layers.{l}."
    sd = repo.fetch([n for n in repo.names(pre) if ".ple_embedding." not in n])
    layer = run.build_layer(cfg, l, {k[len(pre):]: v for k, v in sd.items()})
    del sd
    gate, gu, dn, act = (layer.mlp.gate.weight, layer.mlp.experts.gate_up_proj,
                         layer.mlp.experts.down_proj, layer.mlp.experts.act_fn)

    # MoE inputs of this layer: run the block with the MoE replaced by a recorder
    grab = []
    def record(x, grab=grab):
        grab.append(x.reshape(-1, cfg.hidden_size).to(torch.bfloat16))
        return torch.zeros_like(x)
    layer.mlp.forward = record
    ids = torch.zeros(1, 1, dtype=torch.long)
    moe_in = {}
    for name in ("calib", "heldout"):
        x = torch.load(a.snap / f"{name}_L{l}.pt", mmap=True)
        run.run_layer(cfg, rot, layer, x, torch.zeros(x.shape[:2], dtype=torch.long), 4 if name == "calib" else 8)
        moe_in[name] = torch.cat(grab); grab.clear(); del x
        log(f"L{l} {name}: MoE inputs {tuple(moe_in[name].shape)}")

    everyone = torch.arange(S.E)
    target = {n: R.mixture(*R.routed(v, gate, gu, act, everyone), dn) for n, v in moe_in.items()}
    rng = np.random.default_rng(run.SEED + l)
    rng.choice(moe_in["calib"].shape[0], 1024, replace=False)
    pick = torch.from_numpy(np.sort(rng.choice(moe_in["heldout"].shape[0], 1024, replace=False)))
    keeps = {r: torch.tensor(rec["keep"][r]) for r in a.rules}
    weights = {r: (gate[k].clone(), gu[k].clone(), dn[k].clone()) for r, k in keeps.items()}
    del layer, gate, gu, dn; gc.collect()

    ntok = moe_in["calib"].shape[0]
    chunk = torch.arange(ntok) // 512
    val = chunk % 4 == 3                                   # every 4th sequence chooses lambda
    pooled = lambda p, t: float((p - t).square().sum() / t.square().sum())
    for rule in a.rules:
        g_k, gu_k, dn_k = weights[rule]
        idx = torch.arange(g_k.shape[0])
        data = {n: R.routed(v, g_k, gu_k, act, idx) for n, v in moe_in.items()}
        base = {n: R.mixture(*data[n], dn_k) for n in data}
        rec_rule = {"before": {"heldout_pick": R.rel_err(base["heldout"][pick], target["heldout"][pick]),
                               "heldout": R.rel_err(base["heldout"], target["heldout"]),
                               "heldout_pooled": pooled(base["heldout"], target["heldout"]),
                               "calib_val": R.rel_err(base["calib"][val], target["calib"][val])},
                    "main_run": rec["local"][rule]["rel_err"], "lambda": {}}
        log(f"L{l} {rule}: before {rec_rule['before']['heldout_pick']:.4f} (main run {rec_rule['main_run']:.4f})")
        sl, w, h = data["calib"]
        resid = target["calib"] - base["calib"]
        G, B = R.normal_equations(sl[~val], w[~val], h[~val], resid[~val], idx.numel())
        log(f"L{l} {rule}: normal equations done")
        for lam in (0.3, 1.0, 3.0, 10.0, 30.0):
            new = dn_k + R.solve(G, B, lam)
            pv = R.mixture(sl[val], w[val], h[val], new)
            ph = R.mixture(*data["heldout"], new)
            rec_rule["lambda"][str(lam)] = {"calib_val": R.rel_err(pv, target["calib"][val]),
                                            "heldout": R.rel_err(ph, target["heldout"]),
                                            "heldout_pooled": pooled(ph, target["heldout"])}
            log(f"L{l} {rule}: lambda {lam:g} val {rec_rule['lambda'][str(lam)]['calib_val']:.4f} "
                f"heldout {rec_rule['lambda'][str(lam)]['heldout']:.4f}")
        best = min(rec_rule["lambda"], key=lambda k: rec_rule["lambda"][k]["calib_val"])
        rec_rule["chosen_lambda"] = best
        rec_rule["after"] = rec_rule["lambda"][best]
        results.setdefault(str(l), {})[rule] = rec_rule
        a.out.write_text(json.dumps(results, indent=1))
        del G, B, data, base, resid, sl, w, h; gc.collect()
    del moe_in, target, weights; gc.collect()
log("done")
