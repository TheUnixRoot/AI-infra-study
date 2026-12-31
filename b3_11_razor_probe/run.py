#!/usr/bin/env python
"""One pass over the 40 layers of Qwen4-35B-A3B (CPU, streamed, ~70 GB downloaded, nothing kept):

  * teacher forward on the calibration tokens, scoring every expert with every criterion;
  * each variant (which experts per layer, which PLE table) carries its own activations over the same
    held-out text and factual probes, so end-to-end PPL / KL / accuracy come out of the same pass;
  * per-layer diagnostics: local output error of each selection, a greedy reference, expert orthogonality.
  * a second text ("ood", 24 chunks committed by b3_4, never used to choose any rule) for the decisive streams.

Resumable: a checkpoint is written after every layer.
  python run.py --work DIR [--layers N]
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch import nn
from transformers.models.qwen4_moe import modeling_qwen4_moe as M
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import data as D  # noqa: E402
import io35  # noqa: E402
import scoring as S  # noqa: E402

T35 = "model.language_model."
L, KEEP = 40, 48
SEED = 1234

# name -> (rule that picks the experts, PLE source)
STREAMS = {
    "teacher": ("all", "exact"),
    "v2": ("v2", "compact_v2"),
    "v2_ple74k": ("v2", "t74k"),
    "v2_ple600k": ("v2", "t600k"),
    "v2_plexact": ("v2", "exact"),
    "reapsum48": ("reapsum48", "exact"),
    "reapmean48": ("reapmean48", "exact"),
    "reaprms48": ("reaprms48", "exact"),
    "razor48": ("razor48", "exact"),
    "razorsum48": ("razorsum48", "exact"),
    "rcsloo48": ("rcsloo48", "exact"),
    "iter48": ("iter48", "exact"),
    "greedy48": ("greedy48", "exact"),
    "random48": ("random48", "exact"),
    "reapsum128": ("reapsum128", "exact"),
    "reapmean128": ("reapmean128", "exact"),
    "razor128": ("razor128", "exact"),
    "reapsum192": ("reapsum192", "exact"),
    "razor192": ("razor192", "exact"),
}
V3_STREAMS = {"v3": "compact_v3", "v3_plexact": "exact", "v3_ple600k": "t600k"}
GROUPS = ("heldout", "probe", "ood")
OOD_STREAMS = ("teacher", "v2", "v2_plexact", "reapsum48", "reaprms48", "razor48", "razorsum48", "greedy48",
               "reapsum128", "razor128", "v3", "v3_plexact")


def streams_of(group: str, table: dict) -> list[str]:
    return [s for s in table if group != "ood" or s in OOD_STREAMS]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def rss(tag: str):
    """Resident / peak memory in GiB, printed when MEMLOG is set."""
    if os.environ.get("MEMLOG"):
        v = dict(x.split(":", 1) for x in Path("/proc/self/status").read_text().splitlines() if ":" in x)
        log(f"  mem {tag}: rss {int(v['VmRSS'].split()[0]) / 2**20:.1f} GiB, peak {int(v['VmHWM'].split()[0]) / 2**20:.1f}")


class Given(nn.Module):
    """Stands in for the n-gram embedding: returns the pre-gathered vectors of the current batch."""

    def __init__(self):
        super().__init__()
        self.emb = None

    def forward(self, input_ids, cache=None, **kwargs):
        return self.emb


class MaskedMoE:
    """Forward of the MoE block with a per-token allowed-expert mask (same output as physically slicing)."""

    def __init__(self, block):
        self.block, self.allowed = block, None

    def __call__(self, hidden_states):
        b = self.block
        x = hidden_states.reshape(-1, hidden_states.shape[-1])
        val, idx = S.route(x, b.gate.weight, self.allowed)
        val, idx = val[:, :S.K], idx[:, :S.K]
        w = (val / val.sum(-1, keepdim=True)).to(x.dtype)
        out = b.experts(x, idx, w) + torch.sigmoid(b.shared_expert_gate(x)) * b.shared_expert(x)
        return out.reshape(hidden_states.shape)


class ScoringMoE:
    """Teacher MoE forward that also accumulates the calibration statistics."""

    def __init__(self, block):
        self.block, self.stats, self.group, self.inputs = block, None, 0, []

    def __call__(self, hidden_states):
        b = self.block
        x = hidden_states.reshape(-1, hidden_states.shape[-1])
        self.inputs.append(x.to(torch.bfloat16))
        c = S.score_block(x, b.gate.weight, b.experts.gate_up_proj, b.experts.down_proj, b.experts.act_fn,
                          self.stats, self.group)
        out = c + torch.sigmoid(b.shared_expert_gate(x)) * b.shared_expert(x)
        return out.reshape(hidden_states.shape)


def build_layer(cfg, l: int, sd: dict):
    with torch.device("meta"):
        layer = M.Qwen4MoeTextDecoderLayer(cfg, l)
    if layer.ple is not None:
        layer.ple.ple_embedding = Given()
    sd = {k: v.float() for k, v in sd.items() if ".ple_embedding." not in k}
    layer.load_state_dict(sd, strict=True, assign=True)
    left = [n for n, b in list(layer.named_buffers()) + list(layer.named_parameters()) if b.is_meta]
    assert not left, f"uninitialised: {left}"
    return layer.eval().requires_grad_(False)


class Ple:
    """Per-group, per-source n-gram embeddings [B, T, 2048]."""

    def __init__(self, work: Path, tc: dict):
        z = np.load(work / "ple_vectors.npz")
        self.rows, self.vec = z["rows"], torch.from_numpy(z["vec"].view(np.int16)).view(torch.bfloat16)
        hasher74 = D.Hasher(tc, 74_000)
        self.ids = {g: torch.from_numpy(np.load(work / f"{g}_ids.npy")).long() for g in ("calib",) + GROUPS}
        # even chunks first, then odd: the two halves used for selection stability have the same domain mix
        n = self.ids["calib"].shape[0]
        self.perm = torch.cat([torch.arange(0, n, 2), torch.arange(1, n, 2)])
        self.ids["calib"] = self.ids["calib"][self.perm]
        self.compact = {}
        for tag in ("v2", "v3"):
            table = torch.load(work / f"compact_{tag}.pt", mmap=True)
            assert table.shape[0] == hasher74.table_rows, (table.shape, hasher74.table_rows)
            self.compact[tag] = table
        self.h74 = {g: hasher74(v) for g, v in self.ids.items() if g != "calib"}
        self.work = work

    def get(self, group: str, source: str) -> torch.Tensor:
        if source.startswith("compact_"):
            emb = self.compact[source[8:]][self.h74[group]]
        else:
            rows = np.load(self.work / f"ple_rows_{group}_{source}.npy")
            pos = np.clip(np.searchsorted(self.rows, rows), 0, self.rows.size - 1)
            found = self.rows[pos] == rows
            assert found[rows >= 0].all()
            emb = self.vec[torch.from_numpy(pos)]
            emb = emb * torch.from_numpy(found)[..., None]           # empty slot -> zeros
            if group == "calib":
                emb = emb[self.perm]
        return emb.flatten(-2).float()


def layer_aux(cfg, rot, b: int, t: int):
    xb = torch.zeros(b, t, cfg.hidden_size)
    pe = rot(xb, torch.arange(t).view(1, 1, -1).expand(3, b, -1))
    mk = {"config": cfg, "inputs_embeds": xb, "attention_mask": None, "cache": None}
    return pe, M.create_compression_mask(**mk), M.create_recurrent_attention_mask(**mk)


def run_layer(cfg, rot, layer, x, ids, batch: int, hook=None):
    """x [B, T, HC*H] bf16 -> same, computed in fp32 batches. hook(i0, i1) prepares per-batch state."""
    out = torch.empty_like(x)
    for i0 in range(0, x.shape[0], batch):
        i1 = min(i0 + batch, x.shape[0])
        pe, im, lm = layer_aux(cfg, rot, i1 - i0, x.shape[1])
        if hook:
            hook(i0, i1)
        out[i0:i1] = layer(x[i0:i1].float(), position_embeddings=pe, attention_mask=im, conv_mask=lm,
                           ple_input_ids=ids[i0:i1]).to(torch.bfloat16)
    return out


def v2_keep(v2repo: io35.Repo, l: int, gate35: torch.Tensor, dn35: torch.Tensor) -> torch.Tensor:
    """The user's published selection: each of the 48 router rows is a bit-exact row of the 35B router."""
    mine = v2repo.fetch([f"model.layers.{l}.mlp.gate.weight"])[f"model.layers.{l}.mlp.gate.weight"].float()
    eq = (mine[:, None, :] == gate35[None]).all(-1)                  # [48, 256]
    assert bool((eq.sum(1) == 1).all()), "v2 router rows are not 35B rows"
    idx = eq.int().argmax(1)
    assert idx.unique().numel() == KEEP
    if l == 0:                                                       # v2 = slicing: experts identical too
        name = "model.layers.0.mlp.experts.down_proj"
        assert torch.equal(v2repo.fetch([name])[name].float(), dn35[idx]), "v2 experts differ from the 35B"
        log("v2 check: router rows and experts of layer 0 are bit-exact slices of the 35B")
    return idx.sort().values


class Store:
    """Activations after n layers: work/state/L{n}/*.pt, plus meta.json naming the last complete n."""

    def __init__(self, work: Path):
        self.root = work / "state"
        self.root.mkdir(exist_ok=True)
        meta = self.root / "meta.json"
        self.meta = json.loads(meta.read_text()) if meta.is_file() else {"done": 0, "layers": []}

    def path(self, n: int, name: str) -> Path:
        return self.root / f"L{n}" / f"{name}.pt"

    def load(self, n: int, name: str) -> torch.Tensor:
        return torch.load(self.path(n, name), mmap=True)

    def save(self, n: int, name: str, x: torch.Tensor):
        self.path(n, name).parent.mkdir(exist_ok=True)
        torch.save(x, self.path(n, name))

    def commit(self, n: int):
        tmp = self.root / "meta.tmp"
        tmp.write_text(json.dumps(dict(self.meta, done=n)))
        os.replace(tmp, self.root / "meta.json")
        self.meta["done"] = n
        shutil.rmtree(self.root / f"L{n - 1}", ignore_errors=True)


def process_layer(l, cfg, cfg48, rot, repo, v2repo, v3repo, sd35, sd3, store, ple, work):
    t0 = time.time()
    layer = build_layer(cfg, l, sd35)
    sd35.clear()                                                        # the fp32 copy is in the layer now
    gate, gu, dn = layer.mlp.gate.weight, layer.mlp.experts.gate_up_proj, layer.mlp.experts.down_proj
    act = layer.mlp.experts.act_fn
    res = store.meta
    is_ple = layer.ple is not None

    # ---- 1. calibration: teacher forward + statistics (two halves for stability)
    scorer = ScoringMoE(layer.mlp)
    scorer.stats = S.new_stats()
    layer.mlp.forward = scorer
    calib_ids = ple.ids["calib"]
    calib_emb = ple.get("calib", "exact") if is_ple else None

    def calib_hook(i0, i1):
        scorer.group = 0 if i0 < calib_ids.shape[0] // 2 else 1
        if is_ple:
            layer.ple.ple_embedding.emb = calib_emb[i0:i1]

    rss("layer built")
    store.save(l + 1, "calib", run_layer(cfg, rot, layer, store.load(l, "calib"), calib_ids, 4, calib_hook))
    moe_in = torch.cat(scorer.inputs)                                   # [65536, H] bf16
    scorer.inputs.clear()
    del calib_emb
    rss("calibration done")
    t_cal = time.time() - t0

    # ---- 2. selections of this layer
    crit = S.criteria(scorer.stats)
    keep = {f"{c}{k}": S.top(crit[c], k) for c, k in (("reapsum", 48), ("reapmean", 48), ("reaprms", 48),
            ("razor", 48), ("razorsum", 48), ("rcsloo", 48), ("freq", 48), ("reapsum", 128), ("reapmean", 128),
            ("razor", 128), ("reapsum", 192), ("razor", 192))}
    (work / "stats").mkdir(exist_ok=True)
    torch.save(scorer.stats, work / "stats" / f"L{l}.pt")               # enough to re-rank offline
    dominated = int(scorer.stats["dominated"].sum())
    keep["v2"] = v2_keep(v2repo, l, gate, dn)
    keep["all"] = torch.arange(S.E)
    g = torch.Generator().manual_seed(SEED + l)
    keep["random48"] = torch.randperm(S.E, generator=g)[:KEEP].sort().values
    half = {h: S.criteria(scorer.stats, (h,)) for h in (0, 1)}
    stability = {c: int(np.intersect1d(S.top(half[0][c], 48), S.top(half[1][c], 48)).size)
                 for c in ("reapsum", "reapmean", "reaprms", "razor", "razorsum", "rcsloo")}

    # ---- 2b. iterative RAZOR: rescore with only the 128 survivors routed, then keep 48
    it_stats = S.new_stats()
    allowed128 = S.mask_of(keep["razor128"])
    for i0 in range(0, moe_in.shape[0], 2048):
        S.score_block(moe_in[i0:i0 + 2048].float(), gate, gu, dn, act, it_stats, 0, allowed=allowed128)
    it_score = S.criteria(it_stats)["razor"].masked_fill(~allowed128, -1)
    keep["iter48"] = S.top(it_score, 48)

    # ---- 2c. greedy oracle fitted on a calibration sample
    rng = np.random.default_rng(SEED + l)
    fit = moe_in[torch.from_numpy(np.sort(rng.choice(moe_in.shape[0], 1024, replace=False)))].float()
    G, p = S.all_expert_gram(fit, gate, gu, dn, act)
    _, h, cc = S.teacher_target(G, p)
    keep["greedy48"] = S.greedy(G, p, h, cc, KEEP)
    del G, p, h, cc, moe_in

    rss("selections done")
    # ---- 3. variants: each stream is routed within its own experts, with its own PLE vectors
    masked = MaskedMoE(layer.mlp)
    layer.mlp.forward = masked
    teacher_in = []
    for grp in GROUPS:
        ids = ple.ids[grp]
        t = ids.shape[1]
        for name in streams_of(grp, STREAMS):
            rule, source = STREAMS[name]
            masked.allowed = S.mask_of(keep[rule])
            emb = ple.get(grp, source) if is_ple else None

            def hook(i0, i1):
                if is_ple:
                    layer.ple.ple_embedding.emb = emb[i0:i1]

            grab = []
            capture = name == "teacher" and grp == "heldout"       # inputs for the local diagnostics
            if capture:
                h = layer.mlp.register_forward_pre_hook(lambda m, a: grab.append(a[0].clone()))
            key = f"{grp}__{name}"
            store.save(l + 1, key, run_layer(cfg, rot, layer, store.load(l, key), ids, 8 if t > 64 else 100, hook))
            if capture:
                h.remove()
                teacher_in = torch.cat([a.reshape(-1, cfg.hidden_size) for a in grab])

    rss("35B streams done")
    # ---- 4. local diagnostics on held-out teacher tokens (never used to select)
    pick = torch.from_numpy(np.sort(rng.choice(teacher_in.shape[0], 1024, replace=False)))
    G, p = S.all_expert_gram(teacher_in[pick].float(), gate, gu, dn, act)
    w, h, cc = S.teacher_target(G, p)
    used = w > 0
    local = {}
    for rule, ks in keep.items():
        m = S.mask_of(ks)
        local[rule] = {"rel_err": S.local_error(G, p, h, cc, m),
                       "teacher_top8_retained": float((used & m).sum() / used.sum()),
                       "all8_removed": float((~(used & m).any(1)).float().mean())}
    orth = {"output": S.orthogonality(G), "weights": S.weight_orthogonality(gu, dn)}
    rss("diagnostics done")
    del G, p, w, h, cc, teacher_in, layer, masked, scorer
    gc.collect()

    # ---- 5. the published healed model (v3): its own weights, same text
    l3 = build_layer(cfg48, l, sd3)
    sd3.clear()
    for grp in GROUPS:
        ids = ple.ids[grp]
        t = ids.shape[1]
        for name in streams_of(grp, V3_STREAMS):
            source = V3_STREAMS[name]
            emb = ple.get(grp, source) if is_ple else None

            def hook3(i0, i1):
                if is_ple:
                    l3.ple.ple_embedding.emb = emb[i0:i1]

            key = f"{grp}__{name}"
            store.save(l + 1, key, run_layer(cfg48, rot, l3, store.load(l, key), ids, 8 if t > 64 else 100, hook3))
    rss("v3 streams done")
    del l3
    gc.collect()

    res["layers"].append({"layer": l, "local": local, "dominated_tokens": dominated, "stability_half_vs_half": stability, "orthogonality": orth,
                          "keep": {k: v.tolist() for k, v in keep.items() if k != "all"}})
    log(f"L{l:02d} {time.time() - t0:5.0f}s (calib {t_cal:.0f}s) err razor48={local['razor48']['rel_err']:.3f} "
        f"reap48={local['reapsum48']['rel_err']:.3f} greedy48={local['greedy48']['rel_err']:.3f} "
        f"128={local['razor128']['rel_err']:.3f} | maxcos w={orth['weights']['mean_max_cos']:.3f} "
        f"out={orth['output']['mean_max_cos']:.3f}")


def finish(cfg, rot, repo, v3repo, store, ple, work, out_dir):
    """Final mixer + LM head; PPL, KL, probe accuracy of every stream."""
    def mixer_of(r, pre):
        m = M.Qwen4MoeTextGatedResidual(cfg, use_combine=False)
        names = [pre + k for k in m.state_dict()]
        sd = r.fetch(names)
        m.load_state_dict({k: sd[pre + k].float() for k in m.state_dict()}, strict=True)
        return m.eval()

    mix35 = mixer_of(repo, T35 + "hyper_connection_mixer.")
    mix3 = mixer_of(v3repo, "model.hyper_connection_mixer.")
    head35 = repo.fetch(["lm_head.weight"])["lm_head.weight"].float()
    head3 = v3repo.fetch(["lm_head.weight"])["lm_head.weight"].float() if "lm_head.weight" in v3repo.tensors else head35
    names = list(STREAMS) + list(V3_STREAMS)
    probe_meta = json.loads((work / "probe_meta.json").read_text(encoding="utf-8"))
    hm = json.loads((D.ART / "eval_heldout_meta.json").read_text(encoding="utf-8"))["chunks"]
    om = json.loads((D.ART / "ood" / "ood_meta.json").read_text(encoding="utf-8"))["chunks"]
    domains = {"heldout": [c["domain"] for c in hm] + ["en_extra"] * 8, "ood": [c["domain"] for c in om]}
    res = {s: {} for s in names}
    with torch.no_grad():
        for grp in GROUPS:
            ids = ple.ids[grp]
            n, t = ids.shape
            here = streams_of(grp, STREAMS) + streams_of(grp, V3_STREAMS)
            nll = {s: torch.zeros(n, t - 1) for s in here}
            top = {s: torch.zeros(n, t - 1, dtype=torch.bool) for s in here}
            kl = {s: torch.zeros(n, t - 1) for s in here}
            klr = {s: torch.zeros(n, t - 1) for s in here}            # KL(student || teacher), as in the paper
            same = {s: torch.zeros(n, t - 1, dtype=torch.bool) for s in here}
            step = 1 if t > 64 else 8
            acts = {s: store.load(store.meta["done"], f"{grp}__{s}") for s in here}
            for i0 in range(0, n, step):
                i1 = min(n, i0 + step)
                tgt = ids[i0:i1, 1:]
                ref = None
                for s in here:
                    mix, head = (mix3, head3) if s in V3_STREAMS else (mix35, head35)
                    lp = torch.log_softmax(mix(acts[s][i0:i1].float())[:, :-1] @ head.T, -1)
                    nll[s][i0:i1] = -lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
                    am = lp.argmax(-1)
                    top[s][i0:i1] = am == tgt
                    if ref is None:                       # first stream is the teacher
                        ref, ref_am = lp, am
                    kl[s][i0:i1] = (ref.exp() * (ref - lp)).sum(-1)
                    klr[s][i0:i1] = (lp.exp() * (lp - ref)).sum(-1)
                    same[s][i0:i1] = am == ref_am
                if grp != "probe":
                    log(f"  scoring {grp} chunk {i0 + 1}/{n}")
            if grp == "heldout":
                nll_teacher = nll["teacher"]
            for s in here:
                if grp == "probe":
                    items = []
                    for i, m in enumerate(probe_meta):
                        a, b = m["ans_start"] - 1, m["len"] - 1
                        items.append({"ok": bool(top[s][i, a:b].all()), "first_ok": bool(top[s][i, a]),
                                      "nll": float(nll[s][i, a:b].sum()), "first_nll": float(nll[s][i, a])})
                    res[s]["probes"] = items
                    continue

                def ppl(sel):
                    return math.exp(float(nll[s][sel].mean()))
                dom = domains[grp]
                r = {"ppl": {d: ppl([i for i, x in enumerate(dom) if x == d]) for d in dict.fromkeys(dom)},
                     "chunk_nll": nll[s].mean(1).tolist(), "chunk_kl": kl[s].mean(1).tolist(),
                     "chunk_klr": klr[s].mean(1).tolist(), "kl_teacher": float(kl[s].mean()),
                     "kl_reverse": float(klr[s].mean()), "same_top1": float(same[s].float().mean())}
                r["ppl"]["all"] = ppl(list(range(n)))
                if grp == "heldout":
                    r["ppl"]["base8"], r["ppl"]["all16"] = ppl(list(range(8))), r["ppl"]["all"]
                    res[s].update(r)
                else:
                    res[s]["ood"] = r
    # b3_4 measured the teacher's per-token NLL on CPU keeping FP32 between layers; here activations are
    # stored in BF16, so single tokens differ by rounding (check_fp32.py closes the gap)
    known = torch.from_numpy(np.load(D.ART / "eval_nll_teacher_v2.npy"))
    diff = (nll_teacher - known).abs()
    res["teacher"]["vs_b3_4_token_nll"] = {"mean_abs_diff": float(diff.mean()), "p99": float(diff.quantile(0.99))}
    log("teacher vs b3_4 per-token NLL:", res["teacher"]["vs_b3_4_token_nll"])
    out = {"meta": {"calib_tokens": int(ple.ids["calib"].numel()), "heldout_tokens": int(ple.ids["heldout"].numel()),
                    "ood_tokens": int(ple.ids["ood"].numel()),
                    "probes": len(probe_meta), "streams": {**{k: list(v) for k, v in STREAMS.items()},
                                                          **{k: ["v3", v] for k, v in V3_STREAMS.items()}}},
           "results": res, "layers": store.meta["layers"], "probe_meta": probe_meta}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "razor_probe.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    log("written", out_dir / "razor_probe.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=HERE / "artifacts")
    ap.add_argument("--layers", type=int, default=L, help="stop after this many layers (smoke test)")
    ap.add_argument("--snap-layers", type=int, nargs="*", default=[],
                    help="keep the 35B activations entering these layers in WORK/snap (input of refit_test.py)")
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("THREADS", "4")))
    torch.set_grad_enabled(False)
    work = a.work
    tc = json.loads((work / "text_config.json").read_text())
    cfg = Qwen4MoeTextConfig(**tc)
    cfg._attn_implementation = "sdpa"
    cfg48 = Qwen4MoeTextConfig(**dict(tc, num_experts=KEEP, ngram_vocab_size_base=74_000, split_ngram_parts=1))
    cfg48._attn_implementation = "sdpa"
    cfg._experts_implementation = cfg48._experts_implementation = "eager"
    rot = M.Qwen4MoeTextRotaryEmbedding(cfg).eval()
    repo = io35.Repo(D.SRC35, work)
    v2repo = io35.Repo(D.MINE, work, revision="v2-zero-train")
    v3repo = io35.Repo(D.MINE, work, revision="v3-healed")
    ple = Ple(work, tc)

    store = Store(work)
    if store.meta["done"] == 0:
        emb = repo.fetch([T35 + "embed_tokens.weight"])[T35 + "embed_tokens.weight"]
        hc = cfg.hc_count
        store.save(0, "calib", emb[ple.ids["calib"]].repeat(1, 1, hc))
        for g in GROUPS:
            x = emb[ple.ids[g]].repeat(1, 1, hc)
            for name in streams_of(g, STREAMS) + streams_of(g, V3_STREAMS):
                store.save(0, f"{g}__{name}", x)
        del emb
    else:
        log(f"resuming after layer {store.meta['done'] - 1}")

    def fetch(l):
        """Download one layer of both models to disk (so the prefetched one does not occupy RAM)."""
        paths = []
        for tag, r, pre in (("35b", repo, T35), ("v3", v3repo, "model.")):
            sd = r.fetch([n for n in r.names(f"{pre}layers.{l}.") if ".ple_embedding." not in n
                          and "ngram_embedding" not in n])
            path = work / f"layer_{tag}_{l}.pt"
            torch.save({k.split(f"layers.{l}.", 1)[1]: v for k, v in sd.items()}, path)
            paths.append(path)
        return paths

    done = store.meta["done"]
    with ThreadPoolExecutor(1) as ex:
        nxt = ex.submit(fetch, done) if done < a.layers else None
        for l in range(done, a.layers):
            paths = nxt.result()
            nxt = ex.submit(fetch, l + 1) if l + 1 < a.layers else None
            sd35, sd3 = (torch.load(p, mmap=True) for p in paths)
            process_layer(l, cfg, cfg48, rot, repo, v2repo, v3repo, sd35, sd3, store, ple, work)
            store.commit(l + 1)
            if l + 1 in a.snap_layers:                       # commit() drops them one layer later
                (work / "snap").mkdir(exist_ok=True)
                shutil.copy(store.path(l + 1, "calib"), work / "snap" / f"calib_L{l + 1}.pt")
                shutil.copy(store.path(l + 1, "heldout__teacher"), work / "snap" / f"heldout_L{l + 1}.pt")
            for p in paths:
                p.unlink()
    finish(cfg, rot, repo, v3repo, store, ple, work, a.out)


if __name__ == "__main__":
    main()
