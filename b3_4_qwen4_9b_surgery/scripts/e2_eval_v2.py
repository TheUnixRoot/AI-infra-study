#!/usr/bin/env python
"""E2 (local, 0 EUR, no BF16 written): evaluate expert-selection candidates directly from the local mirror.

For every layer the teacher layer (256 experts, fp32 compute, from mirror35/) is applied to:
  * the teacher stream, and
  * one pruned stream per (candidate x PLE variant): the same layer with only the candidate's 48 experts + 48 router rows
    (sliced in memory), PLE variant 'compact' (real n-gram module with the v2 compact table) or 'exact' (teacher PLE).
Candidates: stats_v2/keep_<C>.json from E1, plus 'V1' (artifacts/router_selection_48.json) as a control in the same harness.
After layer 39: PPL (base 8 chunks to compare with v1's 37.9, per domain, EN-extra, all 16), KLD(teacher||candidate),
SameTop-1 and cosine per layer. Output: artifacts/e2_v2.json. Checkpoints every N layers (resumable).

  python e2_eval_v2.py --candidates C1 C3b C4b C0 --variants compact exact
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import stream_stats_v2 as SS  # noqa: E402  (mirror, aux, helpers; also sets env/imports)
import eval_9b_local as E  # noqa: E402
import extract_ple_bf16 as P  # noqa: E402
import stream_surgery_bf16 as S  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT, TMP, ART = SS.ROOT, SS.TMP, SS.ART
DT = torch.float32
log = E.log
WORK = TMP / "e2"


def load_keep(name: str) -> np.ndarray:
    if name == "V1":
        d = json.loads((ROOT.parent / "artifacts" / "router_selection_48.json").read_text(encoding="utf-8"))["layers"]  # repo-root artifacts/
        return np.asarray([d[str(l)]["kept_experts"] for l in range(40)])
    return np.asarray(json.loads((SS.STAT / f"keep_{name}.json").read_text())["layers"])


def real_compact_embedding(cfg9):
    """Real Qwen4MoeTextNGramEmbedding (base 74000) loaded with the v2 compact table, fp32."""
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextNGramEmbedding
    emb = E._new(Qwen4MoeTextNGramEmbedding, cfg9, cfg9.ple_embed_dim, 1, 0)
    raw = np.fromfile(TMP / "ple_compact_v2_bf16.bin", dtype=np.uint16).reshape(-1, 128)
    w = torch.from_numpy(raw.view(np.int16)).view(torch.bfloat16)
    assert tuple(w.shape) == tuple(emb.ngram_embedding.weight.shape), (w.shape, emb.ngram_embedding.weight.shape)
    with torch.no_grad():
        emb.ngram_embedding.weight.copy_(w)
    return emb.eval().requires_grad_(False).float()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", nargs="+", default=["C1", "C3b", "C4b", "C0"])
    ap.add_argument("--variants", nargs="+", default=["compact", "exact"], choices=["compact", "exact"])
    ap.add_argument("--ckpt-every", type=int, default=10)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--dry-layers", type=int, default=0, help="prueba: solo N capas (sin metricas finales)")
    ap.add_argument("--out", type=Path, default=ART / "e2_v2.json")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    WORK.mkdir(parents=True, exist_ok=True)

    cands = list(dict.fromkeys(["V1"] + args.candidates))
    keeps = {c: load_keep(c) for c in cands}
    flat = IO_flat()
    mir = SS.Mirror(flat)
    missing = [l for l in range(args.dry_layers or 40) if not mir.complete(l)]
    if missing:
        raise SystemExit(f"espejo incompleto: faltan capas {missing[:8]}... (corre Fase A / --mirror-only)")
    cfg = S.make_cfg(256)
    m9 = ROOT / "out" / "Qwen4-9B-BF16"
    ck9, cfg9 = E.Ckpt(m9), E.load_cfg(m9)
    hm = json.loads((ART / "eval_heldout_meta.json").read_text(encoding="utf-8"))["chunks"]
    ev_doms = [c["domain"] for c in hm] + ["en"] * 8
    ev_ids = torch.from_numpy(np.concatenate([np.load(ART / "eval_35b_heldout_ids.npy"), np.load(ART / "eval_en_extra_ids.npy")]).astype(np.int64))
    NC, T = ev_ids.shape
    mini = torch.load(SS.MINI, weights_only=False)
    rows_sorted, vectors = mini["orig_rows"].numpy(), mini["vectors"]
    assert torch.equal(mini["eval_input_ids"].long(), ev_ids)
    ple_ev = SS.teacher_ple(mini, "eval_teacher_ids", rows_sorted, vectors, 0, NC)

    emb = ck9.get("model.embed_tokens.weight")
    x0 = emb[ev_ids].to(DT).repeat(1, 1, cfg.hc_count); del emb; gc.collect()
    keys = ["teacher"] + [f"{c}|{v}" for c in cands for v in args.variants]
    ck_p = WORK / "ckpt.pt"
    if args.resume and ck_p.is_file():
        ck = torch.load(ck_p, weights_only=False)
        X, start, cos_log = ck["X"], ck["next"], ck["cos"]
        if set(X) != set(keys):
            raise SystemExit("el checkpoint no coincide con los candidatos pedidos; borra .tmp/e2/ckpt.pt")
        log(f"reanudando E2 en la capa {start}")
    else:
        X = {k: x0.clone() for k in keys}; start, cos_log = 0, {k: [] for k in keys if k != "teacher"}
    rot = E.Qwen4MoeTextRotaryEmbedding(cfg).eval()
    pe, im, lm, _ids0 = SS.aux(cfg, rot, NC, T)
    holder = {"emb": None}
    compact = real_compact_embedding(cfg9) if "compact" in args.variants else None

    with P._KeepAwake():
        for l in range(start, args.dry_layers or 40):
            t0 = time.perf_counter()
            man = json.loads((mir.dest(l) / "manifest.json").read_text())
            lay = S.build_layer(cfg, l, man, mir.dest(l), DT, holder)
            gate, ex = lay.mlp.gate, lay.mlp.experts
            w_g, w_gu, w_dn = gate.weight.data, ex.gate_up_proj.data, ex.down_proj.data
            exact_mod = lay.ple.ple_embedding if lay.ple is not None else None
            if l == 1:
                holder["emb"] = ple_ev
            kw = dict(position_embeddings=pe, attention_mask=im, conv_mask=lm, ple_input_ids=ev_ids)
            with torch.no_grad():
                X["teacher"] = lay(X["teacher"], **kw)
                for c in cands:
                    kt = torch.from_numpy(keeps[c][l].astype(np.int64))
                    gate.weight.data, ex.gate_up_proj.data, ex.down_proj.data = w_g[kt], w_gu[kt], w_dn[kt]
                    gate.num_experts = ex.num_experts = len(kt)
                    for v in args.variants:
                        k = f"{c}|{v}"
                        if l == 1:
                            lay.ple.ple_embedding = compact if v == "compact" else exact_mod
                        X[k] = lay(X[k], **kw)
                        if l == 1:
                            lay.ple.ple_embedding = exact_mod
                        a, b = X["teacher"].reshape(-1, X["teacher"].shape[-1]), X[k].reshape(-1, X[k].shape[-1])
                        cos_log[k].append(round(float(torch.nn.functional.cosine_similarity(a, b, dim=-1).mean()), 5))
                    gate.weight.data, ex.gate_up_proj.data, ex.down_proj.data = w_g, w_gu, w_dn
                    gate.num_experts = ex.num_experts = 256
            del lay, w_g, w_gu, w_dn; gc.collect()
            log(f"L{l:02d} {time.perf_counter() - t0:.0f}s | cos " + " ".join(f"{k.split('|')[0]}{'c' if k.endswith('compact') else 'e'}={v[-1]:.3f}" for k, v in cos_log.items()))
            if (l + 1) % args.ckpt_every == 0 and l < 39:
                torch.save({"X": X, "next": l + 1, "cos": cos_log}, ck_p.with_suffix(".part"))
                ck_p.with_suffix(".part").replace(ck_p)

        if args.dry_layers:
            log(f"DRY-RUN E2 OK: {args.dry_layers} capas; cos finales " + json.dumps({k: v[-1] for k, v in cos_log.items()}))
            return 0
        mixer = E._new(SS.Qwen4MoeTextGatedResidual, cfg9, use_combine=False)
        mixer.load_state_dict({k: ck9.get("model.hyper_connection_mixer." + k) for k in mixer.state_dict()}, strict=True)
        mixer = mixer.eval().requires_grad_(False).float()
        W = ck9.get("lm_head.weight").float()
        H = {k: mixer(x) for k, x in X.items()}
        del X; gc.collect()
        streams = [k for k in keys if k != "teacher"]
        nll_t = torch.zeros(NC, T - 1)
        nll = {k: torch.zeros(NC, T - 1) for k in streams}
        kld = {k: torch.zeros(NC, T - 1) for k in streams}
        same1 = {k: torch.zeros(NC, T - 1) for k in streams}
        with torch.no_grad():
            for i in range(NC):
                for a in range(0, T - 1, 64):
                    e = min(a + 64, T - 1)
                    tgt = ev_ids[i, a + 1:e + 1].unsqueeze(1)
                    lt = torch.log_softmax(H["teacher"][i, a:e] @ W.T, -1)
                    nll_t[i, a:e] = -lt.gather(1, tgt).squeeze(1)
                    pt, t1 = lt.exp(), lt.argmax(-1)
                    for k in streams:
                        ls = torch.log_softmax(H[k][i, a:e] @ W.T, -1)
                        nll[k][i, a:e] = -ls.gather(1, tgt).squeeze(1)
                        kld[k][i, a:e] = (pt * (lt - ls)).sum(-1)
                        same1[k][i, a:e] = (ls.argmax(-1) == t1).float()

    groups = {"base8": list(range(8)), "all16": list(range(NC)), "en_extra": list(range(8, 16))}
    for d in ("en", "es", "code", "think"):
        groups[d] = [i for i in range(8) if ev_doms[i] == d]
    groups["en_all10"] = [i for i in range(NC) if ev_doms[i] == "en"]

    def ppl(t, idx):
        return round(math.exp(float(t[idx].mean())), 3)
    res = {"teacher": {g: ppl(nll_t, idx) for g, idx in groups.items()}, "candidates": {}, "cands": cands, "variants": args.variants,
           "ev_domains": ev_doms, "note": "base8 = los 8 chunks de v1 (v1 PPL 37.9 en su arnes); compact = PLE v2 compacto, exact = PLE exacto del teacher"}
    for k in streams:
        res["candidates"][k] = {
            "ppl": {g: ppl(nll[k], idx) for g, idx in groups.items()},
            "ratio_to_teacher_base8": round(ppl(nll[k], groups["base8"]) / res["teacher"]["base8"], 3),
            "kld_mean": round(float(kld[k].mean()), 4), "kld_median": round(float(kld[k].median()), 4),
            "same_top1_pct": round(100 * float(same1[k].mean()), 2),
            "cos_mean": round(float(np.mean(cos_log[k])), 4), "cos_final": cos_log[k][-1], "cos_per_layer": cos_log[k]}
    args.out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    log("TEACHER", json.dumps(res["teacher"]))
    for k, v in res["candidates"].items():
        log(f"{k:>14} base8={v['ppl']['base8']:8.2f} all16={v['ppl']['all16']:8.2f} ratio={v['ratio_to_teacher_base8']:6.2f} kld={v['kld_mean']:.3f} top1={v['same_top1_pct']:.1f}% cos_final={v['cos_final']:.3f}")
    return 0


def IO_flat():
    import _surgery_io as IO
    return IO.flat_index(IO.load_headers())


if __name__ == "__main__":
    sys.exit(main())
