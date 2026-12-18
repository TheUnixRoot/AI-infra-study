#!/usr/bin/env python3
"""Carril analítico de la escalera (1a y 1b): KL(35B ‖ corriente) por dominio × idioma sobre el eval_holdout, en UNA pasada por el
espejo local del 35B (generaliza b3_4 e2_eval_v2.py a K y PLE variables).

Cada capa del 35B (fp32, desde mirror35/) se aplica a la corriente del teacher y a cada corriente candidata:
  keep  "ALL" (256 expertos, 1a) o un keep_*.json {k, layers} (1b: C5 con K y α), recortando expertos y filas del router en memoria;
  ple   "exact" (tabla del teacher) o un .bin compacto con su base por cabeza (1a: barrido base × τ).
Tras la capa 39: PPL, KL(teacher‖corriente) y SameTop-1 por dominio×idioma, y la caché de logits top-64 del teacher (para los
peldaños que se evalúan fuera de este arnés). Reanudable cada --ckpt-every capas.

  python scripts/ladder_eval.py --spec specs/1a.json --eval-ids data/ladder/eval_ids.npy --eval-meta data/ladder/eval_meta.json \
      --minimap <ple_calib_minimap_*.pt con las filas exactas del eval> --out artifacts/ladder_eval_1a.json --measure-prefix kl.1a
  spec: {"streams": [{"name": "ple_b74000_t1", "keep": "ALL", "ple": {"bin": "...bin", "base": 74000}}, ...]}
"""
from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
B34 = HERE.parent / "b3_4_qwen4_9b_surgery" / "scripts"
sys.path.insert(0, str(B34))
import stream_stats_v2 as SS  # noqa: E402
import eval_9b_local as E  # noqa: E402
import extract_ple_bf16 as PB  # noqa: E402
import stream_surgery_bf16 as S  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

DT = torch.float32
log = E.log
TOPK = 64


class MemmapEmbedding(torch.nn.Module):
    """Sustituye a nn.Embedding de la PLE: lee las filas pedidas de la tabla compacta en disco (memmap, BF16 -> fp32).
    Cargar las 15 tablas en RAM (hasta 6 GB BF16 / 12 GB fp32 cada una) agotaba los 16 GB del equipo (noche B3.5, 2026-12-17)."""

    def __init__(self, path: Path, rows: int, dim: int = 128):
        super().__init__()
        self.mm = np.memmap(path, dtype=np.uint16, mode="r", shape=(rows, dim))
        self.dim = dim
        self.weight = torch.zeros(1)          # solo para .device en Qwen4MoeTextNGramEmbedding.forward

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        idx = ids.reshape(-1).cpu().numpy()
        v = torch.from_numpy(np.ascontiguousarray(self.mm[idx]).view(np.int16)).view(torch.bfloat16).to(DT)
        return v.reshape(*ids.shape, self.dim)


class _SeqMemmapGather(torch.nn.Module):
    """Plan B (pre-carga de eval): lee solo las filas unicas de eval por streaming secuencial en bloques de 64 MiB (sin seeks aleatorios en HDD)."""

    def __init__(self, path: Path, rows: int, dim: int = 128):
        super().__init__()
        self.path, self.rows, self.dim = path, rows, dim
        self.weight = torch.zeros(1)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        idx = ids.reshape(-1).cpu().numpy()
        uniq, inv = np.unique(idx, return_inverse=True)
        out_u16 = np.empty((uniq.size, self.dim), dtype=np.uint16)
        if uniq.size:
            row_bytes = self.dim * 2
            chunk_rows = max(1, (64 << 20) // row_bytes)
            buf = np.empty(chunk_rows * self.dim, dtype=np.uint16)
            max_row = min(self.rows, int(uniq[-1]) + 1)
            pos = 0
            with open(self.path, "rb") as fh:
                for r0 in range(0, max_row, chunk_rows):
                    r1 = min(r0 + chunk_rows, max_row)
                    n_read = r1 - r0
                    lo = pos
                    hi = int(np.searchsorted(uniq, r1, side="left"))
                    if hi == lo:
                        fh.seek(n_read * row_bytes, os.SEEK_CUR)
                        continue
                    n_bytes = n_read * row_bytes
                    mv = memoryview(buf).cast("B")[:n_bytes]
                    got = 0
                    while got < n_bytes:
                        k = fh.readinto(mv[got:])
                        if not k:
                            raise IOError(f"EOF inesperado leyendo {self.path}")
                        got += k
                    chunk_view = buf[:n_read * self.dim].reshape(n_read, self.dim)
                    out_u16[lo:hi] = chunk_view[uniq[lo:hi] - r0]
                    pos = hi
        gathered = out_u16[inv]
        v = torch.from_numpy(gathered.view(np.int16)).view(torch.bfloat16)
        return v.reshape(*ids.shape, self.dim)


class PrecomputedPLE(torch.nn.Module):
    """Devuelve el tensor PLE pre-extraido para eval_ids (bit a bit igual que MemmapEmbedding, ~33,5 MB BF16 por corriente)."""

    def __init__(self, emb_bf16: torch.Tensor):
        super().__init__()
        self.emb = emb_bf16

    def forward(self, input_ids, cache=None, **kw):
        return self.emb.to(DT)


def compact_embedding(cfg9, bin_path: Path, base: int, eval_ids: torch.Tensor | None = None):
    """Módulo PLE real de Qwen4 con base por cabeza `base`. Con `eval_ids`, pre-extrae las ~131k filas antes de L00 y cierra el memmap."""
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextNGramEmbedding, _build_layer_multipliers
    c = copy.deepcopy(cfg9)
    c.ngram_vocab_size_base = base
    with torch.device("meta"):
        emb = Qwen4MoeTextNGramEmbedding(c, c.ple_embed_dim, 1, 0)
    sizes, offs, _tot, padded = S.ple_layout(base)
    if list(emb.head_vocab_sizes) != sizes or list(emb.head_offsets) != offs:
        raise SystemExit(f"layout PLE del módulo != ple_layout({base})")
    rows = bin_path.stat().st_size // (128 * 2)
    if rows != padded:
        raise SystemExit(f"{bin_path.name}: {rows} filas != {padded} (base {base})")
    emb.layer_multipliers = torch.as_tensor(_build_layer_multipliers(c.vocab_size, c.ngram_size, 0, c.seed), dtype=torch.long)
    emb.ngram_heads_vocab_sizes = torch.tensor(sizes, dtype=torch.long)
    emb.ngram_heads_offsets = torch.tensor(offs, dtype=torch.long)
    if eval_ids is not None:
        emb.ngram_embedding = _SeqMemmapGather(bin_path, rows)
        with torch.no_grad():
            pre = emb(eval_ids, cache=None)
        del emb
        return PrecomputedPLE(pre)
    emb.ngram_embedding = MemmapEmbedding(bin_path, rows)
    return emb.eval().requires_grad_(False)


def build_layer_fp32(cfg, l: int, man: dict, dest: Path, holder: dict):
    """Construye la capa directo en fp32 y copia tensores BF16 por bloques sin duplicar BF16+fp32 ni reservar PLE temporal."""
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextDecoderLayer
    c_l = cfg
    if l + 1 in getattr(cfg, "ple_layer_ids", ()):
        c_l = copy.copy(cfg)
        c_l.ngram_vocab_size_base = 2
    torch.set_default_dtype(DT)
    try:
        layer = Qwen4MoeTextDecoderLayer(c_l, l)
    finally:
        torch.set_default_dtype(torch.float32)
    if layer.ple is not None:
        layer.ple.ple_embedding = S.MiniMapEmbedding(holder)
    params = dict(layer.named_parameters())
    rels = set(man["tensors"])
    assert set(params) == rels, sorted(set(params) ^ rels)[:6]
    with torch.no_grad():
        for rel, info in man["tensors"].items():
            p = params[rel]
            shape = tuple(info["shape"])
            assert tuple(p.shape) == shape, rel
            fpath = dest / info["file"]
            with open(fpath, "rb") as fh:
                if len(shape) >= 2 and shape[0] > 1:
                    row_elems = int(math.prod(shape[1:]))
                    step = max(1, (64 << 20) // max(1, row_elems * 2))
                    buf = np.empty(min(shape[0], step) * row_elems, dtype=np.uint16)
                    for i0 in range(0, shape[0], step):
                        i1 = min(i0 + step, shape[0])
                        n_el = (i1 - i0) * row_elems
                        mv = memoryview(buf).cast("B")[: n_el * 2]
                        got = 0
                        while got < n_el * 2:
                            k = fh.readinto(mv[got:])
                            if not k:
                                raise IOError(f"EOF inesperado leyendo {fpath}")
                            got += k
                        blk = torch.from_numpy(buf[:n_el].view(np.int16)).view(torch.bfloat16).reshape(i1 - i0, *shape[1:])
                        p.data[i0:i1].copy_(blk)
                else:
                    n_el = int(math.prod(shape))
                    buf = np.empty(n_el, dtype=np.uint16)
                    mv = memoryview(buf).cast("B")
                    got = 0
                    while got < n_el * 2:
                        k = fh.readinto(mv[got:])
                        if not k:
                            raise IOError(f"EOF inesperado leyendo {fpath}")
                        got += k
                    blk = torch.from_numpy(buf.view(np.int16)).view(torch.bfloat16).reshape(shape)
                    p.data.copy_(blk)
    return layer.eval().requires_grad_(False)


def load_keep(spec) -> np.ndarray | None:
    if spec == "ALL":
        return None
    d = json.loads(Path(spec).read_text(encoding="utf-8"))
    arr = np.asarray(d["layers"], dtype=np.int64)
    if arr.shape[0] != 40:
        raise SystemExit(f"{spec}: {arr.shape[0]} capas")
    return arr


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", type=Path, required=True)
    ap.add_argument("--eval-ids", type=Path, required=True)
    ap.add_argument("--eval-meta", type=Path, required=True)
    ap.add_argument("--minimap", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--measure-prefix", default=None, help="si se da, fusiona '<prefijo>.<stream>' = KL medio en measurements.json")
    ap.add_argument("--work", type=Path, default=None)
    ap.add_argument("--topk-cache", type=Path, default=None, help="guarda logits top-64 del teacher (.npz)")
    ap.add_argument("--ckpt-every", type=int, default=5)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--dry-layers", type=int, default=0)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    spec = json.loads(a.spec.read_text(encoding="utf-8"))["streams"]
    names = [s["name"] for s in spec]
    if len(set(names)) != len(names) or "teacher" in names:
        raise SystemExit("nombres de corriente repetidos o reservados")
    work = a.work or (SS.TMP / f"ladder_eval_{a.spec.stem}")
    work.mkdir(parents=True, exist_ok=True)

    import _surgery_io as IO
    mir = SS.Mirror(IO.flat_index(IO.load_headers()))
    missing = [l for l in range(a.dry_layers or 40) if not mir.complete(l)]
    if missing:
        raise SystemExit(f"espejo incompleto: faltan capas {missing[:8]}")
    cfg = S.make_cfg(256)
    m9 = SS.ROOT / "out" / "Qwen4-9B-BF16"          # embed, mixer HC y lm_head: copias literales del 35B en la cirugía
    ck9, cfg9 = E.Ckpt(m9), E.load_cfg(m9)
    meta = json.loads(a.eval_meta.read_text(encoding="utf-8"))["chunks"]
    ev_ids = torch.from_numpy(np.load(a.eval_ids).astype(np.int64))
    NC, T = ev_ids.shape
    if len(meta) != NC:
        raise SystemExit("eval_meta y eval_ids no casan")
    keeps = {s["name"]: load_keep(s["keep"]) for s in spec}
    keys = ["teacher"] + names
    ck_p = work / "ckpt.pt"
    if ck_p.is_file():
        ck = torch.load(ck_p, weights_only=False)
        if list(ck["X"]) != keys:
            raise SystemExit(f"checkpoint de otras corrientes: borra {ck_p}")
        X, start, cos_log = ck["X"], ck["next"], ck["cos"]
        log(f"reanudando en la capa {start}")
    else:
        emb = ck9.get("model.embed_tokens.weight")
        x0 = emb[ev_ids].to(DT).repeat(1, 1, cfg.hc_count)
        del emb; gc.collect()
        X = {k: x0.clone() for k in keys[:-1]}
        X[keys[-1]] = x0
        del x0; gc.collect()
        start, cos_log = 0, {k: [] for k in names}
    ple_ev, ples = None, {}
    if start <= 1 and (a.dry_layers == 0 or a.dry_layers > 1):
        mini = torch.load(a.minimap, weights_only=False)
        if not torch.equal(mini["eval_input_ids"].long(), ev_ids):
            raise SystemExit("el minimapa no corresponde a este eval_holdout (eval_input_ids distintos)")
        ple_ev = SS.teacher_ple(mini, "eval_teacher_ids", mini["orig_rows"].numpy(), mini["vectors"], 0, NC)
        del mini; gc.collect()
        for s in spec:
            p = s["ple"]
            if p == "exact":
                ples[s["name"]] = "exact"
            else:
                tp = time.perf_counter()
                ples[s["name"]] = compact_embedding(cfg9, Path(p["bin"]), int(p["base"]), eval_ids=ev_ids)
                log(f"PLE {s['name']} pre-extraida en {time.perf_counter() - tp:.1f}s")
    rot = E.Qwen4MoeTextRotaryEmbedding(cfg).eval()
    pe, im, lm, _ = SS.aux(cfg, rot, NC, T)
    holder = {"emb": None}

    with PB._KeepAwake():
        for l in range(start, a.dry_layers or 40):
            t0 = time.perf_counter()
            man = json.loads((mir.dest(l) / "manifest.json").read_text())
            lay = build_layer_fp32(cfg, l, man, mir.dest(l), holder)
            gate, ex = lay.mlp.gate, lay.mlp.experts
            w_g, w_gu, w_dn = gate.weight.data, ex.gate_up_proj.data, ex.down_proj.data
            exact_mod = lay.ple.ple_embedding if lay.ple is not None else None
            if l == 1:
                holder["emb"] = ple_ev
            kw = dict(position_embeddings=pe, attention_mask=im, conv_mask=lm, ple_input_ids=ev_ids)
            with torch.no_grad():
                X["teacher"] = lay(X["teacher"], **kw)
                for n in names:
                    kp = keeps[n]
                    if kp is not None:
                        kt = torch.from_numpy(kp[l])
                        gate.weight.data, ex.gate_up_proj.data, ex.down_proj.data = w_g[kt], w_gu[kt], w_dn[kt]
                        gate.num_experts = ex.num_experts = len(kt)
                    if l == 1 and ples[n] != "exact":
                        lay.ple.ple_embedding = ples[n]
                    X[n] = lay(X[n], **kw)
                    if l == 1:
                        lay.ple.ple_embedding = exact_mod
                    if kp is not None:
                        gate.weight.data, ex.gate_up_proj.data, ex.down_proj.data = w_g, w_gu, w_dn
                        gate.num_experts = ex.num_experts = 256
                    ta, sb = X["teacher"].reshape(-1, X["teacher"].shape[-1]), X[n].reshape(-1, X[n].shape[-1])
                    cos_log[n].append(round(float(torch.nn.functional.cosine_similarity(ta, sb, dim=-1).mean()), 5))
            if l == 1:
                holder["emb"] = None
                ple_ev = None
                ples.clear()
            del lay, w_g, w_gu, w_dn; gc.collect()
            log(f"L{l:02d} {time.perf_counter() - t0:.0f}s | cos min {min(v[-1] for v in cos_log.values()):.3f} "
                f"max {max(v[-1] for v in cos_log.values()):.3f}")
            if (l + 1) % a.ckpt_every == 0 and l < 39:
                torch.save({"X": X, "next": l + 1, "cos": cos_log}, ck_p.with_suffix(".part"))
                ck_p.with_suffix(".part").replace(ck_p)
        if a.dry_layers:
            log(f"DRY-RUN OK ({a.dry_layers} capas)")
            return 0

        mixer = E._new(SS.Qwen4MoeTextGatedResidual, cfg9, use_combine=False)
        mixer.load_state_dict({k: ck9.get("model.hyper_connection_mixer." + k) for k in mixer.state_dict()}, strict=True)
        mixer = mixer.eval().requires_grad_(False).float()
        W = ck9.get("lm_head.weight").float()
        H = {k: mixer(x) for k, x in X.items()}
        del X; gc.collect()
        nll_t = torch.zeros(NC, T - 1)
        nll = {k: torch.zeros(NC, T - 1) for k in names}
        kld = {k: torch.zeros(NC, T - 1) for k in names}
        same1 = {k: torch.zeros(NC, T - 1) for k in names}
        top_v = torch.zeros(NC, T - 1, TOPK, dtype=torch.float16)
        top_i = torch.zeros(NC, T - 1, TOPK, dtype=torch.int32)
        with torch.no_grad():
            for i in range(NC):
                for s0 in range(0, T - 1, 64):
                    e = min(s0 + 64, T - 1)
                    tgt = ev_ids[i, s0 + 1:e + 1].unsqueeze(1)
                    lt = torch.log_softmax(H["teacher"][i, s0:e] @ W.T, -1)
                    nll_t[i, s0:e] = -lt.gather(1, tgt).squeeze(1)
                    tv, ti = lt.topk(TOPK, -1)
                    top_v[i, s0:e], top_i[i, s0:e] = tv.half(), ti.int()
                    pt, t1 = lt.exp(), lt.argmax(-1)
                    for k in names:
                        ls = torch.log_softmax(H[k][i, s0:e] @ W.T, -1)
                        nll[k][i, s0:e] = -ls.gather(1, tgt).squeeze(1)
                        kld[k][i, s0:e] = (pt * (lt - ls)).sum(-1)
                        same1[k][i, s0:e] = (ls.argmax(-1) == t1).float()

    groups = {"all": list(range(NC))}
    for i, m in enumerate(meta):
        groups.setdefault(f"{m['domain']}.{m['lang']}", []).append(i)
        groups.setdefault(m["domain"], []).append(i)
        groups.setdefault(f"lang.{m['lang']}", []).append(i)

    def ppl(t, idx):
        return round(math.exp(float(t[idx].mean())), 4)
    res = {"eval_ids_sha256": hashlib.sha256(a.eval_ids.read_bytes()).hexdigest(), "spec": spec, "groups": groups,
           "teacher_ppl": {g: ppl(nll_t, idx) for g, idx in groups.items()}, "streams": {}}
    for k in names:
        res["streams"][k] = {
            "kl": {g: round(float(kld[k][idx].mean()), 5) for g, idx in groups.items()},
            "ppl": {g: ppl(nll[k], idx) for g, idx in groups.items()},
            "same_top1_pct": round(100 * float(same1[k].mean()), 2),
            "cos_final": cos_log[k][-1], "cos_per_layer": cos_log[k]}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    if a.topk_cache:
        a.topk_cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(a.topk_cache, values=top_v.numpy(), indices=top_i.numpy(), eval_ids=ev_ids.numpy())
        res["topk_cache_sha256"] = hashlib.sha256(a.topk_cache.read_bytes()).hexdigest()
        a.out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    if a.measure_prefix:
        mf = HERE / "artifacts" / "measurements.json"
        meas = json.loads(mf.read_text(encoding="utf-8")) if mf.is_file() else {}
        for k in names:
            meas[f"{a.measure_prefix}.{k}"] = res["streams"][k]["kl"]["all"]
        mf.write_text(json.dumps(dict(sorted(meas.items())), indent=1) + "\n", encoding="utf-8", newline="\n")
    log("TEACHER ppl all=" + str(res["teacher_ppl"]["all"]))
    for k, v in res["streams"].items():
        log(f"{k:>28} KL={v['kl']['all']:.4f} ppl={v['ppl']['all']:.3f} top1={v['same_top1_pct']:.1f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
