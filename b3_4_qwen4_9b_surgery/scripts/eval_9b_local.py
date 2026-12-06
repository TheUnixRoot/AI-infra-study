#!/usr/bin/env python
"""Local layer-by-layer BF16 pass of out/Qwen4-9B-BF16 (PyTorch, CPU, 0 network).

Stages
  --selftest   build a tiny random Qwen4 MoE, compare this streaming harness against the official HF forward
               (unpadded + right-padded batch). Must pass before trusting any number below.
  PPL          held-out ids (artifacts/eval_35b_heldout_ids.npy) -> PPL global / per domain, final post-mixer hidden
               H_9B (float32, reusable later against the 35B), per-token NLL and top-5.
  GEN          greedy decode (raw and chat-template) of two prompts, batched, recomputing the prefix each step
               (no KV cache: layers are streamed from disk, so it is exact by construction).

Only one decoder layer (plus embeddings / lm_head) is resident unless --cache-gib is given.
Never touches out/ (read-only), never writes outside artifacts/ and .tmp/.
"""
from __future__ import annotations

import argparse
import collections
import gc
import json
import math
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TMP = ROOT / ".tmp"
ART = ROOT / "artifacts"
for _k in ("HF_HOME", "HUGGINGFACE_HUB_CACHE", "HF_HUB_CACHE"):
    os.environ[_k] = str(TMP / "hf_cache")
for _k in ("TMP", "TEMP", "TMPDIR"):
    os.environ[_k] = str(TMP)
os.environ.setdefault("PYTHONUTF8", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from safetensors import safe_open  # noqa: E402
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig  # noqa: E402
from transformers.models.qwen4_moe.modeling_qwen4_moe import (  # noqa: E402
    Qwen4MoeForCausalLM,
    Qwen4MoeTextDecoderLayer,
    Qwen4MoeTextGatedResidual,
    Qwen4MoeTextRotaryEmbedding,
    create_compression_mask,
    create_recurrent_attention_mask,
)

DOMAINS = ["en", "es", "code", "think"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


class Ckpt:
    def __init__(self, d: Path):
        self.d = Path(d)
        self._hdr: dict = {}
        idx =self.d / "model.safetensors.index.json"
        if idx.is_file():
            self.wm = json.loads(idx.read_text(encoding="utf-8"))["weight_map"]
        else:
            with safe_open(str(self.d / "model.safetensors"), "pt") as f:
                self.wm = {k: "model.safetensors" for k in f.keys()}

    def key(self, k: str) -> str:
        k2 = k.replace("ngram_embedding.weight", "ngram_embedding.shard_0.weight")  # split_ngram_parts=1 disk layout
        return k2 if k2 in self.wm else k

    def get(self, k: str) -> torch.Tensor:
        """Plain file reads (no mmap): header lookup + seek/readinto into a fresh tensor."""
        import struct
        k = self.key(k)
        fn = self.wm[k]
        if fn not in self._hdr:
            with open(self.d / fn, "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                self._hdr[fn] = (8 + n, json.loads(fh.read(n)))
        base, h = self._hdr[fn]
        info = h[k]
        a, b = info["data_offsets"]
        dt = {"BF16": torch.bfloat16, "F32": torch.float32, "I64": torch.int64, "F16": torch.float16}[info["dtype"]]
        t = torch.empty(b - a, dtype=torch.uint8)
        with open(self.d / fn, "rb") as fh:
            fh.seek(base + a)
            mv = memoryview(t.numpy())
            got = 0
            while got < b - a:
                n = fh.readinto(mv[got:got + 64 * 2**20])
                if not n:
                    raise IOError(f"short read {k}")
                got += n
        return t.view(dt).reshape(info["shape"])


def load_cfg(d: Path) -> Qwen4MoeTextConfig:
    cfg = Qwen4MoeTextConfig.from_pretrained(str(d))
    cfg._attn_implementation = "eager"
    return cfg


def _new(cls, *a, **k):
    torch.set_default_dtype(torch.bfloat16)
    try:
        return cls(*a, **k)
    finally:
        torch.set_default_dtype(torch.float32)


def build_layer(ck: Ckpt, cfg, l: int, dtype: torch.dtype):
    layer = _new(Qwen4MoeTextDecoderLayer, cfg, l)
    pre = f"model.layers.{l}."
    sd = {}
    for k, v in layer.state_dict().items():
        t = ck.get(pre + k)
        assert tuple(t.shape) == tuple(v.shape), (k, tuple(t.shape), tuple(v.shape))
        sd[k] = t
    layer.load_state_dict(sd, strict=True)
    layer.eval().requires_grad_(False)
    return layer.float() if dtype == torch.float32 else layer


class LayerStore:
    """Builds layers on demand; optional LRU residency budget (GiB, counted in compute dtype)."""

    def __init__(self, ck, cfg, dtype, cache_gib: float):
        self.ck, self.cfg, self.dtype, self.budget = ck, cfg, dtype, cache_gib * 2**30
        self.cache: collections.OrderedDict[int, tuple[torch.nn.Module, int]] = collections.OrderedDict()
        self.size = 0
        self.load_s = 0.0

    def get(self, l: int):
        if l in self.cache:
            self.cache.move_to_end(l)
            return self.cache[l][0]
        t0 = time.perf_counter()
        layer = build_layer(self.ck, self.cfg, l, self.dtype)
        self.load_s += time.perf_counter() - t0
        nb = sum(p.numel() * p.element_size() for p in layer.parameters())
        if self.budget and nb <= self.budget:
            self.cache[l] = (layer, nb)
            self.size += nb
            while self.size > self.budget and len(self.cache) > 1:
                _, (old, ob) = self.cache.popitem(last=False)
                self.size -= ob
                del old
        return layer


class Ctx:
    def __init__(self, ck: Ckpt, cfg, dtype: torch.dtype, cache_gib: float, need_head: bool = True):
        self.ck, self.cfg, self.dtype = ck, cfg, dtype
        self.store = LayerStore(ck, cfg, dtype, cache_gib)
        self.rot = Qwen4MoeTextRotaryEmbedding(cfg).eval()
        self.embed = ck.get("model.embed_tokens.weight")  # bf16 [V,H]
        mixer = _new(Qwen4MoeTextGatedResidual, cfg, use_combine=False)
        mixer.load_state_dict({k: ck.get("model.hyper_connection_mixer." + k) for k in mixer.state_dict()}, strict=True)
        mixer.eval().requires_grad_(False)
        self.mixer = mixer.float() if dtype == torch.float32 else mixer
        self.W32 = ck.get("lm_head.weight").float() if need_head else None  # fp32 head: precise logits
        self.eos = cfg.eos_token_id[0] if isinstance(cfg.eos_token_id, list) else cfg.eos_token_id
        self.layer_norms: list[float] = []

    @torch.no_grad()
    def hidden(self, ids: torch.Tensor, attn: torch.Tensor | None = None, verbose: bool = False) -> torch.Tensor:
        B, T = ids.shape
        emb = self.embed[ids].to(self.dtype)
        pos = torch.arange(T).view(1, 1, -1).expand(3, B, -1)
        pe = self.rot(emb, pos)
        mk = {"config": self.cfg, "inputs_embeds": emb, "attention_mask": attn, "cache": None}
        im, lm = create_compression_mask(**mk), create_recurrent_attention_mask(**mk)
        ple_ids = torch.where(lm.bool(), ids, self.eos) if lm is not None else ids
        x = emb.repeat(1, 1, self.cfg.hc_count)
        self.layer_norms = []
        for l in range(self.cfg.num_hidden_layers):
            t0 = time.perf_counter()
            layer = self.store.get(l)
            t1 = time.perf_counter()
            x = layer(x, position_embeddings=pe, attention_mask=im, conv_mask=lm, ple_input_ids=ple_ids)
            self.layer_norms.append(float(x.float().pow(2).mean().sqrt()))
            if verbose:
                log(f"  L{l:02d} load={t1 - t0:5.1f}s fwd={time.perf_counter() - t1:5.1f}s rms={self.layer_norms[-1]:.3f}")
            del layer
        return self.mixer(x)

    @torch.no_grad()
    def logits(self, h: torch.Tensor) -> torch.Tensor:
        return h.float() @ self.W32.T


def pick_dtype(ck, cfg, mode: str) -> torch.dtype:
    if mode != "auto":
        return torch.bfloat16 if mode == "bf16" else torch.float32
    res = {}
    ids = torch.zeros(1, 64, dtype=torch.long)
    for name, dt in (("bf16", torch.bfloat16), ("fp32", torch.float32)):
        c = Ctx(ck, cfg, dt, 0, need_head=False)
        layer = c.store.get(0)
        emb = c.embed[ids].to(dt)
        pe = c.rot(emb, torch.arange(64).view(1, 1, -1).expand(3, 1, -1))
        mk = {"config": cfg, "inputs_embeds": emb, "attention_mask": None, "cache": None}
        im, lm = create_compression_mask(**mk), create_recurrent_attention_mask(**mk)
        x = emb.repeat(1, 1, cfg.hc_count)
        with torch.no_grad():
            layer(x, position_embeddings=pe, attention_mask=im, conv_mask=lm, ple_input_ids=ids)
            t = time.perf_counter()
            layer(x, position_embeddings=pe, attention_mask=im, conv_mask=lm, ple_input_ids=ids)
        res[name] = time.perf_counter() - t
        del c, layer
        gc.collect()
    log("dtype benchmark (layer 0, 64 tok):", {k: round(v, 3) for k, v in res.items()})
    return torch.bfloat16 if res["bf16"] <= res["fp32"] else torch.float32


# ---------------------------------------------------------------- selftest
def selftest(args) -> int:
    d = TMP / "selftest_model"
    torch.manual_seed(0)
    base = json.loads((args.model_dir / "config.json").read_text(encoding="utf-8"))
    base.update(num_hidden_layers=4, layer_types=base["layer_types"][:4], num_experts=8, num_experts_per_tok=2,
                vocab_size=4000, ngram_vocab_size_base=2000, bos_token_id=1, eos_token_id=1)
    cfg = Qwen4MoeTextConfig(**{k: v for k, v in base.items() if k not in ("architectures", "model_type", "transformers_version")})
    cfg._attn_implementation = "eager"
    torch.set_default_dtype(torch.bfloat16)
    try:
        ref = Qwen4MoeForCausalLM(cfg).eval()
    finally:
        torch.set_default_dtype(torch.float32)
    with torch.no_grad():  # random norms/gates so every path matters
        for n, p in ref.named_parameters():
            if p.ndim == 1:
                p.normal_(0.0, 0.1)
    log("selftest: saving tiny model ->", d.name)
    from safetensors.torch import save_file
    d.mkdir(parents=True, exist_ok=True)
    # same on-disk layout as out/Qwen4-9B-BF16: fused experts + `ngram_embedding.shard_0.weight`
    sd = {k.replace("ngram_embedding.weight", "ngram_embedding.shard_0.weight"): v.contiguous().clone()
          for k, v in ref.state_dict().items()}
    save_file(sd, str(d / "model.safetensors"), metadata={"format": "pt"})
    cfg.save_pretrained(str(d))
    del sd
    ck = Ckpt(d)
    cfg2 = load_cfg(d)
    ctx = Ctx(ck, cfg2, torch.bfloat16, 0)
    ok = True
    g = torch.Generator().manual_seed(1)
    ids = torch.randint(2, 4000, (2, 24), generator=g)
    with torch.no_grad():
        want = ref(input_ids=ids).logits.float()
    got = ctx.logits(ctx.hidden(ids))
    d1 = float((want - got).abs().max())
    c1 = float(torch.nn.functional.cosine_similarity(want.reshape(-1, want.shape[-1]), got.reshape(-1, got.shape[-1]), dim=-1).min())
    log(f"selftest unpadded: max|dlogit|={d1:.4g} min cos={c1:.6f} (logit scale {float(want.abs().mean()):.3g})")
    ok &= c1 > 0.999
    # right-padded batch vs each sequence alone
    lens = [24, 9]
    pad = torch.full((2, 24), ctx.eos)
    am = torch.zeros(2, 24, dtype=torch.long)
    for i, n in enumerate(lens):
        pad[i, :n] = ids[i, :n]
        am[i, :n] = 1
    got = ctx.logits(ctx.hidden(pad, am))
    for i, n in enumerate(lens):
        with torch.no_grad():
            w = ref(input_ids=ids[i:i + 1, :n]).logits.float()[0, n - 1]
        a = got[i, n - 1]
        cs = float(torch.nn.functional.cosine_similarity(w, a, dim=0))
        log(f"selftest padded seq{i} len={n}: cos(last-pos logits)={cs:.6f} argmax_equal={int(w.argmax()) == int(a.argmax())}")
        ok &= cs > 0.999 and int(w.argmax()) == int(a.argmax())
    log("SELFTEST", "PASS" if ok else "FAIL")
    return 0 if ok else 1


# ---------------------------------------------------------------- PPL
def run_ppl(ctx: Ctx, args) -> dict:
    ids_np = np.load(args.ids)
    meta = json.loads((ART / "eval_heldout_meta.json").read_text(encoding="utf-8"))
    doms = [c["domain"] for c in meta["chunks"]]
    ids = torch.from_numpy(ids_np.astype(np.int64))
    N, T = ids.shape
    log(f"PPL pass: {N} chunks x {T} tokens, dtype={ctx.dtype}")
    t0 = time.perf_counter()
    h = ctx.hidden(ids, None, verbose=True)
    log(f"hidden done in {time.perf_counter() - t0:.0f}s (layer load total {ctx.store.load_s:.0f}s)")
    np.save(ART / "eval_H_9B.npy", h.float().numpy())
    nll = torch.zeros(N, T - 1)
    top5 = torch.zeros(N, T - 1, 5, dtype=torch.int32)
    for i in range(N):
        for s in range(0, T - 1, 64):
            e = min(s + 64, T - 1)
            lg = ctx.logits(h[i, s:e])
            lp = torch.log_softmax(lg, dim=-1)
            nll[i, s:e] = -lp.gather(1, ids[i, s + 1:e + 1].unsqueeze(1)).squeeze(1)
            top5[i, s:e] = lg.topk(5, dim=-1).indices.int()
    np.save(ART / "eval_nll_9b.npy", nll.numpy())
    np.save(ART / "eval_top5_9b.npy", top5.numpy())
    per_dom = {}
    for d in DOMAINS:
        idx = [i for i, x in enumerate(doms) if x == d]
        m = float(nll[idx].mean())
        per_dom[d] = {"chunks": len(idx), "tokens": len(idx) * (T - 1), "mean_nll": round(m, 4), "ppl": round(math.exp(m), 3)}
    g = float(nll.mean())
    top1 = float((top5[..., 0].long() == ids[:, 1:]).float().mean())
    return {"seq": T, "chunks": N, "global_mean_nll": round(g, 4), "global_ppl": round(math.exp(g), 3),
            "uniform_ppl_reference": ctx.cfg.vocab_size, "top1_next_token_acc": round(top1, 4), "by_domain": per_dom,
            "per_chunk_ppl": [round(math.exp(float(nll[i].mean())), 2) for i in range(N)],
            "layer_rms": [round(x, 3) for x in ctx.layer_norms]}


# ---------------------------------------------------------------- GEN
def run_gen(ctx: Ctx, args) -> list[dict]:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(args.model_dir), trust_remote_code=True)
    prompts = ["The capital of France is", "1, 2, 3, 4,"]
    seqs, tags = [], []
    for p in prompts:
        seqs.append(tok(p, add_special_tokens=False)["input_ids"]); tags.append(("raw", p))
    for p in prompts:
        txt = tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
        seqs.append(tok(txt, add_special_tokens=False)["input_ids"]); tags.append(("chat_template", p))
    n0 = [len(s) for s in seqs]
    log("GEN prompts tokens:", n0, "| new tokens:", args.gen_tokens)
    for step in range(args.gen_tokens):
        t0 = time.perf_counter()
        T = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), T), ctx.eos, dtype=torch.long)
        am = torch.zeros(len(seqs), T, dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, :len(s)] = torch.tensor(s)
            am[i, :len(s)] = 1
        h = ctx.hidden(ids, am)
        for i, s in enumerate(seqs):
            s.append(int(ctx.logits(h[i, len(s) - 1].unsqueeze(0)).argmax()))
        log(f"  gen step {step + 1}/{args.gen_tokens} {time.perf_counter() - t0:.0f}s (load {ctx.store.load_s:.0f}s cum)")
    out = []
    for (mode, p), s, n in zip(tags, seqs, n0):
        out.append({"mode": mode, "prompt": p, "new_token_ids": s[n:], "continuation": tok.decode(s[n:])})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, default=ROOT / "out" / "Qwen4-9B-BF16")
    ap.add_argument("--ids", type=Path, default=ART / "eval_35b_heldout_ids.npy")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--skip-ppl", action="store_true")
    ap.add_argument("--skip-gen", action="store_true")
    ap.add_argument("--gen-tokens", type=int, default=20)
    ap.add_argument("--cache-gib", type=float, default=0.0, help="LRU residency budget for built layers")
    ap.add_argument("--dtype", choices=["auto", "bf16", "fp32"], default="auto")
    ap.add_argument("--out", type=Path, default=ART / "eval_9b_local.json")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    if args.selftest:
        return selftest(args)
    ck = Ckpt(args.model_dir)
    cfg = load_cfg(args.model_dir)
    dtype = pick_dtype(ck, cfg, args.dtype)
    ctx = Ctx(ck, cfg, dtype, args.cache_gib)
    res = json.loads(args.out.read_text(encoding="utf-8")) if args.out.is_file() else {}
    res.update({"model": "out/Qwen4-9B-BF16", "compute_dtype": str(dtype).replace("torch.", ""), "num_experts": cfg.num_experts})
    if not args.skip_ppl:
        res["ppl"] = run_ppl(ctx, args)
        args.out.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
        log("PPL:", json.dumps({k: res["ppl"][k] for k in ("global_ppl", "top1_next_token_acc", "by_domain")}))
    if not args.skip_gen:
        res["greedy"] = run_gen(ctx, args)
        args.out.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
        for g in res["greedy"]:
            log("GEN", g["mode"], repr(g["prompt"]), "->", repr(g["continuation"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
