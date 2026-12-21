#!/usr/bin/env python
"""Phase A (v2, 0 EUR): local mirror of the 35B layers + calibration statistics + teacher lockstep on the held-out.

For every layer l = 0..39 (one at a time, sequential, resumable):
  * mirror: layer l of Qwen4-35B-A3B (BF16, per-tensor raw files, no PLE table) is kept in mirror35/layer_l
            (downloaded by HTTP Range if missing; the next layer is prefetched while this one computes);
  * teacher forward (fp32 compute) over the v2 router corpus (192 x 512 tokens, activations bf16 between layers,
    exact teacher PLE injected at layer 1) with an instrumented experts forward that accumulates, per domain and expert:
        hits (top-8 selections), sum of gate weights (exactly the official post-top-8 weights), REAP saliency sum g*||f||_2,
        sum ||f||_2 and the full-softmax router mass (C0 reference);
  * the same layer is applied to the held-out stream (8 base + 8 EN extra chunks x 256) recording the teacher top-8 routing.
After layer 39 it writes the teacher's held-out PPL and final hidden states (post HC mixer) for E1/E2.

RAM guard: activations start in RAM (bf16). After layer 0 the process RSS peak and free system RAM are recorded; if
RSS > --rss-limit-gib (8.5) or free RAM < --free-limit-gib (2.5) activations move to memmap files on D:.

  python stream_stats_v2.py --selftest-experts --layer-dir <layer dir>   # instrumented forward == official (no network)
  python stream_stats_v2.py --resume                                     # full run
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import json
import math
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from ctypes import wintypes
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import _surgery_io as IO  # noqa: E402  (fija HF_HOME/TMP en .tmp)
import eval_9b_local as E  # noqa: E402
import extract_ple_bf16 as P  # noqa: E402  (_KeepAwake)
import stream_surgery_bf16 as S  # noqa: E402  (make_cfg, build_layer, MiniMapEmbedding)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from transformers.models.qwen4_moe.modeling_qwen4_moe import (  # noqa: E402
    Qwen4MoeTextGatedResidual,
    create_compression_mask,
    create_recurrent_attention_mask,
)

ROOT, TMP, ART = E.ROOT, E.TMP, E.ART
DATA2 = ROOT / "data_v2"
MIRROR = ROOT / "mirror35"
STAT = ROOT / "stats_v2"
WORK = TMP / "phase_a"
MINI = TMP / "ple_calib_minimap_v2.pt"
DOMS = ["en", "es", "code", "think", "chat"]   # b3_4. B3.5: 8 dominios + clean_syntax_backbone (--domains)
DEFAULT_DOMS = list(DOMS)
CALIB_IDS = DATA2 / "router_calib_v2_ids.npy"
CALIB_META = DATA2 / "router_calib_v2_meta.json"
EVAL_IDS: Path | None = None   # B3.5 (--eval-ids/--eval-meta): eval_holdout propio; None = hold-out de 16 trozos de b3_4
EVAL_META: Path | None = None
ART_OUT = ART          # B3.5 (--art-out): dónde se escriben PPL/NLL/H del teacher; las entradas se siguen leyendo de ART
DT = torch.float32
log = E.log
NE, TOPK, H4 = 256, 8, 8192


# ---------------------------------------------------------------- memory helpers (Windows)
class _PMC(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t)]


class _MEMSTAT(ctypes.Structure):
    _fields_ = [("dwLength", wintypes.DWORD), ("dwMemoryLoad", wintypes.DWORD), ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong), ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong), ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong), ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]


def rss_gib(peak: bool = True) -> float:
    pmc = _PMC(); pmc.cb = ctypes.sizeof(_PMC)
    k32, ps = ctypes.WinDLL("kernel32", use_last_error=True), ctypes.WinDLL("psapi", use_last_error=True)
    k32.GetCurrentProcess.restype = wintypes.HANDLE            # without explicit types the 64-bit handle is truncated -> 0 bytes
    ps.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PMC), wintypes.DWORD]
    ps.GetProcessMemoryInfo.restype = wintypes.BOOL
    ok = ps.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
    if not ok:
        return -1.0
    return (pmc.PeakWorkingSetSize if peak else pmc.WorkingSetSize) / 2**30


def free_ram_gib() -> float:
    m = _MEMSTAT(); m.dwLength = ctypes.sizeof(_MEMSTAT)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.ullAvailPhys / 2**30


def free_disk_gib() -> float:
    return shutil.disk_usage(str(ROOT)).free / 2**30


# ---------------------------------------------------------------- instrumented experts / gate
class LayerStats:
    def __init__(self, ne: int = NE):
        z = lambda: torch.zeros(len(DOMS), ne, dtype=torch.float64)  # noqa: E731
        self.hits, self.gsum, self.reap, self.fnorm, self.mass = z(), z(), z(), z(), z()
        self.tokens = torch.zeros(len(DOMS), dtype=torch.float64)
        self.dom = None            # [N] domain id per flattened token of the current batch
        self.accumulate = True     # False on the held-out stream
        self.eval_top8 = []        # held-out stream: teacher top-8 indices per batch


def instrument(layer, st: LayerStats):
    """Replace the experts forward by an equivalent one that also accumulates the statistics; hook the gate."""
    ex = layer.mlp.experts

    def fwd(hidden_states, top_k_index, top_k_weights):
        out = torch.zeros_like(hidden_states)
        nd = len(DOMS)
        for e in range(ex.num_experts):
            tok, pos = torch.where(top_k_index == e)
            if tok.numel() == 0:
                continue
            cur = hidden_states[tok]
            gate, up = torch.nn.functional.linear(cur, ex.gate_up_proj[e]).chunk(2, dim=-1)
            f = torch.nn.functional.linear(ex.act_fn(gate) * up, ex.down_proj[e])
            w = top_k_weights[tok, pos]
            if st.accumulate:
                d = st.dom[tok]
                fn = f.float().norm(dim=-1).double()
                wd = w.double()
                st.hits[:, e] += torch.bincount(d, minlength=nd).double()
                st.gsum[:, e] += torch.bincount(d, weights=wd, minlength=nd)
                st.reap[:, e] += torch.bincount(d, weights=wd * fn, minlength=nd)
                st.fnorm[:, e] += torch.bincount(d, weights=fn, minlength=nd)
            out.index_add_(0, tok, (f * w[:, None]).to(out.dtype))
        return out

    ex.forward = fwd

    def gate_hook(_m, _i, o):
        logits, _scores, idx = o
        if st.accumulate:
            probs = torch.softmax(logits.float(), dim=-1).double()
            for d in range(len(DOMS)):
                m = st.dom == d
                if m.any():
                    st.mass[d] += probs[m].sum(0)
        else:
            st.eval_top8.append(idx.to(torch.int16).cpu())

    return layer.mlp.gate.register_forward_hook(gate_hook)


# ---------------------------------------------------------------- activation store (RAM <-> memmap)
class Acts:
    """bf16 activations [N,T,8192]. mode 'ram' keeps a tensor; 'disk' reads/writes uint16 memmaps on D:."""

    def __init__(self, shape, mode: str):
        self.shape, self.mode, self.t, self.mm = shape, mode, None, None

    def load(self, path: Path):
        if self.mode == "ram":
            self.t = torch.from_numpy(np.load(path)).view(torch.bfloat16)
        else:
            self.mm = np.load(path, mmap_mode="r")

    def new(self, path: Path):
        if self.mode == "ram":
            self.t = torch.zeros(self.shape, dtype=torch.bfloat16)
        else:
            self.mm = np.lib.format.open_memmap(path, mode="w+", dtype=np.uint16, shape=self.shape)

    def get(self, i0, i1) -> torch.Tensor:
        if self.mode == "ram":
            return self.t[i0:i1]
        return torch.from_numpy(np.ascontiguousarray(self.mm[i0:i1]).view(np.int16)).view(torch.bfloat16)

    def set(self, i0, i1, x: torch.Tensor):
        if self.mode == "ram":
            self.t[i0:i1] = x.to(torch.bfloat16)
        else:
            self.mm[i0:i1] = x.to(torch.bfloat16).view(torch.int16).numpy().view(np.uint16)

    def save(self, path: Path):
        tmp = path.with_name(path.stem + ".part.npy")
        if self.mode == "ram":
            np.save(tmp, self.t.view(torch.int16).numpy().view(np.uint16))
        else:
            self.mm.flush()
            del self.mm
            self.mm = None
        if self.mode == "ram":
            os.replace(tmp, path)


# ---------------------------------------------------------------- mirror
class Mirror:
    def __init__(self, flat, n_layers=40, root: Path = MIRROR):
        self.flat, self.n, self.root = flat, n_layers, root
        self.pool = ThreadPoolExecutor(1)
        self.fut: dict[int, object] = {}

    def dest(self, l: int) -> Path:
        return self.root / f"layer_{l}"

    def complete(self, l: int) -> bool:
        m = self.dest(l) / "manifest.json"
        return m.is_file() and json.loads(m.read_text()).get("complete", False)

    def _dl(self, l: int):
        t0 = time.perf_counter()
        man = IO.download_layer(self.flat, l, self.dest(l))
        return man, time.perf_counter() - t0

    def prefetch(self, l: int):
        if l < self.n and l not in self.fut and not self.complete(l):
            if free_disk_gib() < 12:
                raise SystemExit(f"DISK_MARGIN_PAUSE: D: free {free_disk_gib():.1f} GiB < 12 antes de descargar la capa {l}")
            self.fut[l] = self.pool.submit(self._dl, l)

    def get(self, l: int):
        self.root.mkdir(parents=True, exist_ok=True)
        if self.complete(l):
            return json.loads((self.dest(l) / "manifest.json").read_text()), 0.0, False
        self.prefetch(l)
        t0 = time.perf_counter()
        man, took = self.fut.pop(l).result()
        return man, time.perf_counter() - t0, True


# ---------------------------------------------------------------- helpers
def teacher_ple(mini: dict, key_ids: str, rows_sorted: np.ndarray, vectors: torch.Tensor, i0: int, i1: int) -> torch.Tensor:
    ids = mini[key_ids][i0:i1].numpy()
    pos = np.searchsorted(rows_sorted, ids)
    assert (rows_sorted[pos] == ids).all(), "fila PLE del teacher ausente del minimap v2"
    v = vectors[torch.from_numpy(pos.reshape(-1))]
    return v.reshape(ids.shape[0], ids.shape[1], -1).to(DT)


def aux(cfg, rot, B, T):
    xb = torch.zeros(B, T, cfg.hidden_size, dtype=DT)
    pe = rot(xb, torch.arange(T).view(1, 1, -1).expand(3, B, -1))
    mk = {"config": cfg, "inputs_embeds": xb, "attention_mask": None, "cache": None}
    return pe, create_compression_mask(**mk), create_recurrent_attention_mask(**mk), torch.zeros(B, T, dtype=torch.long)


def selftest_experts(layer_dir: Path | None) -> int:
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextSparseMoeBlock
    cfg = S.make_cfg(256)
    torch.manual_seed(0)
    if layer_dir is None:  # synthetic small MoE block (same code path, no 3 GB layer needed)
        cfg.num_experts, cfg.moe_intermediate_size, cfg.shared_expert_intermediate_size = 16, 128, 128
        blk = Qwen4MoeTextSparseMoeBlock(cfg)
        with torch.no_grad():
            for p in blk.parameters():
                p.normal_(0.0, 0.05)
        blk.eval()

        class _L:  # minimal stand-in exposing .mlp like a decoder layer
            mlp = blk
        lay = _L()
    else:
        holder = {"emb": None}
        man = json.loads((layer_dir / "manifest.json").read_text())
        assert man["complete"]
        lay = S.build_layer(cfg, 7, man, layer_dir, DT, holder)
    N = 1024
    x = (torch.randn(N, cfg.hidden_size) * 1.0).to(DT)
    with torch.no_grad():
        want = lay.mlp(x.view(1, N, -1)).clone()
        st = LayerStats(lay.mlp.experts.num_experts)
        st.dom = torch.randint(0, len(DOMS), (N,))
        h = instrument(lay, st)
        t0 = time.perf_counter()
        got = lay.mlp(x.view(1, N, -1))
        dt = time.perf_counter() - t0
        h.remove()
    err = float((want - got).abs().max())
    rel = float((want - got).norm() / want.norm())
    log(f"selftest experts: max|dif|={err:.3g} rel={rel:.3g} | forward instrumentado {dt:.1f}s para {N} tokens")
    s = st.hits.sum().item()
    log(f"  sum(hits)={s:.0f} (esperado {N * TOPK}) | sum(gsum)={st.gsum.sum().item():.1f} (esperado {N}, pesos top-k renormalizados) | "
        f"sum(mass)={st.mass.sum().item():.1f} (esperado {N}) | reap_total={st.reap.sum().item():.2f} | cv hits={float(st.hits.sum(0).std() / st.hits.sum(0).mean()):.2f}")
    ok = rel < 1e-5 and abs(s - N * TOPK) < 0.5 and abs(st.mass.sum().item() - N) < 1e-3
    log("SELFTEST-EXPERTS", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def configure(doms: list[str], calib_ids: Path | None = None, calib_meta: Path | None = None,
              stats_dir: Path | None = None, minimap: Path | None = None) -> None:
    """Valores por defecto = b3_4. Con dominios propios, los npz guardan tambien `domains` (los lee e1_select_v2)."""
    global DOMS, CALIB_IDS, CALIB_META, STAT, MINI, WORK
    doms = [d.strip() for d in doms if d.strip()]
    if len(set(doms)) != len(doms) or not doms:
        raise ValueError(f"dominios vacios o repetidos: {doms}")
    DOMS = doms
    CALIB_IDS = calib_ids or CALIB_IDS
    CALIB_META = calib_meta or CALIB_META
    if stats_dir is not None:
        STAT, WORK = stats_dir, TMP / ("phase_a_" + stats_dir.name)
    MINI = minimap or MINI


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest-experts", action="store_true")
    ap.add_argument("--layer-dir", type=Path, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--mirror-only", action="store_true", help="solo descargar el espejo (sin computo)")
    ap.add_argument("--max-layers", type=int, default=40)
    ap.add_argument("--act-mode", choices=["auto", "ram", "disk"], default="auto")
    ap.add_argument("--rss-limit-gib", type=float, default=8.5)
    ap.add_argument("--free-limit-gib", type=float, default=2.5)
    ap.add_argument("--cb", type=int, default=4, help="chunks calibracion por forward")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--domains", default=",".join(DEFAULT_DOMS),
                    help="dominios de router_cal en orden (B3.5: los 8 + clean_syntax_backbone)")
    ap.add_argument("--calib-ids", type=Path, default=None, help="ids de router_cal (.npy [N,T]); por defecto el de b3_4")
    ap.add_argument("--calib-meta", type=Path, default=None, help="meta por chunk con 'domain'")
    ap.add_argument("--stats-dir", type=Path, default=None, help="salida layer_XX.npz (por defecto stats_v2/)")
    ap.add_argument("--minimap", type=Path, default=None, help="minimapa PLE (extract_ple_v2 --base/--tau)")
    ap.add_argument("--art-out", type=Path, default=None, help="salida de PPL/NLL/H del teacher (no pisa artifacts/ de b3_4)")
    ap.add_argument("--eval-ids", type=Path, default=None)
    ap.add_argument("--eval-meta", type=Path, default=None)
    args = ap.parse_args()
    if args.eval_ids is not None:
        global EVAL_IDS, EVAL_META
        EVAL_IDS, EVAL_META = args.eval_ids, args.eval_meta
    if args.art_out is not None:
        global ART_OUT
        ART_OUT = args.art_out
        ART_OUT.mkdir(parents=True, exist_ok=True)
    configure(args.domains.split(","), args.calib_ids, args.calib_meta, args.stats_dir, args.minimap)
    torch.set_num_threads(args.threads)
    if args.selftest_experts:
        return selftest_experts(args.layer_dir)

    WORK.mkdir(parents=True, exist_ok=True); STAT.mkdir(parents=True, exist_ok=True)
    flat = IO.flat_index(IO.load_headers())
    mir = Mirror(flat)
    if args.mirror_only:
        with P._KeepAwake():
            for l in range(min(args.max_layers, 40)):
                man, wait, dl = mir.get(l)
                mir.prefetch(l + 1)
                log(f"espejo capa {l:02d}: {'descargada' if dl else 'ya estaba'} ({wait:.0f}s) | D: libres {free_disk_gib():.1f} GiB")
        return 0

    for p in (MINI, CALIB_IDS, CALIB_META):
        if not p.is_file():
            raise SystemExit(f"falta {p} (Fase B / corpus v2)")
    cfg = S.make_cfg(256)
    ck9 = E.Ckpt(ROOT / "out" / "Qwen4-9B-BF16")
    cfg9 = E.load_cfg(ROOT / "out" / "Qwen4-9B-BF16")
    calib = torch.from_numpy(np.load(CALIB_IDS).astype(np.int64))
    cmeta = json.loads(CALIB_META.read_text(encoding="utf-8"))
    cdom = torch.tensor([DOMS.index(m["domain"]) for m in cmeta])
    if EVAL_IDS is None:
        hm = json.loads((ART / "eval_heldout_meta.json").read_text(encoding="utf-8"))["chunks"]
        ev_doms = [c["domain"] for c in hm] + ["en"] * 8
        ev_ids = torch.from_numpy(np.concatenate([np.load(ART / "eval_35b_heldout_ids.npy"), np.load(ART / "eval_en_extra_ids.npy")]).astype(np.int64))
    else:
        ev_doms = [f"{c['domain']}.{c['lang']}" for c in json.loads(EVAL_META.read_text(encoding="utf-8"))["chunks"]]
        ev_ids = torch.from_numpy(np.load(EVAL_IDS).astype(np.int64))
    NC, TC = calib.shape
    NE_, TE = ev_ids.shape
    mini = torch.load(MINI, weights_only=False)
    rows_sorted, vectors = mini["orig_rows"].numpy(), mini["vectors"]
    assert torch.equal(mini["calib_input_ids"].long(), calib) and torch.equal(mini["eval_input_ids"].long(), ev_ids), "minimap != corpus actual"

    state_p = WORK / "state.json"
    state = json.loads(state_p.read_text()) if (args.resume and state_p.is_file()) else {"next": 0, "mode": "ram" if args.act_mode != "disk" else "disk", "layers": []}
    mode = state["mode"]
    XC, XCn, XE = WORK / "X.npy", WORK / "X_next.npy", WORK / "XE.npy"
    xc, xcn = Acts((NC, TC, H4), mode), Acts((NC, TC, H4), mode)
    if state["next"] == 0:
        emb = ck9.get("model.embed_tokens.weight")
        x0 = emb[calib].repeat(1, 1, cfg.hc_count)             # bf16 exact (embedding rows copied verbatim)
        xe = emb[ev_ids].to(DT).repeat(1, 1, cfg.hc_count)
        del emb; gc.collect()
        xc.new(XC); [xc.set(i, i + 8, x0[i:i + 8]) for i in range(0, NC, 8)]
        xc.save(XC) if mode == "ram" else xc.mm.flush()
        del x0
        np.save(XE, xe.numpy())
        if mode == "disk":
            xc.mm = None
    else:
        xe = torch.from_numpy(np.load(XE))
    xc.load(XC)

    rot = E.Qwen4MoeTextRotaryEmbedding(cfg).eval()
    pe_c, im_c, lm_c, ids_c = aux(cfg, rot, args.cb, TC)
    pe_e, im_e, lm_e, ids_e = aux(cfg, rot, NE_, TE)
    holder = {"emb": None}
    mixer = E._new(Qwen4MoeTextGatedResidual, cfg9, use_combine=False)
    mixer.load_state_dict({k: ck9.get("model.hyper_connection_mixer." + k) for k in mixer.state_dict()}, strict=True)
    mixer = mixer.eval().requires_grad_(False).float()
    ple_ev = teacher_ple(mini, "eval_teacher_ids", rows_sorted, vectors, 0, NE_)

    with P._KeepAwake():
        mir.prefetch(state["next"])
        done = 0
        while state["next"] < 40 and done < args.max_layers:
            l = state["next"]
            t0 = time.perf_counter()
            man, wait, dl = mir.get(l)
            mir.prefetch(l + 1)
            lay = S.build_layer(cfg, l, man, mir.dest(l), DT, holder)
            st = LayerStats()
            hk = instrument(lay, st)
            xcn.new(XCn)
            t1 = time.perf_counter()
            with torch.no_grad():
                for c0 in range(0, NC, args.cb):
                    c1 = c0 + args.cb
                    x = xc.get(c0, c1).to(DT)
                    st.accumulate, st.dom = True, cdom[c0:c1].repeat_interleave(TC)
                    st.tokens += torch.bincount(st.dom, minlength=len(DOMS)).double() if False else 0
                    if l == 1:
                        holder["emb"] = teacher_ple(mini, "calib_teacher_ids", rows_sorted, vectors, c0, c1)
                    y = lay(x, position_embeddings=pe_c, attention_mask=im_c, conv_mask=lm_c, ple_input_ids=ids_c)
                    xcn.set(c0, c1, y)
                # held-out stream (not accumulated: only teacher top-8 routing)
                st.accumulate, st.eval_top8 = False, []
                if l == 1:
                    holder["emb"] = ple_ev
                xe = lay(xe, position_embeddings=pe_e, attention_mask=im_e, conv_mask=lm_e, ple_input_ids=ids_e)
            hk.remove()
            t_fwd = time.perf_counter() - t1
            toks = torch.bincount(cdom.repeat_interleave(TC), minlength=len(DOMS)).double()
            top8 = torch.cat(st.eval_top8).view(NE_, TE, TOPK).numpy()
            np.savez(STAT / f"layer_{l:02d}.tmp.npz", hits=st.hits.numpy(), gsum=st.gsum.numpy(), reap=st.reap.numpy(),
                     fnorm=st.fnorm.numpy(), mass=st.mass.numpy(), tokens=toks.numpy(), eval_top8=top8,
                     **({} if DOMS == DEFAULT_DOMS else {"domains": np.asarray(DOMS)}))
            os.replace(STAT / f"layer_{l:02d}.tmp.npz", STAT / f"layer_{l:02d}.npz")
            del lay; gc.collect()
            xcn.save(XCn)
            if mode == "ram":
                os.replace(XCn, XC)
                xc.t = xcn.t; xcn.t = None
            else:
                xcn.mm = None; xc.mm = None
                os.replace(XCn, XC)
                xc.load(XC)
            np.save(WORK / "XE.part.npy", xe.numpy()); os.replace(WORK / "XE.part.npy", XE)
            peak, free = rss_gib(), free_ram_gib()
            row = {"layer": l, "download_wait_s": round(wait, 1), "forward_s": round(t_fwd, 1), "total_s": round(time.perf_counter() - t0, 1),
                   "rss_peak_gib": round(peak, 2), "free_ram_gib": round(free, 2), "mode": mode,
                   "cv_hits": round(float(st.hits.sum(0).std() / st.hits.sum(0).mean()), 3)}
            state["layers"].append(row); state["next"] = l + 1
            # evaluated after EVERY layer (a resumed run never executes layer 0): switch once, persisted in state.json
            if args.act_mode == "auto" and mode == "ram" and (peak > args.rss_limit_gib or free < args.free_limit_gib):
                log(f"GUARDIA DE RAM: RSS pico {peak:.2f} GiB / libre {free:.2f} GiB -> activaciones a memmap en D:")
                state["mode"] = mode = "disk"
                xc = Acts((NC, TC, H4), "disk"); xcn = Acts((NC, TC, H4), "disk"); xc.load(XC)
            state_p.write_text(json.dumps(state), encoding="utf-8")
            log(f"L{l:02d} ok | descarga {wait:.0f}s fwd {t_fwd:.0f}s total {row['total_s']:.0f}s | RSS pico {peak:.2f} GiB, RAM libre {free:.2f} GiB, modo {mode} | cv(hits) {row['cv_hits']} | D: {free_disk_gib():.1f} GiB")
            done += 1

        if state["next"] >= 40:
            log("capas completas: PPL del teacher en el held-out")
            h = mixer(xe)
            np.save(ART_OUT / "eval_H_teacher_v2.npy", h.numpy())
            W = ck9.get("lm_head.weight").float()
            nll = torch.zeros(NE_, TE - 1)
            for i in range(NE_):
                for a in range(0, TE - 1, 64):
                    e = min(a + 64, TE - 1)
                    lp = torch.log_softmax(h[i, a:e] @ W.T, dim=-1)
                    nll[i, a:e] = -lp.gather(1, ev_ids[i, a + 1:e + 1].unsqueeze(1)).squeeze(1)
            np.save(ART_OUT / "eval_nll_teacher_v2.npy", nll.numpy())
            by = {}
            for d in dict.fromkeys(ev_doms):
                idx = [i for i, x in enumerate(ev_doms) if x == d]
                by[d] = round(math.exp(float(nll[idx].mean())), 3)
            res = {"teacher": "Qwen4-35B-A3B BF16 (espejo local, fp32 compute, PLE exacto)", "held_out_chunks": NE_,
                   "global_ppl": round(math.exp(float(nll.mean())), 3), "by_domain": by,
                   "per_chunk_ppl": [round(math.exp(float(nll[i].mean())), 2) for i in range(NE_)], "domains": ev_doms}
            (ART_OUT / "teacher_eval_v2.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
            log("TEACHER", json.dumps({k: res[k] for k in ("global_ppl", "by_domain")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
