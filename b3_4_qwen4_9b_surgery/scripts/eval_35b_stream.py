#!/usr/bin/env python
"""Fase 0.5 (0 EUR): Qwen4-35B-A3B (profesor, BF16, streaming capa a capa) vs out/Qwen4-9B-BF16 sobre el held-out.

Para cada capa l=0..39, en lockstep sobre los mismos tokens:
  * profesor: descarga SOLO la capa l por HTTP Range a .tmp (~1.7 GB), la carga, propaga, la borra (0 GB persistentes);
              layer 1 usa el PLE EXACTO del 35B (filas de la tabla de 41 GB pedidas por Range, solo las ids unicas);
  * 9B local: capa l desde out/Qwen4-9B-BF16 (PLE compacto propio).
  Guarda coseno / rel-L2 / RMS por capa, y al final H_35B y H_9B (post mixer HC), y calcula sobre TODO el vocabulario
  (lm_head del 9B == el del profesor, copiado verbatim en la cirugia): PPL por dominio, KLD(35B||9B), SameTop-1/5.

  python eval_35b_stream.py --selftest-ple     # valida el hash PLE contra el modulo HF (sin red)
  python eval_35b_stream.py --resume           # pasada completa; reanuda tras cualquier caida
Solo escribe en .tmp/ y artifacts/. out/ es de solo lectura.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import _surgery_io as IO  # noqa: E402  (fija HF_HOME/TMP en .tmp)
import eval_9b_local as E  # noqa: E402
import extract_ple_bf16 as P  # noqa: E402
import stream_surgery_bf16 as S  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from transformers.models.qwen4_moe.modeling_qwen4_moe import (  # noqa: E402
    create_compression_mask,
    create_recurrent_attention_mask,
)

ROOT, TMP, ART = E.ROOT, E.TMP, E.ART
WORK = TMP / "eval35"
STATE_J, X35_P, X9_P, PLE_NPZ = WORK / "state.json", WORK / "X35.npy", WORK / "X9.npy", WORK / "ple_rows.npz"
log = E.log
DT = torch.float32


# ---------------------------------------------------------------- PLE exacto del profesor
def teacher_head_rows(ids_np: np.ndarray) -> np.ndarray:
    a = json.loads((TMP / "i64_audit.json").read_text())
    mult, primes, offs = a["layer_multipliers"], a["ngram_heads_vocab_sizes"], a["ngram_heads_offsets"]
    out = []
    for b in range(ids_np.shape[0]):
        m2, m3 = P.mixed_ids(ids_np[b], mult)
        out.append(P.head_ids(m2, m3, primes, offs))
    return np.stack(out)  # int64 [B,T,16]


def fetch_ple_rows(rows: np.ndarray, flat: dict) -> tuple[np.ndarray, np.ndarray]:
    """Unique global rows -> BF16 vectors (uint16 [U,128]) via HTTP Range, cached in .tmp."""
    uniq = np.unique(rows)
    if PLE_NPZ.is_file():
        z = np.load(PLE_NPZ)
        if np.array_equal(z["rows"], uniq):
            log(f"PLE rows: {len(uniq)} desde cache")
            return z["rows"], z["vecs"]
    base = {k: IO.tensor_abs(flat, P.SHARD_PREFIX.format(k=k)) for k in range(P.N_SHARDS)}
    local = threading.local()
    vecs = np.zeros((len(uniq), P.HEAD_DIM), np.uint16)
    done = [0]
    lock = threading.Lock()

    def one(i: int) -> None:
        r = int(uniq[i])
        k, rr = divmod(r, P.SHARD_ROWS)
        sf, a, _ = base[k]
        off = a + rr * P.ROW_BYTES
        if not hasattr(local, "box"):
            local.box = [P._make_session()]
        data, _ = P._fetch_range_chunk(local.box, f"https://huggingface.co/{P.REPO_ID}/resolve/main/{sf}",
                                       off, off + P.ROW_BYTES - 1, P.ROW_BYTES, k, rr)
        vecs[i] = np.frombuffer(data, np.uint16)
        with lock:
            done[0] += 1
            if done[0] % 2000 == 0:
                log(f"  PLE rows {done[0]}/{len(uniq)}")

    log(f"PLE rows unicas a pedir por Range: {len(uniq)}")
    with ThreadPoolExecutor(6) as ex:
        list(ex.map(one, range(len(uniq))))
    np.savez(PLE_NPZ, rows=uniq, vecs=vecs)
    return uniq, vecs


def teacher_ple_tensor(rows: np.ndarray, uniq: np.ndarray, vecs: np.ndarray) -> torch.Tensor:
    idx = np.searchsorted(uniq, rows)
    assert (uniq[idx] == rows).all()
    v = vecs[idx]  # [B,T,16,128] uint16
    t = torch.from_numpy(v.reshape(rows.shape[0], rows.shape[1], -1).view(np.int16)).view(torch.bfloat16)
    return t.to(DT)


def selftest_ple() -> int:
    """Mi replica numpy del hash (la del extractor) == forward del modulo HF, con EOS dentro de la secuencia."""
    cfg = E.load_cfg(ROOT / "out" / "Qwen4-9B-BF16")
    torch.manual_seed(0)
    mod = E._new(__import__("transformers.models.qwen4_moe.modeling_qwen4_moe", fromlist=["x"]).Qwen4MoeTextNGramEmbedding,
                 cfg, cfg.ple_embed_dim, 1, 0)
    with torch.no_grad():
        mod.ngram_embedding.weight.normal_()
    rng = np.random.default_rng(0)
    ids = rng.integers(0, cfg.vocab_size, size=(2, 64)).astype(np.int64)
    ids[0, [10, 30]] = cfg.eos_token_id if not isinstance(cfg.eos_token_id, list) else cfg.eos_token_id[0]
    primes, offs, _ = P.head_layout(cfg.ngram_vocab_size_base)
    mult = P.layer_multipliers()
    assert list(map(int, mod.ngram_heads_vocab_sizes)) == primes, "primos HF != extractor"
    assert [int(x) for x in mod.layer_multipliers] == mult, "multiplicadores HF != extractor"
    with torch.no_grad():
        want = mod(torch.from_numpy(ids), None).float()
    tbl = mod.ngram_embedding.weight.detach().float().numpy()
    got = []
    for b in range(2):
        m2, m3 = P.mixed_ids(ids[b], mult)
        r = P.head_ids(m2, m3, primes, offs)
        got.append(tbl[r].reshape(len(ids[b]), -1))
    err = float(np.abs(want.numpy() - np.stack(got)).max())
    log(f"selftest PLE: max|dif|={err:.3g} (0 = identico)")
    ok = err == 0.0
    log("SELFTEST-PLE", "PASS" if ok else "FAIL")
    return 0 if ok else 1


# ---------------------------------------------------------------- profesor por capas
class TeacherStore:
    def __init__(self, cfg, flat, holder):
        self.cfg, self.flat, self.holder = cfg, flat, holder
        self.pool = ThreadPoolExecutor(1)
        self.pending: dict[int, object] = {}
        self.dl_s = 0.0

    def _dl(self, l: int):
        dest = WORK / f"layer_{l}"
        t0 = time.perf_counter()
        man = IO.download_layer(self.flat, l, dest)
        return man, dest, time.perf_counter() - t0

    def prefetch(self, l: int) -> None:
        if l < self.cfg.num_hidden_layers and l not in self.pending:
            self.pending[l] = self.pool.submit(self._dl, l)

    def get(self, l: int):
        self.prefetch(l)
        t0 = time.perf_counter()
        man, dest, took = self.pending.pop(l).result()
        wait = time.perf_counter() - t0
        self.prefetch(l + 1)  # la siguiente baja mientras se computa esta
        layer = S.build_layer(self.cfg, l, man, dest, DT, self.holder)
        shutil.rmtree(dest, ignore_errors=True)
        self.dl_s += wait
        log(f"  teacher L{l:02d}: descarga {took:.0f}s (esperada {wait:.0f}s)")
        return layer


def prep(cfg, rot, embed, ids):
    B, T = ids.shape
    emb = embed[ids].to(DT)
    pe = rot(emb, torch.arange(T).view(1, 1, -1).expand(3, B, -1))
    mk = {"config": cfg, "inputs_embeds": emb, "attention_mask": None, "cache": None}
    return emb, pe, create_compression_mask(**mk), create_recurrent_attention_mask(**mk)


def metrics_full_vocab(ctx, h35: torch.Tensor, h9: torch.Tensor, ids: torch.Tensor, doms: list[str]) -> dict:
    N, T, _ = h35.shape
    W = ctx.W32
    nll35, nll9 = torch.zeros(N, T - 1), torch.zeros(N, T - 1)
    kld, same1, in5 = torch.zeros(N, T - 1), torch.zeros(N, T - 1), torch.zeros(N, T - 1)
    for i in range(N):
        for s in range(0, T - 1, 64):
            e = min(s + 64, T - 1)
            l35 = torch.log_softmax(h35[i, s:e] @ W.T, dim=-1)
            l9 = torch.log_softmax(h9[i, s:e] @ W.T, dim=-1)
            tgt = ids[i, s + 1:e + 1].unsqueeze(1)
            nll35[i, s:e] = -l35.gather(1, tgt).squeeze(1)
            nll9[i, s:e] = -l9.gather(1, tgt).squeeze(1)
            kld[i, s:e] = (l35.exp() * (l35 - l9)).sum(-1)
            t9 = l9.argmax(-1)
            same1[i, s:e] = (l35.argmax(-1) == t9).float()
            in5[i, s:e] = (l35.topk(5, -1).indices == t9.unsqueeze(1)).any(1).float()
    np.save(ART / "eval_35b_nll.npy", nll35.numpy())
    np.save(ART / "eval_35b_vs_9b_kld.npy", kld.numpy())

    def agg(idx):
        sel = lambda x: x[idx].reshape(-1)  # noqa: E731
        k = sel(kld)
        return {"tokens": int(k.numel()), "ppl_35b": round(math.exp(float(sel(nll35).mean())), 3),
                "ppl_9b": round(math.exp(float(sel(nll9).mean())), 3),
                "mean_kld_35b_to_9b": round(float(k.mean()), 4), "median_kld": round(float(k.median()), 4),
                "same_top1_pct": round(100 * float(sel(same1).mean()), 2),
                "top1_9b_in_top5_35b_pct": round(100 * float(sel(in5).mean()), 2)}
    out = {"global": agg(list(range(N))), "by_domain": {}}
    for d in dict.fromkeys(doms):
        out["by_domain"][d] = agg([i for i, x in enumerate(doms) if x == d])
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest-ple", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--chunks", type=int, nargs="+", default=[0, 2, 4, 6], help="indices del held-out (1 por dominio)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", type=Path, default=ART / "eval_bf16_35b_vs_9b.json")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    if args.selftest_ple:
        return selftest_ple()

    WORK.mkdir(parents=True, exist_ok=True)
    meta = json.loads((ART / "eval_heldout_meta.json").read_text(encoding="utf-8"))
    ids_np = np.load(ART / "eval_35b_heldout_ids.npy")[args.chunks].astype(np.int64)
    doms = [meta["chunks"][i]["domain"] for i in args.chunks]
    ids = torch.from_numpy(ids_np)
    B, T = ids.shape
    log(f"chunks={args.chunks} dominios={doms} -> {B}x{T} tokens | dtype={DT}")

    m9 = ROOT / "out" / "Qwen4-9B-BF16"
    ck9, cfg9 = E.Ckpt(m9), E.load_cfg(m9)
    cfg35 = S.make_cfg(256)  # 256 expertos; el PLE del profesor se inyecta por holder (no se construye su tabla)
    ctx = E.Ctx(ck9, cfg9, DT, 0, need_head=False)  # embed + mixer + rotary (identicos al profesor: copiados verbatim)
    flat = IO.flat_index(IO.load_headers())
    holder = {"emb": None}
    store = TeacherStore(cfg35, flat, holder)

    state = json.loads(STATE_J.read_text()) if (args.resume and STATE_J.is_file()) else {"next": 0, "layers": []}
    emb, pe, im, lm = prep(cfg9, ctx.rot, ctx.embed, ids)
    if state["next"] > 0:
        x35, x9 = torch.from_numpy(np.load(X35_P)), torch.from_numpy(np.load(X9_P))
        log(f"reanudando en capa {state['next']}")
    else:
        x35 = emb.repeat(1, 1, cfg9.hc_count)
        x9 = x35.clone()

    with P._KeepAwake():
        # PLE exacto del profesor, en un hilo, mientras se computa la capa 0
        ple_box: dict = {}
        def _ple():
            rows = teacher_head_rows(ids_np)
            uniq, vecs = fetch_ple_rows(rows, flat)
            ple_box["emb"] = teacher_ple_tensor(rows, uniq, vecs)
        th = threading.Thread(target=_ple, daemon=True)
        th.start()
        store.prefetch(state["next"])
        t_all = time.perf_counter()
        with torch.no_grad():
            for l in range(state["next"], cfg9.num_hidden_layers):
                t0 = time.perf_counter()
                if l == 1:
                    th.join()
                    if "emb" not in ple_box:
                        raise RuntimeError("fallo la descarga del PLE del profesor")
                    holder["emb"] = ple_box["emb"]
                lay = store.get(l)
                x35 = lay(x35, position_embeddings=pe, attention_mask=im, conv_mask=lm, ple_input_ids=ids)
                del lay; gc.collect()
                l9 = E.build_layer(ck9, cfg9, l, DT)
                x9 = l9(x9, position_embeddings=pe, attention_mask=im, conv_mask=lm, ple_input_ids=ids)
                del l9; gc.collect()
                a, b = x35.reshape(-1, x35.shape[-1]), x9.reshape(-1, x9.shape[-1])
                cos = float(torch.nn.functional.cosine_similarity(a, b, dim=-1).mean())
                rel = float((a - b).norm() / (a.norm() + 1e-8))
                row = {"layer": l, "cos": round(cos, 5), "rel_l2": round(rel, 4), "rms_35b": round(float(a.pow(2).mean().sqrt()), 4),
                       "rms_9b": round(float(b.pow(2).mean().sqrt()), 4), "seconds": round(time.perf_counter() - t0, 1)}
                state["layers"].append(row); state["next"] = l + 1
                np.save(X35_P.with_suffix(".tmp.npy"), x35.numpy()); np.save(X9_P.with_suffix(".tmp.npy"), x9.numpy())
                X35_P.with_suffix(".tmp.npy").replace(X35_P); X9_P.with_suffix(".tmp.npy").replace(X9_P)
                STATE_J.write_text(json.dumps(state), encoding="utf-8")
                log(f"L{l:02d} cos={cos:.4f} relL2={rel:.3f} rms35={row['rms_35b']} rms9={row['rms_9b']} ({row['seconds']}s)")
        log(f"capas hechas en {time.perf_counter() - t_all:.0f}s | espera de descarga {store.dl_s:.0f}s")

        h35, h9 = ctx.mixer(x35), ctx.mixer(x9)
        np.save(ART / "eval_H_35B.npy", h35.numpy())
        chk = np.load(ART / "eval_H_9B.npy")[args.chunks]
        log(f"sanidad: max|H_9B recomputado - H_9B guardado| = {float(np.abs(h9.numpy() - chk).max()):.3g}")
        ctx.W32 = ck9.get("lm_head.weight").float()
        res = {"teacher": "Qwen/Qwen4-35B-A3B (BF16, streaming, 256 expertos, PLE exacto)", "student": "out/Qwen4-9B-BF16",
               "chunks": args.chunks, "domains": doms, "seq": T, "compute_dtype": "float32",
               "per_layer": state["layers"], **metrics_full_vocab(ctx, h35, h9, ids, doms)}
    args.out.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    log("RESUMEN", json.dumps(res["global"]))
    for d, v in res["by_domain"].items():
        log("  ", d, json.dumps(v))
    return 0


if __name__ == "__main__":
    sys.exit(main())
