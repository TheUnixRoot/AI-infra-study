#!/usr/bin/env python3
"""Carril analitico MC (macro_mc para G-K, 0 EUR): exactitud por log-probabilidad de opcion sobre 300 items fijos (semilla 1234).

Conjunto fijo (gates.json): 100 HEAD-QA ES + 100 MedMCQA + 100 MMLU-ProX (50 ES + 50 EN) de las revisiones fijadas en
datasets_manifest.json. Una sola pasada por el espejo del 35B (K=128 vs K=144 con la PLE ganadora de G-PLE), reutilizando
`PrecomputedPLE` y `build_layer_fp32` de `ladder_eval.py`.

  python scripts/mc_eval.py --build-pack --tokenizer <dir> --out data/mc_pack_300
  python scripts/mc_eval.py --spec data/specs/1b_mc.json --pack data/mc_pack_300 --out artifacts/mc_eval_1b.json --measurements artifacts/measurements.json
  python scripts/mc_eval.py --selftest
"""
from __future__ import annotations

import argparse
import ast
import gc
import hashlib
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

import _path  # noqa: F401
from ladder import paired_stats

HERE = Path(__file__).resolve().parents[1]
B34_SCRIPTS = HERE.parent / "b3_4_qwen4_9b_surgery" / "scripts"
for p in (HERE / "scripts", B34_SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

LETTERS = "ABCDEFGHIJ"
PROX_DOMAINS = {"biology", "chemistry", "physics", "computer science", "economics", "business", "law", "health"}


def _manifest_rev(ds: str) -> str:
    m = {d["id"]: d for d in json.loads((HERE / "datasets_manifest.json").read_text(encoding="utf-8"))["datasets"]}
    if ds not in m or not m[ds].get("revision"):
        raise SystemExit(f"{ds} sin revision fijada")
    return m[ds]["revision"]


def _sample_det(items: list[dict], n: int, seed: int = 1234) -> list[dict]:
    items = sorted(items, key=lambda r: hashlib.sha256(f"{seed}:{r['id']}".encode()).hexdigest())
    return items[:n]


def build_mc_300(tok, out_dir: Path, max_len: int = 256, seed: int = 1234) -> Path:
    import pandas as pd
    from huggingface_hub import hf_hub_download

    def pq(ds: str, f: str):
        return pd.read_parquet(hf_hub_download(ds, f, repo_type="dataset", revision=_manifest_rev(ds)))

    def fmt(id_: str, suite: str, lang: str, q: str, opts: list[str], gold_idx: int) -> dict:
        instr = "Responde únicamente con la letra de la opción correcta." if lang == "es" else "Answer with the letter of the correct option only."
        tag = "Respuesta:" if lang == "es" else "Answer:"
        body = q.strip() + "\n" + "\n".join(f"{LETTERS[i]}) {o}" for i, o in enumerate(opts))
        return {"id": id_, "suite": suite, "lang": lang, "prompt": f"{instr}\n\n{body}\n{tag}",
                "n_options": len(opts), "gold_idx": int(gold_idx)}

    hq = []
    for r in pq("EleutherAI/headqa", "es/test.parquet").itertuples():
        ans = ast.literal_eval(r.answers.replace("}\n {", "}, {").replace("} {", "}, {")) if isinstance(r.answers, str) else list(r.answers)
        ans = sorted(ans, key=lambda a: int(a["aid"]))
        gold = [i for i, a in enumerate(ans) if int(a["aid"]) == int(r.ra)][0]
        hq.append(fmt(f"headqa:{r.name}:{r.qid}", "headqa_es", "es", r.qtext, [a["atext"] for a in ans], gold))

    med = [
        fmt(f"medmcqa:{r.id}", "medmcqa", "en", r.question, [r.opa, r.opb, r.opc, r.opd], int(r.cop))
        for r in pq("openlifescienceai/medmcqa", "data/validation-00000-of-00001.parquet").itertuples()
        if r.choice_type == "single"
    ]

    prox_es, prox_en = [], []
    for lang, bucket in (("es", prox_es), ("en", prox_en)):
        for r in pq("li-lab/MMLU-ProX", f"{lang}/test-00000-of-00001.parquet").itertuples():
            if r.category not in PROX_DOMAINS:
                continue
            opts = [getattr(r, f"option_{i}") for i in range(10)]
            opts = [o for o in opts if isinstance(o, str) and o.strip() and o.strip().lower() != "nan"]
            bucket.append(fmt(f"mmluprox_{lang}:{r.question_id}", "mmlu_prox", lang, r.question, opts, int(r.answer_index)))

    items = _sample_det(hq, 100, seed) + _sample_det(med, 100, seed) + _sample_det(prox_es, 50, seed) + _sample_det(prox_en, 50, seed)
    return tokenize_mc_pack(items, tok, out_dir, max_len=max_len)


def tokenize_mc_pack(items: list[dict], tok, out_dir: Path, max_len: int = 256, eos_id: int = 248044) -> Path:
    opt_token_ids = []
    for ch in LETTERS:
        tids = tok.encode(f" {ch}", add_special_tokens=False)
        if len(tids) != 1:
            tids = tok.encode(ch, add_special_tokens=False)
        opt_token_ids.append(int(tids[-1]))

    pad_id = tok.eos_token_id if tok.eos_token_id is not None else eos_id
    ids_mat = np.full((len(items), max_len), pad_id, dtype=np.int32)
    meta_rows = []
    for i, it in enumerate(items):
        pids = tok.encode(it["prompt"], add_special_tokens=False)
        if len(pids) > max_len:
            pids = pids[-max_len:]
        ids_mat[i, :len(pids)] = pids
        meta_rows.append({"id": it["id"], "suite": it["suite"], "lang": it["lang"],
                          "pos": len(pids) - 1, "n_options": it["n_options"], "gold_idx": it["gold_idx"]})

    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "mc_ids.npy", ids_mat)
    (out_dir / "mc_meta.json").write_text(json.dumps({
        "seq": max_len, "option_token_ids": opt_token_ids, "items": meta_rows,
    }, indent=1, ensure_ascii=False), encoding="utf-8")
    (out_dir / "mc_items.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in items) + "\n", encoding="utf-8")
    return out_dir


def score_mc_logits(logits_by_stream: dict[str, torch.Tensor], meta: dict, resamples: int = 10_000, seed: int = 1234) -> dict:
    """logits_by_stream[name]: [N, 10] log-probs o logits sobre las opciones A..J."""
    items = meta["items"]
    suites = sorted({it["suite"] for it in items})
    vecs: dict[str, dict[str, np.ndarray]] = {}
    out: dict = {"streams": {}, "paired": {}}
    for name, lg in logits_by_stream.items():
        vecs[name] = {}
        for s in suites:
            idx = [i for i, it in enumerate(items) if it["suite"] == s]
            corr = []
            for i in idx:
                nopt = items[i]["n_options"]
                pred = int(lg[i, :nopt].argmax())
                corr.append(1.0 if pred == items[i]["gold_idx"] else 0.0)
            vecs[name][s] = np.asarray(corr, dtype=np.float64)
        out["streams"][name] = {
            "macro_mc": round(paired_stats.macro(vecs[name]), 3),
            "by_suite_pct": {s: round(100.0 * float(v.mean()), 2) for s, v in vecs[name].items()},
        }
    names = list(logits_by_stream)
    if len(names) >= 2:
        a, b = names[0], names[1]
        out["paired"][f"{a}-{b}"] = paired_stats.paired_bootstrap_macro(vecs[a], vecs[b], resamples=resamples, seed=seed)
    return out


def _make_causal_batches(pos_list: list[int], batch_size: int) -> tuple[list[int], list[int], list[tuple[int, int, int]]]:
    """Ordena por longitud creciente (`pos`) para podar padding causal sin alterar el estado oculto en `pos`."""
    n = len(pos_list)
    perm = sorted(range(n), key=lambda i: (pos_list[i], i))
    inv_perm = [0] * n
    for p_idx, orig_idx in enumerate(perm):
        inv_perm[orig_idx] = p_idx
    bs = max(1, int(batch_size))
    batches = []
    for b0 in range(0, n, bs):
        b1 = min(b0 + bs, n)
        seq_b = max(pos_list[perm[i]] for i in range(b0, b1)) + 1
        batches.append((b0, b1, seq_b))
    return perm, inv_perm, batches


def _run_causal_step(lay, x_batches: list[torch.Tensor], aux_fn, kw_extra_fn=None) -> None:
    """Actualiza in-place cada microlote [b0:b1, :seq_b] asumiendo causalidad estricta."""
    cache: dict[tuple[int, int], tuple] = {}
    for bi, x_b in enumerate(x_batches):
        key = (int(x_b.shape[0]), int(x_b.shape[1]))
        if key not in cache:
            cache[key] = aux_fn(*key)
        pe_b, im_b, lm_b = cache[key]
        kw = {"position_embeddings": pe_b, "attention_mask": im_b, "conv_mask": lm_b}
        if kw_extra_fn is not None:
            kw.update(kw_extra_fn(bi))
        x_batches[bi] = lay(x_b, **kw)


def eval_mc_mirror(
    spec: list[dict],
    pack_dir: Path,
    threads: int = 4,
    dry_layers: int = 0,
    batch_size: int = 32,
    work_dir: Path | None = None,
    ckpt_every: int = 5,
) -> dict:
    import eval_9b_local as E
    import extract_ple_bf16 as PB
    import ladder_eval as LE
    import stream_stats_v2 as SS
    import stream_surgery_bf16 as S
    import _surgery_io as IO

    torch.set_num_threads(threads)
    mir = SS.Mirror(IO.flat_index(IO.load_headers()))
    missing = [l for l in range(dry_layers or 40) if not mir.complete(l)]
    if missing:
        raise SystemExit(f"espejo incompleto: faltan capas {missing[:8]}")
    cfg = S.make_cfg(256)
    m9 = SS.ROOT / "out" / "Qwen4-9B-BF16"
    ck9, cfg9 = E.Ckpt(m9), E.load_cfg(m9)
    mc_ids_raw = torch.from_numpy(np.load(pack_dir / "mc_ids.npy").astype(np.int64))
    meta = json.loads((pack_dir / "mc_meta.json").read_text(encoding="utf-8"))
    NC, T = mc_ids_raw.shape
    pos_raw = [int(it["pos"]) for it in meta["items"]]
    if len(pos_raw) != NC:
        raise SystemExit("mc_meta.json y mc_ids.npy no casan")
    perm, inv_perm, batches = _make_causal_batches(pos_raw, batch_size)
    mc_ids_p = mc_ids_raw[perm]
    del mc_ids_raw

    names = [s["name"] for s in spec]
    keeps = {s["name"]: LE.load_keep(s["keep"]) for s in spec}
    work = work_dir or (SS.TMP / "mc_eval_work")
    work.mkdir(parents=True, exist_ok=True)
    ck_p = work / "ckpt.pt"
    pack_sha = hashlib.sha256((pack_dir / "mc_ids.npy").read_bytes()).hexdigest()

    if ck_p.is_file():
        ck = torch.load(ck_p, weights_only=False)
        if list(ck["Xb"]) != names or ck.get("pack_sha") != pack_sha or ck.get("batches") != batches:
            raise SystemExit(f"checkpoint incompatible: borra {ck_p}")
        Xb, start = ck["Xb"], int(ck["next"])
        E.log(f"[mc_eval] reanudando en capa {start}")
    else:
        emb = ck9.get("model.embed_tokens.weight")
        x_base = [emb[mc_ids_p[b0:b1, :seq_b]].to(torch.float32).repeat(1, 1, cfg.hc_count) for b0, b1, seq_b in batches]
        del emb; gc.collect()
        Xb = {k: [t.clone() for t in x_base] for k in names[:-1]}
        Xb[names[-1]] = x_base
        del x_base; gc.collect()
        start = 0

    ples: dict[str, LE.PrecomputedPLE] = {}
    if start <= 1 and (dry_layers == 0 or dry_layers > 1):
        ple_cache: dict[tuple[str, int], LE.PrecomputedPLE] = {}
        for s in spec:
            key = (str(Path(s["ple"]["bin"]).resolve()), int(s["ple"]["base"]))
            if key not in ple_cache:
                tp = time.perf_counter()
                ple_cache[key] = LE.compact_embedding(cfg9, Path(s["ple"]["bin"]), int(s["ple"]["base"]), eval_ids=mc_ids_p)
                E.log(f"[mc_eval] PLE {Path(key[0]).name} pre-extraida en {time.perf_counter() - tp:.1f}s")
            ples[s["name"]] = ple_cache[key]

    rot = E.Qwen4MoeTextRotaryEmbedding(cfg).eval()
    holder = {"emb": None}
    aux_fn = lambda bs_b, seq_b: SS.aux(cfg, rot, bs_b, seq_b)[:3]

    with PB._KeepAwake():
        for l in range(start, dry_layers or 40):
            t0 = time.perf_counter()
            man = json.loads((mir.dest(l) / "manifest.json").read_text())
            lay = LE.build_layer_fp32(cfg, l, man, mir.dest(l), holder)
            gate, ex = lay.mlp.gate, lay.mlp.experts
            w_g, w_gu, w_dn = gate.weight.data, ex.gate_up_proj.data, ex.down_proj.data
            exact_mod = lay.ple.ple_embedding if lay.ple is not None else None
            with torch.no_grad():
                for n in names:
                    kp = keeps[n]
                    if kp is not None:
                        kt = torch.from_numpy(kp[l])
                        gate.weight.data, ex.gate_up_proj.data, ex.down_proj.data = w_g[kt], w_gu[kt], w_dn[kt]
                        gate.num_experts = ex.num_experts = len(kt)
                    ple_emb = ples[n].emb if l == 1 else None

                    def _kw(bi: int, _pe=ple_emb):
                        b0, b1, seq_b = batches[bi]
                        if _pe is not None:
                            lay.ple.ple_embedding = LE.PrecomputedPLE(_pe[b0:b1, :seq_b])
                        return {"ple_input_ids": mc_ids_p[b0:b1, :seq_b]}

                    _run_causal_step(lay, Xb[n], aux_fn, _kw)
                    if l == 1:
                        lay.ple.ple_embedding = exact_mod
                    if kp is not None:
                        gate.weight.data, ex.gate_up_proj.data, ex.down_proj.data = w_g, w_gu, w_dn
                        gate.num_experts = ex.num_experts = 256
            if l == 1:
                ples.clear()
                gc.collect()
            del lay, w_g, w_gu, w_dn; gc.collect()
            E.log(f"[mc_eval] L{l:02d} {time.perf_counter() - t0:.0f}s")
            if ckpt_every > 0 and (l + 1) % ckpt_every == 0 and l < 39 and not dry_layers:
                torch.save({"Xb": Xb, "next": l + 1, "pack_sha": pack_sha, "batches": batches}, ck_p.with_suffix(".part"))
                ck_p.with_suffix(".part").replace(ck_p)
    if dry_layers:
        return {"dry_layers": dry_layers}

    mixer = E._new(SS.Qwen4MoeTextGatedResidual, cfg9, use_combine=False)
    mixer.load_state_dict({k: ck9.get("model.hyper_connection_mixer." + k) for k in mixer.state_dict()}, strict=True)
    mixer = mixer.eval().requires_grad_(False).float()
    W = ck9.get("lm_head.weight").float()
    opt_ids = torch.tensor(meta["option_token_ids"], dtype=torch.long)
    W_opt = W[opt_ids]
    logits_by_stream = {}
    with torch.no_grad():
        for n in names:
            h_ans_sorted = torch.zeros(NC, W_opt.shape[1], dtype=torch.float32)
            for (b0, b1, _seq_b), x_b in zip(batches, Xb.pop(n)):
                h = mixer(x_b)
                pos_b = torch.tensor([pos_raw[perm[i]] for i in range(b0, b1)], dtype=torch.long)
                h_ans_sorted[b0:b1] = h[torch.arange(b1 - b0), pos_b]
            logits_by_stream[n] = h_ans_sorted[inv_perm] @ W_opt.T
    return score_mc_logits(logits_by_stream, meta)


def selftest() -> int:
    class _FakeTok:
        eos_token_id = 1

        def encode(self, s: str, add_special_tokens: bool = False):
            if s.strip() in LETTERS and len(s.strip()) == 1:
                return [10 + LETTERS.index(s.strip())]
            return [2 + (abs(hash(w)) % 40) for w in s.split()]

    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        items = [
            {"id": f"q{i}", "suite": ("headqa_es", "medmcqa", "mmlu_prox")[i % 3], "lang": "es",
             "prompt": f"Pregunta {i}\nA) a\nB) b\nRespuesta:", "n_options": 4, "gold_idx": i % 4}
            for i in range(12)
        ]
        p = tokenize_mc_pack(items, _FakeTok(), t, max_len=16, eos_id=1)
        meta = json.loads((p / "mc_meta.json").read_text())
        assert np.load(p / "mc_ids.npy").shape == (12, 16)
        lg_a = torch.zeros(12, 10)
        lg_b = torch.zeros(12, 10)
        for i, it in enumerate(items):
            lg_a[i, it["gold_idx"]] = 5.0
            lg_b[i, (it["gold_idx"] + 1) % 4] = 5.0
        res = score_mc_logits({"1b_k128": lg_a, "1b_k144": lg_b}, meta, resamples=200)
        assert res["streams"]["1b_k128"]["macro_mc"] == 100.0
        assert res["streams"]["1b_k144"]["macro_mc"] == 0.0
        assert res["paired"]["1b_k128-1b_k144"]["ci_high"] == 100.0

        # Equivalencia exacta de causal batch trimming vs secuencia completa sin podar
        torch.manual_seed(0)
        causal_layer = torch.nn.TransformerEncoderLayer(d_model=8, nhead=2, dim_feedforward=16, dropout=0.0, batch_first=True).eval()
        pos_ex = [3, 11, 5, 7, 2, 14]
        x_full = torch.randn(6, 16, 8)
        m_full = torch.triu(torch.full((16, 16), float("-inf")), diagonal=1)
        with torch.no_grad():
            y_full = causal_layer(x_full, src_mask=m_full)[torch.arange(6), pos_ex]
            perm, inv_perm, batches = _make_causal_batches(pos_ex, batch_size=2)
            x_b = [x_full[perm][b0:b1, :sb].clone() for b0, b1, sb in batches]
            y_sorted = torch.zeros(6, 8)
            for (b0, b1, sb), xb in zip(batches, x_b):
                m_b = torch.triu(torch.full((sb, sb), float("-inf")), diagonal=1)
                yb = causal_layer(xb, src_mask=m_b)
                y_sorted[b0:b1] = yb[torch.arange(b1 - b0), [pos_ex[perm[i]] for i in range(b0, b1)]]
            assert torch.allclose(y_full, y_sorted[inv_perm], atol=1e-5, rtol=1e-5)
    print("SELFTEST-MC-EVAL PASS")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--build-pack", action="store_true")
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--pack", type=Path, default=HERE / "data" / "mc_pack_300")
    ap.add_argument("--spec", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--measurements", type=Path, default=None)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--work", type=Path, default=None)
    ap.add_argument("--ckpt-every", type=int, default=5)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--dry-layers", type=int, default=0)
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if a.build_pack:
        if not a.tokenizer:
            raise SystemExit("--build-pack requiere --tokenizer")
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.tokenizer, trust_remote_code=True)
        build_mc_300(tok, a.pack)
        return 0
    if not a.spec or not a.out:
        raise SystemExit("--spec y --out requeridos")
    spec = json.loads(a.spec.read_text(encoding="utf-8"))["streams"]
    res = eval_mc_mirror(spec, a.pack, threads=a.threads, dry_layers=a.dry_layers,
                         batch_size=a.batch_size, work_dir=a.work, ckpt_every=a.ckpt_every)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    if a.measurements and "streams" in res:
        mf = a.measurements
        meas = json.loads(mf.read_text(encoding="utf-8")) if mf.is_file() else {}
        for k, v in res["streams"].items():
            meas[f"macro_mc.{k}"] = v["macro_mc"]
        for pair, p in res.get("paired", {}).items():
            meas[f"macro_mc.delta.{pair}"] = round(p["delta"], 3)
            meas[f"macro_mc.ci95_low.{pair}"] = round(p["ci_low"], 3)
            meas[f"macro_mc.ci95_high.{pair}"] = round(p["ci_high"], 3)
        mf.write_text(json.dumps(dict(sorted(meas.items())), indent=1) + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
