#!/usr/bin/env python
"""Evaluacion LOCAL AUTORITATIVA (CPU, fp32 capa a capa, 0 EUR) de un checkpoint del healing frente al teacher y a v2.

Reutiliza el arnes de v2 (`eval_9b_local.py`) con los mismos 16 chunks held-out (8 base + 8 EN extra, el mismo orden que `e2_eval_v2.py`),
pero escribe TODAS sus salidas en `artifacts/v3_eval/` y en el JSON de --out: NO toca `eval_H_9B.npy`, `eval_nll_9b.npy` ni `eval_top5_9b.npy`
(diagnosticos versionados de v1/v2). Gate de coherencia (PPL): base8 <= 2,5x el teacher.

  python eval_heal_v3.py --model-dir out/Qwen4-9B-v3-BF16 --out artifacts/eval_v3_bf16.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_9b_local as E  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = E.ROOT
ART0 = E.ART


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, default=ROOT / "out" / "Qwen4-9B-v3-BF16")
    ap.add_argument("--out", type=Path, default=ART0 / "eval_v3_bf16.json")
    ap.add_argument("--ids", type=Path, default=ROOT / "data_heal" / "heldout_ids.npy")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--dtype", choices=["auto", "bf16", "fp32"], default="auto")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    outdir = ART0 / "v3_eval"
    outdir.mkdir(parents=True, exist_ok=True)
    ids = np.load(a.ids)
    assert ids.shape[0] == 16, ids.shape
    base_dom = ["en", "en", "es", "es", "code", "code", "think", "think"]
    doms = base_dom + ["en_extra"] * 8
    (outdir / "eval_heldout_meta.json").write_text(json.dumps({"chunks": [{"domain": "en" if d == "en_extra" else d} for d in doms]}), encoding="utf-8")
    E.ART = outdir                                         # run_ppl lee/escribe aqui, no en artifacts/
    ck = E.Ckpt(a.model_dir)
    cfg = E.load_cfg(a.model_dir)
    dtype = E.pick_dtype(ck, cfg, a.dtype)
    ctx = E.Ctx(ck, cfg, dtype, 0.0)
    args = argparse.Namespace(ids=a.ids)
    ppl = E.run_ppl(ctx, args)
    nll = torch.from_numpy(np.load(outdir / "eval_nll_9b.npy"))

    def pp(idx):
        return round(math.exp(float(nll[idx].mean())), 3)
    ref = json.loads((ART0 / "e2_v2.json").read_text())
    t, v2 = ref["teacher"], ref["candidates"]["C3b|compact"]["ppl"]
    res = {"model": a.model_dir.name, "compute_dtype": str(dtype).replace("torch.", ""), "num_experts": cfg.num_experts,
           "base8": pp(slice(0, 8)), "all16": pp(slice(0, 16)),
           "by_domain": {d: pp([i for i, x in enumerate(doms) if x == d]) for d in ("en", "es", "code", "think", "en_extra")},
           "en_all10": pp([i for i, x in enumerate(doms) if x in ("en", "en_extra")]),
           "per_chunk_ppl": ppl["per_chunk_ppl"], "top1_next_token_acc_16": ppl["top1_next_token_acc"]}
    res["ratio_to_teacher"] = {"base8": round(res["base8"] / t["base8"], 3), "all16": round(res["all16"] / t["all16"], 3),
                               **{d: round(res["by_domain"][d] / t[d], 3) for d in ("en", "es", "code", "think", "en_extra")}}
    res["v2_reference"] = {"base8": v2["base8"], "all16": v2["all16"], **{d: v2[d] for d in ("en", "es", "code", "think", "en_extra")}}
    res["improve_vs_v2"] = {"base8": round(res["base8"] / v2["base8"], 3), "all16": round(res["all16"] / v2["all16"], 3)}
    res["gate_ppl_base8_max"] = round(t["base8"] * 2.5, 3)
    res["gate_ppl_pass"] = bool(res["base8"] <= res["gate_ppl_base8_max"])
    a.out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    E.log("RESULTADO", json.dumps({k: res[k] for k in ("base8", "all16", "by_domain", "ratio_to_teacher", "gate_ppl_pass")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
