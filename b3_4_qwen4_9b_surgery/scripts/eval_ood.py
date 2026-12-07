#!/usr/bin/env python
"""PPL fuera de distribucion (24 chunks de artifacts/ood/) de varios checkpoints en el MISMO arnes fp32 capa a capa. 0 EUR, CPU.

  python eval_ood.py --models out/Qwen4-9B-v2-BF16 out/Qwen4-9B-v3-BF16 --out artifacts/eval_ood_v2_v3.json

Cada modelo se evalua en una pasada independiente (se libera la RAM entre ambos). Escribe sus salidas intermedias en artifacts/ood/_run/ (no toca los
diagnosticos versionados de v1/v2/v3). Criterio de sanidad fijado ANTES de medir: v3 es sano si su PPL media geometrica sobre los 24 chunks es menor que
la de v2 y ningun dominio empeora mas de un 5 %.
"""
from __future__ import annotations

import argparse
import gc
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
    ap.add_argument("--models", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, default=ART0 / "eval_ood.json")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    meta = json.loads((ART0 / "ood" / "ood_meta.json").read_text(encoding="utf-8"))
    doms = meta["domains"]
    ids_path = ART0 / "ood" / "ood_ids.npy"
    run_dir = ART0 / "ood" / "_run"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "eval_heldout_meta.json").write_text(json.dumps({"chunks": [{"domain": d} for d in doms]}), encoding="utf-8")
    res = {"split": {"chunks": len(doms), "domains": {d: doms.count(d) for d in dict.fromkeys(doms)}, "sha256": meta["sha256"], "dedup": meta["dedup"]}, "models": {}}
    for md in a.models:
        E.ART = run_dir                                    # run_ppl lee/escribe aqui
        ck = E.Ckpt(md)
        cfg = E.load_cfg(md)
        dtype = E.pick_dtype(ck, cfg, "auto")
        ctx = E.Ctx(ck, cfg, dtype, 0.0)
        ppl = E.run_ppl(ctx, argparse.Namespace(ids=ids_path))
        nll = torch.from_numpy(np.load(run_dir / "eval_nll_9b.npy"))

        def pp(idx):
            return round(math.exp(float(nll[idx].mean())), 3)
        r = {d: pp([i for i, x in enumerate(doms) if x == d]) for d in dict.fromkeys(doms)}
        r["all"] = pp(slice(0, len(doms)))                # exp(media de NLL) = media geometrica de PPL por token
        r["per_chunk"] = ppl["per_chunk_ppl"]
        r["dtype"] = str(dtype).replace("torch.", "")
        res["models"][md.name] = r
        E.log("OOD", md.name, json.dumps({k: v for k, v in r.items() if k != "per_chunk"}))
        del ctx, ck
        gc.collect()
    names = list(res["models"])
    if len(names) == 2:
        old, new = (res["models"][n] for n in names)
        res["v3_over_v2"] = {d: round(new[d] / old[d], 3) for d in list(dict.fromkeys(doms)) + ["all"]}
        worse = [d for d in dict.fromkeys(doms) if new[d] > 1.05 * old[d]]
        res["sane"] = bool(new["all"] < old["all"] and not worse)
        res["worse_domains"] = worse
    a.out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    E.log("RESULTADO OOD", json.dumps({k: res[k] for k in ("v3_over_v2", "sane", "worse_domains") if k in res}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
