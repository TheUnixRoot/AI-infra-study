#!/usr/bin/env python3
"""Barrido PLE (1a, cambio 1): extrae las tablas compactas de TODAS las (base, τ) en UN solo paso por la tabla PLE del 35B.

La tabla del 35B (128 shards, 41 GB) vive en HF y se lee por rangos. Hacerlo una vez por base serían ~200 GB; aquí:
  1. plan de cada (base, τ) con extract_ple_v2.build_plan (n-gramas del ple_corpus → fila teacher ganadora por slot),
     con el mismo router_cal y eval_holdout para todas (filas EXACTAS del teacher para el minimapa);
  2. unión de todas las filas necesarias y UNA pasada por los 128 shards a un directorio compartido (reanudable por shard);
  3. finalize de cada configuración: ple_compact_v2_b{B}_t{τ}_bf16.bin + minimapa + informe (llenado y pureza del ganador).

  python scripts/ple_sweep_extract.py --corpus data/ladder/ple_corpus.txt --calib-ids data/ladder/calib_ids.npy \
      --eval-ids data/ladder/eval_ids.npy [--bases 74000 250000 500000 1000000 1500000] [--taus 1 2 3]
  python scripts/ple_sweep_extract.py ... --plan-only          # solo planes + recuento de filas a descargar

Salidas en b3_4_qwen4_9b_surgery/.tmp/ (no versionado); resumen en artifacts/ple_sweep_extract.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parent / "b3_4_qwen4_9b_surgery" / "scripts"))
import extract_ple_v2 as P  # noqa: E402

GATES = json.loads((HERE / "gates.json").read_text(encoding="utf-8"))["gates"]["G-PLE"]["params"]


def configs(bases, taus):
    return [(int(b), int(t)) for b in bases for t in taus]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--calib-ids", type=Path, required=True)
    ap.add_argument("--eval-ids", type=Path, required=True)
    ap.add_argument("--bases", type=int, nargs="+", default=GATES["bases"])
    ap.add_argument("--taus", type=int, nargs="+", default=GATES["taus"])
    ap.add_argument("--shard-dir", type=Path, default=P.TMP / "ple_sweep_shards")
    ap.add_argument("--plan-only", action="store_true")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--chunk-mib", type=int, default=16)
    a = ap.parse_args()
    for f in (a.corpus, a.calib_ids, a.eval_ids):
        if not f.is_file():
            raise SystemExit(f"falta {f}")
    P.CORPUS_F, P.CALIB_F, P.EVAL_FILES = a.corpus.resolve(), a.calib_ids.resolve(), [a.eval_ids.resolve()]
    P.SHARD_DIR = a.shard_dir
    a.shard_dir.mkdir(parents=True, exist_ok=True)
    cfgs = configs(a.bases, a.taus)
    out = {"configs": [], "bases": a.bases, "taus": a.taus}
    plans = {}
    t0 = time.time()
    for b, t in cfgs:
        P.configure(b, t)
        plans[(b, t)] = P.build_plan()
        print(f"[plan] base={b} tau={t} filas_sel={int((plans[(b, t)]['sel'] >= 0).sum())} ({time.time() - t0:.0f}s)", flush=True)
    need = np.unique(np.concatenate([np.concatenate([p["sel"][p["sel"] >= 0], p["cal_orig"].ravel(), p["eval_orig"].ravel()])
                                     for p in plans.values()]))
    digest = hashlib.sha256(need.tobytes()).hexdigest()
    out["union_rows"] = int(need.size)
    out["union_gib"] = round(need.size * P.ROW_BYTES / 2**30, 2)
    print(f"[union] {need.size:,} filas ({out['union_gib']} GiB) de {P.N_SHARDS * P.SHARD_ROWS:,}", flush=True)
    if a.plan_only:
        (HERE / "artifacts" / "ple_sweep_plan.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
        return 0

    man_f = a.shard_dir / "need.json"
    if man_f.is_file() and json.loads(man_f.read_text())["digest"] != digest:
        raise SystemExit("las filas necesarias cambiaron (otro corpus/calib/eval): vacía el directorio de shards")
    man_f.write_text(json.dumps({"digest": digest, "rows": int(need.size)}))
    P.configure(a.bases[0], a.taus[0])
    table = P.shard_table()
    with P._KeepAwake():
        for k in range(P.N_SHARDS):
            fp = a.shard_dir / f"shard_{k:03d}.npz"
            if P._valid_shard_npz(fp):
                continue
            lo, hi = np.searchsorted(need, [k * P.SHARD_ROWS, (k + 1) * P.SHARD_ROWS])
            need_local = need[lo:hi] - k * P.SHARD_ROWS
            ts = time.time()
            fn, bb, ee = table[k]
            rows, vecs, retries = P.stream_shard(k, fn, bb, ee, need_local, a.chunk_mib * 2**20, workers=a.workers)
            assert rows.size == need_local.size
            tmp = fp.with_suffix(".npz.tmp")
            with open(tmp, "wb") as fh:
                np.savez(fh, rows=rows, vecs=vecs)
            tmp.replace(fp)
            print(f"[shard] {k + 1:3d}/{P.N_SHARDS} filas={rows.size:,} {time.time() - ts:.0f}s retries={retries} "
                  f"D: {P.free_gib():.1f} GiB", flush=True)
    for b, t in cfgs:
        P.configure(b, t)
        rep_f = P.TMP / f"ple_extract_report_v2{P.out_suffix()}.json"
        bin_f = P.TMP / f"ple_compact_v2{P.out_suffix()}_bf16.bin"
        if rep_f.is_file() and bin_f.is_file() and json.loads(rep_f.read_text())["compact_bytes"] == bin_f.stat().st_size:
            rep = json.loads(rep_f.read_text())          # reanudación: esta configuración ya se finalizó
        else:
            rep = P.finalize(plans[(b, t)])
        plan_rep = json.loads((P.CKPT / "plan_report.json").read_text())
        out["configs"].append({"base": b, "tau": t, **{k: plan_rep[k] for k in plan_rep if k != "corpus_tokens"},
                               "compact_bytes": rep["compact_bytes"], "rows_nonzero": rep["rows_nonzero"],
                               "corpus_tokens": plan_rep["corpus_tokens"],
                               "bin": f"ple_compact_v2{P.out_suffix()}_bf16.bin",
                               "minimap": f"ple_calib_minimap_v2{P.out_suffix()}.pt"})
        print(f"[final] base={b} tau={t} bytes={rep['compact_bytes']:,} llenos={plan_rep['slots_filled_pct_of_raw']}% "
              f"pureza={plan_rep['winner_purity_token_weighted']}", flush=True)
    (HERE / "artifacts" / "ple_sweep_extract.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
