#!/usr/bin/env python3
"""Held-out + OOD evaluation of a ternary student against the BF16 teacher (same harness for baseline and trained models).

  python klqat_eval.py --teacher-gguf <un-rotated F16.gguf> --student-gguf <rotated F16 .gguf> --data <data_dir> --out eval.json

`--student-gguf` may be the N3A-1 GPTQ F16 file (baseline) or the F16 produced by klqat_export.py (final): both have exact
{-d,0,+d} groups, so `load_student` recovers the same levels. Reports internal PPL (all scored tokens), reverse KL(s||t)
(the training objective at T=1) and forward KL(t||s) (the llama-perplexity KLD direction). These numbers come from THIS
PyTorch harness; the leak gate (F16 -> PQ2_0) is measured with llama-perplexity by the orchestrator, not here.
"""
from __future__ import annotations

import os

os.environ["USE_HUB_KERNELS"] = "NO"          # before torch/transformers (healing-run lesson)
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from klqat_paths import ensure_paths  # noqa: E402

HERE = ensure_paths()
import klqat_model as M  # noqa: E402


def _finish(acc: dict) -> dict:
    n = max(1, acc["n"])
    return {"tokens": acc["n"], "ppl": math.exp(acc["nll"] / n), "nll": acc["nll"] / n,
            "kl_s_t": acc["kl_s_t"] / n, "kl_t_s": acc["kl_t_s"] / n}


@torch.no_grad()
def eval_split(student: M.HybridLM, teacher: M.HybridLM | None, ids: torch.Tensor, batch: int = 4, chunk: int = 512,
               score_from: int = 1, domains: list[str] | None = None) -> dict:
    """ids [R, L] int64. Row = context window; target j (token j+1) is scored iff j >= score_from-1.
    teacher=None -> only the student's PPL (KL fields are 0)."""
    dev = next(student.parameters()).device
    was = student.training
    student.eval()
    tot = {"nll": 0.0, "kl_s_t": 0.0, "kl_t_s": 0.0, "n": 0}
    by_dom: dict[str, dict] = {}
    for r0 in range(0, ids.shape[0], batch):
        rows = ids[r0:r0 + batch].to(dev)
        x, y = rows[:, :-1], rows[:, 1:].clone()
        y[:, :max(0, score_from - 1)] = -100
        hs, Ws = student(x)
        if teacher is not None:
            ht, Wt = teacher(x)
        else:
            ht, Wt = hs, Ws
        H = hs.shape[-1]
        # per-row accumulation keeps the domain breakdown exact
        for i in range(rows.shape[0]):
            t = M.chunked_eval_terms(hs[i].reshape(-1, H), Ws, ht[i].reshape(-1, H), Wt, y[i].reshape(-1), chunk)
            for k in tot:
                tot[k] += t[k]
            if domains is not None:
                d = by_dom.setdefault(domains[r0 + i], {"nll": 0.0, "kl_s_t": 0.0, "kl_t_s": 0.0, "n": 0})
                for k in d:
                    d[k] += t[k]
    student.train(was)
    out = {"all": _finish(tot)}
    if by_dom:
        out["by_domain"] = {k: _finish(v) for k, v in sorted(by_dom.items())}
    return out


def load_split(data: Path, name: str) -> tuple[torch.Tensor, list[str] | None]:
    ids = torch.from_numpy(np.load(data / f"{name}_ids.npy").astype(np.int64))
    meta = data / f"{name}_meta.json"
    doms = json.loads(meta.read_text(encoding="utf-8")).get("domains") if meta.exists() else None
    return ids, doms


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--teacher-gguf", type=Path, required=True)
    ap.add_argument("--student-gguf", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--splits", default="heldout,ood")
    ap.add_argument("--ood-score-from", type=int, default=256, help="mimic llama-perplexity: score the 2nd half of each 512 window")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp32"])
    ap.add_argument("--grid", default=None, choices=[None, "bf16", "fp16"])
    ap.add_argument("--v-order", default="auto", choices=["auto", "tiled", "grouped"])
    ap.add_argument("--gdn-backend", default="auto", choices=["auto", "fla", "torch"])
    ap.add_argument("--no-teacher", action="store_true")
    a = ap.parse_args(argv)
    dtype = torch.bfloat16 if a.dtype == "bf16" else torch.float32
    grid = a.grid or ("bf16" if a.dtype == "bf16" else "fp16")
    backend = M.set_gdn_backend(a.gdn_backend)
    t0 = time.time()
    student, st = M.load_student(a.student_gguf, a.v_order, grid, dtype, a.device)
    teacher = None if a.no_teacher else M.load_teacher(a.teacher_gguf, a.v_order, dtype, a.device)
    res = {"student": a.student_gguf.name, "teacher": a.teacher_gguf.name, "gdn_backend": backend, "dtype": a.dtype,
           "grid": grid, "init_stats": st, "splits": {}}
    for sp in [s for s in a.splits.split(",") if s]:
        ids, doms = load_split(a.data, sp)
        sf = a.ood_score_from if sp == "ood" else 1
        res["splits"][sp] = eval_split(student, teacher, ids, a.batch, score_from=sf, domains=doms)
    res["seconds"] = round(time.time() - t0, 1)
    a.out.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: v["all"] for k, v in res["splits"].items()}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
