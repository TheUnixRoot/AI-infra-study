#!/usr/bin/env python3
"""(1) Inyección de los picos del profesor en B y (2) hipótesis C: llegar a ~4 B sin tocar d_model = 4096. Todo emulado sobre el
profesor, sin entrenar y sin gasto.

    python smoke_c.py plan --teacher DIR --work W --out WC      # estadísticas FFN 12288->6144 con las neuronas de pico protegidas
    python smoke_c.py eval --teacher DIR --work W --plan-c WC/plan.pt --set s3|wiki --variants a,b,... --out F.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lab  # noqa: E402

PROTECT = {3: [4479], 19: [1866, 6714]}            # neuronas que escriben los picos
SINKS = {3: [299], 19: [1533, 3420]}               # capa (del profesor) tras la que nacen -> canales
DROP_B = [12, 13, 15, 16]
MERGE = {"ffn": "merge", "head": "merge", "chan": "merge"}


def variants_for(work: Path) -> dict:
    by = {v["name"]: v["all"]["kl"] for v in json.loads((work / "s1_layers.json").read_text(encoding="utf-8"))["variants"]}
    drop30 = lab.choose_layers([by[f"sin_capa_{l:02d}"] for l in range(len(by) - 1)], 6)
    c = {"ffn": "merge", "head": "merge", "plan": "c"}
    return {"profesor": {}, "B": {**MERGE, "drop": DROP_B}, "B_inyeccion_canal": {**MERGE, "drop": DROP_B, "inject": "canal"},
            "B_inyeccion_estado": {**MERGE, "drop": DROP_B, "inject": "estado"}, "C32": {**c, "drop": DROP_B}, "C30": {**c, "drop": drop30}}


def run(tc: lab.Teacher, ids: np.ndarray, variants: dict, plans: dict, log=print):
    """Recorre el modelo capa a capa con todas las variantes a la vez; inyecta y mide los picos. variants[0] debe ser el profesor."""
    names = list(variants)
    assert names[0] == "profesor"
    N, T = ids.shape
    cs = lab.rope(T, tc.hd, tc.theta, tc.device)
    emb = tc.rows("model.embed_tokens.weight", ids).reshape(N, T, tc.d)
    H = {}
    for n in names:
        v = variants[n]
        x = emb
        if v.get("chan"):
            x = lab.project(x.reshape(-1, tc.d).to(tc.device), plans[v.get("plan", "b")]["chan"][v["chan"]], "right").cpu().reshape(N, T, tc.d)
        H[n] = x.clone()
    sinks: dict = {}
    seen = torch.zeros(N, T, dtype=torch.bool)
    trace: dict = {n: {} for n in names}
    Q = plans["b"]["chan"]["merge"][1]
    for l in range(tc.L):
        t0 = time.time()
        w = tc.layer(l)
        for n in names:
            v = variants[n]
            if l in v.get("drop", ()):
                continue
            wv = w if n == "profesor" else lab.edit_layer(tc, w, l, v, plans[v.get("plan", "b")])
            for c in range(N):
                H[n][c] = lab.layer_forward(tc, wv, H[n][c].to(tc.device), cs).cpu()
            del wv
        del w
        if l in SINKS:                                            # los picos nuevos de esta capa se definen en el profesor
            norms = H["profesor"].norm(dim=2)
            big = (norms > 10 * norms.median()) & ~seen
            seen |= big
            sinks[l] = big
            for n in names:
                mode = variants[n].get("inject")
                if not mode:
                    continue
                delta = H["profesor"][big] - H[n][big]                  # [m, d]
                if mode == "canal":
                    # solo la dirección del pico, ya expresada en la base PCA del alumno: V = ortonormalizar(P e_c), P = Q Q^T
                    V, _ = torch.linalg.qr(Q @ Q.T[:, SINKS[l]])
                    add = (delta @ V) @ V.T
                else:                                                    # todo el estado, proyectado a la base: Q Q^T delta
                    add = (delta @ Q) @ Q.T
                rows = H[n][big] + add
                H[n][big] = rows
        for born, mask in sinks.items():                          # valor de cada pico en cada variante, en sus canales
            for n in names:
                tv = H["profesor"][mask][:, SINKS[born]]
                sv = H[n][mask][:, SINKS[born]]
                sign = torch.sign(tv)
                trace[n].setdefault(born, {})[l] = {"profesor_abs": float(tv.abs().mean()), "variante_con_signo": float((sv * sign).mean()),
                                                    "razon": float((sv * sign).sum() / tv.abs().sum()), "signo_igual_pct": float(100 * (sv * sign > 0).float().mean())}
        log(f"[fwd] capa {l + 1}/{tc.L} {time.time() - t0:.0f}s")
    norm = tc.t("model.norm.weight").cpu()
    first = T // 2
    hs = [(lab.rms(H[n][:, first:T - 1], tc.eps) * norm).reshape(-1, tc.d) for n in names]
    return hs, trace, {str(l): int(m.sum()) for l, m in sinks.items()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["plan", "eval"])
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--work", required=True, help="carpeta con plan.pt y s1_layers.json")
    ap.add_argument("--plan-c")
    ap.add_argument("--set", choices=["s3", "wiki"], default="s3")
    ap.add_argument("--variants", default="profesor,B,B_inyeccion_canal,B_inyeccion_estado,C32,C30")
    ap.add_argument("--corpus", default=str(lab.ROOT / ".tmp/exp002/corpus"))
    ap.add_argument("--vocab-dir", default=str(lab.ROOT / ".tmp/exp002/vocab"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    tc = lab.Teacher(a.teacher, a.device)
    work = Path(a.work)
    t0 = time.time()
    with torch.inference_mode():
        if a.cmd == "plan":
            ids, _ = lab.corpus_chunks(a.teacher, Path(a.corpus), "calib", 8)
            out = Path(a.out)
            out.mkdir(parents=True, exist_ok=True)
            plan, report = lab.run_stats(tc, ids, 6144, 3072, out, protect=PROTECT)
            torch.save(plan, out / "plan.pt")
            lab.save_json(out / "s0_3_report_c.json", report)
        else:
            if a.set == "s3":
                ids_l, lab_l = lab.corpus_chunks(a.teacher, Path(a.corpus), "eval", 3)
                ids, labels = np.concatenate([ids_l, lab.wiki_chunks(6)]), lab_l + ["wiki"] * 6
            else:
                ids, labels = lab.wiki_chunks(64), ["wiki"] * 64
            variants = variants_for(work)
            variants = {n: variants[n] for n in a.variants.split(",")}
            plans = {"b": torch.load(work / "plan.pt", weights_only=False), "c": torch.load(a.plan_c, weights_only=False)}
            hs, trace, nsinks = run(tc, ids, variants, plans)
            out = {"conjunto": a.set, "bloques": len(labels), "tokens_pico": nsinks, "variantes": {n: v for n, v in variants.items()}, "picos": trace, "medidas": {}}
            names = list(variants)
            for vocab in (98304, 65536):
                kept = np.array(json.loads((Path(a.vocab_dir) / f"keep_ids_{vocab}.json").read_text(encoding="utf-8")), dtype=np.int64)
                res = lab.score(tc, hs, [{"name": n} for n in names], lab.targets_of(ids), kept, log=lambda *_: None)
                for r in lab.summarize(res, labels):
                    out["medidas"].setdefault(r["name"], {})[str(vocab)] = {g: r[g] for g in ["all"] + sorted(set(labels))}
            lab.save_json(Path(a.out), out)
            for n in names:
                m = out["medidas"][n]
                print(f"{n:20s} KL={m['98304']['all']['kl']:.3f} PPL={m['98304']['all']['ppl']:.2f} SameTop={m['98304']['all']['same_top_pct']:.1f} "
                      f"KL_vocab98k={m['98304']['all']['kl_kept']:.3f} KL_vocab65k={m['65536']['all']['kl_kept']:.3f}")
    print(f"[{a.cmd}] {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
