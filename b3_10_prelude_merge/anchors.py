#!/usr/bin/env python3
"""¿El ancla sirve para «volver al principio»? (profesor)

Predicción escrita antes de medir: si es un punto muerto y no una memoria, (1) cambiar la palabra de la posición 0 afecta a lo que se
predice 256-510 tokens después igual o MENOS que cambiar una palabra cualquiera del medio; (2) las anclas reciben mucha atención pero lo
que devuelven (||v||) es pequeño frente al resto; (3) en la capa 3 basta con el signo y una magnitud fija.

    python anchors.py --teacher DIR --data DIR --keep-ids F --out F.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lab  # noqa: E402
import refit  # noqa: E402

VARIANTS = ["base", "otra_palabra_pos0", "otra_palabra_pos100", "capa3_signo_y_magnitud_fija"]


def attention_probe(tc, w, x, cs, first: int):
    """Pesos de atención de las posiciones [first, T) y norma de los vectores de valor por posición (promedio sobre cabezas)."""
    T = x.shape[0]
    cos, sin = cs
    h = lab.rms(x, tc.eps) * w["n1"]
    q = (h @ w["q"].T).view(T, tc.nh, tc.hd).transpose(0, 1)
    k = (h @ w["k"].T).view(T, tc.nkv, tc.hd).transpose(0, 1)
    v = (h @ w["v"].T).view(T, tc.nkv, tc.hd)
    q = lab.rms(q, tc.eps) * w["qn"]
    k = lab.rms(k, tc.eps) * w["kn"]
    q = q * cos + lab.rot(q) * sin
    k = (k * cos + lab.rot(k) * sin).repeat_interleave(tc.nh // tc.nkv, 0)
    s = (q[:, first:] @ k.transpose(1, 2)) / math.sqrt(tc.hd)
    mask = torch.arange(T, device=x.device)[None, :] <= torch.arange(first, T, device=x.device)[:, None]
    att = torch.softmax(s.masked_fill(~mask[None], -math.inf), -1)
    return att.mean((0, 1)), v.norm(dim=2).mean(1)          # [T] masa media recibida, [T] ||v||


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--keep-ids", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--chunks", type=int, default=12)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    tc = lab.Teacher(a.teacher, a.device)
    keep = np.array(json.loads(Path(a.keep_ids).read_text(encoding="utf-8")), dtype=np.int64)
    ids = keep[refit.train_chunks(Path(a.data), a.chunks, offset=0.5)]
    N, T = ids.shape
    first = T // 2
    report: dict = {"chunks": N}
    with torch.inference_mode():
        cs = lab.rope(T, tc.hd, tc.theta, tc.device)
        H = {}
        for name in VARIANTS:
            mod = ids.copy()
            if name.startswith("otra_palabra"):
                p = 0 if name.endswith("pos0") else 100
                mod[:, p] = np.roll(ids[:, p], 1)                      # la palabra de esa posición en OTRO bloque
            H[name] = tc.rows("model.embed_tokens.weight", mod).reshape(N, T, tc.d).clone()
        anchors = torch.zeros(N, T, dtype=torch.bool)
        anchors[:, 0] = True
        layers = []
        for l in range(tc.L):
            w = tc.layer(l)
            mass = {"pos0": 0.0, "otras_anclas": 0.0}
            vn_a, vn_o, n_other = [], [], 0
            for c in range(N):
                att, vnorm = attention_probe(tc, w, H["base"][c].to(tc.device), cs, first)
                att, vnorm = att.cpu(), vnorm.cpu()
                others = anchors[c].clone()
                others[0] = False
                mass["pos0"] += float(att[0]) / N
                mass["otras_anclas"] += float(att[others].sum()) / N
                vn_a.append(vnorm[anchors[c]])
                vn_o.append(vnorm[~anchors[c]])
                n_other += int(others.sum())
            layers.append({"capa": l, "atencion_pos0": mass["pos0"], "atencion_otras_anclas": mass["otras_anclas"],
                           "tokens_otras_anclas_por_bloque": n_other / N,
                           "v_anclas_sobre_v_resto": float(torch.cat(vn_a).median() / torch.cat(vn_o).median())})
            for name, X in H.items():
                for c in range(N):
                    X[c] = lab.layer_forward(tc, w, X[c].to(tc.device), cs).cpu()
            if l == 3:
                norms = H["base"].norm(dim=2)
                big = norms > 10 * norms.median()
                anchors |= big
                vals = H["base"][big][:, 299]
                pos = big.nonzero()[:, 1]
                report["capa3_canal299"] = {
                    "pos0": {"n": int((pos == 0).sum()), "positivos": int((vals[pos == 0] > 0).sum()), "media_abs": float(vals[pos == 0].abs().mean()),
                             "desv_abs": float(vals[pos == 0].abs().std())},
                    "resto": {"n": int((pos != 0).sum()), "positivos": int((vals[pos != 0] > 0).sum()), "media_abs": float(vals[pos != 0].abs().mean()),
                              "desv_abs": float(vals[pos != 0].abs().std())}}
                mag = float(vals.abs().mean())
                Y = H["capa3_signo_y_magnitud_fija"]
                rows = Y[big]
                rows[:, 299] = torch.sign(rows[:, 299]) * mag
                Y[big] = rows
            if l == 19:
                norms = H["base"].norm(dim=2)
                anchors |= norms > 10 * norms.median()
            print(f"[fwd] capa {l + 1}/{tc.L}", flush=True)
        norm = tc.t("model.norm.weight").cpu()
        hs = [(lab.rms(H[v][:, first:T - 1], tc.eps) * norm).reshape(-1, tc.d) for v in VARIANTS]
        res = lab.score(tc, hs, [{"name": v} for v in VARIANTS], lab.targets_of(ids), None, log=lambda *_: None)
    report["capas"] = layers
    report["intervencion"] = {r["name"]: {"kl": float(r["kl"].mean()), "same_top_pct": float(100 * r["same_top"].mean())} for r in res}
    print("capa3:", json.dumps(report["capa3_canal299"]))
    print("intervencion:", json.dumps(report["intervencion"]))
    for x in layers:
        print("L{capa:02d} att_pos0={atencion_pos0:.3f} att_otras={atencion_otras_anclas:.3f} (n={tokens_otras_anclas_por_bloque:.1f}) v_ancla/v={v_anclas_sobre_v_resto:.2f}".format(**x))
    Path(a.out).write_text(json.dumps(report, indent=1), encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
