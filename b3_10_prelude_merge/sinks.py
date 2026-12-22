#!/usr/bin/env python3
"""¿Qué son las activaciones masivas de prelude-base? Qué tokens las disparan, cuánto varían y qué pasa al tocarlas (profesor).

Predicción escrita antes de medir: si son un punto de referencia fijo (Sun et al., arXiv 2402.17762), aparecen en la posición inicial y en
delimitadores, valen casi siempre lo mismo, sustituirlas por su media no cambia la salida y ponerlas a cero la destroza. Si fueran
detectores de contenido, variarían según el token y sustituirlas por la media dañaría.

    python sinks.py --teacher DIR --data DIR --keep-ids F --out F.json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lab  # noqa: E402
import refit  # noqa: E402

LAYERS = (3, 19)          # capas tras las que aparecen (S0.3: cambio relativo del residual 30 y 1,4)


def main() -> int:
    from tokenizers import Tokenizer
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--keep-ids", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--chunks", type=int, default=12)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    tc = lab.Teacher(a.teacher, a.device)
    tok = Tokenizer.from_file(str(Path(a.teacher) / "tokenizer.json"))
    keep = np.array(json.loads(Path(a.keep_ids).read_text(encoding="utf-8")), dtype=np.int64)
    ids = keep[refit.train_chunks(Path(a.data), a.chunks, offset=0.5)]          # filas que el ajuste no usó
    N, T = ids.shape
    variants = ["base"] + [f"{kind}_capa{l}" for l in LAYERS for kind in ("cero", "media")]
    report: dict = {"chunks": N, "capas": {}}
    with torch.inference_mode():
        cs = lab.rope(T, tc.hd, tc.theta, tc.device)
        H = {"base": tc.rows("model.embed_tokens.weight", ids).reshape(N, T, tc.d).clone()}
        seen = torch.zeros(N, T, dtype=torch.bool)
        for l in range(tc.L):
            w = tc.layer(l)
            for name, X in H.items():
                for c in range(N):
                    X[c] = lab.layer_forward(tc, w, X[c].to(tc.device), cs).cpu()
            if l in LAYERS:
                X = H["base"]
                norms = X.norm(dim=2)
                big = (norms > 10 * norms.median()) & ~seen                      # nuevas en esta capa
                seen |= big
                vals = X[big]                                                    # [n, d]
                ch = torch.nonzero(vals.abs().mean(0) > 0.1 * vals.abs().mean(0).max()).reshape(-1)[:8]
                stats = [{"canal": int(c), "media": float(vals[:, c].mean()), "desv": float(vals[:, c].std()),
                          "min": float(vals[:, c].min()), "max": float(vals[:, c].max())} for c in ch]
                pos = [int(p) for _, p in big.nonzero().tolist()]
                texts = Counter(repr(tok.decode([int(ids[c, p])], skip_special_tokens=False)) for c, p in big.nonzero().tolist())
                all_texts = Counter(repr(tok.decode([int(i)], skip_special_tokens=False)) for i in ids.reshape(-1))
                top = [{"token": t, "veces_masivo": n, "veces_total": all_texts[t]} for t, n in texts.most_common(12)]
                report["capas"][str(l)] = {"tokens_masivos": int(big.sum()), "de": int(N * T), "en_posicion_0": sum(p == 0 for p in pos),
                                           "norma_masivos": float(norms[big].mean()), "norma_mediana": float(norms.median()),
                                           "canales": stats, "tokens": top}
                print(f"capa {l}:", json.dumps(report["capas"][str(l)], ensure_ascii=False), flush=True)
                mean = vals[:, ch].mean(0)
                for kind, value in (("cero", torch.zeros_like(mean)), ("media", mean)):
                    Y = X.clone()
                    rows = Y[big]
                    rows[:, ch] = value
                    Y[big] = rows
                    H[f"{kind}_capa{l}"] = Y
            print(f"[fwd] capa {l + 1}/{tc.L} ({len(H)} variantes)", flush=True)
        first = T // 2
        norm = tc.t("model.norm.weight").cpu()
        hs = [(lab.rms(H[v][:, first:T - 1], tc.eps) * norm).reshape(-1, tc.d) for v in variants]
        res = lab.score(tc, hs, [{"name": v} for v in variants], lab.targets_of(ids), None, log=lambda *_: None)
    import math
    report["intervencion"] = {r["name"]: {"kl": float(r["kl"].mean()), "same_top_pct": float(100 * r["same_top"].mean()),
                                          "ppl": float(math.exp(min(700.0, float(r["nll"].mean()))))} for r in res}
    print("intervencion:", json.dumps(report["intervencion"]))
    Path(a.out).write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
