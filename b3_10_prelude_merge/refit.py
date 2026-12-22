#!/usr/bin/env python3
"""Ajuste gratuito del alumno (sin gradientes): mínimos cuadrados con ridge, capa a capa, de las matrices que escriben en el residual.

Para cada capa del alumno (en orden, con las anteriores ya ajustadas) se busca la corrección de `o_proj` y `down_proj` que acerca su
estado al del profesor expresado en la base del alumno (Q^T x); al final se ajusta la matriz de salida. La regularización de cada matriz
se elige en bloques apartados e incluye «no tocar», así que no empeora allí. Calibración: filas del corpus de healing (nunca la evaluación).

    python refit.py fit  --teacher DIR --student DIR --plan W/plan.pt --data DIR --out DIR --chunks 96
    python refit.py eval --teacher DIR --students a=DIR,b=DIR --wiki FILE.raw --corpus DIR --out FILE.json
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lab  # noqa: E402
import materialize  # noqa: E402

ALPHAS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)


def keep_of(student: Path) -> np.ndarray:
    return np.array(json.loads((student / "keep_ids.json").read_text(encoding="utf-8")), dtype=np.int64)


def train_chunks(data: Path, n: int, offset: float = 0.0) -> np.ndarray:
    """n bloques de 512 repartidos por todo el corpus de healing (ids del vocabulario recortado)."""
    man = json.loads((data / "train_manifest.json").read_text(encoding="utf-8"))
    total = sum(s["rows"] for s in man["shards"])
    picks = [int((i + offset) * total / n) for i in range(n)]
    out, base = [], 0
    for s in man["shards"]:
        arr = None
        for r in picks:
            if base <= r < base + s["rows"]:
                arr = np.load(data / s["name"], mmap_mode="r") if arr is None else arr
                out.append(np.asarray(arr[r - base][:lab.CTX], dtype=np.int64))
        base += s["rows"]
    return np.stack(out)


class Acc:
    """Ecuaciones normales por partes: G = F^T F, B = F^T R, e = ||R||^2. El ajuste va en la GPU; la validación en la CPU (2 GB)."""

    def __init__(self, nf: int, no: int, dev: str):
        self.G = [torch.zeros(nf, nf, device=dev), torch.zeros(nf, nf)]
        self.B = [torch.zeros(nf, no, device=dev), torch.zeros(nf, no)]
        self.e = [0.0, 0.0]

    def add(self, F: torch.Tensor, R: torch.Tensor, val: bool):
        i = int(val)
        if val:
            F, R = F.cpu(), R.cpu()
        self.G[i].addmm_(F.T, F)
        self.B[i].addmm_(F.T, R)
        self.e[i] += float(R.double().pow(2).sum())

    def solve(self) -> tuple[torch.Tensor | None, dict]:
        """Devuelve (D [nf, no] o None si no tocar es lo mejor, informe). D corrige la matriz: W_nueva = W + D^T."""
        G, B = self.G[0], self.B[0]
        Gv, Bv, ev = self.G[1], self.B[1], self.e[1]
        scale = float(G.diagonal().mean()) + 1e-12
        best, pick, alpha = ev, None, None
        for a in ALPHAS:
            M = G.clone()
            M.diagonal().add_(a * scale)
            L, info = torch.linalg.cholesky_ex(M)
            del M
            if int(info) != 0:
                continue
            D = torch.cholesky_solve(B, L).cpu()
            del L
            err = ev - 2 * float((D.double() * Bv.double()).sum()) + float((D.double() * (Gv @ D).double()).sum())
            if math.isfinite(err) and err < best:
                best, pick, alpha = err, D.to(G.device), a
        return pick, {"alpha": alpha, "error_val_antes": ev, "error_val_despues": best, "reduccion": 1 - best / max(ev, 1e-30)}


def row_weights(target: torch.Tensor, mode: str) -> torch.Tensor:
    """1/||objetivo|| por token: las capas siguientes normalizan el estado (RMS), así que importa el error RELATIVO. Sin esto, los
    pocos tokens con activación masiva (norma ~1900 frente a una mediana de 4) se llevan el 92 % de la regresión."""
    if mode == "none":
        return torch.ones(target.shape[0], 1, device=target.device)
    return 1.0 / (target.norm(dim=1, keepdim=True) + 1e-6)


def state_errors(HS: torch.Tensor, ty: torch.Tensor) -> dict:
    """Error relativo por token: mediana (tokens normales) y media en los de activación masiva (norma > 10 x mediana)."""
    num = tot = 0.0
    rel, norms = [], []
    for c in range(HS.shape[0]):
        t = ty[c].float()
        e = (HS[c] - t).pow(2).sum(1)
        n2 = t.pow(2).sum(1)
        num += float(e.double().sum())
        tot += float(n2.double().sum())
        rel.append(e / (n2 + 1e-12))
        norms.append(n2.sqrt())
    rel, norms = torch.cat(rel), torch.cat(norms)
    big = norms > 10 * norms.median()
    return {"global": num / max(tot, 1e-30), "mediana_por_token": float(rel.median()), "media_en_masivos": float(rel[big].mean()) if bool(big.any()) else None,
            "tokens_masivos": int(big.sum())}


def fit(teacher: str, student: str, plan, data: Path, out: Path, chunks: int, device: str, val_every: int = 6, log=print,
        weight: str = "norm", layers: int = 0, ckpt_every: int = 4) -> dict:
    tc, st = lab.Teacher(teacher, device), lab.Teacher(student, device)
    info = json.loads((Path(student) / "materialize.json").read_text(encoding="utf-8"))
    keep = keep_of(Path(student))
    ids = train_chunks(data, chunks) if isinstance(data, Path) else data
    N, T = ids.shape
    val = [c % val_every == val_every - 1 for c in range(N)]
    Q = materialize.basis(plan, info["ops"].get("chan"), tc.d)
    Q = torch.eye(tc.d) if Q is None else Q
    Qd = Q.to(device)
    cs, css = lab.rope(T, tc.hd, tc.theta, device), lab.rope(T, st.hd, st.theta, device)
    HT = tc.rows("model.embed_tokens.weight", keep[ids]).reshape(N, T, tc.d).clone()
    HS = st.rows("model.embed_tokens.weight", ids).reshape(N, T, st.d).clone()
    kept = [l for l in range(tc.L) if l not in set(info["drop"])]
    assert len(kept) == st.L
    new: dict = {}
    report = {"chunks": N, "val": int(sum(val)), "capas": []}
    nt = 0

    out.mkdir(parents=True, exist_ok=True)
    ckpt = out / "_ckpt.pt"
    key = f"{student}|{chunks}|{weight}|{info['drop']}|{int(ids.sum())}"
    start = 0
    if ckpt.exists():
        d = torch.load(ckpt, weights_only=False)
        if d["key"] == key:
            start, nt, HT, HS, new, report = d["next"], d["nt"], d["HT"], d["HS"], d["new"], d["report"]
            log(f"[fit] reanudo en la capa {start + 1}")

    def advance(upto: int):
        nonlocal nt
        while nt < upto:
            w = tc.layer(nt)
            for c in range(N):
                HT[c] = lab.layer_forward(tc, w, HT[c].to(device), cs).cpu()
            nt += 1

    stop = min(layers or len(kept), len(kept))
    for s, l in list(enumerate(kept))[start:stop]:
        t0 = time.time()
        advance(l)
        wt = tc.layer(l)
        ta = torch.empty(N, T, st.d, dtype=torch.float16)     # estado del profesor tras la atención, en la base del alumno
        ty = torch.empty_like(ta)                             # y tras la capa completa
        for c in range(N):
            x = HT[c].to(device)
            pr: dict = {}
            y = lab.layer_forward(tc, wt, x, cs, pr)
            ta[c] = ((x + pr["z"] @ wt["o"].T) @ Qd).cpu()
            ty[c] = (y @ Qd).cpu()
            HT[c] = y.cpu()
        nt += 1
        del wt
        ws = st.layer(s)
        # atención
        Z = torch.empty(N, T, st.nh * st.hd, dtype=torch.float16)
        acc = Acc(st.nh * st.hd, st.d, device)
        for c in range(N):
            x = HS[c].to(device)
            _, z = lab.attention(st, ws, x, css)
            Z[c] = z.cpu()
            tgt = ta[c].to(device).float()
            rw = row_weights(tgt, weight)
            acc.add(z * rw, (tgt - x - z @ ws["o"].T) * rw, val[c])
        D, ra = acc.solve()
        if D is not None:
            ws["o"] = ws["o"] + D.T
        del acc, D
        for c in range(N):
            HS[c] = HS[c] + (Z[c].to(device).float() @ ws["o"].T).cpu()
        del Z
        # FFN
        acc = Acc(st.ffn, st.d, device)
        for c in range(N):
            x = HS[c].to(device)
            _, f = lab.ffn(st, ws, x)
            tgt = ty[c].to(device).float()
            rw = row_weights(tgt, weight)
            acc.add(f * rw, (tgt - x - f @ ws["down"].T) * rw, val[c])
        ws = {k: v.cpu() for k, v in ws.items()}          # hueco para la resolución de 9216 x 9216
        if device != "cpu":
            torch.cuda.empty_cache()
        D, rf = acc.solve()
        ws = {k: v.to(device) for k, v in ws.items()}
        if D is not None:
            ws["down"] = ws["down"] + D.T
        del acc, D
        if device != "cpu":
            torch.cuda.empty_cache()
        for c in range(N):
            x = HS[c].to(device)
            _, f = lab.ffn(st, ws, x)
            HS[c] = (x + f @ ws["down"].T).cpu()
        new[f"model.layers.{s}.self_attn.o_proj.weight"] = ws["o"].cpu()
        new[f"model.layers.{s}.mlp.down_proj.weight"] = ws["down"].cpu()
        err = state_errors(HS, ty)
        report["capas"].append({"capa": s, "capa_profesor": l, "attn": ra, "ffn": rf, "error_estado": err})
        masivos = "" if err["media_en_masivos"] is None else f", masivos {err['media_en_masivos']:.3f} (n={err['tokens_masivos']})"
        log(f"[fit] capa {s + 1}/{st.L} (profesor {l}) {time.time() - t0:.0f}s  attn -{100 * ra['reduccion']:.0f}%  ffn -{100 * rf['reduccion']:.0f}%  "
            f"error por token {err['mediana_por_token']:.4f}{masivos}")
        del ws, ta, ty
        if ckpt_every and (s + 1) % ckpt_every == 0 and s + 1 < stop:
            torch.save({"key": key, "next": s + 1, "nt": nt, "HT": HT, "HS": HS, "new": new, "report": report}, str(ckpt) + ".part")
            Path(str(ckpt) + ".part").replace(ckpt)
    if layers and layers < len(kept):
        (out / "refit_report_parcial.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
        return report
    advance(tc.L)
    # matriz de salida: γ_T·n(x_T) ≈ A · (γ_S·n(h_S)); A0 = diag(γ_T) Q es la que ya lleva el alumno
    gt, gs = tc.t("model.norm.weight"), st.t("model.norm.weight")
    A0 = gt[:, None] * Qd
    acc = Acc(st.d, tc.d, device)
    for c in range(N):
        m = lab.rms(HS[c].to(device), st.eps) * gs
        u = lab.rms(HT[c].to(device), tc.eps) * gt
        acc.add(m, u - m @ A0.T, val[c])
    D, rh = acc.solve()
    report["salida"] = rh
    if D is not None:
        A = A0 + D.T
        head = torch.empty(len(keep), st.d)
        kt = torch.from_numpy(np.minimum(keep, tc.vocab - 1))
        for r0, w in tc.head_chunks("lm_head.weight", 16384):
            sel = (kt >= r0) & (kt < r0 + w.shape[0])
            head[sel] = (w[(kt[sel] - r0).to(device)] @ A).cpu()
        new["lm_head.weight"] = head
    log(f"[fit] salida -{100 * rh['reduccion']:.0f}%")
    # escribir el alumno ajustado
    writer = materialize.ShardWriter(out)
    for name in st.st.keys():
        writer.add(name, new[name] if name in new else st.st.read(name))
    writer.close()
    for f in ("config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "materialize.json", "keep_ids.json"):
        if (Path(student) / f).exists():
            shutil.copy(Path(student) / f, out / f)
    (out / "refit_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    ckpt.unlink(missing_ok=True)
    return report


# ----------------------------------------------------------------------------------------------- evaluación
def eval_hidden(tc: lab.Teacher, ids: np.ndarray) -> torch.Tensor:
    return lab.final_hidden(tc, ids, [{"name": "m"}], None, log=lambda *_: None)[0]


def score(teacher: lab.Teacher, students: dict, ids: np.ndarray, keep: np.ndarray, device: str, log=print) -> dict:
    """KL(profesor restringido al vocabulario conservado ‖ alumno), SameTop y PPL de cada alumno sobre ids del vocabulario recortado."""
    ht = eval_hidden(teacher, keep[ids])
    log("[eval] profesor hecho")
    hs = {}
    for name, d in students.items():
        sm = lab.Teacher(d, device)
        hs[name] = (eval_hidden(sm, ids), torch.cat([w.cpu() for _, w in sm.head_chunks("lm_head.weight")]))
        log(f"[eval] alumno {name} hecho")
    if device != "cpu":
        torch.cuda.empty_cache()
    kt = torch.from_numpy(np.minimum(keep, teacher.vocab - 1))
    T = ids.shape[1]
    tgt = torch.from_numpy(ids[:, T // 2 + 1:T].reshape(-1)).to(device)
    n = len(tgt)
    names = ["profesor"] + list(students)
    logz = {m: torch.full((n,), -math.inf, dtype=torch.float64, device=device) for m in names}
    best = {m: torch.full((n,), -math.inf, device=device) for m in names}
    arg = {m: torch.zeros(n, dtype=torch.long, device=device) for m in names}
    ltgt = {m: torch.zeros(n, device=device) for m in names}
    B = 256

    def blocks():
        for r0, w in teacher.head_chunks("lm_head.weight", 8192):
            sel = (kt >= r0) & (kt < r0 + w.shape[0])
            if not bool(sel.any()):
                continue
            lo, cnt = int(sel.nonzero()[0]), int(sel.sum())
            yield lo, {"profesor": (ht, w[(kt[sel] - r0).to(device)]), **{m: (h, W[lo:lo + cnt].to(device)) for m, (h, W) in hs.items()}}

    for lo, blk in blocks():
        for m, (h, W) in blk.items():
            for s in range(0, n, B):
                lg = h[s:s + B].to(device) @ W.T
                logz[m][s:s + B] = torch.logaddexp(logz[m][s:s + B], torch.logsumexp(lg, 1).double())
                mx, am = lg.max(1)
                upd = mx > best[m][s:s + B]
                best[m][s:s + B] = torch.where(upd, mx, best[m][s:s + B])
                arg[m][s:s + B] = torch.where(upd, am + lo, arg[m][s:s + B])
                t = tgt[s:s + B] - lo
                inside = (t >= 0) & (t < W.shape[0])
                rows = torch.arange(len(t), device=device)[inside]
                ltgt[m][s + rows] = lg[rows, t[inside]]
    kl = {m: torch.zeros(n, dtype=torch.float64, device=device) for m in students}
    for lo, blk in blocks():
        for s in range(0, n, B):
            h, W = blk["profesor"]
            lpt = (h[s:s + B].to(device) @ W.T).double() - logz["profesor"][s:s + B, None]
            pt = lpt.exp()
            for m in students:
                h2, W2 = blk[m]
                lps = (h2[s:s + B].to(device) @ W2.T).double() - logz[m][s:s + B, None]
                kl[m][s:s + B] += (pt * (lpt - lps)).sum(1)
    per = T // 2 - 1
    res = {"posiciones": n, "profesor_ppl": float(math.exp((logz["profesor"] - ltgt["profesor"].double()).mean()))}
    for m in students:
        res[m] = {"kl": float(kl[m].mean()), "same_top_pct": float(100 * (arg[m] == arg["profesor"]).double().mean()),
                  "ppl": float(math.exp(min(700.0, float((logz[m] - ltgt[m].double()).mean())))),
                  "kl_por_bloque": [float(x) for x in kl[m].reshape(-1, per).mean(1)]}
    return res


def eval_sets(student: Path, wiki: Path, corpus: Path, wiki_n: int, per_lang: int) -> dict:
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(student / "tokenizer.json"))
    eos = tok.token_to_id("<eos>")
    w = tok.encode(wiki.read_text(encoding="utf-8"), add_special_tokens=False).ids
    sets = {"wiki_test": np.array(w[:wiki_n * lab.CTX], dtype=np.int64).reshape(wiki_n, lab.CTX)}
    parts = []
    for lang in lab.LANGS:
        ids: list[int] = []
        for e in tok.encode_batch(lab.read_docs(corpus / f"{lang}_eval.jsonl"), add_special_tokens=False):
            ids += e.ids + [eos]
        parts.append(lab.make_chunks(ids, per_lang))
    sets["multilingue"] = np.concatenate(parts)
    return sets


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fit", "eval"])
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--student")
    ap.add_argument("--students")
    ap.add_argument("--plan")
    ap.add_argument("--data")
    ap.add_argument("--out", required=True)
    ap.add_argument("--chunks", type=int, default=96)
    ap.add_argument("--weight", choices=["norm", "none"], default="norm")
    ap.add_argument("--layers", type=int, default=0, help="parar tras N capas del alumno (prueba)")
    ap.add_argument("--wiki")
    ap.add_argument("--wiki-chunks", type=int, default=64)
    ap.add_argument("--corpus")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    t0 = time.time()
    with torch.inference_mode():
        if a.cmd == "fit":
            fit(a.teacher, a.student, torch.load(a.plan, weights_only=False), Path(a.data), Path(a.out), a.chunks, a.device,
                weight=a.weight, layers=a.layers)
        else:
            students = dict(kv.split("=", 1) for kv in a.students.split(","))
            tc = lab.Teacher(a.teacher, a.device)
            first = Path(next(iter(students.values())))
            res = {}
            for name, ids in eval_sets(first, Path(a.wiki), Path(a.corpus), a.wiki_chunks, 3).items():
                res[name] = score(tc, students, ids, keep_of(first), a.device)
                print(name, json.dumps({m: {k: round(v, 4) for k, v in r.items() if k != "kl_por_bloque"} if isinstance(r, dict) else r
                                        for m, r in res[name].items()}), flush=True)
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8", newline="\n")
    print(f"[{a.cmd}] {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
