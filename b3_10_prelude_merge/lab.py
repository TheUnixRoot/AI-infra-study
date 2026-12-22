#!/usr/bin/env python3
"""Arnés capa a capa de Exp002: estadísticas de fusión/poda sobre el profesor (S0.3) y KLD de variantes sin entrenar (S1).

El profesor no cabe en la GPU: se lee del safetensors una capa cada vez y el estado oculto de todas las muestras vive en RAM. Cada
operación de recorte se EMULA editando los pesos en el espacio original (equivalente exacto a quitar la unidad):
- neurona de FFN `b`: (fusión) down[:,A] += down[:,b]·c^T y down[:,b]=0; (poda) down[:,b]=0;
- cabeza Q `b`: (fusión) Wo[:,A] += Wo[:,b]·C^T y Wo[:,b]=0; (poda) Wo[:,b]=0;
- canales del residual: se proyectan TODOS los que escriben en él (embedding, o_proj, down) con P = QQ^T (PCA) o diag(máscara).

    python lab.py g0    --teacher DIR --work W                    # identidad sobre wiki.test: PPL frente a HF
    python lab.py stats --teacher DIR --work W                    # S0.3 + planes de recorte
    python lab.py s1    --teacher DIR --work W                    # KLD de las variantes
    python lab.py layers --teacher DIR --work W                   # KLD al saltar cada capa (brazo A)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import struct
import time
from pathlib import Path

os.environ.setdefault("USE_HUB_KERNELS", "NO")

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
LANGS = ("en", "es", "fr", "de", "zh", "code")
CTX = 512
F32 = torch.float32


# ----------------------------------------------------------------------------------------------- profesor
_DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}


class Reader:
    """safetensors por lecturas explícitas de rangos: en Windows, mapear 17 GB agota el fichero de paginación (error 1455)."""

    def __init__(self, path: Path):
        self.path = str(path)
        with open(self.path, "rb") as fh:
            (n,) = struct.unpack("<Q", fh.read(8))
            self.header = json.loads(fh.read(n))
        self.header.pop("__metadata__", None)
        self.start = 8 + n

    def keys(self):
        return list(self.header)

    def shape(self, name: str) -> tuple:
        return tuple(self.header[name]["shape"])

    def read(self, name: str, r0: int = 0, r1: int | None = None) -> torch.Tensor:
        """Filas [r0, r1) del tensor (todas si r1 es None)."""
        h = self.header[name]
        shape = h["shape"]
        dtype = _DTYPES[h["dtype"]]
        row = (h["data_offsets"][1] - h["data_offsets"][0]) // shape[0]
        r1 = shape[0] if r1 is None else r1
        buf = bytearray((r1 - r0) * row)
        with open(self.path, "rb", buffering=0) as fh:
            fh.seek(self.start + h["data_offsets"][0] + r0 * row)
            view, got = memoryview(buf), 0
            while got < len(buf):
                n = fh.readinto(view[got:])
                if not n:
                    raise OSError(f"lectura corta en {name}")
                got += n
        return torch.frombuffer(buf, dtype=dtype).reshape([r1 - r0] + list(shape[1:]))


class Shards:
    """Varios ficheros safetensors (model.safetensors.index.json) con la misma interfaz que Reader."""

    def __init__(self, folder: Path):
        wm = json.loads((folder / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
        readers = {f: Reader(folder / f) for f in sorted(set(wm.values()))}
        self.map = {k: readers[f] for k, f in wm.items()}

    def keys(self):
        return list(self.map)

    def shape(self, name: str) -> tuple:
        return self.map[name].shape(name)

    def read(self, name: str, r0: int = 0, r1: int | None = None) -> torch.Tensor:
        return self.map[name].read(name, r0, r1)


class Teacher:
    def __init__(self, path: str, device: str):
        p = Path(path)
        cfg = json.loads((p / "config.json").read_text(encoding="utf-8"))
        self.cfg = cfg
        self.st = Reader(p / "model.safetensors") if (p / "model.safetensors").exists() else Shards(p)
        self.device = device
        self.L = cfg["num_hidden_layers"]
        self.d = cfg["hidden_size"]
        self.nh = cfg["num_attention_heads"]
        self.nkv = cfg["num_key_value_heads"]
        self.hd = cfg.get("head_dim") or self.d // self.nh
        self.ffn = cfg["intermediate_size"]
        self.eps = cfg["rms_norm_eps"]
        self.theta = (cfg.get("rope_parameters") or {}).get("rope_theta") or cfg.get("rope_theta")
        self.vocab = self.st.shape("lm_head.weight")[0] if "lm_head.weight" in self.st.keys() else cfg["vocab_size"]

    def t(self, name: str) -> torch.Tensor:
        return self.st.read(name).to(self.device, F32)

    def layer(self, l: int) -> dict:
        pre = f"model.layers.{l}."
        names = dict(n1="input_layernorm", n2="post_attention_layernorm", q="self_attn.q_proj", k="self_attn.k_proj", v="self_attn.v_proj",
                     o="self_attn.o_proj", qn="self_attn.q_norm", kn="self_attn.k_norm", gate="mlp.gate_proj", up="mlp.up_proj", down="mlp.down_proj")
        return {k: self.t(pre + v + ".weight") for k, v in names.items()}

    def rows(self, name: str, ids: np.ndarray) -> torch.Tensor:
        uniq, inv = np.unique(ids, return_inverse=True)
        rows = torch.cat([self.st.read(name, int(i), int(i) + 1) for i in uniq]).to(F32)
        return rows[torch.from_numpy(inv.reshape(-1))]

    def head_chunks(self, name: str, step: int = 32768):
        n = self.st.shape(name)[0]
        for r in range(0, n, step):
            yield r, self.st.read(name, r, min(r + step, n)).to(self.device, F32)


# ----------------------------------------------------------------------------------------------- forward de Qwen3
def rms(x: torch.Tensor, eps: float) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


def rope(T: int, hd: int, theta: float, device: str):
    inv = 1.0 / (theta ** (torch.arange(0, hd, 2, device=device, dtype=F32) / hd))
    emb = torch.outer(torch.arange(T, device=device, dtype=F32), inv)
    emb = torch.cat([emb, emb], -1)
    return emb.cos()[None], emb.sin()[None]


def rot(x: torch.Tensor) -> torch.Tensor:
    a, b = x.chunk(2, -1)
    return torch.cat([-b, a], -1)


def attention(tc: Teacher, w: dict, x: torch.Tensor, cs) -> tuple[torch.Tensor, torch.Tensor]:
    """Devuelve (n1, z): la entrada normalizada y las salidas concatenadas de las cabezas (antes de o_proj)."""
    T = x.shape[0]
    cos, sin = cs
    n1 = rms(x, tc.eps)
    h = n1 * w["n1"]
    q = (h @ w["q"].T).view(T, tc.nh, tc.hd).transpose(0, 1)
    k = (h @ w["k"].T).view(T, tc.nkv, tc.hd).transpose(0, 1)
    v = (h @ w["v"].T).view(T, tc.nkv, tc.hd).transpose(0, 1)
    q = rms(q, tc.eps) * w["qn"]
    k = rms(k, tc.eps) * w["kn"]
    q = q * cos + rot(q) * sin
    k = k * cos + rot(k) * sin
    g = tc.nh // tc.nkv
    k = k.repeat_interleave(g, 0)
    v = v.repeat_interleave(g, 0)
    z = torch.nn.functional.scaled_dot_product_attention(q[None], k[None], v[None], is_causal=True)[0]
    return n1, z.transpose(0, 1).reshape(T, tc.nh * tc.hd)


def ffn(tc: Teacher, w: dict, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Devuelve (n2, f): la entrada normalizada y la activación de las neuronas (antes de down_proj)."""
    n2 = rms(x, tc.eps)
    h = n2 * w["n2"]
    return n2, torch.nn.functional.silu(h @ w["gate"].T) * (h @ w["up"].T)


def layer_forward(tc: Teacher, w: dict, x: torch.Tensor, cs, probe: dict | None = None) -> torch.Tensor:
    """x: [T, d] (una secuencia). `probe` recoge n1, z (salidas por cabeza), n2 y f (activación de las neuronas)."""
    n1, z = attention(tc, w, x, cs)
    x = x + z @ w["o"].T
    n2, f = ffn(tc, w, x)
    if probe is not None:
        probe.update(n1=n1, z=z, n2=n2, f=f)
    return x + f @ w["down"].T


# ----------------------------------------------------------------------------------------------- datos
def read_docs(path: Path) -> list[str]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(x) for x in fh]


def make_chunks(ids: list[int], n: int) -> np.ndarray:
    """n chunks de CTX tokens repartidos a lo largo de la secuencia (sin solaparse)."""
    total = len(ids) // CTX
    if total < n:
        raise SystemExit(f"solo hay {total} chunks, hacen falta {n}")
    pick = [int(i * total / n) for i in range(n)]
    return np.array([ids[c * CTX:(c + 1) * CTX] for c in pick], dtype=np.int64)


def corpus_chunks(tc_dir: str, corpus: Path, part: str, per_lang: int) -> tuple[np.ndarray, list[str]]:
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(Path(tc_dir) / "tokenizer.json"))
    eos = tok.token_to_id("<eos>")
    out, lab = [], []
    for lang in LANGS:
        ids: list[int] = []
        for enc in tok.encode_batch(read_docs(corpus / f"{lang}_{part}.jsonl"), add_special_tokens=False):
            ids += enc.ids + [eos]
        out.append(make_chunks(ids, per_lang))
        lab += [lang] * per_lang
    return np.concatenate(out), lab


def wiki_chunks(n: int) -> np.ndarray:
    ids = np.fromfile(ROOT / "infra/modal-train/data/prelude_hf_ids_wiki_test.int32", dtype=np.int32).astype(np.int64)
    return ids[:n * CTX].reshape(n, CTX)


# ----------------------------------------------------------------------------------------------- variantes
def project(mat: torch.Tensor, P, side: str) -> torch.Tensor:
    """P = ('mask', m) o ('basis', Q[d, k]); side='left' para pesos [d, in], 'right' para filas [n, d]."""
    kind, val = P
    val = val.to(mat.device)
    if kind == "mask":
        return mat * (val[:, None] if side == "left" else val[None, :])
    return val @ (val.T @ mat) if side == "left" else (mat @ val) @ val.T


def edit_layer(tc: Teacher, w: dict, l: int, var: dict, plan) -> dict:
    out = w
    if var.get("ffn"):
        r = plan["layers"][l]["ffn"][var["ffn"]]
        b = r["b"].to(tc.device)
        down = out["down"].clone()
        if "A" in r:                                                     # fusión: repartir en las compañeras
            A, C = r["A"].to(tc.device), r["C"].to(tc.device)
            src = out["down"][:, b]
            for i in range(0, len(b), 1024):                             # por partes: [M, k, d] entero no cabe en 2 GB
                add = src[:, i:i + 1024].T[:, None, :] * C[i:i + 1024, :, None]
                down.index_add_(1, A[i:i + 1024].reshape(-1), add.reshape(-1, tc.d).T)
        down[:, b] = 0
        out = dict(out, down=down)
    if var.get("head"):
        o = out["o"].clone()
        for r in plan["layers"][l]["head"][var["head"]]:
            bc = torch.arange(r["b"] * tc.hd, (r["b"] + 1) * tc.hd, device=tc.device)
            if "A" in r:
                ac = torch.cat([torch.arange(a * tc.hd, (a + 1) * tc.hd, device=tc.device) for a in r["A"]])
                o[:, ac] += out["o"][:, bc] @ r["C"].to(tc.device).T
            o[:, bc] = 0
        out = dict(out, o=o)
    if var.get("chan"):
        P = plan["chan"][var["chan"]]
        out = dict(out, o=project(out["o"], P, "left"), down=project(out["down"], P, "left"))
    return out


# ----------------------------------------------------------------------------------------------- estadísticas (S0.3)
def pick_removals(order: list[int], partners: list[list[int]], M: int, protect: set = frozenset()) -> list[int]:
    """Voraz por coste creciente: quitar `b` protege a su mejor compañera aún viva, para no eliminar las dos de una pareja gemela."""
    order = [b for b in order if b not in protect]
    removed, protected, out = set(), set(), []
    for b in order:
        if len(out) == M:
            return out
        if b in protected:
            continue
        p = next((a for a in partners[b] if a not in removed), None)
        if p is not None:
            protected.add(p)
        removed.add(b)
        out.append(b)
    out += [b for b in order if b not in removed][:M - len(out)]      # solo si casi todo quedó protegido (recortes enormes)
    return out


def ffn_plans(G: torch.Tensor, down_norm2: torch.Tensor, keep: int, k_multi: int = 8, protect: list | None = None) -> tuple[dict, dict]:
    """G = F^T F (ffn x ffn) en GPU. Devuelve planes {prune, merge1, mergek} y métricas de redundancia."""
    n = G.shape[0]
    M = n - keep
    d2 = G.diagonal().clamp_min(1e-20).clone()
    energy = d2 * down_norm2
    sd = d2.sqrt()

    def corr2_rows(rows: torch.Tensor, banned: torch.Tensor | None) -> torch.Tensor:
        c = (G[rows] / sd[rows, None] / sd[None, :]).pow(2)
        if banned is not None:
            c[:, banned] = -1.0
        c[torch.arange(len(rows), device=G.device), rows] = -1.0
        return c

    def solve(rows: torch.Tensor, A: torch.Tensor):
        k = A.shape[1]
        GAA = G[A[:, :, None], A[:, None, :]]
        GAb = G[A, rows[:, None]]
        scale = d2[A].mean(1)
        GAA = GAA + torch.eye(k, device=G.device)[None] * (1e-4 * scale)[:, None, None]
        C = torch.linalg.solve(GAA, GAb[:, :, None])[:, :, 0]
        rho = ((d2[rows] - (C * GAb).sum(1)) / d2[rows]).clamp(0.0, 1.0)
        return C, rho

    def topk_partners(rows: torch.Tensor, k: int, banned):
        parts = [corr2_rows(rows[i:i + 2048], banned).topk(k, 1).indices for i in range(0, len(rows), 2048)]
        return torch.cat(parts) if parts else rows.new_zeros((0, k))

    all_rows = torch.arange(n, device=G.device)
    plans, metrics = {}, {}
    guard = set(protect or ())                                   # neuronas que ni se eliminan ni reciben columnas de otras
    guard_t = torch.tensor(sorted(guard), dtype=torch.long, device=G.device)
    ranked = energy.argsort()
    prune_b = ranked[~torch.isin(ranked, guard_t)][:M]
    plans["prune"] = {"b": prune_b.cpu()}
    total_e = energy.sum()
    metrics["prune_energia_perdida"] = float(energy[prune_b].sum() / total_e)
    for name, k in (("merge1", 1), ("merge", min(k_multi, keep))):
        A0 = topk_partners(all_rows, k, None)
        rho0 = torch.cat([solve(all_rows[i:i + 2048], A0[i:i + 2048])[1] for i in range(0, n, 2048)])
        order = (rho0 * energy).argsort().cpu().tolist()                  # las que menos se perderían si se fusionan
        b = torch.tensor(pick_removals(order, A0.cpu().tolist(), M, guard), dtype=torch.long, device=G.device)
        A = topk_partners(b, k, torch.cat([b, guard_t]))                  # compañeras SOLO entre las conservadas y no protegidas
        C, rho = solve(b, A)
        plans[name] = {"b": b.cpu(), "A": A.cpu(), "C": C.cpu()}
        metrics[name + "_rho_mediana"] = float(rho.median()) if M else 0.0
        metrics[name + "_energia_perdida"] = float((rho * energy[b]).sum() / total_e)
    return plans, metrics


def head_plans(tc: Teacher, Z: list[torch.Tensor], o: torch.Tensor) -> tuple[dict, dict]:
    """Z[g] = z_g^T z_g (g*hd x g*hd) del grupo KV g. Quita UNA cabeza Q por grupo."""
    g = tc.nh // tc.nkv
    hd = tc.hd
    plans = {"prune": [], "merge": []}
    rhos, lost_p, lost_m, total = [], 0.0, 0.0, 0.0
    for gi, Zg in enumerate(Z):
        cand = []
        for b in range(g):
            head = gi * g + b
            ib = torch.arange(b * hd, (b + 1) * hd, device=Zg.device)
            ia = torch.cat([torch.arange(a * hd, (a + 1) * hd, device=Zg.device) for a in range(g) if a != b])
            Zaa, Zab, Zbb = Zg[ia][:, ia], Zg[ia][:, ib], Zg[ib][:, ib]
            ridge = 1e-4 * Zaa.diagonal().mean() + 1e-12
            C = torch.linalg.solve(Zaa + ridge * torch.eye(len(ia), device=Zg.device), Zab)
            Wb = o[:, head * hd:(head + 1) * hd]
            e = float(((Wb @ Zbb) * Wb).sum())
            err = max(float(((Wb @ (Zbb - Zab.T @ C)) * Wb).sum()), 0.0)
            cand.append(dict(b=head, A=[gi * g + a for a in range(g) if a != b], C=C.cpu(), e=e, err=err))
        total += sum(c["e"] for c in cand)
        p = min(cand, key=lambda c: c["e"])
        m = min(cand, key=lambda c: c["err"])
        plans["prune"].append({"b": p["b"]})
        plans["merge"].append({"b": m["b"], "A": m["A"], "C": m["C"]})
        lost_p += p["e"]
        lost_m += m["err"]
        rhos.append(min(m["err"] / max(m["e"], 1e-20), 1.0))
    return plans, {"merge_rho_mediana": float(np.median(rhos)), "prune_energia_perdida": lost_p / total, "merge_energia_perdida": lost_m / total}


def weight_cos(mat: torch.Tensor, seed: int = 0) -> dict:
    """Coseno máximo al vecino entre filas, frente a la misma estadística con filas gaussianas del mismo tamaño (descriptivo)."""
    def stat(m):
        m = torch.nn.functional.normalize(m, dim=1)
        out = []
        for i in range(0, m.shape[0], 2048):
            s = m[i:i + 2048] @ m.T
            s[torch.arange(s.shape[0], device=m.device), torch.arange(i, i + s.shape[0], device=m.device)] = -2.0
            out.append(s.max(1).values)
        return float(torch.cat(out).median())
    gen = torch.Generator().manual_seed(seed)
    rand = torch.randn(mat.shape, generator=gen).to(mat.device)
    return {"mediana_max_cos": stat(mat), "aleatorio": stat(rand)}


def run_stats(tc: Teacher, ids: np.ndarray, keep_ffn: int, keep_chan: int, work: Path, weight_layers=(), log=print,
              protect: dict | None = None) -> tuple[dict, dict]:
    N = ids.shape[0]
    T = ids.shape[1]
    cs = rope(T, tc.hd, tc.theta, tc.device)
    X = tc.rows("model.embed_tokens.weight", ids).reshape(N, T, tc.d).clone()
    S = torch.zeros(tc.d, tc.d, dtype=torch.float64)
    score_abs = torch.zeros(tc.d, dtype=torch.float64)
    raw_abs = X.abs().sum((0, 1)).double()
    emb_abs = raw_abs.clone()
    plan = {"layers": [], "chan": {}}
    report = {"layers": []}
    prev_delta = None
    g = tc.nh // tc.nkv
    for l in range(tc.L):
        t0 = time.time()
        w = tc.layer(l)
        F = torch.empty(N * T, tc.ffn)
        Sl = torch.zeros(tc.d, tc.d, device=tc.device)
        Z = [torch.zeros(g * tc.hd, g * tc.hd, device=tc.device) for _ in range(tc.nkv)]
        X_out = torch.empty_like(X)
        for c in range(N):
            x = X[c].to(tc.device)
            pr: dict = {}
            y = layer_forward(tc, w, x, cs, pr)
            X_out[c] = y.cpu()
            F[c * T:(c + 1) * T] = pr["f"].cpu()
            Sl += pr["n1"].T @ pr["n1"] + pr["n2"].T @ pr["n2"]
            score_abs += ((pr["n1"] * w["n1"]).abs().sum(0) + (pr["n2"] * w["n2"]).abs().sum(0)).double().cpu()
            zg = pr["z"].view(T, tc.nkv, g * tc.hd)
            for gi in range(tc.nkv):
                Z[gi] += zg[:, gi].T @ zg[:, gi]
        S += Sl.double().cpu()
        raw_abs += X_out.abs().sum((0, 1)).double()
        hp, hm = head_plans(tc, Z, w["o"])
        cosm = {}
        if l in weight_layers:
            cosm = {"gate": weight_cos(w["gate"]), "q_cabezas": weight_cos(w["q"].view(tc.nh, -1))}
        down_norm2 = w["down"].pow(2).sum(0)
        del w, Sl, Z
        torch.cuda.empty_cache() if tc.device != "cpu" else None
        G = torch.zeros(tc.ffn, tc.ffn, device=tc.device)
        for r in range(0, F.shape[0], 4096):
            fb = F[r:r + 4096].to(tc.device)
            G.addmm_(fb.T, fb)
        del F
        fp, fm = ffn_plans(G, down_norm2, keep_ffn, protect=(protect or {}).get(l))
        del G
        torch.cuda.empty_cache() if tc.device != "cpu" else None
        plan["layers"].append({"ffn": fp, "head": hp})
        delta = (X_out - X).reshape(-1)
        rec = {"layer": l, "ffn": fm, "head": hm, "delta_rel": float(delta.norm() / X.reshape(-1).norm()), "coseno_pesos": cosm}
        if prev_delta is not None:
            rec["cos_delta_previa"] = float(torch.dot(delta, prev_delta) / (delta.norm() * prev_delta.norm()))
        prev_delta = delta.clone()
        report["layers"].append(rec)
        X = X_out
        log(f"[stats] capa {l + 1}/{tc.L} {time.time() - t0:.1f}s  ffn rho={fm['merge_rho_mediana']:.3f}  cabeza rho={hm['merge_rho_mediana']:.3f}")
    # canales del residual: PCA (fusión) frente a máscara por puntuación (poda, blueprint b.1)
    evals, evecs = torch.linalg.eigh(S)
    order = evals.argsort(descending=True)
    Q = evecs[:, order[:keep_chan]].float()
    lm = torch.zeros(tc.d, dtype=torch.float64)
    for _, rows in tc.head_chunks("lm_head.weight"):
        lm += rows.double().pow(2).sum(0).cpu()
    gain = tc.t("model.norm.weight").double().cpu().abs()
    head = lm.sqrt() * gain
    n_tok = N * T
    act = (emb_abs + score_abs) / n_tok
    score = act / act.mean() + 0.25 * head / head.mean()
    massive = torch.topk(raw_abs, max(1, keep_chan // 256)).indices
    score[massive] = float("inf")
    mask = torch.zeros(tc.d)
    mask[torch.topk(score, keep_chan).indices] = 1.0
    plan["chan"] = {"prune": ("mask", mask), "merge": ("basis", Q)}
    diag = S.diagonal()
    report["chan"] = {"keep": keep_chan, "varianza_retenida_pca": float(evals[order[:keep_chan]].sum() / evals.sum()),
                      "varianza_retenida_mascara": float(diag[mask.bool()].sum() / diag.sum())}
    return plan, report


# ----------------------------------------------------------------------------------------------- evaluación (S1)
def final_hidden(tc: Teacher, ids: np.ndarray, variants: list[dict], plan, log=print) -> list[torch.Tensor]:
    """Estado oculto de la SEGUNDA MITAD de cada chunk (tras la norma final), por variante: [N*(T/2-1), d]."""
    N, T = ids.shape
    cs = rope(T, tc.hd, tc.theta, tc.device)
    emb = tc.rows("model.embed_tokens.weight", ids).reshape(N, T, tc.d)
    Hs = []
    for var in variants:
        if var.get("skip"):                    # idéntica al profesor hasta la capa saltada: se copia al llegar (la [0] es el profesor)
            assert not any(k in var for k in ("ffn", "head", "chan", "emb"))
            Hs.append(None)
            continue
        x = tc.rows("lm_head.weight", ids).reshape(N, T, tc.d) if var.get("emb") == "head" else emb
        if var.get("chan"):
            x = project(x.reshape(-1, tc.d).to(tc.device), plan["chan"][var["chan"]], "right").cpu().reshape(N, T, tc.d)
        Hs.append(x.clone())
    for l in range(tc.L):
        t0 = time.time()
        w = tc.layer(l)
        forks = [vi for vi, var in enumerate(variants) if var.get("skip", (None,))[0] == l]
        for vi in forks:
            Hs[vi] = Hs[0].clone()                                        # antes de aplicar la capa l al profesor
        for vi, var in enumerate(variants):
            if Hs[vi] is None or vi in forks or l in var.get("drop", ()):
                continue
            wv = edit_layer(tc, w, l, var, plan)
            for c in range(N):
                Hs[vi][c] = layer_forward(tc, wv, Hs[vi][c].to(tc.device), cs).cpu()
            del wv
        del w
        log(f"[fwd] capa {l + 1}/{tc.L} {time.time() - t0:.1f}s ({len(variants)} variantes)")
    norm = tc.t("model.norm.weight").cpu()
    first = T // 2
    return [(rms(H[:, first:T - 1], tc.eps) * norm).reshape(-1, tc.d) for H in Hs]


def score(tc: Teacher, hs: list[torch.Tensor], variants: list[dict], targets: np.ndarray, kept: np.ndarray | None, log=print) -> list[dict]:
    """hs[0] es el profesor. Dos pasadas sobre las cabezas de salida por bloques: (1) logZ, argmax y logit del objetivo; (2) KL."""
    dev = tc.device
    if dev != "cpu":
        torch.cuda.empty_cache()
    n = hs[0].shape[0]
    V = tc.vocab
    mask = torch.ones(V, dtype=torch.bool) if kept is None else torch.zeros(V, dtype=torch.bool)
    if kept is not None:
        mask[torch.from_numpy(kept[kept < V])] = True
    tgt = torch.from_numpy(targets).to(dev)
    heads = sorted({v.get("head_src", "head") for v in variants})
    names = {"head": "lm_head.weight", "emb": "model.embed_tokens.weight"}
    B = 256                                # posiciones por bloque: la 1050 tiene 2 GB y el KL va en doble precisión

    def blocks(src):
        yield from tc.head_chunks(names[src], 8192)

    m = len(variants)
    logz = torch.full((m, n), -math.inf, dtype=torch.float64, device=dev)
    logzk = logz.clone()
    best = torch.full((m, n), -math.inf, device=dev)
    arg = torch.zeros((m, n), dtype=torch.long, device=dev)
    ltgt = torch.zeros((m, n), device=dev)
    for src in heads:
        for r0, W in blocks(src):
            r1 = r0 + W.shape[0]
            mk = mask[r0:r1].to(dev)
            for vi, var in enumerate(variants):
                if var.get("head_src", "head") != src:
                    continue
                for s in range(0, n, B):
                    lg = hs[vi][s:s + B].to(dev) @ W.T
                    logz[vi, s:s + B] = torch.logaddexp(logz[vi, s:s + B], torch.logsumexp(lg, 1).double())
                    logzk[vi, s:s + B] = torch.logaddexp(logzk[vi, s:s + B], torch.logsumexp(lg.masked_fill(~mk[None], -math.inf), 1).double())
                    mx, am = lg.max(1)
                    upd = mx > best[vi, s:s + B]
                    best[vi, s:s + B] = torch.where(upd, mx, best[vi, s:s + B])
                    arg[vi, s:s + B] = torch.where(upd, am + r0, arg[vi, s:s + B])
                    t = tgt[s:s + B] - r0
                    inside = (t >= 0) & (t < W.shape[0])
                    rows = torch.arange(len(t), device=dev)[inside]
                    ltgt[vi, s + rows] = lg[rows, t[inside]]
    log("[score] pasada 1 hecha")
    kl = torch.zeros((m, n), dtype=torch.float64, device=dev)
    klk = torch.zeros((m, n), dtype=torch.float64, device=dev)
    mass = torch.zeros(n, dtype=torch.float64, device=dev)
    teacher_src = variants[0].get("head_src", "head")
    others = sorted(set(heads) - {teacher_src})
    Wt_iter = blocks(teacher_src)
    other_iters = {s: blocks(s) for s in others}
    for r0, W in Wt_iter:
        cur = {teacher_src: W}
        for s_ in others:
            cur[s_] = next(other_iters[s_])[1]
        mk = mask[r0:r0 + W.shape[0]].to(dev)
        for s in range(0, n, B):
            lt = (hs[0][s:s + B].to(dev) @ W.T).double()
            lpt = lt - logz[0, s:s + B, None]
            pt = lpt.exp()
            lptk = (lt - logzk[0, s:s + B, None]).masked_fill(~mk[None], -math.inf)
            ptk = lptk.exp()
            mass[s:s + B] += pt[:, mk].sum(1)
            for vi, var in enumerate(variants):
                ls = (hs[vi][s:s + B].to(dev) @ cur[var.get("head_src", "head")].T).double()
                kl[vi, s:s + B] += (pt * (lpt - (ls - logz[vi, s:s + B, None]))).sum(1)
                d = lptk - (ls - logzk[vi, s:s + B, None])
                klk[vi, s:s + B] += torch.where(mk[None], ptk * d, torch.zeros_like(d)).sum(1)
    log("[score] pasada 2 hecha")
    out = []
    for vi, var in enumerate(variants):
        nll = (logz[vi] - ltgt[vi].double()).cpu().numpy()
        out.append({"name": var["name"], "kl": kl[vi].cpu().numpy(), "kl_kept": klk[vi].cpu().numpy(), "nll": nll,
                    "same_top": (arg[vi] == arg[0]).cpu().numpy(), "teacher_mass_kept": mass.cpu().numpy()})
    return out


def summarize(res: list[dict], labels: list[str]) -> list[dict]:
    """labels = idioma de cada chunk; cada chunk aporta CTX/2-1 posiciones puntuadas."""
    per = len(res[0]["kl"]) // len(labels)
    lab = np.repeat(np.array(labels), per)
    out = []
    for r in res:
        row = {"name": r["name"]}
        for group in ["all"] + sorted(set(labels)):
            m = np.ones(len(lab), bool) if group == "all" else lab == group
            row[group] = {"kl": float(r["kl"][m].mean()), "kl_kept": float(r["kl_kept"][m].mean()), "same_top_pct": float(100 * r["same_top"][m].mean()),
                          "ppl": float(math.exp(r["nll"][m].mean())), "masa_profesor_en_vocab": float(r["teacher_mass_kept"][m].mean())}
        row["kl_por_chunk"] = [float(x) for x in r["kl"].reshape(len(labels), per).mean(1)]
        out.append(row)
    return out


def cached_hidden(tc: Teacher, ids: np.ndarray, variants: list[dict], plan, cache: Path) -> list[torch.Tensor]:
    """El forward es lo caro (~30 min en S1): se guarda antes de puntuar y se reutiliza si muestras, variantes y plan coinciden."""
    stamp = (cache.parent / "plan.pt")
    key = hashlib.sha256(ids.tobytes() + json.dumps(variants, sort_keys=True).encode()
                         + (str(stamp.stat().st_mtime_ns) if plan is not None else "").encode()).hexdigest()
    if cache.exists():
        d = torch.load(cache, weights_only=False)
        if d["key"] == key:
            print(f"[fwd] reutilizo {cache.name}")
            return d["hs"]
    hs = final_hidden(tc, ids, variants, plan)
    torch.save({"key": key, "hs": hs}, cache)
    return hs


def choose_layers(delta_kl: list[float], n: int, protect: int = 2, max_adjacent: int = 2) -> list[int]:
    """Quita las `n` capas de menor ΔKL individual, sin tocar las `protect` primeras y últimas ni más de `max_adjacent` seguidas."""
    L, out = len(delta_kl), set()
    for l in sorted(range(protect, L - protect), key=lambda i: (delta_kl[i], i)):
        if len(out) == n:
            break
        run, i = 1, l - 1
        while i in out:
            run, i = run + 1, i - 1
        i = l + 1
        while i in out:
            run, i = run + 1, i + 1
        if run <= max_adjacent:
            out.add(l)
    if len(out) < n:
        raise SystemExit(f"no se pueden quitar {n} capas con esas protecciones (salen {len(out)})")
    return sorted(out)


def s3_variants(work: Path, drop_a: int, drop_b: int) -> tuple[list[dict], dict]:
    d = json.loads((work / "s1_layers.json").read_text(encoding="utf-8"))
    by = {v["name"]: v["all"]["kl"] for v in d["variants"]}
    kl = [by[f"sin_capa_{l:02d}"] for l in range(len(by) - 1)]
    a, b = choose_layers(kl, drop_a), choose_layers(kl, drop_b)
    merge = {"ffn": "merge", "head": "merge", "chan": "merge"}
    prune = {"ffn": "prune", "head": "prune", "chan": "prune"}
    return ([{"name": "profesor"}, {"name": "A_fusion", **merge, "drop": a}, {"name": "B_fusion", **merge, "drop": b},
             {"name": "A_poda", **prune, "drop": a}, {"name": "B_poda", **prune, "drop": b},
             {"name": "solo_capas_A", "drop": a}, {"name": "solo_capas_B", "drop": b}], {"A": a, "B": b})


def verify_student(tc: Teacher, student: str, plan, ops: dict, drop: list[int], keep: np.ndarray, ids_new: np.ndarray, device: str) -> dict:
    """Misma secuencia (ids del vocabulario recortado) por la emulación sobre el profesor y por el alumno físico: comparar logits."""
    st = Teacher(student, device)
    var = {"name": "v", **ops, "drop": drop}
    emu = final_hidden(tc, keep[ids_new], [{"name": "profesor"}, var], plan)[1]
    phy = final_hidden(st, ids_new, [{"name": "profesor"}], None)[0]
    k = torch.from_numpy(keep)
    le, lp = [], []
    for (r0, w) in tc.head_chunks("lm_head.weight", 8192):
        sel = k[(k >= r0) & (k < r0 + w.shape[0])] - r0
        le.append((emu.to(tc.device) @ w[sel.to(tc.device)].T).cpu())
    for (_, w) in st.head_chunks("lm_head.weight", 8192):
        lp.append((phy.to(st.device) @ w.T).cpu())
    a, b = torch.cat(le, 1).float(), torch.cat(lp, 1).float()
    pa, pb = torch.log_softmax(a.double(), 1), torch.log_softmax(b.double(), 1)
    return {"posiciones": int(a.shape[0]), "vocab": int(a.shape[1]), "kl_emulacion_alumno": float((pa.exp() * (pa - pb)).sum(1).mean()),
            "top1_igual_pct": float(100 * (a.argmax(1) == b.argmax(1)).float().mean()), "max_dif_logit": float((a - b).abs().max()),
            "max_logit": float(a.abs().max())}


def targets_of(ids: np.ndarray) -> np.ndarray:
    T = ids.shape[1]
    return ids[:, T // 2 + 1:T].reshape(-1)


VARIANTS = [
    {"name": "profesor"},
    {"name": "ffn_poda", "ffn": "prune"}, {"name": "ffn_fusion1", "ffn": "merge1"}, {"name": "ffn_fusion8", "ffn": "merge"},
    {"name": "cabezas_poda", "head": "prune"}, {"name": "cabezas_fusion", "head": "merge"},
    {"name": "canales_poda", "chan": "prune"}, {"name": "canales_pca", "chan": "merge"},
    {"name": "todo_poda", "ffn": "prune", "head": "prune", "chan": "prune"},
    {"name": "todo_fusion", "ffn": "merge", "head": "merge", "chan": "merge"},
    {"name": "atar_cabeza_a_embedding", "head_src": "emb"}, {"name": "atar_embedding_a_cabeza", "emb": "head"},
]


def save_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8", newline="\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["g0", "stats", "s1", "layers", "s3", "verify"])
    ap.add_argument("--student")
    ap.add_argument("--drop-a", type=int, default=13)
    ap.add_argument("--drop-b", type=int, default=4)
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--corpus", default=str(ROOT / ".tmp/exp002/corpus"))
    ap.add_argument("--keep-ids", default=str(ROOT / ".tmp/exp002/vocab/keep_ids_98304.json"))
    ap.add_argument("--keep-ffn", type=int, default=9216)
    ap.add_argument("--keep-chan", type=int, default=3072)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    tc = Teacher(a.teacher, a.device)
    t0 = time.time()
    with torch.inference_mode():
        if a.cmd == "g0":
            ids = wiki_chunks(8)
            hs = cached_hidden(tc, ids, [{"name": "profesor"}], None, work / "hidden_g0.pt")
            r = score(tc, hs, [{"name": "profesor"}], targets_of(ids), None)[0]
            res = {"ppl": float(math.exp(r["nll"].mean())), "ppl_hf_s1a": 6.8532, "chunks": 8}
            res["dif_pct"] = 100 * abs(res["ppl"] / res["ppl_hf_s1a"] - 1)
            res["pasa"] = res["dif_pct"] <= 1.0
            save_json(work / "g0.json", res)
            print(json.dumps(res))
            return 0 if res["pasa"] else 1
        if a.cmd == "verify":
            info = json.loads((Path(a.student) / "materialize.json").read_text(encoding="utf-8"))
            keep = np.array(json.loads(Path(a.keep_ids).read_text(encoding="utf-8")), dtype=np.int64)
            keep = keep[:info["vocab"]]
            new_of = {int(o): n for n, o in enumerate(keep)}
            flat = [new_of[int(i)] for i in wiki_chunks(8).reshape(-1) if int(i) in new_of][:2 * CTX]
            res = verify_student(tc, a.student, torch.load(work / "plan.pt", weights_only=False), info["ops"], info["drop"], keep,
                                 np.array(flat, dtype=np.int64).reshape(2, CTX), a.device)
            res["pasa"] = res["top1_igual_pct"] >= 98.0 and res["kl_emulacion_alumno"] <= 0.005
            save_json(work / "verify_student.json", res)
            print(json.dumps(res))
            return 0 if res["pasa"] else 1
        if a.cmd == "stats":
            ids, lab = corpus_chunks(a.teacher, Path(a.corpus), "calib", 8)
            plan, report = run_stats(tc, ids, a.keep_ffn, a.keep_chan, work, weight_layers=(0, 7, 14, 21, 28, 35))
            torch.save(plan, work / "plan.pt")
            report["calibracion"] = {"chunks": len(lab), "tokens": int(ids.size), "keep_ffn": a.keep_ffn, "keep_chan": a.keep_chan}
            save_json(work / "s0_3_report.json", report)
        else:
            ids_l, lab = corpus_chunks(a.teacher, Path(a.corpus), "eval", 3)
            ids = np.concatenate([ids_l, wiki_chunks(6)])
            lab = lab + ["wiki"] * 6
            kept = np.array(json.loads(Path(a.keep_ids).read_text(encoding="utf-8")), dtype=np.int64)
            dropped = None
            if a.cmd == "s1":
                variants, out_name = VARIANTS, "s1_results.json"
            elif a.cmd == "s3":
                variants, dropped = s3_variants(work, a.drop_a, a.drop_b)
                out_name = "s3_results.json"
            else:
                sel = list(range(0, len(lab), 3))                          # 1 chunk por idioma y 2 de wiki
                ids, lab = ids[sel], [lab[i] for i in sel]
                variants = [{"name": "profesor"}] + [{"name": f"sin_capa_{l:02d}", "skip": (l,)} for l in range(tc.L)]
                out_name = "s1_layers.json"
            plan = torch.load(work / "plan.pt", weights_only=False) if a.cmd in ("s1", "s3") else None
            hs = cached_hidden(tc, ids, variants, plan, work / f"hidden_{a.cmd}.pt")
            res = score(tc, hs, variants, targets_of(ids), kept)
            save_json(work / out_name, {"chunks": len(lab), "labels": lab, "capas_quitadas": dropped, "variants": summarize(res, lab)})
            for row in summarize(res, lab):
                x = row["all"]
                print(f"{row['name']:28s} KL={x['kl']:.4f} SameTop={x['same_top_pct']:.1f}% PPL={x['ppl']:.2f} KL_vocabB={x['kl_kept']:.4f}")
    print(f"[{a.cmd}] {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
