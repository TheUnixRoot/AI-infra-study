#!/usr/bin/env python3
"""Calibracion de expertos (criterio REAP y alternativas) + poda estructural 128 -> K de Gemma 4 26B-A4B. 0 EUR en local (modelo dummy); en la H100 es el mismo codigo.

    python calibrate_and_prune_gemma4_moe.py calibrate --model-dir CKPT --tokens rows.npy --out expert_stats.json [--micro-rows 4] [--max-tokens N] [--device cuda]
    python calibrate_and_prune_gemma4_moe.py plan      --stats expert_stats.json --target-experts 64 [--criterion reap|count|mass] --out pruning_plan.json
    python calibrate_and_prune_gemma4_moe.py prune     --model-dir CKPT --plan pruning_plan.json --out OUT [--text-only] [--shard-gib 4]
    python calibrate_and_prune_gemma4_moe.py all       --model-dir CKPT --tokens rows.npy --target-experts 64 --out OUT [--text-only]

Estadisticas por capa y experto, sobre los tokens de calibracion y con el modelo SIN podar (las capas posteriores ven los estados ocultos del modelo original):
  count  = veces que el router lo coloca en el top-k;
  mass   = suma de los pesos con los que contribuye (top-k renormalizado x per_expert_scale);
  reap   = media, sobre los tokens que lo eligen, de  peso * ||salida del experto||_2   (REAP: activacion ponderada por la masa del router);
  prob   = suma de la probabilidad softmax sobre los 128 (solo informativa: el DESIGN pide no decidir con masa softmax).
La poda indexa la dimension 0 de `experts.gate_up_proj`, `experts.down_proj`, `router.proj.weight` y `router.per_expert_scale` con el MISMO vector de indices por capa; `router.scale`
no se toca. No se reescala nada: el router renormaliza el top-k entre los elegidos, asi que el denominador del softmax (la masa de los expertos podados) se cancela
(verificado numericamente en verify_offline.py contra el modelo original con los expertos podados enmascarados).
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import sys
import types
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from moe_common import AUX_FILES, EXPERT_RX, LANG, is_non_text, load_text_causal_lm, read_config, shard_files, to_text_name  # noqa: E402

CRITERIA = ("reap", "count", "mass")


# ------------------------------------------------------------------------------------------------------------------------------ calibracion
class ExpertRecorder:
    """Instala, en cada capa MoE de un `Gemma4ForCausalLM`, un hook en el router y una copia EXACTA (mismas operaciones) del forward de los expertos que acumula estadisticas."""

    def __init__(self, model):
        self.layers = [(i, l) for i, l in enumerate(model.model.layers) if getattr(l, "enable_moe_block", False)]
        if not self.layers:
            raise ValueError("el modelo no tiene capas con bloque MoE")
        self.E = int(self.layers[0][1].experts.num_experts)
        z = lambda dt: torch.zeros(self.E, dtype=dt)  # noqa: E731
        self.stats = {i: {"count": z(torch.float64), "mass": z(torch.float64), "act": z(torch.float64), "prob": z(torch.float64), "tokens": 0} for i, _ in self.layers}
        self.handles = []
        self._orig = {}

    def install(self):
        for i, layer in self.layers:
            st = self.stats[i]

            def hook(_m, _inp, out, st=st):
                probs = out[0]
                st["prob"] += probs.detach().float().sum(0).cpu().double()
                st["tokens"] += int(probs.shape[0])

            self.handles.append(layer.router.register_forward_hook(hook))
            self._orig[i] = layer.experts.__dict__.get("forward")
            layer.experts.forward = types.MethodType(self._make_forward(st), layer.experts)
        return self

    def remove(self):
        for h in self.handles:
            h.remove()
        for i, layer in self.layers:
            if self._orig.get(i) is None:
                layer.experts.__dict__.pop("forward", None)
            else:
                layer.experts.forward = self._orig[i]

    @staticmethod
    def _make_forward(st):
        def forward(self, hidden_states, top_k_index, top_k_weights):
            final = torch.zeros_like(hidden_states)
            with torch.no_grad():
                mask = torch.nn.functional.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
                hit = torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero()
            for e in hit:
                e = e[0]
                if e == self.num_experts:
                    continue
                pos, tok = torch.where(mask[e])
                cur = hidden_states[tok]
                gate, up = torch.nn.functional.linear(cur, self.gate_up_proj[e]).chunk(2, dim=-1)
                out = torch.nn.functional.linear(self.act_fn(gate) * up, self.down_proj[e])
                w = top_k_weights[tok, pos, None]
                weighted = out * w
                final.index_add_(0, tok, weighted.to(final.dtype))
                ei = int(e)
                st["count"][ei] += int(tok.numel())
                st["mass"][ei] += float(w.float().sum())
                st["act"][ei] += float((w.float()[:, 0] * out.float().norm(dim=-1)).sum())
            return final
        return forward

    def result(self) -> dict:
        layers = {}
        for i, st in self.stats.items():
            cnt = st["count"].clamp(min=1)
            layers[str(i)] = {"count": [int(x) for x in st["count"].tolist()], "mass": st["mass"].tolist(), "reap": (st["act"] / cnt).tolist(),
                              "prob": st["prob"].tolist(), "tokens": int(st["tokens"])}
        return {"num_experts": self.E, "top_k": int(self.layers[0][1].router.config.top_k_experts), "layers": layers}


@torch.no_grad()
def calibrate(model, rows: np.ndarray, micro_rows: int, device: str, max_tokens: int | None = None) -> dict:
    """Pasa las filas de calibracion (int [N, ctx]) por el modelo SIN podar y devuelve las estadisticas por capa."""
    vocab = model.config.vocab_size
    if rows.ndim != 2 or rows.min() < 0 or rows.max() >= vocab:
        raise ValueError(f"filas de calibracion invalidas: forma {rows.shape}, ids en [{rows.min()}, {rows.max()}], vocab {vocab}")
    rec = ExpertRecorder(model).install()
    done = 0
    try:
        for s in range(0, rows.shape[0], micro_rows):
            ids = torch.from_numpy(rows[s:s + micro_rows]).long().to(device)
            model.model(input_ids=ids)                              # solo el tronco (sin logits de 262k)
            done += int(ids.numel())
            if max_tokens and done >= max_tokens:
                break
    finally:
        rec.remove()
    out = rec.result()
    out["tokens_processed"] = done
    return out


# ------------------------------------------------------------------------------------------------------------------------------ plan
def select_experts(layer: dict, criterion: str, k: int) -> tuple[list[int], list[int]]:
    """(conservados ordenados, podados ordenados). Puntuacion alta = se conserva; empates por indice menor (determinista)."""
    if criterion not in CRITERIA:
        raise ValueError(f"criterio {criterion!r} desconocido; opciones {CRITERIA}")
    score = np.asarray(layer[criterion], dtype=np.float64)
    if not np.isfinite(score).all():
        raise ValueError("puntuaciones no finitas")
    if not 0 < k <= len(score):
        raise ValueError(f"target-experts {k} fuera de (0, {len(score)}]")
    order = sorted(range(len(score)), key=lambda e: (-score[e], e))
    keep = sorted(order[:k])
    drop = sorted(order[k:])
    return keep, drop


def make_plan(stats: dict, k: int, criterion: str = "reap", top_k: int | None = None) -> dict:
    E = stats["num_experts"]
    top_k = top_k if top_k is not None else stats.get("top_k")          # el minimo de expertos es top_k_experts (8 en el 26B)
    if top_k is not None and top_k > k:
        raise ValueError(f"top_k_experts={top_k} > target-experts={k}")
    layers = {}
    for li, st in stats["layers"].items():
        keep, drop = select_experts(st, criterion, k)
        layers[li] = {"keep": keep, "drop": drop, "never_selected": [e for e in range(E) if st["count"][e] == 0], "tokens": st["tokens"],
                      "kept_count_share": round(sum(st["count"][e] for e in keep) / max(1, sum(st["count"])), 4)}
    plan = {"criterion": criterion, "from_experts": E, "target_experts": k, "layers": layers,
            "stats_sha256": hashlib.sha256(json.dumps(stats, sort_keys=True).encode()).hexdigest(), "tokens_processed": stats.get("tokens_processed")}
    return plan


# ------------------------------------------------------------------------------------------------------------------------------ poda en streaming
class ShardWriter:
    def __init__(self, out: Path, max_bytes: int):
        self.out, self.max, self.buf, self.size, self.parts, self.map = Path(out), max_bytes, {}, 0, [], {}

    def add(self, name: str, t: torch.Tensor):
        t = t.contiguous()
        self.buf[name] = t
        self.size += t.numel() * t.element_size()
        if self.size >= self.max:
            self.flush()

    def flush(self):
        if not self.buf:
            return
        from safetensors.torch import save_file
        tmp = f"part-{len(self.parts):05d}.safetensors"
        save_file(self.buf, str(self.out / tmp), metadata={"format": "pt"})
        for n in self.buf:
            self.map[n] = tmp
        self.parts.append(tmp)
        self.buf, self.size = {}, 0

    def close(self):
        self.flush()
        n = len(self.parts)
        final = {}
        for i, tmp in enumerate(self.parts):
            nm = "model.safetensors" if n == 1 else f"model-{i + 1:05d}-of-{n:05d}.safetensors"
            (self.out / tmp).replace(self.out / nm)
            final[tmp] = nm
        if n > 1:
            idx = {"metadata": {}, "weight_map": {k: final[v] for k, v in self.map.items()}}
            (self.out / "model.safetensors.index.json").write_text(json.dumps(idx, indent=1) + "\n", encoding="utf-8", newline="\n")
        return sorted(final.values())


def prune_checkpoint(src: Path, plan: dict, out: Path, text_only: bool = False, shard_gib: float = 4.0) -> dict:
    """Escribe el checkpoint podado (BF16, un tensor cada vez) y `pruning_report.json`. Con `text_only` se descartan vision/audio y el layout pasa a `Gemma4ForCausalLM`."""
    from safetensors import safe_open
    src, out = Path(src), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cfg, tc = read_config(src)
    E, K = int(tc["num_experts"]), int(plan["target_experts"])
    if E != plan["from_experts"]:
        raise ValueError(f"el plan es para {plan['from_experts']} expertos y el checkpoint tiene {E}")
    if int(tc["top_k_experts"]) > K:
        raise ValueError("top_k_experts > target-experts")
    keep = {int(l): torch.tensor(v["keep"], dtype=torch.long) for l, v in plan["layers"].items()}
    w = ShardWriter(out, int(shard_gib * 2 ** 30))
    before = after = dropped_nontext = 0
    touched = {}
    for shard in shard_files(src):
        with safe_open(str(shard), framework="pt") as f:
            for name in f.keys():
                t = f.get_tensor(name)
                if text_only and is_non_text(name):
                    dropped_nontext += t.numel()
                    continue
                before += t.numel()
                m = EXPERT_RX.match(name)
                if m:
                    li = int(m.group("layer"))
                    if li not in keep:
                        raise KeyError(f"capa {li} sin entrada en el plan")
                    if t.shape[0] != E:
                        raise ValueError(f"{name}: dim0 {t.shape[0]} != num_experts {E}")
                    t = t.index_select(0, keep[li]).contiguous()
                    touched.setdefault(li, []).append(m.group("what"))
                after += t.numel()
                w.add(to_text_name(name) if text_only else name, t)
    files = w.close()
    bad = {l: v for l, v in touched.items() if sorted(v) != sorted(["experts.gate_up_proj", "experts.down_proj", "router.proj.weight", "router.per_expert_scale"])}
    if bad or sorted(touched) != sorted(keep):
        raise RuntimeError(f"tensores de expertos/router incompletos por capa: {bad} (capas tocadas {sorted(touched)}, en el plan {sorted(keep)})")
    tc2 = dict(tc)
    tc2["num_experts"] = K
    if text_only:
        cfg2 = dict(tc2)
        cfg2["architectures"] = ["Gemma4ForCausalLM"]
        cfg2.setdefault("model_type", "gemma4_text")
        cfg2.setdefault("tie_word_embeddings", cfg.get("tie_word_embeddings", True))
    else:
        cfg2 = dict(cfg)
        cfg2["text_config"] = tc2
    (out / "config.json").write_text(json.dumps(cfg2, indent=1) + "\n", encoding="utf-8", newline="\n")
    for n in AUX_FILES:
        if (src / n).exists():
            (out / n).write_bytes((src / n).read_bytes())
    per_index = (before - after) // (E - K) if E != K else 0
    rep = {"from_experts": E, "to_experts": K, "criterion": plan["criterion"], "text_only": text_only, "params_before": before, "params_after": after,
           "params_removed": before - after, "params_per_expert_index_all_layers": per_index, "non_text_params_dropped": dropped_nontext, "shards": files,
           "layers_pruned": len(keep), "stats_sha256": plan.get("stats_sha256"),
           "checks": {"all_layers_have_the_4_tensors": True, "removed_params_divisible_by_dropped_experts": (before - after) % (E - K) == 0 if E != K else True}}
    (out / "pruning_report.json").write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8", newline="\n")
    return rep


# ------------------------------------------------------------------------------------------------------------------------------ evaluacion de un plan SIN escribir el modelo podado
def _masked_router_forward(drop: torch.Tensor):
    def forward(self, hs):
        h = self.norm(hs) * self.scale * self.scalar_root_size
        sc = self.proj(h)
        sc[:, drop.to(sc.device)] = float("-inf")
        probs = torch.nn.functional.softmax(sc, dim=-1, dtype=torch.float32)
        w, idx = torch.topk(probs, k=self.config.top_k_experts, dim=-1)
        w = w / w.sum(-1, keepdim=True)
        return probs, w * self.per_expert_scale[idx], idx
    return forward


@torch.no_grad()
def mask_eval(model, plan: dict | None, rows: np.ndarray, cache_dir: Path, micro_rows: int, device: str, chunk: int = 256, row_offset: int = 0) -> float:
    """KL medio (sobre el soporte top-k del profesor, ver heal_gemma4_moe.topk_kd_loss) del modelo `model` SIN podar con los expertos del plan ENMASCARADOS en el router (plan=None: sin
    mascara, es decir, el propio profesor). Es numericamente equivalente a podar de verdad (verify_offline.py lo comprueba contra el modelo podado), pero no escribe nada: sirve para
    comparar K y criterios en minutos con un solo modelo cargado."""
    import heal_gemma4_moe as H
    saved = {}
    if plan is not None:
        for li, layer in enumerate(model.model.layers):
            if getattr(layer, "enable_moe_block", False):
                saved[li] = layer.router.__dict__.get("forward")
                layer.router.forward = types.MethodType(_masked_router_forward(torch.tensor(plan["layers"][str(li)]["drop"], dtype=torch.long)), layer.router)
    try:
        cache = H.TeacherCache(cache_dir)
        softcap = getattr(model.config, "final_logit_softcapping", None)
        tot, n = 0.0, 0
        for s in range(0, rows.shape[0], micro_rows):
            idx = np.arange(s, min(s + micro_rows, rows.shape[0]))
            ids = torch.from_numpy(rows[idx]).long().to(device)
            ti, tl = cache.get(idx + row_offset, device)                 # `rows` puede ser un trozo (p. ej. las held-out del final); la cache esta alineada con TODAS las filas
            _, kl = H.topk_kd_loss(model.model(input_ids=ids).last_hidden_state, model.lm_head.weight, ti, tl, softcap, chunk, grad=False)
            tot += kl * len(idx)
            n += len(idx)
    finally:
        for li, f in saved.items():
            if f is None:
                model.model.layers[li].router.__dict__.pop("forward", None)
            else:
                model.model.layers[li].router.forward = f
    return tot / n


# ------------------------------------------------------------------------------------------------------------------------------ PPL / bits por byte con el esquema de llama-perplexity
BOS_ID = 2


@contextlib.contextmanager
def router_mask(model, plan: dict | None):
    """Enmascara en el router los expertos que el plan poda (equivalente numerico a podar de verdad); plan=None no cambia nada. Restaura el forward original al salir."""
    saved = {}
    if plan is not None:
        for li, layer in enumerate(model.model.layers):
            if getattr(layer, "enable_moe_block", False):
                saved[li] = layer.router.__dict__.get("forward")
                layer.router.forward = types.MethodType(_masked_router_forward(torch.tensor(plan["layers"][str(li)]["drop"], dtype=torch.long)), layer.router)
    try:
        yield
    finally:
        for li, f in saved.items():
            if f is None:
                model.model.layers[li].router.__dict__.pop("forward", None)
            else:
                model.model.layers[li].router.forward = f


def tokenize_text(tokenizer_json: Path, text: str) -> list[int]:
    """Como `common_tokenize(prompt, add_special=true)` de llama.cpp para Gemma: <bos> + tokens del texto (sin <eos>, sin parsear tokens especiales)."""
    from tokenizers import Tokenizer
    return [BOS_ID] + Tokenizer.from_file(str(tokenizer_json)).encode(text, add_special_tokens=False).ids


@torch.no_grad()
def text_nll(model, tokens: list[int], ctx: int, chunks: int, device: str) -> tuple[float, int, int]:
    """NLL total, numero de tokens puntuados y bloques, con el esquema EXACTO de `llama-perplexity` (tools/perplexity, b13098): bloques consecutivos de `ctx` tokens, el primer token de cada bloque
    se sustituye por <bos>, y solo se puntua la SEGUNDA MITAD (logits en las posiciones ctx/2 .. ctx-2 predicen los tokens ctx/2+1 .. ctx-1)."""
    first = ctx // 2
    n_chunk = min(chunks, len(tokens) // ctx)
    if n_chunk < 1:
        raise ValueError(f"el texto da {len(tokens)} tokens: no llega a un bloque de {ctx}")
    softcap = getattr(model.config, "final_logit_softcapping", None)
    Wf = model.lm_head.weight.float()
    nll, count = 0.0, 0
    for c in range(n_chunk):
        ids = torch.tensor(tokens[c * ctx:(c + 1) * ctx], dtype=torch.long)
        ids[0] = BOS_ID
        h = model.model(input_ids=ids[None].to(device)).last_hidden_state[0]
        lg = h[first:ctx - 1].float() @ Wf.t()
        if softcap:
            lg = torch.tanh(lg / softcap) * softcap
        lp = torch.log_softmax(lg, dim=-1)
        tgt = ids[first + 1:ctx].to(device)
        nll += float(-lp.gather(-1, tgt[:, None]).sum())
        count += int(tgt.numel())
    return nll, count, n_chunk


def text_bpb(model, tokenizer_json: Path, text: str, ctx: int, chunks: int, device: str, plan: dict | None = None) -> dict:
    """PPL y bits por byte de `model` (con los expertos del `plan` enmascarados, si se pasa) sobre `text`. bpb = log2(PPL) / (bytes del texto / tokens del texto completo con <bos>), la misma
    conversion que `ppl_eval.py` aplica a los GGUF con `llama-tokenize`; asi las cifras de la H100 y las locales son comparables."""
    import math
    toks = tokenize_text(tokenizer_json, text)
    with router_mask(model, plan):
        nll, count, n_chunk = text_nll(model, toks, ctx, chunks, device)
    ppl = math.exp(nll / count)
    bpt = len(text.encode("utf-8")) / len(toks)
    return {"ppl": ppl, "bpb": math.log2(ppl) / bpt, "bytes_per_token": bpt, "tokens_total": len(toks), "chunks": n_chunk, "scored_tokens": count, "ctx": ctx}


def bpb_report(model, tokenizer_json: Path, texts: dict, plans: dict, ctx: int, device: str) -> dict:
    """texts: nombre -> (ruta, chunks); plans: nombre -> plan. Devuelve {'teacher': {texto: metricas}, '<plan>': {...}}. Nunca lanza: un fallo queda en la clave `error`."""
    out: dict = {}
    try:
        loaded = {n: (Path(pth).read_text(encoding="utf-8"), ch) for n, (pth, ch) in texts.items()}
        for label, plan in (("teacher", None), *plans.items()):
            out[label] = {n: text_bpb(model, tokenizer_json, t, ctx, ch, device, plan) for n, (t, ch) in loaded.items()}
    except Exception as e:  # noqa: BLE001
        out["error"] = f"{type(e).__name__}: {str(e)[:300]}"
    return out


# ------------------------------------------------------------------------------------------------------------------------------ CLI
def _load_rows(path: Path, max_rows: int | None = None) -> np.ndarray:
    rows = np.load(path, mmap_mode="r")
    return np.asarray(rows[:max_rows] if max_rows else rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("calibrate")
    c.add_argument("--model-dir", type=Path, required=True)
    c.add_argument("--tokens", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--micro-rows", type=int, default=4)
    c.add_argument("--max-tokens", type=int, default=0)
    c.add_argument("--device", default="cpu")
    p = sub.add_parser("plan")
    p.add_argument("--stats", type=Path, required=True)
    p.add_argument("--target-experts", type=int, required=True)
    p.add_argument("--criterion", choices=CRITERIA, default="reap")
    p.add_argument("--top-k", type=int, default=None)
    p.add_argument("--out", type=Path, required=True)
    r = sub.add_parser("prune")
    r.add_argument("--model-dir", type=Path, required=True)
    r.add_argument("--plan", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--text-only", action="store_true")
    r.add_argument("--shard-gib", type=float, default=4.0)
    m = sub.add_parser("mask-eval", help="KL de uno o varios planes sin escribir modelos podados (router enmascarado)")
    m.add_argument("--model-dir", type=Path, required=True)
    m.add_argument("--tokens", type=Path, required=True)
    m.add_argument("--cache", type=Path, required=True)
    m.add_argument("--plans", type=Path, nargs="+", required=True)
    m.add_argument("--rows", type=int, default=16)
    m.add_argument("--tail", type=int, default=0, help="usar las ULTIMAS N filas (las held-out) en vez de las primeras --rows")
    m.add_argument("--micro-rows", type=int, default=2)
    m.add_argument("--device", default="cpu")
    m.add_argument("--out", type=Path, default=None)
    m.add_argument("--bpb-text", nargs="*", default=[], help="NOMBRE=RUTA:CHUNKS; calcula ademas PPL y bits por byte del profesor y de cada plan sobre esos textos")
    m.add_argument("--tokenizer", type=Path, default=None, help="tokenizer.json (necesario con --bpb-text)")
    m.add_argument("--bpb-ctx", type=int, default=512)
    m.add_argument("--bpb-out", type=Path, default=None)
    a_ = sub.add_parser("all")
    a_.add_argument("--model-dir", type=Path, required=True)
    a_.add_argument("--tokens", type=Path, required=True)
    a_.add_argument("--target-experts", type=int, required=True)
    a_.add_argument("--criterion", choices=CRITERIA, default="reap")
    a_.add_argument("--out", type=Path, required=True)
    a_.add_argument("--text-only", action="store_true")
    a_.add_argument("--micro-rows", type=int, default=4)
    a_.add_argument("--max-tokens", type=int, default=0)
    a_.add_argument("--device", default="cpu")
    a_.add_argument("--shard-gib", type=float, default=4.0)
    a = ap.parse_args(argv)
    if a.cmd in ("calibrate", "all"):
        model = load_text_causal_lm(a.model_dir, torch.bfloat16, a.device)
        stats = calibrate(model, _load_rows(a.tokens), a.micro_rows, a.device, a.max_tokens or None)
        del model
        sp = (a.out if a.cmd == "calibrate" else a.out / "expert_stats.json")
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(json.dumps(stats) + "\n", encoding="utf-8", newline="\n")
        print(json.dumps({"stats": str(sp), "tokens_processed": stats["tokens_processed"]}))
        if a.cmd == "calibrate":
            return 0
        top_k = int(read_config(a.model_dir)[1]["top_k_experts"])
        plan = make_plan(stats, a.target_experts, a.criterion, top_k)
        (a.out / "pruning_plan.json").write_text(json.dumps(plan, indent=1) + "\n", encoding="utf-8", newline="\n")
        rep = prune_checkpoint(a.model_dir, plan, a.out / "pruned", a.text_only, a.shard_gib)
        print(json.dumps({k: rep[k] for k in ("from_experts", "to_experts", "params_before", "params_after")}))
        return 0
    if a.cmd == "mask-eval":
        model = load_text_causal_lm(a.model_dir, torch.bfloat16, a.device)
        allrows = _load_rows(a.tokens)
        rows, off = (allrows[-a.tail:], allrows.shape[0] - a.tail) if a.tail else (allrows[:a.rows], 0)
        res = {"teacher_self_kl": mask_eval(model, None, rows, a.cache, a.micro_rows, a.device, row_offset=off)}
        for pth in a.plans:
            plan = json.loads(pth.read_text(encoding="utf-8"))
            res[f"{plan['criterion']}_{plan['target_experts']}"] = mask_eval(model, plan, rows, a.cache, a.micro_rows, a.device, row_offset=off)
        print(json.dumps(res, indent=1))
        if a.out:
            a.out.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8", newline="\n")
        if a.bpb_text:                                                  # etapa informativa: un fallo NO invalida el mask-eval
            texts = {}
            for spec in a.bpb_text:
                name, rest = spec.split("=", 1)
                pth, ch = rest.rsplit(":", 1)
                texts[name] = (pth, int(ch))
            plans = {f"{json.loads(pl.read_text(encoding='utf-8'))['criterion']}_{json.loads(pl.read_text(encoding='utf-8'))['target_experts']}": json.loads(pl.read_text(encoding="utf-8")) for pl in a.plans}
            rep_ = bpb_report(model, a.tokenizer, texts, plans, a.bpb_ctx, a.device)
            if a.bpb_out:
                a.bpb_out.write_text(json.dumps(rep_, indent=1) + "\n", encoding="utf-8", newline="\n")
            print(json.dumps({k: (v if k == "error" else {n: round(m_["bpb"], 4) for n, m_ in v.items()}) for k, v in rep_.items()}))
        return 0
    if a.cmd == "plan":
        stats = json.loads(a.stats.read_text(encoding="utf-8"))
        plan = make_plan(stats, a.target_experts, a.criterion, a.top_k)
        a.out.write_text(json.dumps(plan, indent=1) + "\n", encoding="utf-8", newline="\n")
        print(json.dumps({"plan": str(a.out), "layers": len(plan["layers"]), "target_experts": a.target_experts}))
        return 0
    plan = json.loads(a.plan.read_text(encoding="utf-8"))
    rep = prune_checkpoint(a.model_dir, plan, a.out, a.text_only, a.shard_gib)
    print(json.dumps({k: rep[k] for k in ("from_experts", "to_experts", "params_before", "params_after", "text_only")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
