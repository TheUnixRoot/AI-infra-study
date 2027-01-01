#!/usr/bin/env python3
"""B3.11 · E0a: captura de mecanismo (M1-M5, S) en los híbridos 3:1 GDN/GDP de `Qwen3-0.6B-Base`.

CPU FP32 con los pesos BF16 publicados subidos a FP32 (exactos). Por cada modelo x relleno (R/N) x secuencia:
  * prefill en tramos de `--segment` tokens con `PowerAttentionDynamicCache`, leyendo ||S||_F por capa lineal y cabeza
    en cada frontera (rejilla de la §5);
  * envoltura de `gdp_forward` / `gdn_forward` que mide cos(k1,k2), alpha, ||v||, beta > 1.9 y max ||A_t||_2 con las
    entradas reales, y (solo en la longitud máxima) repite la recurrencia de la capa con redondeo BF16 estilo `fla`
    sobre las MISMAS entradas FP32 (`delta_bf16`). En modo medición la salida de la capa no cambia (test de paridad);
  * margen de respuesta (suma de log-probs de la clave con *teacher forcing*) en FP32 y, con `--margins-bf16`, en una
    pasada aparte con la recurrencia BF16 emulada sustituyendo a la real (descriptivo).
Las longitudes cortas se leen como prefijos de la secuencia larga (misma clave en d = 0.0, mismo relleno).

Escribe `e0a_heads.jsonl` y `e0a_margins.jsonl` línea a línea (cada secuencia en una sola escritura con fsync); al
relanzar se saltan las secuencias ya completas.
"""
from __future__ import annotations

import argparse
import copy
import importlib
import importlib.machinery
import importlib.util
import json
import os
import sys
import time
import types
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e0a_math import HeadStats, delta_chunk  # noqa: E402

# "repo@revisión" (tag o commit de HF) o ruta local. v1 (tanda3a, beta_scale 2,0) vive en el tag `v1` del repo de v2.
GDP_REPO = "Theunixroot/Qwen3-0.6B-Base-GatedDeltaProduct-Hybrid-3to1-v2"
DEFAULT_CKPT = {
    "gdn": "Theunixroot/Qwen3-0.6B-Base-GatedDeltaNet-Hybrid-3to1@ec4d2b6ceae7c33a0e2bc9be7b8796f2ff5d66f8",
    "gdp_v2": f"{GDP_REPO}@v2",
    "gdp_v1": f"{GDP_REPO}@v1",
}


def split_ckpt(ckpt: str):
    """'repo@rev' -> (repo, rev); una ruta local o un repo sin '@' -> (ckpt, None)."""
    if "@" in ckpt and not Path(ckpt).exists():
        repo, rev = ckpt.rsplit("@", 1)
        return repo, rev
    return ckpt, None
EXPECTED_BETA_SCALE = {"gdp_v1": 2.0, "gdp_v2": 1.5}
KINDS = {"GatedDeltaProductAttention": "gdp", "GatedDeltaNetAttention": "gdn"}


# ---------------------------------------------------------------------------------------------- hooks
class Ctx:
    def __init__(self):
        self.layer = None
        self.stats = None          # HeadStats | None
        self.shadow = None         # dict layer -> S repetido localmente | None
        self.shadow_bf16 = True    # False: repetición FP32 (prueba de validez: debe igualar al estado del modelo)
        self.substitute = False    # True: la recurrencia BF16 emulada sustituye a la real (pasada de margen)


CTX = Ctx()


def _wrap(orig, has_nh: bool):
    def wrapped(q, k, v, log_alpha, beta, scale=1.0, initial_state=None, chunk_size=64):
        layer = CTX.layer
        k5 = k if has_nh else k.unsqueeze(3)
        v5 = v if has_nh else v.unsqueeze(3)
        b4 = beta if has_nh else beta.unsqueeze(3)
        if CTX.stats is not None:
            CTX.stats.update(layer, k5, v5, b4, log_alpha)
        if CTX.shadow is not None:
            CTX.shadow[layer], _ = delta_chunk(k5, v5, log_alpha, b4, S0=CTX.shadow.get(layer), bf16=CTX.shadow_bf16)
        if CTX.substitute:
            S, o = delta_chunk(k5, v5, log_alpha, b4, S0=initial_state, q=q, bf16=True)
            return (o * scale).to(q.dtype), S
        return orig(q, k, v, log_alpha, beta, scale, initial_state, chunk_size)
    wrapped.__wrapped_e0a__ = orig
    return wrapped


def linear_layers(model) -> dict[int, str]:
    out = {}
    for i, layer in enumerate(model.model.layers):
        kind = KINDS.get(type(layer.self_attn).__name__)
        if kind:
            out[i] = kind
    return out


def install_hooks(model, kernel_modules: dict[str, types.ModuleType]):
    """Envuelve gdp_forward/gdn_forward en sus módulos (las capas los importan en cada llamada) y fija CTX.layer."""
    handles = []
    for i, kind in linear_layers(model).items():
        def pre(_m, _a, _kw=None, idx=i):
            CTX.layer = idx
        handles.append(model.model.layers[i].self_attn.register_forward_pre_hook(pre))
    for kind, mod in kernel_modules.items():
        name = f"{kind}_forward"
        fn = getattr(mod, name)
        if not hasattr(fn, "__wrapped_e0a__"):
            setattr(mod, name, _wrap(fn, has_nh=(kind == "gdp")))
    return handles


def uninstall_hooks(handles, kernel_modules):
    for h in handles:
        h.remove()
    for kind, mod in kernel_modules.items():
        name = f"{kind}_forward"
        fn = getattr(mod, name)
        if hasattr(fn, "__wrapped_e0a__"):
            setattr(mod, name, fn.__wrapped_e0a__)


def read_state(cache, idx: int, kind: str) -> torch.Tensor:
    return (cache.gdp_states if kind == "gdp" else cache.gdn_states)[idx]


# ---------------------------------------------------------------------------------------------- una secuencia
@torch.no_grad()
def answer_margin(model, cache, question_ids, answer_ids, device) -> tuple[float, bool]:
    ids = torch.tensor([question_ids + answer_ids[:-1]], device=device)
    logits = model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=len(answer_ids)).logits[0]
    lp = torch.log_softmax(logits.float(), -1)
    tgt = torch.tensor(answer_ids, device=device)
    margin = float(lp[torch.arange(len(answer_ids)), tgt].sum())
    return margin, bool(int(logits[0].argmax()) == answer_ids[0])


def sig(x: float, digits: int = 7) -> float:
    """Redondeo en cifras significativas (FP32 tiene ~7). E0a usaba round(x, 5), que dejaba en 0 normas < 5e-6."""
    return float(f"{float(x):.{digits}g}")


@torch.no_grad()
def run_sequence(model, make_cache, ctx_ids, question_ids, answer_ids, lengths, segment, device,
                 bf16_replay=True, log=print, margin_lengths=()):
    """Prefill por tramos midiendo todo; devuelve dict con trazas, instantáneas, delta_bf16 y margen FP32.

    margin_lengths: longitudes intermedias (prefijos) en las que también se mide el margen, sobre una copia de la caché
    (la pregunta no contamina el estado de la pasada principal)."""
    lin = linear_layers(model)
    L_max = max(lengths)
    assert len(ctx_ids) == L_max and all(L % segment == 0 for L in lengths)
    cache = make_cache()
    CTX.stats, CTX.shadow, CTX.substitute = HeadStats(), ({} if bf16_replay else None), False
    traces = {i: [] for i in lin}
    margins = {}
    t0 = time.time()
    try:
        for s in range(0, L_max, segment):
            ids = torch.tensor([ctx_ids[s: s + segment]], device=device)
            model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
            for i, kind in lin.items():
                traces[i].append(read_state(cache, i, kind)[0].float().norm(dim=(-2, -1)).cpu())
            pos = s + segment
            if pos in lengths:
                CTX.stats.snapshot(pos)
                log(f"    {pos} tokens  {time.time() - t0:.0f} s")
            if pos in margin_lengths and pos != L_max:
                stats, shadow = CTX.stats, CTX.shadow
                CTX.stats, CTX.shadow = None, None          # la pregunta no entra en las estadísticas
                try:
                    margins[pos] = answer_margin(model, copy.deepcopy(cache), question_ids, answer_ids, device)
                finally:
                    CTX.stats, CTX.shadow = stats, shadow
        delta = None
        if bf16_replay:
            delta = {}
            for i, kind in lin.items():
                S = read_state(cache, i, kind)[0].float()
                Sb = CTX.shadow[i][0].float().to(S.device)
                delta[i] = ((Sb - S).norm(dim=(-2, -1)) / S.norm(dim=(-2, -1)).clamp_min(1e-30)).cpu()
        snaps = CTX.stats.snaps
    finally:
        CTX.stats, CTX.shadow = None, None
    margin, hit = answer_margin(model, cache, question_ids, answer_ids, device)
    margins[L_max] = (margin, hit)
    return {"traces": traces, "snaps": snaps, "delta": delta, "margin": margin, "hit": hit, "kinds": lin,
            "margins": margins}


@torch.no_grad()
def margin_bf16(model, make_cache, ctx_ids, question_ids, answer_ids, segment, device):
    """Pasada aparte con la recurrencia BF16 emulada sustituyendo a la real (solo descriptivo)."""
    cache = make_cache()
    CTX.substitute = True
    try:
        for s in range(0, len(ctx_ids), segment):
            ids = torch.tensor([ctx_ids[s: s + segment]], device=device)
            model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
        return answer_margin(model, cache, question_ids, answer_ids, device)
    finally:
        CTX.substitute = False


@torch.no_grad()
def validate(model, make_cache, ids, device, seg=64, n_tok=96):
    """§4: paridad de la implementación (sin datos de mecanismo). Devuelve dict con los diffs y `ok`."""
    lin = linear_layers(model)
    x = torch.tensor([ids], device=device)
    full = model(input_ids=x, past_key_values=make_cache(), use_cache=True).logits[0].float()
    # (a) por tramos de `seg` con caché + repetición FP32 local del estado de cada capa
    cache = make_cache()
    CTX.shadow, CTX.shadow_bf16 = {}, False
    try:
        parts = [model(input_ids=x[:, s: s + seg], past_key_values=cache, use_cache=True).logits[0].float()
                 for s in range(0, x.shape[1], seg)]
        replay = max(float(((CTX.shadow[i][0].float() - read_state(cache, i, k)[0].float()).norm()
                            / read_state(cache, i, k)[0].float().norm()).cpu()) for i, k in lin.items())
    finally:
        CTX.shadow, CTX.shadow_bf16 = None, True
    seg_diff = float((torch.cat(parts, 0) - full).abs().max())
    # (b) token a token (camino de decodificación) en los primeros n_tok tokens
    cache = make_cache()
    tok = [model(input_ids=x[:, t: t + 1], past_key_values=cache, use_cache=True).logits[0, -1].float()
           for t in range(min(n_tok, x.shape[1]))]
    tok_diff = float((torch.stack(tok, 0) - full[: len(tok)]).abs().max())
    nll = torch.nn.functional.cross_entropy(full[:-1], x[0, 1:])
    out = {"tokens": x.shape[1], "segment_vs_full_max_abs": seg_diff, "token_vs_full_max_abs": tok_diff,
           "fp32_replay_vs_model_rel": replay, "ppl": float(torch.exp(nll)),
           "finite": bool(torch.isfinite(full).all())}
    out["ok"] = out["finite"] and seg_diff < 1e-3 and tok_diff < 1e-3 and replay < 1e-4
    return out


def records(model_name, filler, seed, lengths, segment, res, depth=None):
    """Líneas de e0a_heads.jsonl (esquema de PREREGISTRATION_E0a.md §8; con `depth` si la aguja no está en d = 0.0)."""
    out = []
    L_max = max(lengths)
    for L in sorted(lengths):
        n = L // segment
        for i, kind in res["kinds"].items():
            snap = res["snaps"][L][i]
            tr = torch.stack(res["traces"][i][:n], 0)         # [n, H]
            for h in range(tr.shape[1]):
                out.append({
                    "model": model_name, "filler": filler, "length": L, "seq": seed, "layer": i, "head": h,
                    "norm_trace": [sig(x) for x in tr[:, h]],
                    "max_A2": float(snap["max_A2"][h]),
                    "cos12_median": None if snap["cos12_median"] is None else float(snap["cos12_median"][h]),
                    "alpha_mean": float(snap["alpha_mean"][h]),
                    "v_norm_mean": float(snap["v_norm_mean"][h]),
                    "frac_beta_gt_1_9": float(snap["frac_beta_gt_1_9"][h]),
                    "delta_bf16": (float(res["delta"][i][h]) if (L == L_max and res["delta"] is not None) else None),
                })
                if depth is not None:
                    out[-1]["depth"] = depth
    return out


# ---------------------------------------------------------------------------------------------- carga real
def stub_retention():
    """`modeling_brumby` importa `retention` (fork sm_61 no publicado); los híbridos GDN/GDP no lo usan."""
    if "retention" in sys.modules:
        return
    mod = types.ModuleType("retention")

    def _unused(*_a, **_k):
        raise RuntimeError("Power Retention no se usa en E0a (solo híbridos GDN/GDP)")
    mod.power_retention = mod.power_retention_inference = mod.power_retention_chunk = _unused
    mod.compute_expanded_dim = lambda head_dim, deg=2: head_dim
    sys.modules["retention"] = mod


def stub_fla():
    """transformers comprueba que `import fla` funcione aunque el backend `pytorch` nunca lo use (fla exige Triton,
    sm_80+). Si algo llegara a usarlo, el atributo no existe y falla en vez de medir con otro núcleo."""
    if importlib.util.find_spec("fla") is None and "fla" not in sys.modules:
        mod = types.ModuleType("fla")
        mod.__spec__ = importlib.machinery.ModuleSpec("fla", None)
        sys.modules["fla"] = mod


def load(ckpt: str, device: str, tokenizer: str = "Qwen/Qwen3-0.6B-Base"):
    os.environ.setdefault("RETENTION_GDP_BACKEND", "pytorch")
    os.environ.setdefault("RETENTION_GDN_BACKEND", "pytorch")
    if os.environ["RETENTION_GDP_BACKEND"] != "pytorch" or os.environ["RETENTION_GDN_BACKEND"] != "pytorch":
        sys.exit("E0a mide la ruta PyTorch FP32: RETENTION_GDP_BACKEND y RETENTION_GDN_BACKEND deben valer pytorch")
    stub_retention()
    stub_fla()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tokenizer)  # los checkpoints no traen tokenizador: es el de la base
    repo, rev = split_ckpt(ckpt)
    model = AutoModelForCausalLM.from_pretrained(repo, revision=rev, code_revision=rev, trust_remote_code=True,
                                                 dtype=torch.float32, attn_implementation="sdpa").to(device).eval()
    pkg = type(model).__module__.rsplit(".", 1)[0]
    modeling = sys.modules[type(model).__module__]
    kernels = {}
    for kind in set(linear_layers(model).values()):
        kernels[kind] = importlib.import_module(f"{pkg}.{kind}")

    def make_cache():
        return modeling.PowerAttentionDynamicCache(model.config, 1, torch.float32, device=device,
                                                   state_dtype=torch.float32)
    return model, tok, kernels, make_cache


def done_keys(path: Path):
    keys = set()
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue  # línea truncada por una interrupción: se rehace la secuencia
            keys.add((r["model"], r["filler"], r["seq"], r.get("depth")))
    return keys


def append_lines(path: Path, lines):
    with open(path, "a", encoding="utf-8") as fh:
        fh.write("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in lines))
        fh.flush()
        os.fsync(fh.fileno())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default="gdn,gdp_v1,gdp_v2")
    ap.add_argument("--ckpt-gdn", default=DEFAULT_CKPT["gdn"])
    ap.add_argument("--ckpt-gdp-v2", default=DEFAULT_CKPT["gdp_v2"])
    ap.add_argument("--ckpt-gdp-v1", default=DEFAULT_CKPT["gdp_v1"])
    ap.add_argument("--tokenizer", default="Qwen/Qwen3-0.6B-Base")
    ap.add_argument("--fillers", default="R,N")
    ap.add_argument("--lengths", default="4096,16384,24576")
    ap.add_argument("--seqs", type=int, default=3)
    ap.add_argument("--seeds", default=None, help="lista de semillas (p. ej. 3,4,5,6,7); por defecto range(--seqs)")
    ap.add_argument("--margin-all-lengths", action="store_true", help="margen también en cada longitud intermedia")
    ap.add_argument("--depths", default=None,
                    help="E0c: profundidades de la aguja (p. ej. 0.25,0.5) con e0a_tasks.build_depth; una sola longitud")
    ap.add_argument("--no-bf16-replay", action="store_true", help="sin repetición BF16 local (sin delta_bf16)")
    ap.add_argument("--segment", type=int, default=512)
    ap.add_argument("--natural-text", default=None, help="fichero de texto natural para el relleno N")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--margins-bf16", action="store_true", help="pasada extra BF16 emulada para el margen (descriptivo)")
    ap.add_argument("--validate", action="store_true", help="solo §4 (paridad), escribe e0a_validity.json")
    ap.add_argument("--out-dir", default=str(Path(__file__).resolve().parent / "artifacts"))
    a = ap.parse_args(argv)

    if a.threads:
        torch.set_num_threads(a.threads)
    from e0a_tasks import build, build_depth
    lengths = [int(x) for x in a.lengths.split(",")]
    natural = Path(a.natural_text).read_text(encoding="utf-8") if a.natural_text else None
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    heads_path, margins_path = out_dir / "e0a_heads.jsonl", out_dir / "e0a_margins.jsonl"
    done = done_keys(heads_path)
    ckpts = {"gdn": a.ckpt_gdn, "gdp_v1": a.ckpt_gdp_v1, "gdp_v2": a.ckpt_gdp_v2}
    for name in a.models.split(","):
        if not ckpts[name]:
            sys.exit(f"falta el checkpoint de {name} (--ckpt-{name.replace('_', '-')})")
    if a.validate:
        report = {}
        for name in a.models.split(","):
            model, tok, kernels, make_cache = load(ckpts[name], a.device, a.tokenizer)
            handles = install_hooks(model, kernels)
            try:
                ids, *_ = build(tok, "N" if natural else "R", 1024, 0, natural)
                report[name] = validate(model, make_cache, ids, a.device)
                scales = sorted({float(m.self_attn.beta_scale) for m in model.model.layers
                                 if hasattr(m.self_attn, "beta_scale")})
                report[name]["beta_scale"] = scales
                report[name]["checkpoint"] = ckpts[name]
                want = EXPECTED_BETA_SCALE.get(name)
                if want is not None and scales != [want]:
                    report[name]["ok"] = False
                    print(f"{name}: beta_scale {scales} != {want}: ¿checkpoint equivocado?")
            finally:
                uninstall_hooks(handles, kernels)
            print(name, json.dumps(report[name]))
            del model
        report["ok"] = all(r["ok"] for r in report.values())
        (out_dir / "e0a_validity.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        sys.exit(0 if report["ok"] else 1)
    for name in a.models.split(","):
        seeds = [int(x) for x in a.seeds.split(",")] if a.seeds else list(range(a.seqs))
        depths = [float(x) for x in a.depths.split(",")] if a.depths else [None]
        if a.depths and len(lengths) != 1:
            sys.exit("--depths exige una sola longitud (--lengths)")
        todo = [(f, s, d) for d in depths for f in a.fillers.split(",") for s in seeds if (name, f, s, d) not in done]
        if not todo:
            print(f"[{name}] completo")
            continue
        print(f"[{name}] cargando {ckpts[name]}")
        model, tok, kernels, make_cache = load(ckpts[name], a.device, a.tokenizer)
        handles = install_hooks(model, kernels)
        try:
            for filler, seed, depth in todo:
                if depth is None:
                    ctx, qids, aids, key = build(tok, filler, max(lengths), seed, natural)
                else:
                    ctx, qids, aids, key = build_depth(tok, filler, max(lengths), seed, depth, natural)
                print(f"  {name} {filler} seq={seed} depth={depth} key={key}")
                res = run_sequence(model, make_cache, ctx, qids, aids, lengths, a.segment, a.device,
                                   bf16_replay=not a.no_bf16_replay,
                                   margin_lengths=tuple(lengths) if a.margin_all_lengths else ())
                margins = [{"model": name, "filler": filler, "seq": seed, "length": L, "precision": "fp32",
                            "margin": m, "first_token_hit": hit} for L, (m, hit) in sorted(res["margins"].items())]
                if depth is not None:
                    for x in margins:
                        x["depth"] = depth
                if a.margins_bf16:
                    m, hit = margin_bf16(model, make_cache, ctx, qids, aids, a.segment, a.device)
                    margins.append({"model": name, "filler": filler, "seq": seed, "length": max(lengths),
                                    "precision": "bf16emu",
                                    "margin": m, "first_token_hit": hit})
                append_lines(margins_path, margins)
                append_lines(heads_path, records(name, filler, seed, lengths, a.segment, res, depth))
        finally:
            uninstall_hooks(handles, kernels)
            del model
    print(f"listo: {heads_path}")


if __name__ == "__main__":
    main()
