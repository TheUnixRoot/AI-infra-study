#!/usr/bin/env python3
"""Healing (recuperacion tras la poda) de Gemma 4 26B-A4B podado: LoRA en expertos/atencion/MLP denso + router y normas descongelados, KD sobre el top-k del profesor. 0 EUR aqui
(modelo dummy); en la H100 es el mismo codigo.

    python heal_gemma4_moe.py cache --model-dir TEACHER_CKPT --tokens rows.npy --out CACHE [--topk 64] [--device cuda]     # logits top-k del profesor SIN podar, a disco
    python heal_gemma4_moe.py train --model-dir PRUNED_CKPT --teacher-cache CACHE --tokens rows.npy --out OUT [--optimizer adamw8bit] [--resume-from OUT/training_state]
        [--export-merged DIR]                                                                                              # LoRA fusionado en un checkpoint HF (para convertir a GGUF)

Por que cache y no profesor vivo: el 26B BF16 (47 GiB) + el podado (~21-26 GiB) + activaciones no caben juntos en 80 GB. Se calcula el top-k del profesor una vez (antes de podar),
se libera, y el alumno entrena leyendo el disco. Perdida: entropia cruzada del alumno (softmax sobre los 262.144 tokens, con el softcap de 30) sobre el soporte top-k del profesor,
renormalizado; el gradiente coincide con el de KL(profesor_topk || alumno) y la KL se registra aparte. La parte del vocabulario fuera del top-k solo entra por el denominador.
El `lm_head` y el softmax se calculan POR TROZOS de tokens con checkpoint: nunca existe el tensor [tokens, 262144] completo.

Heredado del fix del 4B (b3_1 klqat_train.py, importado, no copiado): `make_optimizer` (AdamW8bit de bitsandbytes), `startup_audit` (parametros entrenables/congelados e identidad
optimizador-grupos), `rebuild_optimizer_after_gate`, `clip_group_norms`, `lr_factor`, codigos de salida. Y, reescrito para este modelo con la MISMA semantica: la puerta del minuto 2
con el estado de Adam RESIDENTE (paso 1 -> opt.step(lr=0) -> paso 2, luego estado descartado y optimizador reconstruido), el bucle protegido (cualquier excepcion/OOM -> final.json
rule "exception", exit 4, sin perder el ultimo estado bueno), la comprobacion del tipo de optimizador al reanudar y el guardado periodico.
Nunca imprime ni guarda credenciales.
"""
from __future__ import annotations

import os

os.environ.setdefault("USE_HUB_KERNELS", "NO")
os.environ.setdefault("PYTHONUTF8", "1")

import argparse  # noqa: E402
import gc  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
import types  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from torch.utils.checkpoint import checkpoint  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "b3_1_hadamard_bonsai" / "artifacts" / "qat_handoff_2b_4b"))
from klqat_paths import ensure_paths  # noqa: E402

ensure_paths()
from klqat_train import (EXIT_BAD_INPUT, EXIT_GATE, EXIT_OK, EXIT_RUNTIME, OptimizerUnavailable, _is_cuda, _is_oom, _opt_has_state, _opt_params, _param_abs_sums,  # noqa: E402
                         _param_sums, _peak_gib, _reset_peak, clip_group_norms, jlog, lr_factor, make_optimizer, optimizer_kind, rebuild_optimizer_after_gate,
                         say, startup_audit)
from moe_common import AUX_FILES, load_text_causal_lm, read_config  # noqa: E402

DEFAULT_LR = {"lora": 1e-4, "router": 1e-5, "norms": 1e-5}          # puntos de partida, NO ajustados para este modelo
ATTN_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP_TARGETS = ("gate_proj", "up_proj", "down_proj")


# ------------------------------------------------------------------------------------------------------------------------------ LoRA
class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.base, self.scale = base, alpha / rank
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features, dtype=torch.float32, device=base.weight.device))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, dtype=torch.float32, device=base.weight.device))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):
        return self.base(x) + ((x.float() @ self.lora_A.t()) @ self.lora_B.t() * self.scale).to(x.dtype)


def _expert_lora_forward(self, hidden_states, top_k_index, top_k_weights):
    """Copia exacta del forward de `Gemma4TextExperts` + camino de bajo rango por experto (gate_up y down)."""
    final = torch.zeros_like(hidden_states)
    with torch.no_grad():
        mask = torch.nn.functional.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
        hit = torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero()
    s = self.lora_scale
    for e in hit:
        e = e[0]
        if e == self.num_experts:
            continue
        pos, tok = torch.where(mask[e])
        cur = hidden_states[tok]
        gu = torch.nn.functional.linear(cur, self.gate_up_proj[e]) + ((cur.float() @ self.lora_A_gu[e].t()) @ self.lora_B_gu[e].t() * s).to(cur.dtype)
        gate, up = gu.chunk(2, dim=-1)
        mid = self.act_fn(gate) * up
        out = torch.nn.functional.linear(mid, self.down_proj[e]) + ((mid.float() @ self.lora_A_dn[e].t()) @ self.lora_B_dn[e].t() * s).to(mid.dtype)
        final.index_add_(0, tok, (out * top_k_weights[tok, pos, None]).to(final.dtype))
    return final


def apply_lora(model, rank: int, alpha: float, attn: bool = True, dense_mlp: bool = True, experts: bool = True) -> dict:
    n = {"attn": 0, "mlp": 0, "experts": 0}
    for layer in model.model.layers:
        if attn:
            for nm in ATTN_TARGETS:
                if hasattr(layer.self_attn, nm) and isinstance(getattr(layer.self_attn, nm), nn.Linear):
                    setattr(layer.self_attn, nm, LoRALinear(getattr(layer.self_attn, nm), rank, alpha))
                    n["attn"] += 1
        if dense_mlp:
            for nm in MLP_TARGETS:
                if isinstance(getattr(layer.mlp, nm, None), nn.Linear):
                    setattr(layer.mlp, nm, LoRALinear(getattr(layer.mlp, nm), rank, alpha))
                    n["mlp"] += 1
        if experts and getattr(layer, "enable_moe_block", False):
            ex = layer.experts
            E, H, I = ex.num_experts, ex.hidden_dim, ex.intermediate_dim
            dev = ex.gate_up_proj.device
            ex.lora_A_gu = nn.Parameter(torch.empty(E, rank, H, dtype=torch.float32, device=dev))
            ex.lora_B_gu = nn.Parameter(torch.zeros(E, 2 * I, rank, dtype=torch.float32, device=dev))
            ex.lora_A_dn = nn.Parameter(torch.empty(E, rank, I, dtype=torch.float32, device=dev))
            ex.lora_B_dn = nn.Parameter(torch.zeros(E, H, rank, dtype=torch.float32, device=dev))
            for A in (ex.lora_A_gu, ex.lora_A_dn):
                for e in range(E):
                    nn.init.kaiming_uniform_(A.data[e], a=math.sqrt(5))
            ex.lora_scale = alpha / rank
            ex.forward = types.MethodType(_expert_lora_forward, ex)
            n["experts"] += 1
    return n


def mark_trainable(model) -> dict:
    """Congela todo salvo: LoRA, router (proj, scale, per_expert_scale) y normas/escalares de capa. Devuelve `groups` {grupo: [(nombre, parametro)]}."""
    groups: dict[str, list] = {"lora": [], "router": [], "norms": []}
    for name, p in model.named_parameters():
        if "lora_" in name:
            g = "lora"
        elif ".router." in name:
            g = "router"
        elif "norm" in name or name.endswith("layer_scalar"):
            g = "norms"
        else:
            p.requires_grad_(False)
            continue
        p.requires_grad_(True)
        groups[g].append((name, p))
    return {g: v for g, v in groups.items() if v}


# ------------------------------------------------------------------------------------------------------------------------------ perdida
def _chunk(h, W, idx, tl, softcap):
    logits = h.float() @ W.float().t()
    if softcap:
        logits = torch.tanh(logits / softcap) * softcap
    lq = logits.gather(-1, idx) - torch.logsumexp(logits, -1, keepdim=True)
    p = torch.softmax(tl.float(), -1)
    ce = -(p * lq).sum(-1)
    kl = (p * (torch.log(p.clamp_min(1e-30)) - lq)).sum(-1)
    return ce.sum(), kl.sum().detach()


def topk_kd_loss(hidden, W, idx, tl, softcap, chunk: int = 256, grad: bool = True):
    """(CE sobre el soporte top-k [media por token, con gradiente], KL medio [sin gradiente]). hidden [B,T,H]; idx/tl [B,T,k]."""
    h, i, t = hidden.reshape(-1, hidden.shape[-1]), idx.reshape(-1, idx.shape[-1]).long(), tl.reshape(-1, tl.shape[-1])
    n = h.shape[0]
    ce_sum, kl_sum = 0.0, 0.0
    for s in range(0, n, chunk):
        sl = slice(s, s + chunk)
        if grad:
            ce, kl = checkpoint(_chunk, h[sl], W, i[sl], t[sl], softcap, use_reentrant=False)
        else:
            ce, kl = _chunk(h[sl], W, i[sl], t[sl], softcap)
        ce_sum = ce_sum + ce
        kl_sum = kl_sum + float(kl)
    return ce_sum / n, kl_sum / n


# ------------------------------------------------------------------------------------------------------------------------------ cache del profesor
class TeacherCache:
    def __init__(self, path: Path, mode: str = "r", rows: int = 0, ctx: int = 0, k: int = 0):
        self.path = Path(path)
        if mode == "w":
            self.path.mkdir(parents=True, exist_ok=True)
            self.idx = np.lib.format.open_memmap(self.path / "topk_idx.npy", mode="w+", dtype=np.int32, shape=(rows, ctx, k))
            self.logit = np.lib.format.open_memmap(self.path / "topk_logit.npy", mode="w+", dtype=np.float16, shape=(rows, ctx, k))
        else:
            self.idx = np.load(self.path / "topk_idx.npy", mmap_mode="r")
            self.logit = np.load(self.path / "topk_logit.npy", mmap_mode="r")
            self.meta = json.loads((self.path / "meta.json").read_text(encoding="utf-8"))

    def get(self, rows: np.ndarray, device):
        return torch.from_numpy(np.asarray(self.idx[rows])).to(device), torch.from_numpy(np.asarray(self.logit[rows])).to(device)


@torch.no_grad()
def make_cache(model, rows: np.ndarray, out: Path, k: int, micro_rows: int, device: str, chunk: int = 256, stats_rows: int = 0, stats_out: Path | None = None) -> dict:
    """Caché top-k del profesor. Con `stats_rows` > 0 las primeras filas se pasan con el ExpertRecorder instalado (estadísticas REAP de los expertos) y el resto con el forward nativo,
    rapido: el profesor se recorre UNA sola vez para las dos cosas (cache + calibracion)."""
    softcap = getattr(model.config, "final_logit_softcapping", None)
    W = model.lm_head.weight
    cache = TeacherCache(out, "w", rows.shape[0], rows.shape[1], k)
    rec = None
    if stats_rows > 0:
        from calibrate_and_prune_gemma4_moe import ExpertRecorder
        rec = ExpertRecorder(model).install()
    for s in range(0, rows.shape[0], micro_rows):
        if rec is not None and s >= stats_rows:
            rec.remove()
            res = rec.result()
            res["tokens_processed"] = int(stats_rows * rows.shape[1])
            Path(stats_out).write_text(json.dumps(res), encoding="utf-8")
            rec = None
        ids = torch.from_numpy(rows[s:s + micro_rows]).long().to(device)
        h = model.model(input_ids=ids).last_hidden_state
        flat = h.reshape(-1, h.shape[-1])
        vals, inds = [], []
        for c in range(0, flat.shape[0], chunk):
            lg = flat[c:c + chunk].float() @ W.float().t()
            if softcap:
                lg = torch.tanh(lg / softcap) * softcap
            v, i = torch.topk(lg, k, dim=-1)
            vals.append(v.half().cpu())
            inds.append(i.int().cpu())
        shp = (ids.shape[0], ids.shape[1], k)
        cache.logit[s:s + ids.shape[0]] = torch.cat(vals).reshape(shp).numpy()
        cache.idx[s:s + ids.shape[0]] = torch.cat(inds).reshape(shp).numpy()
    if rec is not None:                                     # todas las filas cayeron dentro de stats_rows
        rec.remove()
        res = rec.result()
        res["tokens_processed"] = int(rows.shape[0] * rows.shape[1])
        Path(stats_out).write_text(json.dumps(res), encoding="utf-8")
    cache.idx.flush()
    cache.logit.flush()
    meta = {"rows": int(rows.shape[0]), "ctx": int(rows.shape[1]), "topk": k, "softcap": softcap, "logit_dtype": "float16 (softcapped)", "model_experts": int(read_config_experts(model))}
    (Path(out) / "meta.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8", newline="\n")
    return meta


def read_config_experts(model) -> int:
    return int(getattr(model.config, "num_experts", 0))


# ------------------------------------------------------------------------------------------------------------------------------ estado de entrenamiento (training_state/)
def save_training_state(dirpath: Path, groups: dict, opt, step: int, extra: dict) -> None:
    from safetensors.torch import save_file
    d = Path(dirpath)
    d.mkdir(parents=True, exist_ok=True)
    tens = {n: p.detach().cpu().contiguous() for ps in groups.values() for n, p in ps}
    save_file(tens, str(d / "trainable.safetensors.tmp"), metadata={"step": str(step), "format": "heal-trainable-v1"})
    torch.save(opt.state_dict(), d / "optimizer.pt.tmp")
    meta = {"step": step, "optimizer": optimizer_kind(opt), "torch": torch.__version__, "groups": {g: [n for n, _ in ps] for g, ps in groups.items()}, **extra}
    (d / "meta.json.tmp").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8", newline="\n")
    for n in ("trainable.safetensors", "optimizer.pt", "meta.json"):
        os.replace(d / (n + ".tmp"), d / n)


def load_training_state(dirpath: Path, groups: dict, opt) -> dict:
    from safetensors.torch import load_file
    d = Path(dirpath)
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    if meta["optimizer"] != optimizer_kind(opt):
        raise SystemExit(f"el estado guardado es de {meta['optimizer']!r} y se pide {optimizer_kind(opt)!r}: no se mezcla (los momentos no son compatibles)")
    tens = load_file(str(d / "trainable.safetensors"))
    with torch.no_grad():
        for ps in groups.values():
            for n, p in ps:
                p.copy_(tens[n].to(device=p.device, dtype=p.dtype))
    opt.load_state_dict(torch.load(d / "optimizer.pt", map_location="cpu"))
    return meta


# ------------------------------------------------------------------------------------------------------------------------------ puerta del minuto 2 (estado de Adam residente)
def minute2_gate(model, fwd_bwd, rows_np, a, device, out_path: Path, opt, groups) -> dict:
    """Un fwd+bwd real debe ser finito y la velocidad llegar a `--tok-s-floor`, todo en `--gate-seconds` (un vigilante mata el proceso con exit 3 si algo se cuelga). Con un optimizador SIN estado:
    paso 1 -> opt.step() con lr=0 (materializa m/v) -> paso 2 CON el estado residente; luego el estado se descarta (pesos intactos, comprobado por checksum) y `rebuild_optimizer_after_gate`
    construye uno nuevo. Un OOM es `fail`, nunca un crash. El registro se escribe siempre en `out_path`."""
    t0 = time.time()

    def _kill():
        out_path.write_text(json.dumps({"check": "minute2", "status": "fail", "reason": "timeout/hang"}) + "\n", encoding="utf-8")
        os._exit(EXIT_GATE)

    timer = threading.Timer(a.gate_seconds + 30, _kill)
    timer.daemon = True
    timer.start()
    rec = {"check": "minute2", "status": "pass", "optimizer": optimizer_kind(opt), "floor_tok_s": a.tok_s_floor, "optimizer_state_resident": False, "peak_allocated_gib": None}
    phase, stepped, saved_lr, sums0, abs0 = "step1", False, None, None, None
    sync = torch.cuda.synchronize if _is_cuda(device) else (lambda: None)
    try:
        model.train()
        do_step = not _opt_has_state(opt)
        if do_step:
            sums0, abs0 = _param_sums(opt), _param_abs_sums(opt)
        _reset_peak(device)
        loss, _ = fwd_bwd(rows_np[:a.micro_rows])
        sync()
        if not math.isfinite(loss):
            raise RuntimeError("perdida no finita en el primer fwd/bwd")
        if do_step:
            phase = "optimizer_step"
            if not all(math.isfinite(v) for v in clip_group_norms(groups, a.clip).values()):
                raise RuntimeError("gradiente no finito en el paso 1 (opt.step() no se ejecuta)")
            saved_lr = [pg["lr"] for pg in opt.param_groups]
            for pg in opt.param_groups:
                pg["lr"] = 0.0
            stepped = True
            opt.step()
            sync()
            for pg, v in zip(opt.param_groups, saved_lr):
                pg["lr"] = v
            saved_lr = None
        for p in model.parameters():
            p.grad = None
        phase = "step2"
        rec["optimizer_state_resident"] = _opt_has_state(opt)
        t1, tok = time.time(), 0
        for _ in range(max(1, a.gate_micro_steps)):
            _, nt = fwd_bwd(rows_np[:a.micro_rows])
            tok += nt
            for p in model.parameters():
                p.grad = None
        sync()
        rec["tok_s"] = tok / max(1e-9, time.time() - t1)
        rec["elapsed_s"] = time.time() - t0
        if rec["tok_s"] < a.tok_s_floor:
            rec.update(status="fail", reason=f"velocidad {rec['tok_s']:.1f} tok/s < suelo {a.tok_s_floor}")
        elif rec["elapsed_s"] > a.gate_seconds:
            rec.update(status="fail", reason=f"la puerta tardo {rec['elapsed_s']:.0f}s > {a.gate_seconds}s")
    except Exception as e:  # noqa: BLE001
        msg = f"{type(e).__name__}: {e}"[:300]
        if _is_oom(e):
            rec.update(status="fail", reason=f"OOM en {phase} (estado de optimizador residente: {_opt_has_state(opt)})", oom=True, oom_phase=phase, error=msg)
        else:
            rec.update(status="fail", reason=msg)
    finally:
        try:
            rec["peak_allocated_gib"], rec["peak_reserved_gib"] = _peak_gib(device)
            if saved_lr is not None:
                for pg, v in zip(opt.param_groups, saved_lr):
                    pg["lr"] = v
            for p in model.parameters():
                p.grad = None
            if stepped:
                opt.state.clear()
                rec["optimizer_state_discarded"] = True
                rec["weights_checksum_unchanged"] = _param_sums(opt) == sums0 and _param_abs_sums(opt) == abs0
                if not rec["weights_checksum_unchanged"]:
                    rec.update(status="fail", reason="el opt.step() con lr=0 cambio los pesos")
            out_path.write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8", newline="\n")
        except Exception as e2:  # noqa: BLE001
            rec.update(status="fail", reason=f"limpieza de la puerta fallo: {type(e2).__name__}: {e2}"[:300])
        finally:
            timer.cancel()
    return rec


# ------------------------------------------------------------------------------------------------------------------------------ fusion LoRA -> checkpoint HF
@torch.no_grad()
def merge_and_save(model, src_dir: Path, out_dir: Path, shard_gib: float = 4.0) -> dict:
    """Pliega los deltas LoRA en los pesos base y escribe el checkpoint HF de solo texto (nombres `model.layers...`, mismo config que `src_dir`), listo para convert_hf_to_gguf.py."""
    from calibrate_and_prune_gemma4_moe import ShardWriter
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sd = dict(model.state_dict())
    for name, mod in model.named_modules():
        if isinstance(mod, LoRALinear):
            bw = sd.pop(name + ".base.weight")
            sd[name + ".weight"] = (bw.float() + (mod.lora_B @ mod.lora_A) * mod.scale).to(bw.dtype)
    for li, layer in enumerate(model.model.layers):
        if getattr(layer, "enable_moe_block", False):
            ex = layer.experts
            gu = ex.gate_up_proj.float() + torch.einsum("eor,eri->eoi", ex.lora_B_gu, ex.lora_A_gu) * ex.lora_scale
            dn = ex.down_proj.float() + torch.einsum("eor,eri->eoi", ex.lora_B_dn, ex.lora_A_dn) * ex.lora_scale
            sd[f"model.layers.{li}.experts.gate_up_proj"] = gu.to(ex.gate_up_proj.dtype)
            sd[f"model.layers.{li}.experts.down_proj"] = dn.to(ex.down_proj.dtype)
    clean = {k: v for k, v in sd.items() if "lora_" not in k and ".base." not in k and k != "lm_head.weight"}
    w = ShardWriter(out_dir, int(shard_gib * 2 ** 30))
    for k in sorted(clean):
        w.add(k, clean[k].detach().cpu())
    files = w.close()
    cfg, tc = read_config(src_dir)
    flat = dict(tc)
    flat["architectures"] = ["Gemma4ForCausalLM"]
    flat.setdefault("model_type", "gemma4_text")
    flat.setdefault("tie_word_embeddings", cfg.get("tie_word_embeddings", True))
    (out_dir / "config.json").write_text(json.dumps(flat, indent=1) + "\n", encoding="utf-8", newline="\n")
    for n in AUX_FILES:
        if (Path(src_dir) / n).exists():
            (out_dir / n).write_bytes((Path(src_dir) / n).read_bytes())
    return {"tensors": len(clean), "shards": files}


# ------------------------------------------------------------------------------------------------------------------------------ entrenamiento
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cache")
    c.add_argument("--model-dir", type=Path, required=True)
    c.add_argument("--tokens", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--topk", type=int, default=64)
    c.add_argument("--micro-rows", type=int, default=2)
    c.add_argument("--device", default="cpu")
    c.add_argument("--dtype", choices=("bf16", "fp32"), default="bf16")
    c.add_argument("--stats-rows", type=int, default=0, help="las primeras N filas tambien alimentan las estadisticas de expertos (--stats-out)")
    c.add_argument("--stats-out", type=Path, default=None)
    t = sub.add_parser("train")
    t.add_argument("--model-dir", type=Path, required=True)
    t.add_argument("--teacher-cache", type=Path, required=True)
    t.add_argument("--tokens", type=Path, required=True)
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--device", default="cpu")
    t.add_argument("--dtype", choices=("bf16", "fp32"), default="bf16")
    t.add_argument("--optimizer", choices=("adamw8bit", "adamw_torch_fused"), default="adamw8bit")
    t.add_argument("--fused", type=int, default=-1)
    t.add_argument("--rank", type=int, default=16)
    t.add_argument("--alpha", type=float, default=32.0)
    t.add_argument("--no-expert-lora", action="store_true")
    t.add_argument("--steps", type=int, default=100)
    t.add_argument("--rows-per-step", type=int, default=8)
    t.add_argument("--micro-rows", type=int, default=1)
    t.add_argument("--chunk", type=int, default=256)
    t.add_argument("--grad-ckpt", type=int, default=1)
    t.add_argument("--lr-lora", type=float, default=DEFAULT_LR["lora"])
    t.add_argument("--lr-router", type=float, default=DEFAULT_LR["router"])
    t.add_argument("--lr-norms", type=float, default=DEFAULT_LR["norms"])
    t.add_argument("--warmup", type=int, default=10)
    t.add_argument("--lr-floor", type=float, default=0.1)
    t.add_argument("--clip", type=float, default=1.0)
    t.add_argument("--eval-rows", type=int, default=4)
    t.add_argument("--eval-every", type=int, default=25)
    t.add_argument("--ckpt-every", type=int, default=50)
    t.add_argument("--resume-from", type=Path, default=None)
    t.add_argument("--probe", action="store_true", help="solo mide velocidad/VRAM: sin evaluacion inicial ni guardados")
    t.add_argument("--gate-seconds", type=float, default=120.0)
    t.add_argument("--gate-micro-steps", type=int, default=2)
    t.add_argument("--tok-s-floor", type=float, default=1.0)
    t.add_argument("--export-merged", type=Path, default=None)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--max-minutes", type=float, default=0.0, help="tope de reloj del bucle: al llegar se para, se guarda el estado y se exporta (regla `time`, exit 0)")
    t.add_argument("--diverge-factor", type=float, default=0.0, help="si la KL held-out supera init_kl x factor se aborta (regla `divergence`, sin exportar); 0 = desactivado")
    return ap


def cmd_cache(a) -> int:
    dtype = torch.bfloat16 if a.dtype == "bf16" else torch.float32
    model = load_text_causal_lm(a.model_dir, dtype, a.device)
    rows = np.load(a.tokens, mmap_mode="r")
    if a.stats_rows and not a.stats_out:
        raise SystemExit("--stats-rows necesita --stats-out")
    meta = make_cache(model, np.asarray(rows), a.out, a.topk, a.micro_rows, a.device, stats_rows=a.stats_rows, stats_out=a.stats_out)
    print(json.dumps(meta))
    return EXIT_OK


def cmd_train(a) -> int:
    a.out.mkdir(parents=True, exist_ok=True)
    device = torch.device(a.device)
    dtype = torch.bfloat16 if a.dtype == "bf16" else torch.float32
    torch.manual_seed(a.seed)
    cache = TeacherCache(a.teacher_cache)
    rows_all = np.asarray(np.load(a.tokens, mmap_mode="r"))
    n_cache = cache.idx.shape[0]
    if rows_all.shape[0] < n_cache or rows_all.shape[1] != cache.idx.shape[1]:
        say("FALLO: los tokens no encajan con la cache del profesor", rows_all.shape, cache.idx.shape)
        return EXIT_BAD_INPUT
    rows_all = rows_all[:n_cache]
    n_eval = min(a.eval_rows, max(1, n_cache // 4))
    train_idx, eval_idx = np.arange(0, n_cache - n_eval), np.arange(n_cache - n_eval, n_cache)
    model = load_text_causal_lm(a.model_dir, dtype, a.device)
    cfg_experts = int(read_config(a.model_dir)[1]["num_experts"])
    if cache.meta.get("model_experts") and cache.meta["model_experts"] == cfg_experts:
        say("AVISO: la cache del profesor y el alumno tienen el mismo numero de expertos; la cache debe salir del modelo SIN podar")
    n_lora = apply_lora(model, a.rank, a.alpha, experts=not a.no_expert_lora)
    groups = mark_trainable(model)
    lr = {"lora": a.lr_lora, "router": a.lr_router, "norms": a.lr_norms}
    try:
        opt = make_optimizer(groups, lr, device, None if a.fused < 0 else bool(a.fused), kind=a.optimizer)
    except OptimizerUnavailable as e:
        say("FALLO (infraestructura):", e)
        return EXIT_BAD_INPUT
    audit = startup_audit(model, nn.Module(), groups, opt)                 # sin profesor residente: la cache lo sustituye
    audit["lora_modules"] = n_lora
    (a.out / "audit.json").write_text(json.dumps(audit, indent=1) + "\n", encoding="utf-8", newline="\n")
    if audit["status"] != "pass":
        say("FALLO en la auditoria de arranque:", audit["failures"])
        return EXIT_GATE
    say("auditoria OK:", {k: audit[k] for k in ("trainable_params", "frozen_params", "optimizer", "est_gib")})
    softcap = getattr(model.config, "final_logit_softcapping", None)
    W = model.lm_head.weight
    if a.grad_ckpt:
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except Exception as e:  # noqa: BLE001
            say("AVISO: no se pudo activar el checkpoint de capas:", type(e).__name__)

    def fwd_bwd(idx_rows, weight: float = 1.0):
        ids = torch.from_numpy(rows_all[idx_rows]).long().to(device)
        ti, tl = cache.get(idx_rows, device)
        h = model.model(input_ids=ids).last_hidden_state
        ce, kl = topk_kd_loss(h, W, ti, tl, softcap, a.chunk, grad=True)
        (ce * weight).backward()
        return float(ce.detach()), int(ids.numel())

    @torch.no_grad()
    def evaluate() -> float:
        model.eval()
        tot, n = 0.0, 0
        for s in range(0, len(eval_idx), max(1, a.micro_rows)):
            r = eval_idx[s:s + max(1, a.micro_rows)]
            ids = torch.from_numpy(rows_all[r]).long().to(device)
            ti, tl = cache.get(r, device)
            _, kl = topk_kd_loss(model.model(input_ids=ids).last_hidden_state, W, ti, tl, softcap, a.chunk, grad=False)
            tot += kl * len(r)
            n += len(r)
        model.train()
        return tot / n

    state = {"step": 0}
    if a.resume_from:
        meta = load_training_state(a.resume_from, groups, opt)
        state["step"] = int(meta["step"])
        say("reanudado desde", a.resume_from, "paso", state["step"])
    m2 = minute2_gate(model, lambda r: fwd_bwd(r), train_idx, a, device, a.out / "gate_minute2.json", opt, groups)
    say("puerta del minuto 2:", {k: m2.get(k) for k in ("status", "tok_s", "peak_allocated_gib", "optimizer_state_resident", "reason")})
    if m2["status"] != "pass":
        return EXIT_GATE
    opt = rebuild_optimizer_after_gate(opt, m2, groups, lr, device, a)
    if a.resume_from and state["step"]:
        load_training_state(a.resume_from, groups, opt)          # la puerta no toca un estado cargado, pero se reaplica por si el optimizador se reconstruyo
    init_kl = None if a.probe else evaluate()
    if init_kl is not None:
        jlog(a.out / "evals.jsonl", {"step": state["step"], "kl_heldout": init_kl})
        say(f"paso {state['step']}: KL held-out (soporte top-k) = {init_kl:.4f}")
    t_start, step0 = time.time(), state["step"]
    best = [init_kl if init_kl is not None else float("inf"), state["step"]]
    final = {"rule": "completed", "exit_code": EXIT_OK}
    try:
        for step in range(step0, a.steps):
            if a.max_minutes and (time.time() - t_start) / 60.0 >= a.max_minutes:
                final = {"rule": "time", "exit_code": EXIT_OK, "reason": f"tope de {a.max_minutes:.1f} min alcanzado en el paso {state['step']}"}
                break
            for pg in opt.param_groups:
                pg["lr"] = pg["base_lr"] * lr_factor(step, a.steps, a.warmup, a.lr_floor)
            batch = train_idx[(np.arange(a.rows_per_step) + step * a.rows_per_step) % len(train_idx)]
            tot, nt = 0.0, 0
            for s in range(0, len(batch), a.micro_rows):
                r = batch[s:s + a.micro_rows]
                l, n = fwd_bwd(r, weight=len(r) / len(batch))
                tot += l * len(r) / len(batch)
                nt += n
            norms = clip_group_norms(groups, a.clip)
            if not all(math.isfinite(v) for v in norms.values()):
                final = {"rule": "divergence", "exit_code": EXIT_OK, "reason": f"norma de gradiente no finita en el paso {step + 1}"}
                break
            opt.step()
            for p in model.parameters():
                p.grad = None
            peak = _peak_gib(device)[0]
            jlog(a.out / "train_log.jsonl", {"step": step + 1, "ce": tot, "tok": nt, "lr": opt.param_groups[0]["lr"], "gnorm": {k: round(v, 4) for k, v in norms.items()},
                                             "peak_gib": peak, "elapsed_s": round(time.time() - t_start, 1)})
            state["step"] = step + 1
            if (step + 1) % a.eval_every == 0 or step + 1 == a.steps:
                kl = evaluate()
                jlog(a.out / "evals.jsonl", {"step": step + 1, "kl_heldout": kl})
                say(f"paso {step + 1}: ce={tot:.4f} KL held-out={kl:.4f}")
                if kl < best[0]:
                    best = [kl, step + 1]
                if a.diverge_factor and init_kl is not None and (not math.isfinite(kl) or kl > init_kl * a.diverge_factor):
                    final = {"rule": "divergence", "exit_code": EXIT_OK, "reason": f"KL held-out {kl:.4f} > {a.diverge_factor} x init {init_kl:.4f}"}
                    break
            if not a.probe and (step + 1) % a.ckpt_every == 0 and step + 1 < a.steps:
                save_training_state(a.out / "training_state", groups, opt, step + 1, {"loss": tot})
    except Exception as e:  # noqa: BLE001
        err = f"{type(e).__name__}: {str(e)[:300]}"
        say("EXCEPCION tras el paso completado", state["step"], err)
        print(traceback.format_exc(), flush=True)
        final = {"rule": "exception", "exit_code": EXIT_RUNTIME, "reason": err, "oom": _is_oom(e)}
        for p in model.parameters():
            p.grad = None
        gc.collect()
    final.update(step=state["step"], seconds=round(time.time() - t_start, 1), init_kl=init_kl, best=best, optimizer=a.optimizer, probe=bool(a.probe))
    if not a.probe and final["rule"] != "divergence" and state["step"] > step0:
        finite = all(bool(torch.isfinite(p.detach()).all()) for ps in groups.values() for _, p in ps)
        if finite:
            save_training_state(a.out / "training_state", groups, opt, state["step"], {"final": True})
            final["training_state"] = "training_state/"
            if a.export_merged and final["exit_code"] == EXIT_OK:
                final["merged"] = merge_and_save(model, a.model_dir, a.export_merged)
    (a.out / "final.json").write_text(json.dumps(final, indent=1) + "\n", encoding="utf-8", newline="\n")
    say("final:", {k: final[k] for k in ("rule", "step", "best", "exit_code")})
    return final["exit_code"]


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    return {"cache": cmd_cache, "train": cmd_train}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
