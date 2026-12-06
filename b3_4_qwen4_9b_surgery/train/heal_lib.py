"""heal_lib — piezas del healing Nivel 1 de Qwen4-9B-v2-BF16 (diseno: infra/scaleway-train/HEALING_N1_DESIGN.md).

Solo depende de torch, numpy, safetensors y transformers (el modelo es el oficial `qwen4_moe`, sin codigo propio del modelo):
  - LoRA propio: `LoRALinear` (atencion, DeltaNet, expertos compartidos) y `ExpertDelta` (parametrizacion sobre los tensores
    fusionados de los 48 expertos: W_eff = bf16(W + escala * B@A), igual que la fusion de `merge_heal_n1.py`).
  - Grupos de parametros con LR diferenciado y recorte de gradiente POR GRUPO.
  - `MasterAdamW`: el modelo sigue en BF16 puro; el optimizador guarda maestros fp32 (AdamW fusionado en GPU).
  - CE por trozos (`chunked_ce`): nunca se materializan los logits completos del vocabulario de 248 K.
  - Datos empaquetados y evaluacion held-out (mismas convenciones que scripts/eval_9b_local.py).
  - `StopController`: criterios de parada de la Tanda 1 (exito, aborto del paso 100, divergencia, empeoramiento, sobreajuste,
    meseta, presupuesto), puros y probados sin GPU.
Todo es probado en CPU con un modelo diminuto (tests/test_heal_n1.py).
"""
from __future__ import annotations

import json
import math
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

# Los kernels del Hub (paquete `kernels`, que `transformers` activa por defecto si esta instalado) se DESCARGAN al llamar a `model.train()`.
# En la Tanda 1 fallo exactamente ahi (HF_HUB_OFFLINE=1: no se puede bajar `kernels-community/fla`) a los 154 s. Son ademas codigo binario
# remoto sin verificar. Se desactivan: DeltaNet usa el `flash-linear-attention` de pip, que `transformers` resuelve al importar (prioridad 2).
os.environ["USE_HUB_KERNELS"] = "NO"

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import parametrize
from torch.utils.checkpoint import checkpoint

EOS = 248044
ROW = 2048

# ----------------------------------------------------------------------------------------------------------- politica de LR
# Puntos de partida SIN respaldo experimental (el Gate 0 los comprueba con 10 pasos). Razon del reparto: las filas raras de la tabla
# PLE reciben pocas actualizaciones en 24 M tokens (necesitan LR alto), pero lo que la LEE (proyecciones PLE compartidas), los routers
# y las hyper-connections es compartido por todos los slots, incluidos los que NO se ven: se mantienen conservadores para no
# desalinearlos.
LR_POLICY = {"ple_table": 1e-3, "lora": 2e-4, "ple_proj": 3e-5, "routers": 2e-5, "hc": 1e-5, "norms": 1e-5}
GROUP_PATTERNS = [  # el primero que encaja gana
    ("ple_table", r"ple\.ple_embedding\.ngram_embedding\.weight$"),
    ("ple_proj", r"\.ple\.(key_proj|value_proj|norm_key|norm_query|norm_conv|conv1d)\.weight$"),
    ("routers", r"mlp\.gate\.weight$|mlp\.shared_expert_gate\.weight$"),
    ("hc", r"hyper_connection"),
    ("norms", r"self_attn\.(q_norm|k_norm)\.weight$|linear_attn\.norm\.weight$"),
    ("lora", r"(^|\.)lora_(A|B)$|\.parametrizations\.(gate_up_proj|down_proj)\.0\.(A|B)$"),
]
LORA_LINEAR_PATTERNS = {
    "attn": r"(^|\.)layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)$",
    "deltanet": r"(^|\.)layers\.\d+\.linear_attn\.(in_proj_qkv|in_proj_z|out_proj)$",
    "shared": r"(^|\.)layers\.\d+\.mlp\.shared_expert\.(gate_proj|up_proj|down_proj)$",
}


@dataclass
class HealConfig:
    r_attn: int = 16
    r_deltanet: int = 16
    r_experts: int = 16
    r_shared: int = 16
    lora_alpha_over_r: float = 2.0     # alpha = 32 con r = 16 -> escala 2
    lr: dict = field(default_factory=lambda: dict(LR_POLICY))
    betas: tuple = (0.9, 0.99)
    eps: float = 1e-8
    warmup_steps: int = 20
    lr_floor: float = 0.1              # el coseno termina en el 10 % del pico
    clip_norm: float = 1.0
    aux_coef: float = 1e-3             # router_aux_loss_coef de config.json
    aux_sample_tokens: int = 2048
    ce_chunk: int = 1024


# ----------------------------------------------------------------------------------------------------------- LoRA
class LoRALinear(nn.Module):
    """y = base(x) + escala * (x A^T) B^T. `base` congelada; A [r,in] (uniforme 1/sqrt(in)), B [out,r] a cero."""

    def __init__(self, base: nn.Linear, r: int, scale: float):
        super().__init__()
        self.base, self.r, self.scale = base, r, scale
        w = base.weight
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, dtype=w.dtype, device=w.device).uniform_(-1 / math.sqrt(base.in_features), 1 / math.sqrt(base.in_features)))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, dtype=w.dtype, device=w.device))

    @property
    def weight(self):  # por si el modelo lee `.weight` directamente
        return self.base.weight

    @property
    def in_features(self):
        return self.base.in_features

    @property
    def out_features(self):
        return self.base.out_features

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scale

    def delta(self):  # [out,in] en fp32
        return self.scale * (self.lora_B.float() @ self.lora_A.float())


class ExpertDelta(nn.Module):
    """Parametrizacion de un tensor de expertos fusionados [E,out,in]: W_eff = (W + escala * B@A por experto) redondeado a la dtype de W."""

    def __init__(self, E: int, out_f: int, in_f: int, r: int, scale: float, dtype, device):
        super().__init__()
        self.scale = scale
        b = 1 / math.sqrt(in_f)
        self.A = nn.Parameter(torch.empty(E, r, in_f, dtype=dtype, device=device).uniform_(-b, b))
        self.B = nn.Parameter(torch.zeros(E, out_f, r, dtype=dtype, device=device))

    def delta(self):
        return self.scale * torch.einsum("eor,eri->eoi", self.B.float(), self.A.float())

    def forward(self, W):
        return (W.float() + self.delta()).to(W.dtype)


def inject_lora(model: nn.Module, cfg: HealConfig) -> dict:
    """Envuelve los lineales objetivo y parametriza los expertos. Devuelve el registro {linears, experts} con sus rutas."""
    scale = cfg.lora_alpha_over_r
    ranks = {"attn": cfg.r_attn, "deltanet": cfg.r_deltanet, "shared": cfg.r_shared}
    reg = {"linears": {}, "experts": {}}
    for path, mod in list(model.named_modules()):
        if not isinstance(mod, nn.Linear):
            continue
        for kind, pat in LORA_LINEAR_PATTERNS.items():
            if re.search(pat, path):
                parent_path, _, child = path.rpartition(".")
                wrapper = LoRALinear(mod, ranks[kind], scale)
                setattr(model.get_submodule(parent_path), child, wrapper)
                reg["linears"][path] = kind
    for path, mod in list(model.named_modules()):
        if re.search(r"(^|\.)layers\.\d+\.mlp\.experts$", path) and hasattr(mod, "gate_up_proj"):
            for attr in ("gate_up_proj", "down_proj"):
                W = getattr(mod, attr)
                E, o, i = W.shape
                W.requires_grad_(False)
                parametrize.register_parametrization(mod, attr, ExpertDelta(E, o, i, cfg.r_experts, scale, W.dtype, W.device))
            reg["experts"][path] = cfg.r_experts
    return reg


def select_trainable(model: nn.Module) -> dict[str, list[tuple[str, nn.Parameter]]]:
    """Congela todo y activa solo los grupos de GROUP_PATTERNS. Devuelve {grupo: [(nombre, parametro)]} (disjuntos)."""
    for p in model.parameters():
        p.requires_grad_(False)
    groups: dict[str, list] = {g: [] for g, _ in GROUP_PATTERNS}
    for name, p in model.named_parameters():
        for g, pat in GROUP_PATTERNS:
            if re.search(pat, name):
                p.requires_grad_(True)
                groups[g].append((name, p))
                break
    return groups


def group_counts(groups) -> dict[str, int]:
    return {g: sum(p.numel() for _, p in ps) for g, ps in groups.items()}


# ----------------------------------------------------------------------------------------------------------- optimizador
class MasterAdamW:
    """AdamW con maestros fp32 por parametro; el modelo conserva su dtype (BF16). LR por grupo x factor del calendario."""

    def __init__(self, groups, cfg: HealConfig, fused: bool | None = None):
        self.cfg = cfg
        self.entries = []   # (grupo, nombre, parametro, maestro)
        pgroups = []
        for g, ps in groups.items():
            if not ps:
                continue
            masters = []
            for name, p in ps:
                m = p.detach().float().clone().requires_grad_(True)
                self.entries.append((g, name, p, m))
                masters.append(m)
            pgroups.append({"params": masters, "lr": cfg.lr[g], "base_lr": cfg.lr[g], "weight_decay": 0.0, "group": g})
        fused = torch.cuda.is_available() and all(p.is_cuda for _, _, p, _ in self.entries) if fused is None else fused
        self.opt = torch.optim.AdamW(pgroups, betas=cfg.betas, eps=cfg.eps, fused=fused)
        self.steps = 0

    def zero_grad(self):
        for _, _, p, m in self.entries:
            p.grad = None
            m.grad = None

    def step(self, lr_factor: float):
        for pg in self.opt.param_groups:
            pg["lr"] = pg["base_lr"] * lr_factor
        for _, _, p, m in self.entries:
            if p.grad is not None:
                m.grad = p.grad.float()
                p.grad = None
        self.opt.step()
        with torch.no_grad():
            for _, _, p, m in self.entries:
                p.copy_(m)
                m.grad = None
        self.steps += 1

    def state_dict(self) -> dict:
        return {"masters": {name: m.detach().cpu() for _, name, _, m in self.entries}, "opt": self.opt.state_dict(), "steps": self.steps}

    def load_state_dict(self, sd: dict):
        with torch.no_grad():
            for _, name, p, m in self.entries:
                m.copy_(sd["masters"][name].to(m.device))
                p.copy_(m)
        self.opt.load_state_dict(sd["opt"])
        self.steps = sd["steps"]


def lr_factor(step: int, total: int, warmup: int, floor: float) -> float:
    """Calentamiento lineal y coseno hasta `floor` (factor del LR pico). step es el indice 0-based del paso a ejecutar."""
    if step < warmup:
        return (step + 1) / warmup
    t = min(1.0, (step - warmup) / max(1, total - warmup))
    return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * t))


def clip_group_norms(groups, max_norm: float) -> dict[str, float]:
    """Recorta el gradiente de CADA grupo a `max_norm` (norma L2 del grupo) y devuelve las normas previas al recorte."""
    norms = {}
    for g, ps in groups.items():
        grads = [p.grad for _, p in ps if p.grad is not None]
        if not grads:
            norms[g] = 0.0
            continue
        n = torch.sqrt(sum((x.float() ** 2).sum() for x in grads))
        norms[g] = float(n)
        if math.isfinite(norms[g]) and norms[g] > max_norm:
            for x in grads:
                x.mul_(max_norm / (norms[g] + 1e-6))
    return norms


# ----------------------------------------------------------------------------------------------------------- perdida
def _ce_sum(h, W, y):
    return F.cross_entropy(F.linear(h, W).float(), y, reduction="sum", ignore_index=-100)


def chunked_ce(hidden: torch.Tensor, weight: torch.Tensor, labels: torch.Tensor, chunk: int = 1024) -> torch.Tensor:
    """CE media sobre las posiciones con etiqueta != -100, calculada por trozos (los logits de cada trozo se recomputan en el backward)."""
    n_valid = (labels != -100).sum().clamp_min(1)
    total = hidden.new_zeros((), dtype=torch.float32)
    for s in range(0, hidden.shape[0], chunk):
        e = s + chunk
        total = total + checkpoint(_ce_sum, hidden[s:e], weight, labels[s:e], use_reentrant=False)
    return total / n_valid


def load_balance(logits: torch.Tensor, top_k: int) -> torch.Tensor:
    """Perdida de balanceo tipo Switch: E * sum_e f_e * P_e (f = fraccion enrutada, sin gradiente; P = probabilidad media)."""
    E = logits.shape[-1]
    probs = torch.softmax(logits.float(), dim=-1)
    idx = probs.topk(top_k, dim=-1).indices
    f = torch.zeros(E, device=logits.device).scatter_add_(0, idx.reshape(-1), torch.ones(idx.numel(), device=logits.device)) / idx.numel()
    return E * (f.detach() * probs.mean(0)).sum()


class RouterAux:
    """Hooks sobre `mlp.gate`: perdida de balanceo sobre una submuestra de tokens, con gradiente SOLO hacia el router
    (la entrada se separa del grafo: no guarda activaciones grandes y es inmune al recomputo del checkpoint)."""

    def __init__(self, model: nn.Module, top_k: int, sample: int = 2048):
        self.top_k, self.sample, self.enabled, self.terms = top_k, sample, False, []
        self.handles = [m.register_forward_hook(self._hook) for n, m in model.named_modules() if n.endswith("mlp.gate")]

    def _hook(self, mod, args, out):
        # El hook hace EXACTAMENTE las mismas operaciones en la pasada original y en el recomputo del checkpoint (si no, PyTorch
        # detecta distinto numero de tensores guardados); solo la pasada original (`enabled`) conserva el termino.
        if not torch.is_grad_enabled():
            return
        x = args[0].detach().reshape(-1, args[0].shape[-1])[: self.sample]
        term = load_balance(F.linear(x, mod.weight), self.top_k)
        if self.enabled:
            self.terms.append(term)

    def pop(self) -> torch.Tensor | None:
        t, self.terms = self.terms, []
        return sum(t) / len(t) if t else None


def lm_loss(model, ids: torch.Tensor, cfg: HealConfig, aux: RouterAux | None = None):
    """ids [B,T] -> (perdida total, CE, aux). El modelo base se llama SIN lm_head: la CE se calcula por trozos."""
    if aux:
        aux.enabled = True
    out = model.model(input_ids=ids, use_cache=False)
    if aux:
        aux.enabled = False
    h = out.last_hidden_state
    H = h.shape[-1]
    ce = chunked_ce(h[:, :-1].reshape(-1, H), model.lm_head.weight, ids[:, 1:].reshape(-1), cfg.ce_chunk)
    a = aux.pop() if aux else None
    return (ce + cfg.aux_coef * a if a is not None else ce), ce.detach(), (a.detach() if a is not None else None)


def enable_checkpointing(model):
    fn = getattr(model, "activation_checkpointing_enable", None)
    try:
        if fn is not None:
            fn(activation_checkpointing_kwargs={"use_reentrant": False})
            return
    except TypeError:
        pass
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})


# ----------------------------------------------------------------------------------------------------------- datos
class PackedRows:
    """Filas de ROW tokens (uint32) en memmap; permutacion fija por semilla; el paso k usa las filas order[k*rows:(k+1)*rows]
    (reanudable: basta el indice de paso). 364 pasos x 32 filas = 11.648 filas de las 11.678 del corpus = una sola pasada de 23,9 M tokens."""

    def __init__(self, path, seed: int = 1234):
        self.arr = np.load(path, mmap_mode="r")
        self.n, self.row_len = self.arr.shape
        self.order = np.random.default_rng(seed).permutation(self.n)

    def step_rows(self, step: int, rows: int) -> torch.Tensor:
        idx = self.order[(step * rows + np.arange(rows)) % self.n]
        return torch.from_numpy(np.asarray(self.arr[np.sort(idx)]).astype(np.int64))


def split_micro(x: torch.Tensor, micro_rows: int):
    return list(torch.split(x, micro_rows, dim=0))


# ----------------------------------------------------------------------------------------------------------- evaluacion held-out
def ppl_summary(nll: torch.Tensor, domains: list[str]) -> dict:
    """nll [N,T-1] -> PPL como en eval_9b_local.py/e2_eval_v2.py: base8 = 8 primeros chunks, all16, por dominio, en_extra, en_all10."""
    g = lambda idx: round(math.exp(float(nll[idx].mean())), 3)  # noqa: E731
    N = nll.shape[0]
    res = {"base8": g(slice(0, min(8, N))), "per_chunk": [round(math.exp(float(nll[i].mean())), 2) for i in range(N)]}
    if N >= 16:
        res["all16"] = g(slice(0, N))
    for d in dict.fromkeys(domains[:N]):
        idx = [i for i, x in enumerate(domains[:N]) if x == d]
        res[d] = g(idx)
    en10 = [i for i, x in enumerate(domains[:N]) if x in ("en", "en_extra")]
    if en10:
        res["en_all10"] = g(en10)
    return res


@torch.no_grad()
def eval_heldout(model, ids: torch.Tensor, domains: list[str], light: bool = False, batch: int = 8, seg: int = 128) -> dict:
    """PPL held-out. light=True evalua solo los 8 chunks base (base8). Deja el modelo en el modo en que estaba."""
    was = model.training
    model.eval()
    dev = next(model.parameters()).device
    N, T = ids.shape
    n = min(8, N) if light else N
    nll = torch.zeros(n, T - 1)
    for i in range(0, n, batch):
        x = ids[i:min(i + batch, n)].to(dev)
        h = model.model(input_ids=x, use_cache=False).last_hidden_state
        for j in range(x.shape[0]):
            for s in range(0, T - 1, seg):
                e = min(s + seg, T - 1)
                lp = torch.log_softmax(F.linear(h[j, s:e], model.lm_head.weight).float(), dim=-1)
                nll[i + j, s:e] = (-lp.gather(1, x[j, s + 1:e + 1].unsqueeze(1)).squeeze(1)).cpu()
    model.train(was)
    return ppl_summary(nll, domains)


# ----------------------------------------------------------------------------------------------------------- estado / checkpoints
def trainable_tensors(model: nn.Module, groups) -> dict[str, torch.Tensor]:
    return {name: p.detach().cpu().contiguous() for ps in groups.values() for name, p in ps}


def save_weights(path, model, groups, meta: dict):
    from safetensors.torch import save_file
    t = trainable_tensors(model, groups)
    save_file(t, str(path), metadata={k: json.dumps(v) for k, v in meta.items()})
    return len(t)


def load_weights(path, model, groups) -> int:
    from safetensors.torch import load_file
    sd = load_file(str(path))
    n = 0
    with torch.no_grad():
        for ps in groups.values():
            for name, p in ps:
                p.copy_(sd[name].to(p.device, p.dtype))
                n += 1
    assert n == len(sd), (n, len(sd))
    return n


# ----------------------------------------------------------------------------------------------------------- criterios de parada
@dataclass
class StopCfg:
    ref_base8: float = 20.769           # v2 en CPU fp32 (reference.json)
    teacher_base8: float = 6.922
    teacher_all16: float = 7.447
    gate_ratio: float = 2.5
    proxy_margin: float = 0.03          # margen de seguridad GPU(bf16) -> arnes CPU fp32 (ruido residual tras calibrar el sesgo)
    bias_base8: float = 1.0             # sesgo medido en el Gate 0: PPL proxy en GPU / PPL de v2 en CPU fp32 (base8)
    bias_all16: float = 1.0
    abort_step: int = 100
    abort_base8: float = 19.5
    div_loss_factor: float = 1.5
    div_loss_steps: int = 10
    div_gn_factor: float = 50.0
    div_gn_window: int = 20
    worsen_factor: float = 1.05
    worsen_consecutive: int = 2
    overfit_consecutive: int = 2
    plateau_after_step: int = 150
    plateau_window: int = 75
    plateau_min_improve: float = 0.01
    success_consecutive: int = 2
    max_seconds: float = 130 * 60
    rate_eur_h: float = 2.8665
    max_eur: float = 6.5

    @property
    def gate_base8(self):
        return self.teacher_base8 * self.gate_ratio

    @property
    def gate_all16(self):
        return self.teacher_all16 * self.gate_ratio

    @property
    def success_base8(self):   # en unidades del PROXY (GPU): el umbral de CPU x sesgo medido x (1 - margen)
        return self.gate_base8 * (1 - self.proxy_margin) * self.bias_base8

    @property
    def success_all16(self):
        return self.gate_all16 * (1 - self.proxy_margin) * self.bias_all16


@dataclass
class Decision:
    rule: str
    reason: str
    export: str = "best"      # 'best' (checkpoint con menor base8) o 'last'


class StopController:
    def __init__(self, cfg: StopCfg):
        self.c = cfg
        self.losses, self.gn = [], {}
        self.best = (float("inf"), -1)         # (base8, paso)
        self.hist = []                         # (paso, base8)
        self.worsen = self.success = self.overfit = 0
        self.full_hist = []                    # (paso, en_extra, loss_ema)
        self.abort_checked = False
        self.high_loss = 0

    def on_step(self, step: int, loss: float, group_norms: dict | None = None) -> Decision | None:
        c = self.c
        if not math.isfinite(loss):
            return Decision("divergence", "perdida no finita", "best")
        self.losses.append(loss)
        init = float(np.mean(self.losses[:3])) if len(self.losses) >= 3 else None
        if init is not None:
            self.high_loss = self.high_loss + 1 if loss > c.div_loss_factor * init else 0
            if self.high_loss >= c.div_loss_steps:
                return Decision("divergence", f"perdida > {c.div_loss_factor}x la inicial durante {c.div_loss_steps} pasos", "best")
        for g, v in (group_norms or {}).items():
            h = self.gn.setdefault(g, [])
            if not math.isfinite(v):
                return Decision("divergence", f"norma de gradiente no finita en {g}", "best")
            if len(h) >= c.div_gn_window:
                med = float(np.median(h[-c.div_gn_window:]))
                if med > 0 and v > c.div_gn_factor * med:
                    return Decision("divergence", f"norma de gradiente de {g} = {v:.3g} > {c.div_gn_factor}x su mediana {med:.3g}", "best")
            h.append(v)
        return None

    def on_eval(self, step: int, ev: dict, kind: str, loss_ema: float | None = None) -> Decision | None:
        c = self.c
        b8 = ev["base8"]
        self.hist.append((step, b8))
        if b8 < self.best[0]:
            self.best = (b8, step)
        # 1) aborto del paso 100: sin mejora clara no hay esperanza razonable
        if not self.abort_checked and step >= c.abort_step:
            self.abort_checked = True
            thr = c.abort_base8 * c.bias_base8
            if b8 > thr:
                return Decision("abort_step100", f"base8 {b8:.2f} > {thr:.2f} en el paso {step} (mejora < {100 * (1 - c.abort_base8 / c.ref_base8):.0f} % sobre v2 = {c.ref_base8})", "best")
        # 2) empeoramiento sostenido frente al mejor
        self.worsen = self.worsen + 1 if b8 > self.best[0] * c.worsen_factor else 0
        if self.worsen >= c.worsen_consecutive:
            return Decision("worsen", f"base8 {b8:.2f} > {c.worsen_factor}x el mejor ({self.best[0]:.2f}) en {self.worsen} evaluaciones seguidas", "best")
        # 3) exito anticipado (evaluaciones completas: necesitan all16)
        if kind == "full" and "all16" in ev:
            ok = b8 <= c.success_base8 and ev["all16"] <= c.success_all16
            self.success = self.success + 1 if ok else 0
            if self.success >= c.success_consecutive:
                return Decision("success", f"base8 {b8:.2f} <= {c.success_base8:.2f} y all16 {ev['all16']:.2f} <= {c.success_all16:.2f} en {self.success} evaluaciones completas", "last")
            # 4) sobreajuste: EN extra sube mientras la perdida de entrenamiento baja
            if loss_ema is not None and "en_extra" in ev:
                if self.full_hist and ev["en_extra"] > self.full_hist[-1][1] and loss_ema < self.full_hist[-1][2]:
                    self.overfit += 1
                else:
                    self.overfit = 0
                self.full_hist.append((step, ev["en_extra"], loss_ema))
                if self.overfit >= c.overfit_consecutive:
                    return Decision("overfit", f"en_extra sube y la perdida de entrenamiento baja en {self.overfit} evaluaciones completas", "best")
        # 5) meseta (solo si todavia no se pasa la puerta)
        if step >= c.plateau_after_step and self.best[0] > c.gate_base8 * c.bias_base8:
            then = [x for s, x in self.hist if s <= step - c.plateau_window]
            if then:
                best_then = min(then)
                if (best_then - self.best[0]) / best_then < c.plateau_min_improve:
                    return Decision("plateau", f"mejora < {100 * c.plateau_min_improve:.0f} % de base8 en {c.plateau_window} pasos (mejor {self.best[0]:.2f})", "best")
        return None

    def on_time(self, elapsed_s: float) -> Decision | None:
        c = self.c
        if elapsed_s >= c.max_seconds:
            return Decision("budget_time", f"{elapsed_s / 60:.0f} min >= {c.max_seconds / 60:.0f} min de entrenamiento", "last")
        spent = elapsed_s / 3600 * c.rate_eur_h
        if spent >= c.max_eur:
            return Decision("budget_eur", f"gasto estimado {spent:.2f} EUR >= {c.max_eur} EUR", "last")
        return None


# ----------------------------------------------------------------------------------------------------------- utilidades
@dataclass
class Session:
    model: nn.Module
    cfg: HealConfig
    reg: dict
    groups: dict
    aux: RouterAux | None
    device: str
    eos: int | None = None

    def opt_zero(self):
        for ps in self.groups.values():
            for _, p in ps:
                p.grad = None


def make_session(model: nn.Module, cfg: HealConfig, device: str, checkpointing: bool = True, with_aux: bool = True) -> Session:
    """Inyecta los LoRA, congela todo salvo los grupos entrenables y deja el modelo en train()."""
    if checkpointing:
        enable_checkpointing(model)
    reg = inject_lora(model, cfg)
    groups = select_trainable(model)
    model.train()
    assert not getattr(model, "use_kernels", False), "los kernels del Hub deben estar desactivados (USE_HUB_KERNELS=NO)"
    aux = RouterAux(model, model.config.num_experts_per_tok, cfg.aux_sample_tokens) if with_aux else None
    eos = model.config.eos_token_id
    return Session(model, cfg, reg, groups, aux, device, eos[0] if isinstance(eos, list) else eos)


def snapshot(sess: Session) -> dict:
    return {name: p.detach().clone() for ps in sess.groups.values() for name, p in ps}


def restore(sess: Session, snap: dict):
    with torch.no_grad():
        for ps in sess.groups.values():
            for name, p in ps:
                p.copy_(snap[name])
    sess.opt_zero()


def gpu_mem_gib() -> dict:
    if not torch.cuda.is_available():
        return {}
    return {"allocated": torch.cuda.memory_allocated() / 2**30, "max_allocated": torch.cuda.max_memory_allocated() / 2**30,
            "total": torch.cuda.get_device_properties(0).total_memory / 2**30}


def load_model(path, dtype=torch.bfloat16, device="cuda"):
    """Carga con el formato en disco de v2 (el WeightConverter de transformers renombra `ngram_embedding.shard_0`)."""
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(str(path), dtype=dtype)
    assert not getattr(m, "use_kernels", False), "los kernels del Hub deben estar desactivados (USE_HUB_KERNELS=NO)"
    m.config.use_cache = False
    return m.to(device)


def now() -> float:
    return time.perf_counter()
