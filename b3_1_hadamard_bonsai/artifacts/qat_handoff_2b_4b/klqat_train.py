#!/usr/bin/env python3
"""KL-QAT trainer for N3A-1 (Qwen3.5-2B / 4B ternary PQ2_0, Hadamard 512, g128).

  python klqat_train.py train --teacher-gguf T.gguf --student-gguf S_rot.gguf --data DATA --out OUT [--resume-from OUT/resume.pt]
  python klqat_train.py gate0 --out OUT          # tiny random model, CPU or GPU, seconds
  python klqat_train.py estimate --size 2b|4b    # analytic VRAM / time ESTIMATE (assumptions printed, not a measurement)

Loss = 0.85 * T^2 * KL(student || teacher) + 0.15 * CE, chunked over the ~248k vocab. Teacher = frozen BF16 on the same GPU.
Optimiser: torch AdamW (fused on CUDA) on fp32 masters, per-group LR and per-group grad clipping.
Exit codes: 0 finished (any stop rule, see final.json), 3 Gate 0 / minute-2 gate abort, 2 bad inputs,
4 exception/OOM inside the training loop (final.json rule "exception").
Never prints or stores credentials.
"""
from __future__ import annotations

import os

os.environ["USE_HUB_KERNELS"] = "NO"          # lessons of the Qwen4-9B healing run: before torch/transformers
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")   # must precede `import torch` (less fragmentation near the 80 GB limit)
os.environ.setdefault("PYTHONUTF8", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import argparse  # noqa: E402
import gc  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from dataclasses import dataclass, field  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from klqat_paths import ensure_paths  # noqa: E402

HERE = ensure_paths()
import klqat_model as M  # noqa: E402
import n3a1_config  # noqa: E402
from klqat_eval import eval_split  # noqa: E402

M.assert_no_hub_kernels()
EXIT_OK, EXIT_BAD_INPUT, EXIT_GATE = 0, 2, 3
EXIT_RUNTIME = 4                     # exception / OOM inside the training loop (final.json rule "exception")


def say(*a) -> None:
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def jlog(path: Path, rec: dict) -> None:
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(rec, sort_keys=True) + "\n")


# ------------------------------------------------------------------------------------------ schedule / clipping / optimiser
def lr_factor(step: int, total: int, warmup: int, floor: float) -> float:
    """Linear warm-up then cosine to `floor` (fraction of the peak LR). step = 0-based index of the step about to run."""
    if step < warmup:
        return (step + 1) / max(1, warmup)
    t = min(1.0, (step - warmup) / max(1, total - warmup))
    return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * t))


def clip_group_norms(groups: dict, max_norm: float) -> dict[str, float]:
    """Clip the gradient of EACH group to `max_norm` (group L2 norm); return pre-clip norms."""
    norms: dict[str, float] = {}
    for g, ps in groups.items():
        grads = [p.grad for _, p in ps if p.grad is not None]
        if not grads:
            norms[g] = 0.0
            continue
        n = float(torch.sqrt(sum((x.float() ** 2).sum() for x in grads)))
        norms[g] = n
        if math.isfinite(n) and n > max_norm:
            for x in grads:
                x.mul_(max_norm / (n + 1e-6))
    return norms


DEFAULT_LR = {"scales": 1e-4, "latent": 5e-5, "embd": 5e-5, "norms": 1e-5, "ssm": 1e-5}   # starting values, NOT tuned


OPTIMIZER_KINDS = ("adamw_torch_fused", "adamw8bit")
ADAMW8BIT_MIN_SIZE = 4096            # bitsandbytes default `min_8bit_size`: smaller tensors keep fp32 moments
_OOM_ERRORS = tuple(c for c in (getattr(torch, "OutOfMemoryError", None), getattr(torch.cuda, "OutOfMemoryError", None))
                    if isinstance(c, type))


_STEP_PHASE = {"in_opt_step": False}  # True only while train_step is inside opt.step() (weights possibly half-updated)


def _is_oom(e: BaseException) -> bool:
    return isinstance(e, _OOM_ERRORS) or (isinstance(e, RuntimeError) and "out of memory" in str(e).lower())


class OptimizerUnavailable(RuntimeError):
    """The requested optimizer backend (bitsandbytes) cannot be imported."""


def make_optimizer(groups: dict, lr: dict, device: torch.device, fused: bool | None = None,
                   kind: str = "adamw_torch_fused") -> torch.optim.Optimizer:
    """kind 'adamw_torch_fused' (default, unchanged: torch.optim.AdamW, fused on CUDA) | 'adamw8bit' (bitsandbytes AdamW8bit:
    block-wise 8-bit moments for tensors >= 4096 elements, fp32 moments for the smaller ones; `fused` is ignored)."""
    if kind not in OPTIMIZER_KINDS:
        raise ValueError(f"unknown optimizer kind {kind!r}; expected one of {OPTIMIZER_KINDS}")
    pgs = [{"params": [p for _, p in ps], "lr": lr[g], "base_lr": lr[g], "weight_decay": 0.0, "group": g}
           for g, ps in groups.items() if ps]
    if kind == "adamw8bit":
        try:                                   # lazy import: bitsandbytes is never imported unless this path is requested
            from bitsandbytes.optim import AdamW8bit
        except Exception as e:  # noqa: BLE001
            raise OptimizerUnavailable("optimizer 'adamw8bit' needs bitsandbytes (pip install bitsandbytes==0.50.2), but it cannot "
                                       f"be imported: {type(e).__name__}: {e}") from e
        return AdamW8bit(pgs, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0, min_8bit_size=ADAMW8BIT_MIN_SIZE)
    fused = (device.type == "cuda") if fused is None else fused
    return torch.optim.AdamW(pgs, betas=(0.9, 0.95), eps=1e-8, fused=fused)


# ------------------------------------------------------------------------------------------ memory telemetry / startup audit
def _is_cuda(device) -> bool:
    return str(device).startswith("cuda") and torch.cuda.is_available()


def _reset_peak(device) -> None:
    if _is_cuda(device):
        torch.cuda.reset_peak_memory_stats(device)


def _peak_gib(device) -> tuple[float | None, float | None]:
    """(max allocated, max reserved) in GiB since the last reset; (None, None) off CUDA."""
    if not _is_cuda(device):
        return None, None
    return torch.cuda.max_memory_allocated(device) / 2 ** 30, torch.cuda.max_memory_reserved(device) / 2 ** 30


def optimizer_kind(opt) -> str:
    if opt is None:
        return "none"
    if type(opt).__name__ == "AdamW8bit":
        return "adamw8bit"
    if isinstance(opt, torch.optim.AdamW):
        return "adamw_torch_fused"
    return type(opt).__name__


def _opt_params(opt) -> list:
    return [p for pg in opt.param_groups for p in pg["params"]]


def _opt_has_state(opt) -> bool:
    return any(len(s) > 0 for s in opt.state.values())


def _param_sums(opt) -> list[float]:
    """Cheap per-tensor checksum of the optimizer's parameters (no large temporaries)."""
    return [float(p.detach().sum()) for p in _opt_params(opt)]


def _param_abs_sums(opt) -> list[float]:
    """Per-tensor sum of absolute values (one transient of the size of the largest tensor, freed immediately)."""
    with torch.no_grad():
        return [float(p.detach().abs().sum()) for p in _opt_params(opt)]


def rebuild_optimizer_after_gate(opt, m2: dict, groups: dict, lr: dict, device, a):
    """After the minute-2 gate: if the gate stepped (lr = 0) and discarded the optimizer state, return a NEW optimizer built
    exactly like the original one (backend internals outside `opt.state` cannot be verified); otherwise (resume path with
    loaded state, or a gate that never stepped) return `opt` unchanged. The caller must rebind: opt = rebuild_...(opt, ...)."""
    if not m2.get("optimizer_state_discarded"):
        return opt
    del opt
    gc.collect()
    if _is_cuda(device):
        torch.cuda.empty_cache()
    return make_optimizer(groups, lr, device, None if a.fused < 0 else bool(a.fused), kind=a.optimizer)


def startup_audit(student, teacher, groups: dict, opt, kind: str | None = None) -> dict:
    """Parameter counts, an ESTIMATED static-memory breakdown and hard consistency checks between the teacher, the student's
    frozen/trainable parameters, `groups` and the optimizer. status == 'fail' must abort the run (EXIT_GATE)."""
    kind = kind or optimizer_kind(opt)
    GiB = 2 ** 30
    s_params, t_params = list(student.parameters()), list(teacher.parameters())
    trainable = [p for p in s_params if p.requires_grad]
    frozen = [p for p in s_params if not p.requires_grad]
    opt_params = _opt_params(opt)
    opt_ids = {id(p) for p in opt_params}
    group_ids = {id(p) for ps in groups.values() for _, p in ps}
    teacher_ids = {id(p) for p in t_params}
    frozen_ids = {id(p) for p in frozen}
    failures: list[str] = []
    n = sum(1 for p in t_params if p.requires_grad)
    if n:
        failures.append(f"{n} teacher parameter tensor(s) have requires_grad=True (the teacher must be frozen)")
    n = len(opt_ids & teacher_ids)
    if n:
        failures.append(f"{n} teacher parameter tensor(s) are present in the optimizer")
    n = len(opt_ids & frozen_ids)
    if n:
        failures.append(f"{n} frozen (non-trainable) student parameter tensor(s) are present in the optimizer")
    n = sum(1 for p in opt_params if not p.requires_grad)
    if n:
        failures.append(f"{n} parameter tensor(s) in the optimizer have requires_grad=False")
    if opt_ids != group_ids:
        failures.append(f"optimizer params != params in groups ({len(opt_ids - group_ids)} tensor(s) only in the optimizer, "
                        f"{len(group_ids - opt_ids)} only in groups)")

    def _bytes(ps) -> int:
        return sum(p.numel() * p.element_size() for p in ps)

    n_opt = sum(p.numel() for p in opt_params)
    if kind == "adamw8bit":
        big = sum(p.numel() for p in opt_params if p.numel() >= ADAMW8BIT_MIN_SIZE)
        opt_bytes = 2 * big + 8 * (n_opt - big)
        opt_note = f"~2 B/param (two uint8 moments) for tensors >= {ADAMW8BIT_MIN_SIZE} elements, 8 B/param for the smaller ones"
    else:
        opt_bytes = 8 * n_opt
        opt_note = "8 B/param (fp32 m and v)"
    est = {"teacher_weights": _bytes(t_params) / GiB, "student_master_weights": _bytes(s_params) / GiB,
           "gradients": _bytes(trainable) / GiB, "optimizer_state": opt_bytes / GiB}
    est["total_static"] = sum(est.values())
    return {"check": "startup_audit", "status": "pass" if not failures else "fail", "failures": failures,
            "optimizer": kind, "optimizer_class": type(opt).__name__,
            "trainable_params": sum(p.numel() for p in trainable), "frozen_params": sum(p.numel() for p in frozen),
            "teacher_params": sum(p.numel() for p in t_params), "optimizer_params": n_opt,
            "teacher_dtypes": sorted({str(p.dtype) for p in t_params}), "est_gib": est, "optimizer_state_assumption": opt_note,
            "note": "ESTIMATE of static tensors only (no activations, checkpoint boundaries, logit chunks, embedding transients or "
                    "CUDA context); the measured peaks are in gate_minute2.json and train_log.jsonl"}


# ------------------------------------------------------------------------------------------ data rows
class PackedRows:
    """Deterministic row sampler: row index of global position p = perm_{p // N}[p % N], perm_e = default_rng(seed+e)."""

    def __init__(self, path: Path, seed: int = 1234):
        self.a = np.load(path, mmap_mode="r")
        self.n, self.seed = int(self.a.shape[0]), seed
        self._perms: dict[int, np.ndarray] = {}

    def _perm(self, e: int) -> np.ndarray:
        if e not in self._perms:
            self._perms = {k: v for k, v in self._perms.items() if k >= e - 1}
            self._perms[e] = np.random.default_rng(self.seed + e).permutation(self.n)
        return self._perms[e]

    def step_rows(self, step: int, rows: int) -> np.ndarray:
        idx = [int(self._perm(p // self.n)[p % self.n]) for p in range(step * rows, (step + 1) * rows)]
        return np.stack([np.asarray(self.a[i]) for i in idx]).astype(np.int64)


# ------------------------------------------------------------------------------------------ stop controller
@dataclass
class StopCfg:
    abort_step: int = 100              # first eval at/after this step must show >= abort_min_improve KL improvement
    abort_min_improve: float = 0.03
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
    success_kl_ratio: float = 0.5      # held-out KL(t||s) <= ratio * KL at step 0 (a STOP RULE, not a claim)
    success_ood_ppl: float | None = None   # optional absolute OOD PPL ceiling (internal harness)
    success_consecutive: int = 2
    max_seconds: float = 3600.0
    rate_eur_h: float | None = None    # None = EUR rule off (set from the CURRENT price list by the orchestrator)
    max_eur: float | None = None


@dataclass
class Decision:
    rule: str
    reason: str
    export: str = "best"               # 'best' (lowest held-out KL among full evals) | 'last'


class StopController:
    def __init__(self, cfg: StopCfg):
        self.c = cfg
        self.losses: list[float] = []
        self.gn: dict[str, list[float]] = {}
        self.init_kl: float | None = None
        self.best = (float("inf"), -1)
        self.hist: list[tuple[int, float]] = []
        self.worsen = self.success = self.overfit = self.high_loss = 0
        self.full_hist: list[tuple[int, float, float]] = []
        self.abort_checked = False

    def on_step(self, step: int, loss: float, group_norms: dict | None = None) -> Decision | None:
        c = self.c
        if not math.isfinite(loss):
            return Decision("divergence", "non-finite loss")
        self.losses.append(loss)
        if len(self.losses) >= 3:
            init = float(np.mean(self.losses[:3]))
            self.high_loss = self.high_loss + 1 if loss > c.div_loss_factor * init else 0
            if self.high_loss >= c.div_loss_steps:
                return Decision("divergence", f"loss > {c.div_loss_factor}x the initial one for {c.div_loss_steps} steps")
        for g, v in (group_norms or {}).items():
            h = self.gn.setdefault(g, [])
            if not math.isfinite(v):
                return Decision("divergence", f"non-finite grad norm in {g}")
            if len(h) >= c.div_gn_window:
                med = float(np.median(h[-c.div_gn_window:]))
                if med > 0 and v > c.div_gn_factor * med:
                    return Decision("divergence", f"grad norm of {g} = {v:.3g} > {c.div_gn_factor}x its median {med:.3g}")
            h.append(v)
        return None

    def on_eval(self, step: int, ev: dict, kind: str, loss_ema: float | None = None) -> Decision | None:
        """ev: {'kl': held-out KL(t||s) on the fixed light subset, 'ppl', optional 'ood_ppl' (kind == 'full')}."""
        c = self.c
        kl = ev["kl"]
        if not math.isfinite(kl):
            return Decision("divergence", "non-finite held-out KL")
        if self.init_kl is None:
            self.init_kl = kl
        self.hist.append((step, kl))
        if kl < self.best[0]:
            self.best = (kl, step)
        if not self.abort_checked and step >= c.abort_step:
            self.abort_checked = True
            thr = self.init_kl * (1 - c.abort_min_improve)
            if kl > thr:
                return Decision("abort_step%d" % c.abort_step,
                                f"held-out KL {kl:.4f} > {thr:.4f} (< {100 * c.abort_min_improve:.0f}% better than step 0: {self.init_kl:.4f})")
        self.worsen = self.worsen + 1 if kl > self.best[0] * c.worsen_factor else 0
        if self.worsen >= c.worsen_consecutive:
            return Decision("worsen", f"KL {kl:.4f} > {c.worsen_factor}x best {self.best[0]:.4f} in {self.worsen} evals in a row")
        if kind == "full" and "ood_ppl" in ev:
            ok = kl <= self.init_kl * c.success_kl_ratio and (c.success_ood_ppl is None or ev["ood_ppl"] <= c.success_ood_ppl)
            self.success = self.success + 1 if ok else 0
            if self.success >= c.success_consecutive:
                return Decision("success", f"KL {kl:.4f} <= {c.success_kl_ratio} x step-0 KL in {self.success} full evals", "last")
            if loss_ema is not None:
                if self.full_hist and ev["ood_ppl"] > self.full_hist[-1][1] and loss_ema < self.full_hist[-1][2]:
                    self.overfit += 1
                else:
                    self.overfit = 0
                self.full_hist.append((step, ev["ood_ppl"], loss_ema))
                if self.overfit >= c.overfit_consecutive:
                    return Decision("overfit", f"OOD PPL rises while train loss falls in {self.overfit} full evals in a row")
        if step >= c.plateau_after_step:
            then = [x for s, x in self.hist if s <= step - c.plateau_window]
            if then:
                bt = min(then)
                if bt > 0 and (bt - self.best[0]) / bt < c.plateau_min_improve:
                    return Decision("plateau", f"< {100 * c.plateau_min_improve:.0f}% KL improvement in {c.plateau_window} steps (best {self.best[0]:.4f})")
        return None

    def on_time(self, elapsed_s: float) -> Decision | None:
        c = self.c
        if elapsed_s >= c.max_seconds:
            return Decision("budget_time", f"{elapsed_s / 60:.0f} min >= {c.max_seconds / 60:.0f} min", "last")
        if c.rate_eur_h and c.max_eur and elapsed_s / 3600 * c.rate_eur_h >= c.max_eur:
            return Decision("budget_eur", f"estimated spend >= {c.max_eur} EUR", "last")
        return None

    def state(self) -> dict:
        return {"losses": list(self.losses), "gn": {k: list(v) for k, v in self.gn.items()}, "init_kl": self.init_kl,
                "best": list(self.best), "hist": [list(x) for x in self.hist], "worsen": self.worsen, "success": self.success,
                "overfit": self.overfit, "high_loss": self.high_loss, "full_hist": [list(x) for x in self.full_hist],
                "abort_checked": self.abort_checked}

    def load_state(self, s: dict) -> None:
        self.losses, self.gn, self.init_kl = list(s["losses"]), {k: list(v) for k, v in s["gn"].items()}, s["init_kl"]
        self.best, self.hist = (s["best"][0], int(s["best"][1])), [(int(a), float(b)) for a, b in s["hist"]]
        self.worsen, self.success, self.overfit, self.high_loss = s["worsen"], s["success"], s["overfit"], s["high_loss"]
        self.full_hist = [(int(a), float(b), float(c)) for a, b, c in s["full_hist"]]
        self.abort_checked = s["abort_checked"]


# ------------------------------------------------------------------------------------------ one micro-batch / one step
def micro_fwd_bwd(student: M.HybridLM, teacher: M.HybridLM, ids: torch.Tensor, a, weight: float = 1.0) -> tuple[float, float, float, int]:
    """Student fwd+bwd on ids [B, L] (inputs ids[:, :-1], targets ids[:, 1:]); loss scaled by `weight` before backward."""
    x, y = ids[:, :-1], ids[:, 1:]
    with torch.no_grad():
        ht, Wt = teacher(x)
    hs, Ws = student(x)
    H = hs.shape[-1]
    loss, kl, ce = M.kl_ce_loss(hs.reshape(-1, H), Ws, ht.reshape(-1, H), Wt, y.reshape(-1),
                                a.temperature, a.kl_weight, a.ce_chunk)
    (loss * weight).backward()
    return float(loss.detach()), float(kl.detach()), float(ce.detach()), int(y.numel())


def train_step(student, teacher, groups, opt, rows: np.ndarray, step: int, total: int, a, device) -> dict:
    student.train()
    M.set_checkpointing(student, a.grad_ckpt)
    _reset_peak(device)                                    # per-step peak telemetry (CUDA only)
    n = rows.shape[0]
    loss = kl = ce = 0.0
    ntok = 0
    for i in range(0, n, a.micro_rows):
        ids = torch.from_numpy(rows[i:i + a.micro_rows]).long().to(device)
        w = ids.shape[0] / n
        l, k, c, nt = micro_fwd_bwd(student, teacher, ids, a, w)
        loss, kl, ce, ntok = loss + l * w, kl + k * w, ce + c * w, ntok + nt
    gn = clip_group_norms(groups, a.clip)
    lrf = lr_factor(step, total, a.warmup, a.lr_floor)
    for pg in opt.param_groups:
        pg["lr"] = pg["base_lr"] * lrf
    _STEP_PHASE["in_opt_step"] = True
    opt.step()
    _STEP_PHASE["in_opt_step"] = False
    opt.zero_grad(set_to_none=True)
    peak_alloc, peak_reserved = _peak_gib(device)
    return {"loss": loss, "kl": kl, "ce": ce, "tokens": ntok, "lr_factor": lrf, "gn": gn,
            "max_mem_alloc_gib": peak_alloc, "max_mem_reserved_gib": peak_reserved}


def save_pack(path: Path, student: M.HybridLM, meta: dict) -> None:
    from safetensors.torch import save_file
    pack = M.model_to_pack(student)
    tmp = path.with_suffix(".tmp")
    save_file(pack, str(tmp), metadata={k: str(v) for k, v in meta.items()})
    os.replace(tmp, path)


def save_resume(path: Path, student, opt, ctl: StopController, step: int, extra: dict) -> None:
    tmp = path.with_suffix(".tmp")
    extra = {**(extra or {}), "optimizer_kind": optimizer_kind(opt)}
    torch.save({"schema": 1, "model": student.state_dict(), "opt": opt.state_dict() if opt is not None else None,
                "step": step, "stop": ctl.state(), "extra": extra}, tmp)
    os.replace(tmp, path)


def load_resume(path: Path, student, opt, ctl: StopController) -> dict:
    sd = torch.load(path, map_location="cpu", weights_only=True)
    assert sd["schema"] == 1
    load_opt = sd["opt"] is not None and opt is not None
    saved_kind = (sd.get("extra") or {}).get("optimizer_kind")
    if load_opt and saved_kind is not None and saved_kind != optimizer_kind(opt):   # checked BEFORE touching the student
        raise ValueError(f"resume file {path} holds optimizer state of kind {saved_kind!r} but the current optimizer is "
                         f"{optimizer_kind(opt)!r}; use the same --optimizer or a lite state (no optimizer state)")
    student.load_state_dict(sd["model"])
    if load_opt:
        opt.load_state_dict(sd["opt"])
    ctl.load_state(sd["stop"])
    return {"step": int(sd["step"]), "extra": sd["extra"], "has_opt": sd["opt"] is not None}


# ------------------------------------------------------------------------------------------ gates
def check_env(device: str, require_fla: bool) -> dict:
    d = {"check": "env", "torch": torch.__version__, "USE_HUB_KERNELS": os.environ.get("USE_HUB_KERNELS"), "status": "pass"}
    try:
        import fla  # noqa: F401
        d["fla"] = getattr(fla, "__version__", "imported")
    except Exception as e:  # noqa: BLE001
        d["fla"] = f"unavailable ({type(e).__name__})"
        if require_fla:
            d.update(status="fail", reason="flash-linear-attention is mandatory for gated-DeltaNet layers")
    try:
        import causal_conv1d  # noqa: F401
        d["causal_conv1d"] = "present (unused: the conv runs in PyTorch)"
    except Exception:  # noqa: BLE001
        d["causal_conv1d"] = "absent (optional, never compiled)"
    if device.startswith("cuda") and not torch.cuda.is_available():
        d.update(status="fail", reason="CUDA requested but unavailable")
    try:
        M.assert_no_hub_kernels()
    except AssertionError as e:
        d.update(status="fail", reason=str(e))
    return d


def check_ste_exact(student: M.HybridLM, seed: int = 0) -> dict:
    """After perturbing latents and scales (so groups are NOT already on levels): effective weights must equal q * d_fp16
    bit for bit, every value in {-d, 0, +d} per g128 group, and d exactly fp16-representable."""
    g = torch.Generator().manual_seed(seed)
    bad, n = [], 0
    with torch.no_grad():
        for name, kind, obj in student.named_gguf_tensors():
            if kind != "quant":
                continue
            obj.weight.add_(0.3 * obj.weight.std() * torch.randn(obj.weight.shape, generator=g).to(obj.weight.device))
            obj.d.mul_(1.0 + 0.2 * torch.rand(obj.d.shape, generator=g).to(obj.d.device))
            eff = obj.effective()
            q, dr = obj.levels()
            d16 = dr.half()
            ok = torch.equal(d16.float(), dr)
            ref = (q.float().view(*dr.shape, -1) * dr[..., None]).view_as(eff)
            ok &= torch.equal(eff, ref)
            gv = eff.view(*dr.shape, -1)
            ok &= bool(((gv == 0) | (gv.abs() == dr[..., None])).all())
            n += 1
            if not ok:
                bad.append(name)
    return {"check": "ste_exact", "status": "pass" if not bad else "fail", "tensors": n, "bad": bad[:5]}


def check_fwd_bwd(student, teacher, groups, ids: torch.Tensor, a) -> dict:
    student.train()
    M.set_checkpointing(student, True)
    for p in student.parameters():
        p.grad = None
    loss, kl, ce, nt = micro_fwd_bwd(student, teacher, ids.to(next(student.parameters()).device), a)
    bad, zero = [], []
    for g, ps in groups.items():
        gr = [p.grad for _, p in ps if p.grad is not None]
        if not ps:
            continue
        if not gr:
            zero.append(g)
        elif not all(bool(torch.isfinite(x).all()) for x in gr):
            bad.append(g)
        elif float(sum((x.float() ** 2).sum() for x in gr)) == 0.0:
            zero.append(g)
    for p in student.parameters():
        p.grad = None
    ok = math.isfinite(loss) and not bad and not zero
    return {"check": "fwd_bwd", "status": "pass" if ok else "fail", "loss": loss, "kl": kl, "ce": ce,
            "nonfinite_groups": bad, "zero_grad_groups": zero}


def check_learning(student, teacher, groups, ids: torch.Tensor, a, device, steps: int = 10) -> dict:
    """Same micro-batch `steps` times: loss(last) <= loss(first) + 0.05 (diagnostic of a working backward/optimiser)."""
    opt = make_optimizer(groups, {g: v * a.gate_lr_mult for g, v in DEFAULT_LR.items()}, torch.device(device), fused=False)
    ids = ids.to(device)
    student.train()
    M.set_checkpointing(student, True)
    ls = []
    for _ in range(steps):
        l, *_ = micro_fwd_bwd(student, teacher, ids, a)
        clip_group_norms(groups, a.clip)
        opt.step()
        opt.zero_grad(set_to_none=True)
        ls.append(l)
    ok = all(math.isfinite(x) for x in ls) and ls[-1] <= ls[0] + 0.05
    return {"check": "learning_signal", "status": "pass" if ok else "fail", "first": ls[0], "last": ls[-1]}


def check_gdn_parity(device: str, tol: float = 5e-2) -> dict:
    """fla chunk_gated_delta_rule vs the exact PyTorch reference on random inputs (GPU only)."""
    if M._GDN_BACKEND["name"] != "fla" or not device.startswith("cuda"):
        return {"check": "gdn_parity", "status": "skip", "reason": "needs backend fla on CUDA"}
    g = torch.Generator(device=device).manual_seed(0)
    B, T, Hh, D = 1, 192, 4, 64
    mk = lambda *s: torch.randn(*s, device=device, generator=g, dtype=torch.bfloat16)  # noqa: E731
    q, k, v = mk(B, T, Hh, D), mk(B, T, Hh, D), mk(B, T, Hh, D)
    q = q / q.float().norm(dim=-1, keepdim=True).to(q.dtype)
    k = k / k.float().norm(dim=-1, keepdim=True).to(k.dtype)
    gg = -torch.rand(B, T, Hh, device=device, generator=g) * 0.5
    beta = torch.rand(B, T, Hh, device=device, generator=g)
    o_fla = M.delta_rule(q, k, v, gg, beta).float()
    o_ref = M.delta_net_chunked_torch(q, k, v, gg, beta).float()
    rel = float((o_fla - o_ref).norm() / o_ref.norm())
    return {"check": "gdn_parity", "status": "pass" if rel < tol else "fail", "rel_err": rel, "tol": tol}


def check_v_order(orig_gguf: Path, device: str = "cpu") -> dict:
    """grouped-forward(original) == tiled-forward(V-heads re-ordered); and tiled != grouped on un-permuted weights."""
    tg = M.load_teacher(orig_gguf, "grouped", torch.float32, device)
    tt = M.load_teacher(orig_gguf, "tiled", torch.float32, device)
    cfg = tg.cfg
    if cfg.ssm_dt_rank == cfg.ssm_groups:
        return {"check": "v_order", "status": "skip", "reason": "equal K/V heads (2B): the switch has no effect"}
    ids = torch.from_numpy(np.random.default_rng(3).integers(0, tg.vocab, (1, 48))).to(device)
    # ORCHESTRATOR FIX (Tanda 0, 2026-12-07): this check runs on `device` (CPU by default) while the global GDN backend may be `fla` (Triton), which
    # rejects CPU tensors ("Pointer argument cannot be accessed from Triton (cpu tensor?)"). The layout comparison needs the reference torch GDN.
    prev_backend = M._GDN_BACKEND["name"]
    M._GDN_BACKEND["name"] = "torch"
    try:
        with torch.no_grad():
            hg, Wg = tg(ids)
            lg = torch.nn.functional.linear(hg, Wg)
            h0, W0 = tt(ids)
            l_unperm = torch.nn.functional.linear(h0, W0)
            M.permute_v_heads_grouped_to_tiled(tt)
            h1, W1 = tt(ids)
            l_perm = torch.nn.functional.linear(h1, W1)
    finally:
        M._GDN_BACKEND["name"] = prev_backend
    differs = float((l_unperm - lg).abs().max())
    same = float((l_perm - lg).abs().max())
    ok = differs > 1e-3 and same < 1e-3
    return {"check": "v_order", "status": "pass" if ok else "fail", "tiled_vs_grouped_unpermuted_maxdiff": differs,
            "tiled_permuted_vs_grouped_maxdiff": same}


def gate0_tiny(work: Path, device: str, require_fla: bool, a) -> list[dict]:
    """Gate 0: everything that can fail cheaply, on a tiny random model (seconds). Any 'fail' aborts (exit 3)."""
    from klqat_tiny import TinyDims, make_tiny_gguf, make_tiny_rotated_template, tiny_ids
    from make_bonsai_ablation import build_ablation_gguf
    work.mkdir(parents=True, exist_ok=True)
    recs = [check_env(device, require_fla)]
    if recs[0]["status"] == "fail":
        return recs
    M.set_gdn_backend(a.gdn_backend if a.gdn_backend != "auto" else "auto")
    dev = torch.device(device)
    out = {}
    for tag, dims in (("2b_like", TinyDims(k_heads=4, v_heads=4)), ("4b_like", TinyDims(k_heads=2, v_heads=4))):
        try:
            o = make_tiny_gguf(work / f"g0_{tag}.gguf", dims, 0)
            r = make_tiny_rotated_template(o, work / f"g0_{tag}_rot.gguf")
            student, _ = M.load_student(r, "auto", a.grid, torch.float32 if device == "cpu" else torch.bfloat16, device)
            teacher = M.load_teacher(o, "auto", torch.float32 if device == "cpu" else torch.bfloat16, device)
            groups = M.param_groups(student)
            ids = torch.from_numpy(tiny_ids(dims.vocab, 2, 65, 1))
            del groups
            recs.append({**check_ste_exact(student), "model": tag})
            if tag == "2b_like":
                recs.append({**check_gdn_parity(device), "model": tag})
            recs.append({**check_v_order(o, "cpu"), "model": tag})
            student, _ = M.load_student(r, "auto", a.grid, torch.float32 if device == "cpu" else torch.bfloat16, device)
            groups = M.param_groups(student)
            recs.append({**check_fwd_bwd(student, teacher, groups, ids, a), "model": tag})
            recs.append({**check_learning(student, teacher, groups, ids, a, device), "model": tag})
        except Exception as e:  # noqa: BLE001
            recs.append({"check": f"gate0_{tag}", "status": "fail", "error": f"{type(e).__name__}: {e}"[:300]})
    return [r for r in recs if r is not None]


def minute2_gate(student, teacher, ids_np: np.ndarray, a, device, out_path: Path, opt=None, groups=None) -> dict:
    """Abort gate: one real-shape fwd+bwd must succeed (finite) and measured throughput must reach `--tok-s-floor`, all within
    `--gate-seconds` of starting the gate. A watchdog thread kills the process (exit 3) if a step hangs.
    With `opt` (and no optimizer state yet) the gate runs step 1 (fwd+bwd) -> opt.step() with lr forced to 0 -> step 2 (fwd+bwd) with
    the optimizer state RESIDENT, then discards that state (weights unchanged, the real run starts from zero moments). If `opt`
    already has state (resume) it only runs the fwd+bwd passes. An OOM becomes status 'fail' (never a crash). The record is also
    written to `out_path`."""
    t0 = time.time()

    def _kill():
        out_path.write_text(json.dumps({"check": "minute2", "status": "fail", "reason": "timeout/hang"}) + "\n", encoding="utf-8")
        os._exit(EXIT_GATE)

    timer = threading.Timer(a.gate_seconds + 30, _kill)
    timer.daemon = True
    timer.start()
    rec: dict = {"check": "minute2", "floor_tok_s": a.tok_s_floor, "status": "pass", "optimizer": optimizer_kind(opt),
                 "optimizer_state_resident": False, "peak_allocated_gib": None, "peak_reserved_gib": None}
    phase, stepped, saved_lr, sums0 = "step1", False, None, None
    abs0 = None
    try:
        student.train()
        M.set_checkpointing(student, a.grad_ckpt)
        ids = torch.from_numpy(ids_np[:a.micro_rows]).long().to(device)
        sync = torch.cuda.synchronize if str(device).startswith("cuda") else (lambda: None)
        do_step = opt is not None and not _opt_has_state(opt)      # fresh optimizer: the gate materialises its state with lr = 0
        if do_step:
            sums0 = _param_sums(opt)
            abs0 = _param_abs_sums(opt)
        _reset_peak(device)                                        # the measured section starts here
        loss, *_ = micro_fwd_bwd(student, teacher, ids, a)         # warm-up (triton autotune / allocator)
        sync()
        if not math.isfinite(loss):
            raise RuntimeError("non-finite loss in the first forward/backward")
        if do_step:
            phase = "optimizer_step"
            if groups is not None:                                 # same transients as a real step (per-group clipping)
                finite = all(math.isfinite(v) for v in clip_group_norms(groups, a.clip).values())
            else:
                finite = all(bool(torch.isfinite(p.grad).all()) for p in _opt_params(opt) if p.grad is not None)
            if not finite:
                raise RuntimeError("non-finite gradient in step 1 (optimizer.step() skipped, weights untouched)")
            saved_lr = [pg["lr"] for pg in opt.param_groups]
            for pg in opt.param_groups:
                pg["lr"] = 0.0
            stepped = True
            opt.step()                                             # lr = 0: weights unchanged, m/v state materialised
            sync()
            for pg, v in zip(opt.param_groups, saved_lr):
                pg["lr"] = v
            saved_lr = None
        for p in student.parameters():
            p.grad = None
        phase = "step2"
        rec["optimizer_state_resident"] = bool(opt is not None and _opt_has_state(opt))
        t1, tok = time.time(), 0
        for _ in range(a.gate_micro_steps if opt is None else max(1, a.gate_micro_steps)):
            _, _, _, nt = micro_fwd_bwd(student, teacher, ids, a)
            tok += nt
            for p in student.parameters():
                p.grad = None
        sync()
        rec["tok_s"] = tok / max(1e-9, time.time() - t1)
        rec["elapsed_s"] = time.time() - t0
        if rec["tok_s"] < a.tok_s_floor:
            rec.update(status="fail", reason=f"throughput {rec['tok_s']:.0f} tok/s < floor {a.tok_s_floor}")
        elif rec["elapsed_s"] > a.gate_seconds:
            rec.update(status="fail", reason=f"gate took {rec['elapsed_s']:.0f}s > {a.gate_seconds}s")
        # peaks (peak_allocated_gib / peak_reserved_gib / peak_vram_gib) are recorded in the `finally` block, also on failure
    except Exception as e:  # noqa: BLE001
        msg = f"{type(e).__name__}: {e}"[:300]
        if isinstance(e, _OOM_ERRORS) or (isinstance(e, RuntimeError) and "out of memory" in str(e).lower()):
            resident = bool(opt is not None and _opt_has_state(opt))
            if phase == "step2" and resident:
                reason = "OOM at step 2 with optimizer state"
            elif phase == "optimizer_step":
                reason = "OOM at optimizer.step() while materialising the optimizer state"
            else:
                reason = f"OOM at {phase} (optimizer state resident: {resident})"
            rec.update(status="fail", reason=reason, oom=True, oom_phase=phase, error=msg, optimizer_state_resident=resident)
        else:
            rec.update(status="fail", reason=msg)
    finally:
        try:
            rec["peak_allocated_gib"], rec["peak_reserved_gib"] = _peak_gib(device)
            if rec["peak_allocated_gib"] is not None:
                rec["peak_vram_gib"] = rec["peak_allocated_gib"]
            if saved_lr is not None:
                for pg, v in zip(opt.param_groups, saved_lr):
                    pg["lr"] = v
            for p in student.parameters():
                p.grad = None
            if stepped:
                opt.state.clear()                                  # the real run starts with zero moments and step count 0
                rec["optimizer_state_discarded"] = True
                sums1 = _param_sums(opt)
                abs1 = _param_abs_sums(opt)
                rec["weights_checksum_unchanged"] = sums1 == sums0
                rec["weights_abs_checksum_unchanged"] = abs1 == abs0
                if not (rec["weights_checksum_unchanged"] and rec["weights_abs_checksum_unchanged"]):
                    rec.update(status="fail", reason="weights changed by the lr=0 optimizer.step()")
                if not all(math.isfinite(v) for v in sums1):
                    rec.update(status="fail", reason="a trainable tensor became non-finite after the lr=0 optimizer.step()")
            out_path.write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8", newline="\n")
        except Exception as e2:  # noqa: BLE001
            rec.update(status="fail", reason=f"gate cleanup failed: {type(e2).__name__}: {e2}"[:300])
        finally:
            timer.cancel()
    return rec


# ------------------------------------------------------------------------------------------ analytic estimates (NOT measurements)
def param_counts(size: str) -> dict:
    s = n3a1_config.get_size(size)
    ter = f32 = 0
    for f in n3a1_config.tensor_inventory(s):
        n = f["ne0"] * f["ne1"] * f["count"]
        if f["dtype"] == "PQ2_0":
            ter += n
        else:
            f32 += n
    emb = s.vocab * s.hidden
    return {"ternary": ter, "f32": f32, "embedding": emb, "layers": s.n_layers, "gdn": s.n_gdn, "full": s.n_full,
            "hidden": s.hidden, "ffn": s.ffn, "vocab": s.vocab, "qkv_dim": s.qkv_dim, "v_inner": s.v_inner}


def estimate(size: str, micro_rows: int = 4, seq: int = 2048, ce_chunk: int = 512, embd_mode: str = "full",
             peak_tflops: float = 756.0, mfus: tuple = (0.15, 0.25, 0.35), tokens: float = 50e6) -> dict:
    p = param_counts(size)
    GiB = 2 ** 30
    tr = p["ternary"]
    emb_trainable = embd_mode == "full"
    latent_n = tr if emb_trainable else tr - p["embedding"]
    st = (latent_n * 16 + (0 if emb_trainable else p["embedding"] * 4)) + (tr / 128) * 16 + p["f32"] * 16
    teacher = tr * 2 + p["f32"] * 4
    V, H = p["vocab"], p["hidden"]
    emb_tr = V * H * (4 + 2 + 4 + 8)                       # effective fp32 + bf16 head copy + grad + q/r transients
    T = seq
    ckpt = p["layers"] * micro_rows * T * H * 2
    work = micro_rows * T * (6 * p["ffn"] + 4 * p["qkv_dim"] + 8 * H) * 2 * 1.5
    layer_w = (3 * p["ffn"] * H + (p["qkv_dim"] + 2 * p["v_inner"]) * H) * 4 * 2
    logits = ce_chunk * V * 4 * 6
    base = st + teacher + emb_tr + ckpt + work + layer_w + logits + 2 * GiB
    flops_tok = 10.0 * (tr + p["f32"])                     # student fwd+recompute+bwd (8N) + teacher fwd (2N)
    rows = {f"mfu_{m:.2f}": {"tok_s": m * peak_tflops * 1e12 / flops_tok,
                             "hours_for_tokens": tokens / (m * peak_tflops * 1e12 / flops_tok) / 3600} for m in mfus}
    return {
        "size": size, "micro_rows": micro_rows, "seq": seq, "embd_mode": embd_mode, "params": p,
        "vram_gib": {"student_master_grad_adam": st / GiB, "teacher_bf16": teacher / GiB, "embedding_transients": emb_tr / GiB,
                     "ckpt_boundaries": ckpt / GiB, "layer_working_set": work / GiB, "layer_weights_transient": layer_w / GiB,
                     "ce_chunk_logits": logits / GiB, "cuda_context_and_slack": 2.0,
                     "total_before_fragmentation": base / GiB, "total_with_15pct_fragmentation": base * 1.15 / GiB},
        "time_assumptions": {"flops_per_token": flops_tok, "peak_tflops_bf16_dense": peak_tflops, "tokens": tokens,
                             "note": "10N FLOPs/token (8N student incl. recompute + 2N teacher); attention/GDN FLOPs ignored; "
                                     "MFU values are ASSUMPTIONS, not measurements"},
        "time": rows,
        "status": "ESTIMATE ONLY (to be verified by the measured peak in gate0.json / train_log.jsonl)",
    }


# ------------------------------------------------------------------------------------------ main
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--teacher-gguf", type=Path, required=True, help="un-rotated F16 GGUF converted from the BF16 checkpoint")
    t.add_argument("--student-gguf", type=Path, required=True, help="N3A-1 rotated GPTQ F16 GGUF (warm start)")
    t.add_argument("--data", type=Path, required=True)
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--resume-from", type=Path, default=None)
    t.add_argument("--with-gate0", action="store_true")
    t.add_argument("--require-gpu", action="store_true")
    t.add_argument("--require-fla", action="store_true")
    t.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    t.add_argument("--dtype", default="bf16", choices=["bf16", "fp32"])
    t.add_argument("--grid", default=None, choices=[None, "bf16", "fp16"], help="scale grid; default bf16 for bf16 compute, fp16 for fp32")
    t.add_argument("--v-order", default="auto", choices=["auto", "tiled", "grouped"])
    t.add_argument("--gdn-backend", default="fla", choices=["auto", "fla", "torch", "fla_stub"])
    t.add_argument("--steps", type=int, default=400, help="TOTAL steps of the schedule (constant across micro-tandas)")
    t.add_argument("--rows", type=int, default=32, help="rows (sequences) per optimiser step")
    t.add_argument("--micro-rows", type=int, default=4)
    t.add_argument("--temperature", type=float, default=2.0)
    t.add_argument("--kl-weight", type=float, default=0.85)
    t.add_argument("--ce-chunk", type=int, default=512)
    t.add_argument("--clip", type=float, default=1.0)
    t.add_argument("--warmup", type=int, default=20)
    t.add_argument("--lr-floor", type=float, default=0.1)
    for g, v in DEFAULT_LR.items():
        t.add_argument(f"--lr-{g}", type=float, default=v)
    t.add_argument("--embd-mode", default="full", choices=["full", "scales"])
    t.add_argument("--train-ssm-misc", action="store_true")
    t.add_argument("--no-grad-ckpt", dest="grad_ckpt", action="store_false")
    t.add_argument("--seed", type=int, default=1234)
    t.add_argument("--eval-every", type=int, default=25)
    t.add_argument("--full-eval-every", type=int, default=100)
    t.add_argument("--light-rows", type=int, default=16)
    t.add_argument("--eval-batch", type=int, default=4)
    t.add_argument("--ood-score-from", type=int, default=256)
    t.add_argument("--ckpt-every", type=int, default=50)
    t.add_argument("--max-steps-this-run", type=int, default=0, help="micro-tanda: stop after N steps, save resume.pt (0 = no limit)")
    t.add_argument("--max-minutes", type=float, default=0.0)
    t.add_argument("--rate-eur-h", type=float, default=None)
    t.add_argument("--max-eur", type=float, default=None)
    t.add_argument("--resume-lite", action="store_true", help="resume.pt without optimiser state (3x smaller; Adam restarts from zero moments, so NOT bit-continuous)")
    t.add_argument("--tok-s-floor", type=float, default=1500.0, help="minute-2 gate floor; catches fallback paths, not a perf claim")
    t.add_argument("--gate-seconds", type=float, default=120.0)
    t.add_argument("--gate-micro-steps", type=int, default=3)
    t.add_argument("--gate-lr-mult", type=float, default=1.0)
    t.add_argument("--abort-step", type=int, default=100)
    t.add_argument("--success-kl-ratio", type=float, default=0.5)
    t.add_argument("--success-ood-ppl", type=float, default=None)
    t.add_argument("--fused", type=int, default=-1, help="-1 auto (fused on CUDA), 0/1 force")
    t.add_argument("--optimizer", default="adamw_torch_fused", choices=list(OPTIMIZER_KINDS),
                   help="adamw_torch_fused = torch AdamW with fp32 moments (8 B/param); adamw8bit = bitsandbytes AdamW8bit (~2 B/param)")
    t.add_argument("--probe", action="store_true",
                   help="throughput/VRAM probe: skip the step-0 evaluation, the periodic checkpoints and the final resume.pt/pack_* saves")
    g = sub.add_parser("gate0")
    g.add_argument("--out", type=Path, required=True)
    g.add_argument("--device", default="cpu")
    g.add_argument("--grid", default="fp16")
    g.add_argument("--gdn-backend", default="auto", choices=["auto", "fla", "torch", "fla_stub"])
    g.add_argument("--require-fla", action="store_true")
    g.add_argument("--clip", type=float, default=1.0)
    g.add_argument("--temperature", type=float, default=2.0)
    g.add_argument("--kl-weight", type=float, default=0.85)
    g.add_argument("--ce-chunk", type=int, default=64)
    g.add_argument("--gate-lr-mult", type=float, default=10.0)
    e = sub.add_parser("estimate")
    e.add_argument("--size", choices=list(n3a1_config.SIZES), required=True)
    e.add_argument("--micro-rows", type=int, default=4)
    e.add_argument("--seq", type=int, default=2048)
    e.add_argument("--embd-mode", default="full", choices=["full", "scales"])
    e.add_argument("--tokens", type=float, default=50e6)
    return ap


def _train_loop(a, student, teacher, groups, opt, ctl, train, do_eval, device, grid, step0, t_start, state) -> Decision | None:
    """The step-0 evaluation + the training loop of cmd_train (unchanged logic). `state` is updated in place after every
    completed step so that the caller knows where an exception happened."""
    loss_ema = state["loss_ema"]
    if step0 == 0 and not a.probe:
        ev0 = do_eval(0, "full")
        ctl.on_eval(0, ev0, "full", None)
        ctl.full_hist.append((0, ev0["ood_ppl"], float("inf")))
        say(f"step 0: held-out KL(t||s)={ev0['kl']:.4f} ppl={ev0['ppl']:.3f} ood_ppl={ev0['ood_ppl']:.3f}")
    decision: Decision | None = None
    for step in range(step0, a.steps):
        te = time.time()
        _STEP_PHASE["in_opt_step"] = False
        r = train_step(student, teacher, groups, opt, train.step_rows(step, a.rows), step, a.steps, a, device)
        state["last_step"] = step + 1
        state["steps_done"] += 1
        loss_ema = r["loss"] if loss_ema is None else 0.9 * loss_ema + 0.1 * r["loss"]
        state["loss_ema"] = loss_ema
        jlog(a.out / "train_log.jsonl", {"step": step + 1, "loss": r["loss"], "kl": r["kl"], "ce": r["ce"], "lr_factor": r["lr_factor"],
                                          "tok_s": r["tokens"] / max(1e-9, time.time() - te), "gn": r["gn"],
                                          "max_mem_alloc_gib": r.get("max_mem_alloc_gib"),
                                          "max_mem_reserved_gib": r.get("max_mem_reserved_gib")})
        decision = ctl.on_step(step + 1, r["loss"], r["gn"]) or ctl.on_time(time.time() - t_start)
        if decision is None and (step + 1) % a.eval_every == 0:
            kind = "full" if (step + 1) % a.full_eval_every == 0 else "light"
            ev = do_eval(step + 1, kind)
            decision = ctl.on_eval(step + 1, ev, kind, loss_ema)
            if kind == "full" and ctl.best[1] == step + 1 and not a.probe:
                save_pack(a.out / "pack_best.safetensors", student, {"step": step + 1, "kl": ev["kl"], "grid": grid})
        if decision is not None:
            break
        if not a.probe and (step + 1) % a.ckpt_every == 0:
            save_resume(a.out / "resume.pt", student, None if a.resume_lite else opt, ctl, step + 1, {"loss_ema": loss_ema})
            state["ckpt_step"] = step + 1
            say(f"checkpoint: resume.pt saved at step {step + 1} ({(a.out / 'resume.pt').stat().st_size / 2 ** 30:.2f} GiB)")
        if a.max_steps_this_run and (step + 1 - step0) >= a.max_steps_this_run and step + 1 < a.steps:
            decision = Decision("tanda_end", f"micro-tanda of {a.max_steps_this_run} steps done; continue with --resume-from", "last")
            break
    return decision


def guarded_train(a, student, teacher, groups, opt, ctl, train, do_eval, device, grid, step0, loss_ema, t_start):
    """Run `_train_loop`; ANY Exception (incl. OOM) becomes final.json {rule: 'exception', exit_code: 4} plus a best-effort
    pack_last (only if >= 1 step completed, opt.step() was not interrupted and the weights are finite). resume.pt is never
    written here. KeyboardInterrupt / SystemExit propagate. Returns (decision, state, None) or (None, state, EXIT_RUNTIME)."""
    state = {"last_step": step0, "loss_ema": loss_ema, "steps_done": 0, "ckpt_step": None}
    _STEP_PHASE["in_opt_step"] = False
    err = None
    try:
        return _train_loop(a, student, teacher, groups, opt, ctl, train, do_eval, device, grid, step0, t_start, state), state, None
    except Exception as e:  # noqa: BLE001
        err = {"reason": f"{type(e).__name__}: {str(e)[:300]}", "oom": bool(_is_oom(e)), "tb": traceback.format_exc()}
    # outside the `except` block: the exception (and the frames/tensors its traceback kept alive) can now be collected
    say(f"EXCEPTION after completed step {state['last_step']} (oom={err['oom']}): {err['reason']}")
    print(err["tb"], flush=True)
    step_clean = state["steps_done"] > 0 and not _STEP_PHASE["in_opt_step"]
    pack_saved = False
    if not a.probe and step_clean:
        try:
            for p in student.parameters():
                p.grad = None
            gc.collect()
            if _is_cuda(device):
                torch.cuda.empty_cache()
            with torch.no_grad():
                finite = all(bool(torch.isfinite(p.detach()).all()) for ps in groups.values() for _, p in ps)
            if finite:
                save_pack(a.out / "pack_last.safetensors", student,
                          {"step": state["last_step"], "grid": grid, "after_exception": 1})
                pack_saved = True
                say(f"best-effort pack_last.safetensors saved (weights of step {state['last_step']})")
            else:
                say("pack_last NOT saved: non-finite weights")
        except Exception as e2:  # noqa: BLE001
            say("best-effort pack_last failed:", f"{type(e2).__name__}: {e2}"[:300])
    final = {"rule": "exception", "reason": err["reason"], "export": "last" if pack_saved else "none", "step": state["last_step"],
             "exit_code": EXIT_RUNTIME, "seconds": round(time.time() - t_start, 1), "best": list(ctl.best), "init_kl": ctl.init_kl,
             "done": False, "oom": err["oom"], "probe": bool(a.probe), "optimizer": getattr(a, "optimizer", None),
             "pack_last_saved": pack_saved, "resume_step": state["ckpt_step"]}
    try:
        (a.out / "final.json").write_text(json.dumps(final, indent=1) + "\n", encoding="utf-8", newline="\n")
    except Exception as e3:  # noqa: BLE001
        say("could not write final.json:", f"{type(e3).__name__}: {e3}"[:300])
    say("final:", final)
    return None, state, EXIT_RUNTIME


def cmd_train(a) -> int:
    t_start = time.time()
    a.out.mkdir(parents=True, exist_ok=True)
    need = [a.teacher_gguf, a.student_gguf, a.data / "train_ids.npy", a.data / "heldout_ids.npy", a.data / "ood_ids.npy"]
    miss = [p.name for p in need if not p.exists()]
    if miss:
        say("missing inputs:", miss)
        return EXIT_BAD_INPUT
    if a.require_gpu and not (a.device.startswith("cuda") and torch.cuda.is_available()):
        say("--require-gpu but no CUDA")
        return EXIT_GATE
    dtype = torch.bfloat16 if a.dtype == "bf16" else torch.float32
    grid = a.grid or ("bf16" if a.dtype == "bf16" else "fp16")
    device = torch.device(a.device)
    a.grid = grid
    if a.with_gate0 and not a.resume_from:
        g0 = gate0_tiny(a.out / "gate0_tmp", a.device, a.require_fla, a)
        (a.out / "gate0.json").write_text(json.dumps(g0, indent=1) + "\n", encoding="utf-8", newline="\n")
        bad = [r for r in g0 if r["status"] == "fail"]
        say("gate0:", {r["check"]: r["status"] for r in g0})
        if bad:
            return EXIT_GATE
    env = check_env(a.device, a.require_fla)
    if env["status"] == "fail":
        say("env check failed:", env)
        return EXIT_GATE
    backend = M.set_gdn_backend(a.gdn_backend)
    if a.require_fla and backend != "fla":
        say("fla required but backend is", backend)
        return EXIT_GATE
    say(f"loading teacher + student (backend={backend}, grid={grid}, dtype={a.dtype})")
    teacher = M.load_teacher(a.teacher_gguf, a.v_order, dtype, device)
    student, init_stats = M.load_student(a.student_gguf, a.v_order, grid, dtype, device)
    assert student.cfg.n_layers == teacher.cfg.n_layers and student.vocab == teacher.vocab
    groups = M.param_groups(student, a.train_ssm_misc, a.embd_mode)
    lr = {g: getattr(a, f"lr_{g}") for g in M.GROUPS}
    try:
        opt = make_optimizer(groups, lr, device, None if a.fused < 0 else bool(a.fused), kind=a.optimizer)
    except OptimizerUnavailable as e:
        say("optimizer unavailable:", e)
        return EXIT_BAD_INPUT
    audit = startup_audit(student, teacher, groups, opt, a.optimizer)
    (a.out / "audit.json").write_text(json.dumps(audit, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    say("startup audit:", json.dumps(audit, sort_keys=True))
    scfg = StopCfg(abort_step=a.abort_step, success_kl_ratio=a.success_kl_ratio, success_ood_ppl=a.success_ood_ppl,
                   max_seconds=(a.max_minutes * 60 if a.max_minutes > 0 else 1e12), rate_eur_h=a.rate_eur_h, max_eur=a.max_eur)
    ctl = StopController(scfg)
    plan = {k: (v.name if isinstance(v, Path) else v) for k, v in vars(a).items()}
    plan.update(audit=audit, optimizer_class=type(opt).__name__, init_stats=init_stats, n_layers=student.cfg.n_layers, v_tiled=bool(student.cfg.v_tiled), backend=backend,
                trainable={g: sum(p.numel() for _, p in ps) for g, ps in groups.items()})
    (a.out / "plan.json").write_text(json.dumps(plan, indent=1, sort_keys=True, default=str) + "\n", encoding="utf-8", newline="\n")

    if audit["status"] != "pass":
        say("startup audit FAILED (abort, exit 3):", audit["failures"])
        return EXIT_GATE

    train = PackedRows(a.data / "train_ids.npy", a.seed)
    held = torch.from_numpy(np.load(a.data / "heldout_ids.npy").astype(np.int64))
    hmeta = a.data / "heldout_meta.json"
    hdom = json.loads(hmeta.read_text(encoding="utf-8")).get("domains") if hmeta.exists() else None
    ood = torch.from_numpy(np.load(a.data / "ood_ids.npy").astype(np.int64))

    step0, loss_ema = 0, None
    if a.resume_from:
        try:
            info = load_resume(a.resume_from, student, opt, ctl)
        except ValueError as e:
            say("cannot resume:", e)
            return EXIT_BAD_INPUT
        step0, loss_ema = info["step"], info["extra"].get("loss_ema")
        say(f"resumed at step {step0} (optimizer state: {info['has_opt']})")
    m2 = minute2_gate(student, teacher, train.step_rows(step0, a.micro_rows), a, device, a.out / "gate_minute2.json", opt, groups)
    (a.out / "gate_minute2.json").write_text(json.dumps(m2, indent=1) + "\n", encoding="utf-8", newline="\n")
    say("minute-2 gate:", m2)
    if m2["status"] != "pass":
        return EXIT_GATE
    opt = rebuild_optimizer_after_gate(opt, m2, groups, lr, device, a)     # fresh optimizer if the gate stepped (lr = 0)
    for p in student.parameters():
        p.grad = None
    # the gate's optimiser step (if any) ran with lr = 0 and its state was discarded: weights untouched, moments start from zero

    def do_eval(step: int, kind: str) -> dict:
        light = eval_split(student, teacher, held[:a.light_rows], a.eval_batch)["all"]
        ev = {"kl": light["kl_t_s"], "kl_s_t": light["kl_s_t"], "ppl": light["ppl"]}
        if kind == "full":
            full = eval_split(student, teacher, held, a.eval_batch, domains=hdom)
            o = eval_split(student, teacher, ood, a.eval_batch, score_from=a.ood_score_from)["all"]
            ev.update(ood_ppl=o["ppl"], ood_kl_t_s=o["kl_t_s"], heldout_full=full)
        jlog(a.out / "evals.jsonl", {"step": step, "kind": kind, **ev})
        return ev

    decision, tstate, exc_rc = guarded_train(a, student, teacher, groups, opt, ctl, train, do_eval, device, grid, step0, loss_ema, t_start)
    if exc_rc is not None:                                     # final.json (rule "exception") already written; resume.pt untouched
        return exc_rc
    last_step, loss_ema = tstate["last_step"], tstate["loss_ema"]
    if decision is None:
        decision = Decision("completed", f"{a.steps} steps done", "last")
    if not a.probe:                                            # a probe writes no multi-GiB state
        save_resume(a.out / "resume.pt", student, None if a.resume_lite else opt, ctl, last_step, {"loss_ema": loss_ema})
    if not a.probe and decision.rule not in ("tanda_end", "divergence"):       # never export diverged weights
        if decision.export == "last" or not (a.out / "pack_best.safetensors").exists():
            save_pack(a.out / "pack_last.safetensors", student, {"step": last_step, "grid": grid})
    final = {"rule": decision.rule, "reason": decision.reason, "export": decision.export, "step": last_step,
             "exit_code": EXIT_OK, "seconds": round(time.time() - t_start, 1), "best": list(ctl.best), "init_kl": ctl.init_kl,
             "done": decision.rule != "tanda_end", "probe": bool(a.probe), "optimizer": a.optimizer}
    (a.out / "final.json").write_text(json.dumps(final, indent=1) + "\n", encoding="utf-8", newline="\n")
    say("final:", final)
    return EXIT_OK


def cmd_gate0(a) -> int:
    recs = gate0_tiny(a.out, a.device, a.require_fla, a)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "gate0.json").write_text(json.dumps(recs, indent=1) + "\n", encoding="utf-8", newline="\n")
    for r in recs:
        print(r["status"].upper(), r["check"], r.get("model", ""), flush=True)
    return EXIT_GATE if any(r["status"] == "fail" for r in recs) else EXIT_OK


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    if a.cmd == "estimate":
        print(json.dumps(estimate(a.size, a.micro_rows, a.seq, embd_mode=a.embd_mode, tokens=a.tokens), indent=1))
        return 0
    return cmd_gate0(a) if a.cmd == "gate0" else cmd_train(a)


if __name__ == "__main__":
    raise SystemExit(main())
