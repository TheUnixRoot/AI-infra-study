#!/usr/bin/env python3
"""Entrenamiento Paso 2 (LoRA por dominio) y 1c (healing condicional) de B3.5 sobre heal_lib.

Reutiliza `b3_4_qwen4_9b_surgery/train/heal_lib.py` (`LoRALinear`, `ExpertDelta`, `MasterAdamW`, `chunked_ce`).
Reglas del plan (G-S0-exps / G-S0-gate / PLAN §4):
  - Paso 2 (`--mode lora`): r=16/32, alpha=2r, loss ENMASCARADA en el prompt (labels == -100), router_aux_loss = 0,
    entrena SOLO atencion (+ DeltaNet) y expertos (+ shared opcional), SIN `mlp.gate` ni PLE/HC/normas.
  - 1c (`--mode heal`): healing CE sobre `healing_train` (prosa + instrucciones/CoT enmascaradas).
  - Reanudable por preemption (`--resume` desde work/resume.pt) y verificable en CPU/CUDA con `tiny_model.py` (`--smoke`).

  python b3_5_qwen4_ladder/train/lora_train.py --smoke --with-gate0 --out .tmp/smoke_lora
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
B34_TRAIN = REPO / "b3_4_qwen4_9b_surgery" / "train"
if str(B34_TRAIN) not in sys.path:
    sys.path.insert(0, str(B34_TRAIN))

os.environ.setdefault("USE_HUB_KERNELS", "NO")

import numpy as np  # noqa: E402
import torch  # noqa: E402

import heal_lib as H  # noqa: E402


def build_lora_config(r: int = 16, lr: float = 2e-4, alpha_over_r: float = 2.0, warmup_steps: int = 20,
                      ce_chunk: int = 1024) -> H.HealConfig:
    cfg = H.HealConfig(r_attn=r, r_deltanet=r, r_experts=r, r_shared=r, lora_alpha_over_r=alpha_over_r,
                       warmup_steps=warmup_steps, aux_coef=0.0, ce_chunk=ce_chunk)
    cfg.lr["lora"] = lr
    return cfg


def inject_paso2_lora(model: torch.nn.Module, cfg: H.HealConfig, include_shared: bool = False) -> dict:
    """Envuelve attn (+ shared opcional) con LoRALinear y expertos con ExpertDelta. Nunca toca mlp.gate."""
    scale = cfg.lora_alpha_over_r
    ranks = {"attn": cfg.r_attn, "deltanet": cfg.r_deltanet, "shared": cfg.r_shared}
    patterns = {k: v for k, v in H.LORA_LINEAR_PATTERNS.items() if include_shared or k != "shared"}
    reg: dict = {"linears": {}, "experts": {}}
    for path, mod in list(model.named_modules()):
        if not isinstance(mod, torch.nn.Linear):
            continue
        for kind, pat in patterns.items():
            if re.search(pat, path):
                parent_path, _, child = path.rpartition(".")
                setattr(model.get_submodule(parent_path), child, H.LoRALinear(mod, ranks[kind], scale))
                reg["linears"][path] = kind
    for path, mod in list(model.named_modules()):
        if re.search(r"(^|\.)layers\.\d+\.mlp\.experts$", path) and hasattr(mod, "gate_up_proj"):
            for attr in ("gate_up_proj", "down_proj"):
                W = getattr(mod, attr)
                E, o, i = W.shape
                W.requires_grad_(False)
                torch.nn.utils.parametrize.register_parametrization(
                    mod, attr, H.ExpertDelta(E, o, i, cfg.r_experts, scale, W.dtype, W.device)
                )
            reg["experts"][path] = cfg.r_experts
    return reg


def select_paso2_trainable(model: torch.nn.Module) -> dict[str, list[tuple[str, torch.nn.Parameter]]]:
    """Paso 2: SOLO los parametros LoRA (attn + expertos [+ shared]); mlp.gate, PLE, HC y normas permanecen congelados."""
    for p in model.parameters():
        p.requires_grad_(False)
    lora_pat = r"(^|\.)lora_(A|B)$|\.parametrizations\.(gate_up_proj|down_proj)\.0\.(A|B)$"
    ps = []
    for name, p in model.named_parameters():
        if re.search(lora_pat, name):
            p.requires_grad_(True)
            ps.append((name, p))
    return {"lora": ps}


def make_lora_session(model: torch.nn.Module, cfg: H.HealConfig, device: str, mode: str = "lora",
                      include_shared: bool = False, checkpointing: bool = True) -> H.Session:
    if checkpointing:
        H.enable_checkpointing(model)
    if mode == "lora":
        reg = inject_paso2_lora(model, cfg, include_shared=include_shared)
        groups = select_paso2_trainable(model)
        aux = None
    elif mode == "heal":
        reg = H.inject_lora(model, cfg)
        groups = H.select_trainable(model)
        aux = H.RouterAux(model, model.config.num_experts_per_tok, cfg.aux_sample_tokens) if cfg.aux_coef > 0 else None
    else:
        raise ValueError(f"modo desconocido: {mode}")
    model.train()
    assert not getattr(model, "use_kernels", False), "USE_HUB_KERNELS debe ser NO"
    eos = model.config.eos_token_id
    return H.Session(model, cfg, reg, groups, aux, device, eos[0] if isinstance(eos, list) else eos)


def masked_lm_loss(model: torch.nn.Module, input_ids: torch.Tensor, labels: torch.Tensor,
                   cfg: H.HealConfig, aux: H.RouterAux | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """CE enmascarada: solo posiciones con labels[:, 1:] != -100 contribuyen a la perdida."""
    if aux:
        aux.enabled = True
    out = model.model(input_ids=input_ids, use_cache=False)
    if aux:
        aux.enabled = False
    h = out.last_hidden_state
    H_dim = h.shape[-1]
    ce = H.chunked_ce(h[:, :-1].reshape(-1, H_dim), model.lm_head.weight, labels[:, 1:].reshape(-1), cfg.ce_chunk)
    a = aux.pop() if aux else None
    return (ce + cfg.aux_coef * a if a is not None else ce), ce.detach(), (a.detach() if a is not None else None)


def _tok_ids(res) -> list[int]:
    return list(res["input_ids"]) if isinstance(res, dict) or hasattr(res, "keys") else list(res)


def _normalize_qwen_messages(messages: list[dict]) -> tuple[list[dict], bool]:
    """Convierte <think>...</think> en reasoning_content (formato nativo del template Qwen4) y decide enable_thinking."""
    has_think = False
    norm = []
    for m in messages:
        m2 = dict(m)
        if m2.get("role") == "assistant" and isinstance(m2.get("content"), str) and "<think>" in m2["content"]:
            mt = re.search(r"<think>(.*?)</think>(.*)", m2["content"], re.S)
            if mt:
                has_think = True
                m2["reasoning_content"] = mt.group(1).strip()
                m2["content"] = mt.group(2).lstrip("\n")
        elif m2.get("role") == "assistant" and m2.get("reasoning_content"):
            has_think = True
        norm.append(m2)
    return norm, has_think


def encode_messages_masked(messages: list[dict], tokenizer, max_len: int, pad_id: int) -> tuple[list[int], list[int]]:
    """Tokeniza una conversacion dejando labels=-100 en los turnos no-assistant y en las cabeceras de rol."""
    norm_msgs, has_think = _normalize_qwen_messages(messages)
    ids: list[int] = []
    labs: list[int] = []
    for idx, msg in enumerate(norm_msgs):
        prev_len = len(ids)
        try:
            upto = _tok_ids(tokenizer.apply_chat_template(
                norm_msgs[:idx + 1], tokenize=True, add_generation_prompt=False, enable_thinking=has_think))
        except TypeError:
            upto = _tok_ids(tokenizer.apply_chat_template(norm_msgs[:idx + 1], tokenize=True, add_generation_prompt=False))
        if msg["role"] == "assistant" and idx > 0:
            try:
                gen_pre = _tok_ids(tokenizer.apply_chat_template(
                    norm_msgs[:idx], tokenize=True, add_generation_prompt=True, enable_thinking=has_think))
            except TypeError:
                gen_pre = _tok_ids(tokenizer.apply_chat_template(norm_msgs[:idx], tokenize=True, add_generation_prompt=True))
            if gen_pre[:prev_len] == ids and upto[:len(gen_pre)] == gen_pre:
                hdr = gen_pre[prev_len:]
                ans = upto[len(gen_pre):]
                ids.extend(hdr)
                labs.extend([-100] * len(hdr))
                ids.extend(ans)
                labs.extend(ans)
            else:
                delta = upto[prev_len:]
                ids.extend(delta)
                labs.extend(delta)
        elif msg["role"] == "assistant":
            delta = upto[prev_len:]
            ids.extend(delta)
            labs.extend(delta)
        else:
            delta = upto[prev_len:]
            ids.extend(delta)
            labs.extend([-100] * len(delta))
        if len(ids) >= max_len:
            break
    ids = ids[:max_len]
    labs = labs[:max_len]
    if len(ids) < max_len:
        pad = max_len - len(ids)
        ids += [pad_id] * pad
        labs += [-100] * pad
    return ids, labs


class MaskedBatchLoader:
    """Carga lotes (input_ids, labels) desde .npz (input_ids, labels) o .jsonl (pre-tokenizado o messages)."""

    def __init__(self, path: Path, seed: int = 1234, tokenizer=None, max_len: int = 2048, pad_id: int = 248044):
        path = Path(path)
        if path.suffix == ".npz":
            z = np.load(path)
            self.ids = z["input_ids"].astype(np.int64)
            self.labs = z["labels"].astype(np.int64)
        elif path.suffix == ".npy":
            arr = np.load(path).astype(np.int64)
            self.ids = arr
            self.labs = arr.copy()
        elif path.suffix == ".jsonl":
            rows_id, rows_lb = [], []
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                if "input_ids" in r and "labels" in r:
                    ri, rl = list(r["input_ids"])[:max_len], list(r["labels"])[:max_len]
                    if len(ri) < max_len:
                        pad = max_len - len(ri)
                        ri += [pad_id] * pad
                        rl += [-100] * pad
                elif "messages" in r:
                    if tokenizer is None:
                        raise ValueError("jsonl con messages requiere tokenizer")
                    ri, rl = encode_messages_masked(r["messages"], tokenizer, max_len, pad_id)
                elif "text" in r:
                    if tokenizer is None:
                        raise ValueError("jsonl con text requiere tokenizer")
                    toks = tokenizer(r["text"], add_special_tokens=False)["input_ids"][:max_len]
                    ri = toks + [pad_id] * max(0, max_len - len(toks))
                    rl = toks + [-100] * max(0, max_len - len(toks))
                else:
                    continue
                if any(x != -100 for x in rl[1:]):
                    rows_id.append(ri)
                    rows_lb.append(rl)
            self.ids = np.asarray(rows_id, dtype=np.int64)
            self.labs = np.asarray(rows_lb, dtype=np.int64)
        else:
            raise ValueError(f"formato de datos no soportado: {path}")
        if self.ids.shape[0] == 0:
            raise ValueError(f"{path}: 0 filas validas")
        self.n = self.ids.shape[0]
        self.order = np.random.default_rng(seed).permutation(self.n)

    def step_batch(self, step: int, rows: int) -> tuple[torch.Tensor, torch.Tensor]:
        idx = self.order[(step * rows + np.arange(rows)) % self.n]
        return torch.from_numpy(self.ids[idx].copy()), torch.from_numpy(self.labs[idx].copy())


@torch.no_grad()
def eval_masked(model: torch.nn.Module, loader: MaskedBatchLoader, batch: int = 8, max_rows: int = 32) -> dict:
    was = model.training
    model.eval()
    dev = next(model.parameters()).device
    n = min(loader.n, max_rows)
    tot_nll, tot_tok = 0.0, 0
    for i0 in range(0, n, batch):
        i1 = min(i0 + batch, n)
        x = torch.from_numpy(loader.ids[i0:i1]).to(dev)
        y = torch.from_numpy(loader.labs[i0:i1]).to(dev)
        h = model.model(input_ids=x, use_cache=False).last_hidden_state
        for j in range(x.shape[0]):
            logits = torch.nn.functional.linear(h[j, :-1], model.lm_head.weight).float()
            loss = torch.nn.functional.cross_entropy(logits, y[j, 1:], ignore_index=-100, reduction="sum")
            cnt = int((y[j, 1:] != -100).sum())
            tot_nll += float(loss)
            tot_tok += cnt
    model.train(was)
    mean_nll = tot_nll / max(1, tot_tok)
    return {"val_loss": round(mean_nll, 5), "val_ppl": round(math.exp(min(mean_nll, 20.0)), 4), "val_tokens": tot_tok}


def train_step(sess: H.Session, opt: H.MasterAdamW, step: int, total: int, ids: torch.Tensor, labels: torch.Tensor,
               micro_rows: int) -> dict:
    cfg = sess.cfg
    micros_i = H.split_micro(ids, micro_rows)
    micros_l = H.split_micro(labels, micro_rows)
    n_tok = sum(int((ml[:, 1:] != -100).sum()) for ml in micros_l)
    n_tok = max(1, n_tok)
    ce_s = aux_s = 0.0
    for mi, ml in zip(micros_i, micros_l):
        mi, ml = mi.to(sess.device), ml.to(sess.device)
        toks_m = int((ml[:, 1:] != -100).sum())
        if toks_m == 0:
            continue
        frac = toks_m / n_tok
        loss, ce, aux = masked_lm_loss(sess.model, mi, ml, cfg, sess.aux)
        (loss * frac).backward()
        ce_s += float(ce) * frac
        aux_s += (float(aux) if aux is not None else 0.0) * frac
    gn = H.clip_group_norms(sess.groups, cfg.clip_norm)
    lrf = H.lr_factor(step, total, cfg.warmup_steps, cfg.lr_floor)
    opt.step(lrf)
    opt.zero_grad()
    return {"loss": ce_s, "aux": aux_s, "gn": gn, "lr_factor": lrf, "tokens": n_tok}


def run_gate0(sess: H.Session, loader: MaskedBatchLoader, micro_rows: int, steps_total: int, out: Path) -> dict:
    ids, labs = loader.step_batch(0, micro_rows)
    snap = H.snapshot(sess)
    sess.opt_zero()
    loss, ce, _ = masked_lm_loss(sess.model, ids.to(sess.device), labs.to(sess.device), sess.cfg, sess.aux)
    loss.backward()
    bad = [n for ps in sess.groups.values() for n, p in ps if p.grad is not None and not torch.isfinite(p.grad).all()]
    gate_grads = [n for n, p in sess.model.named_parameters() if n.endswith("mlp.gate.weight") and p.grad is not None]
    sess.opt_zero()
    opt = H.MasterAdamW(sess.groups, sess.cfg)
    losses = []
    for s in range(6):
        r = train_step(sess, opt, s, max(10, steps_total), ids, labs, micro_rows)
        losses.append(r["loss"])
    H.restore(sess, snap)
    ckpt = out / "gate0_save.tmp.safetensors"
    H.save_weights(ckpt, sess.model, sess.groups, {"gate0": True})
    H.load_weights(ckpt, sess.model, sess.groups)
    ckpt.unlink(missing_ok=True)
    ok = math.isfinite(float(ce)) and not bad and not (sess.aux is None and gate_grads) and losses[-1] <= losses[0] + 0.05
    rep = {"passed": ok, "ce0": round(float(ce), 5), "loss_6": [round(x, 4) for x in losses],
           "nonfinite": bad[:5], "gate_grads": gate_grads[:5]}
    (out / "gate0.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    return rep


def build_smoke_masked_npz(dst: Path, vocab: int = 512, rows: int = 24, row_len: int = 48, seed: int = 0) -> tuple[Path, Path]:
    dst.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    tr = rng.integers(2, vocab, size=(rows, row_len), dtype=np.int64)
    tl = tr.copy()
    tl[:, :16] = -100
    va = rng.integers(2, vocab, size=(8, row_len), dtype=np.int64)
    vl = va.copy()
    vl[:, :16] = -100
    tp, vp = dst / "train_masked.npz", dst / "val_masked.npz"
    np.savez(tp, input_ids=tr, labels=tl)
    np.savez(vp, input_ids=va, labels=vl)
    return tp, vp


def train(args: argparse.Namespace) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    work = out / "work"
    work.mkdir(parents=True, exist_ok=True)
    if args.smoke:
        from tiny_model import build_tiny_checkpoint
        args.model = str(build_tiny_checkpoint(out / "tiny_ckpt", torch.float32))
        tp, vp = build_smoke_masked_npz(out / "tiny_data", rows=max(12, args.rows * 3))
        args.train_data, args.val_data = str(tp), str(vp)
        if args.device in ("auto", "cpu"):
            args.device, args.dtype = "cpu", "float32"
        args.steps = min(args.steps, 8)
        args.micro_rows = min(args.micro_rows, 2)
        args.eval_every = min(args.eval_every, 4)
        args.ckpt_every = min(args.ckpt_every, 4)

    dev = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = {"bfloat16": torch.bfloat16, "float32": torch.float32}[args.dtype]
    torch.manual_seed(args.seed)
    model = H.load_model(args.model, dtype, dev)
    tok = None
    if str(args.train_data).endswith(".jsonl"):
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.tokenizer or args.model, trust_remote_code=True)
    cfg = build_lora_config(r=args.r, lr=args.lr, alpha_over_r=args.alpha_over_r,
                            warmup_steps=args.warmup_steps, ce_chunk=args.ce_chunk)
    sess = make_lora_session(model, cfg, dev, mode=args.mode, include_shared=args.include_shared,
                             checkpointing=not args.no_checkpointing)
    loader = MaskedBatchLoader(Path(args.train_data), seed=args.seed, tokenizer=tok, max_len=args.seq_len)
    val_loader = MaskedBatchLoader(Path(args.val_data), seed=args.seed + 1, tokenizer=tok, max_len=args.seq_len) if args.val_data else None

    if args.with_gate0 or args.gate0_only:
        rep = run_gate0(sess, loader, args.micro_rows, args.steps, out)
        if not rep["passed"]:
            return 3
        if args.gate0_only:
            return 0

    opt = H.MasterAdamW(sess.groups, cfg)
    start = 0
    best_val = float("inf")
    resume_p = Path(args.resume) if args.resume else (work / "resume.pt")
    if (args.resume or args.auto_resume) and resume_p.is_file():
        ck = torch.load(resume_p, map_location="cpu", weights_only=False)
        opt.load_state_dict(ck["opt_state"])
        start = int(ck["step"])
        best_val = float(ck.get("best_val", float("inf")))
        print(f"[lora_train] reanudado en paso {start}", flush=True)

    meta_base = {"mode": args.mode, "r": cfg.r_attn, "lora_alpha": int(round(cfg.lora_alpha_over_r * cfg.r_attn)),
                 "lora_scale": cfg.lora_alpha_over_r, "include_shared": args.include_shared, "base": str(args.model)}
    t0 = time.perf_counter()
    for step in range(start, args.steps):
        ids, labs = loader.step_batch(step, args.rows)
        r = train_step(sess, opt, step, args.steps, ids, labs, args.micro_rows)
        done = step + 1
        rec = {"step": done, "loss": round(r["loss"], 5), "aux": round(r["aux"], 5),
               "lr_factor": round(r["lr_factor"], 4), "tokens": r["tokens"]}
        with open(out / "train_log.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        if val_loader is not None and (done % args.eval_every == 0 or done == args.steps):
            ev = eval_masked(sess.model, val_loader, batch=args.micro_rows)
            with open(out / "evals.jsonl", "a", encoding="utf-8") as fh:
                fh.write(json.dumps({"step": done, **ev}) + "\n")
            if ev["val_loss"] < best_val:
                best_val = ev["val_loss"]
                H.save_weights(out / "lora_state_best.safetensors.part", sess.model, sess.groups, {**meta_base, "step": done, **ev})
                (out / "lora_state_best.safetensors.part").replace(out / "lora_state_best.safetensors")
        if done % args.ckpt_every == 0 or done == args.steps:
            torch.save({"opt_state": opt.state_dict(), "step": done, "best_val": best_val}, work / "resume.pt.part")
            (work / "resume.pt.part").replace(work / "resume.pt")
        if args.kill_at and done == args.kill_at:
            print(f"[lora_train] preemption simulada en paso {done}", flush=True)
            return 17

    H.save_weights(out / "lora_state_last.safetensors.part", sess.model, sess.groups, {**meta_base, "step": args.steps})
    (out / "lora_state_last.safetensors.part").replace(out / "lora_state_last.safetensors")
    summary = {"steps": args.steps, "best_val": best_val if math.isfinite(best_val) else None,
               "elapsed_s": round(time.perf_counter() - t0, 2), "counts": H.group_counts(sess.groups)}
    (out / "final.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--mode", choices=("lora", "heal"), default="lora")
    ap.add_argument("--model", default=None)
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--train-data", default=None)
    ap.add_argument("--val-data", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha-over-r", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--rows", type=int, default=4)
    ap.add_argument("--micro-rows", type=int, default=2)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--warmup-steps", type=int, default=10)
    ap.add_argument("--ce-chunk", type=int, default=1024)
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--ckpt-every", type=int, default=25)
    ap.add_argument("--include-shared", action="store_true")
    ap.add_argument("--no-checkpointing", action="store_true")
    ap.add_argument("--with-gate0", action="store_true")
    ap.add_argument("--gate0-only", action="store_true")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--auto-resume", action="store_true")
    ap.add_argument("--kill-at", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    a = ap.parse_args()
    if not a.smoke and (not a.model or not a.train_data):
        raise SystemExit("--model y --train-data requeridos (o --smoke)")
    return train(a)


if __name__ == "__main__":
    sys.exit(main())
