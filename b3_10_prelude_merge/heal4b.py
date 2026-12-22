#!/usr/bin/env python3
"""S4 de Exp002: healing KL del alumno materializado (~4 B) con el profesor de 9 B en la misma GPU.

- El profesor se envuelve en `TeacherView`: recibe ids del vocabulario recortado, los traduce a los originales y expone solo las filas
  conservadas de su `lm_head`. Así la pérdida de `b3_6/heal_lib` (KL + CE por bloques) funciona sin cambios.
- Optimizador: LowMemAdamW (BF16 con redondeo estocástico, sin copia fp32). Checkpoint con estado completo y reanudación exacta.
- Puertas: rendimiento mínimo en los primeros minutos, mejora mínima del KL en el paso `--abort-step`, tope de minutos y de euros.

    python heal4b.py train --teacher DIR --student DIR --data DIR --out OUT [--keep-ids F] [--probe]
    python heal4b.py gate0 --out OUT            # profesor y alumno diminutos: aprende y reanuda igual (CUDA si la hay)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path

os.environ["USE_HUB_KERNELS"] = "NO"

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE / "vendor", HERE.parent / "b3_6_prelude_prune_n3a1" / "scripts"):
    if p.is_dir():
        sys.path.insert(0, str(p))
import heal_lib as H  # noqa: E402
import lowmem_adamw as O  # noqa: E402


def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ----------------------------------------------------------------------------------------------- profesor
class _Body(torch.nn.Module):
    def __init__(self, body, keep):
        super().__init__()
        self.body = body
        self.register_buffer("keep", keep, persistent=False)

    def forward(self, input_ids, **kw):
        return self.body(input_ids=self.keep[input_ids], **kw)


class TeacherView(torch.nn.Module):
    """Profesor visto desde el vocabulario recortado. `keep[nuevo_id] = id_original` (filas fuera de rango -> la última, p. ej. <pad>)."""

    def __init__(self, teacher, keep: torch.Tensor):
        super().__init__()
        V = teacher.lm_head.weight.shape[0]
        keep = keep.clamp(max=V - 1)
        dev = teacher.lm_head.weight.device
        head = torch.nn.Module()
        head.register_buffer("weight", teacher.lm_head.weight.detach()[keep.to(dev)].clone())
        self.lm_head = head
        self.model = _Body(teacher.model, keep.to(dev))
        teacher.lm_head = torch.nn.Identity()          # libera la matriz completa


# ----------------------------------------------------------------------------------------------- entrenamiento
def parameter_groups(model) -> dict:
    """Como `heal_lib.select_trainable`, pero con `lm_head` sin atar (grupo `embed`)."""
    patterns = [("embed", r"(^|\.)(embed_tokens|lm_head)\.weight$")] + H.GROUP_PATTERNS[1:]
    groups: dict = {g: [] for g, _ in patterns}
    for name, p in model.named_parameters():               # named_parameters no repite los tensores atados
        p.requires_grad_(True)
        g = next((g for g, pat in patterns if re.search(pat, name)), None)
        if g is None:
            raise AssertionError(f"parámetro fuera de todo grupo: {name}")
        groups[g].append((name, p))
    return groups


def build_optimiser(model, lr_scale: float):
    groups = parameter_groups(model)
    params, lrs = [], []
    for g, ps in groups.items():
        for _, p in ps:
            params.append(p)
            lrs.append(H.LR_POLICY[g] * lr_scale)
    return groups, O.LowMemAdamW(params, lrs)


def save_checkpoint(out: Path, student, opt, step: int, meta: dict):
    from safetensors.torch import save_file
    state = {k: v.detach().cpu().contiguous() for k, v in student.state_dict().items()}
    if student.config.tie_word_embeddings:
        state.pop("lm_head.weight", None)
    tmp = out / "pack_last.safetensors.part"
    save_file(state, str(tmp), metadata={"format": "pt"})
    os.replace(tmp, out / "pack_last.safetensors")
    torch.save({"step": step, "opt": opt.state_dict(), "meta": meta}, out / "resume.pt.part")
    os.replace(out / "resume.pt.part", out / "resume.pt")


def load_checkpoint(folder: Path, student, opt) -> tuple[int, dict]:
    from safetensors.torch import load_file
    state = load_file(str(folder / "pack_last.safetensors"))
    missing, unexpected = student.load_state_dict(state, strict=False)
    assert not unexpected and all(m == "lm_head.weight" and student.config.tie_word_embeddings for m in missing), (missing, unexpected)
    d = torch.load(folder / "resume.pt", weights_only=False)
    opt.load_state_dict(d["opt"])
    return d["step"], d["meta"]


def run_train(a, student, teacher, data_dir: Path, out: Path) -> dict:
    """student y teacher (TeacherView) ya en el dispositivo. Devuelve el `final.json`."""
    dev = next(student.parameters()).device
    cuda = dev.type == "cuda"
    V = student.config.vocab_size if a.vocab_cols == 0 else a.vocab_cols
    cfg = H.HealConfig(vocab_cols=V, chunk=a.chunk)
    data = H.ShardedRows(data_dir / "train", a.seed)
    held, domains = H.load_eval_split(data_dir / "heldout")
    held = held[:, :a.eval_len]
    H.enable_checkpointing(student)
    student.train()
    teacher.eval()
    groups, opt = build_optimiser(student, a.lr_scale)
    out.mkdir(parents=True, exist_ok=True)
    start, best = 0, None
    if a.resume:
        start, meta = load_checkpoint(Path(a.resume), student, opt)
        best = meta.get("kl0")
        say(f"reanudado en el paso {start}")
    total = a.total_steps or a.steps
    log = out / "train_log.jsonl"

    def evaluate(step):
        t = time.time()
        r = H.eval_split(student, teacher, held, domains, V, batch=a.eval_batch, max_rows_per_domain=a.eval_rows)
        rec = {"step": step, "eval": r, "eval_s": round(time.time() - t, 1)}
        with open(log, "a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(rec) + "\n")
        say(f"[eval] paso {step} KL={r['_macro']['kl']:.4f} PPL/profesor={r['_macro']['ppl_ratio']:.2f}")
        return r["_macro"]

    def finish(rule, code, extra=None):
        fin = {"rule": rule, "exit_code": code, "export": "last", "steps": opt.steps, "kl0": kl0, "last_eval": last}
        fin.update(extra or {})
        (out / "final.json").write_text(json.dumps(fin, indent=1), encoding="utf-8")
        return fin

    last = evaluate(start)
    kl0 = best if best is not None else last["kl"]
    t_train, tok, step = time.time(), 0, start
    n_micro = None
    while step < start + a.steps and step < total:
        rows = data.step_rows(step, a.rows)
        micros = list(torch.split(rows, a.micro_rows, dim=0))
        agg = dict(loss=0.0, kl=0.0, ce=0.0)
        n_tok = rows.shape[0] * (rows.shape[1] - 1)
        for m in micros:
            frac = m.shape[0] * (m.shape[1] - 1) / n_tok
            loss, kl, ce = H.distill_loss(student, teacher, m.to(dev), cfg, use_checkpoint=True)
            (loss * frac).backward()
            agg["loss"] += float(loss) * frac
            agg["kl"] += float(kl) * frac
            agg["ce"] += float(ce) * frac
        if not math.isfinite(agg["loss"]):
            return finish("non_finite", 3)
        gn = H.clip_group_norms(groups, cfg.clip_norm)
        opt.step(O.lr_factor(step, total, cfg.warmup_steps, cfg.lr_floor))
        step += 1
        tok += n_tok
        dt = time.time() - t_train
        speed = tok / dt
        if step - start == 1 or (step % a.log_every == 0):
            rec = dict(step=step, tok_s=round(speed, 1), tokens=tok, gn={k: round(v, 3) for k, v in gn.items()}, **{k: round(v, 4) for k, v in agg.items()})
            if cuda:
                rec["vram_gib"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
            with open(log, "a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(rec) + "\n")
            say("[paso]", json.dumps(rec))
        if a.min_tok_s and step - start == 3 and speed < a.min_tok_s:
            save_checkpoint(out, student, opt, step, {"kl0": kl0})
            return finish("too_slow", 4, {"tok_s": speed})
        if a.probe and step - start >= a.probe:
            return finish("probe_done", 0, {"tok_s": speed, "vram_gib": torch.cuda.max_memory_allocated() / 2 ** 30 if cuda else None})
        if step % a.eval_every == 0:
            last = evaluate(step)
            if a.abort_step and step >= a.abort_step and last["kl"] > a.abort_kl_ratio * kl0:
                save_checkpoint(out, student, opt, step, {"kl0": kl0})
                return finish("abort_no_learning", 2, {"kl0": kl0})
        if step % a.ckpt_every == 0:
            save_checkpoint(out, student, opt, step, {"kl0": kl0})
            say(f"[ckpt] paso {step}")
        hours = (time.time() - a.t0) / 3600
        if (a.max_minutes and hours * 60 >= a.max_minutes) or (a.max_eur and hours * a.rate_eur_h >= a.max_eur):
            break
    last = evaluate(step)
    save_checkpoint(out, student, opt, step, {"kl0": kl0})
    return finish("completed" if step >= min(total, start + a.steps) else "budget_time", 0, {"tokens": tok, "tok_s": tok / max(time.time() - t_train, 1e-9)})


# ----------------------------------------------------------------------------------------------- gate0: diminutos
def make_tiny(root: Path, seed: int = 0):
    """Profesor Qwen3 diminuto, alumno materializado con fusión real y vocabulario recortado, y datos de juguete."""
    from transformers import Qwen3Config, Qwen3ForCausalLM

    import lab
    import materialize
    torch.manual_seed(seed)
    cfg = Qwen3Config(hidden_size=64, num_hidden_layers=4, num_attention_heads=8, num_key_value_heads=2, head_dim=8, intermediate_size=96,
                      vocab_size=200, rms_norm_eps=1e-5, rope_theta=10000.0, tie_word_embeddings=False, attention_bias=False,
                      initializer_range=0.15)
    Qwen3ForCausalLM(cfg).save_pretrained(root / "teacher", safe_serialization=True)
    keep = np.arange(0, 200, 2, dtype=np.int64)
    rng = np.random.default_rng(seed)
    tc = lab.Teacher(str(root / "teacher"), "cpu")
    with torch.inference_mode():
        plan, _ = lab.run_stats(tc, keep[rng.integers(0, 100, (6, 64))], 64, 48, root, log=lambda *_: None)
        materialize.build(str(root / "teacher"), plan, root / "student", {"ffn": "merge", "head": "merge", "chan": "merge"}, [1], "none", keep)
    (root / "keep.json").write_text(json.dumps(keep.tolist()), encoding="utf-8")
    pattern = rng.integers(0, 100, 17)
    for name, n in (("train", 256), ("heldout", 8)):
        (root / "data" / name).mkdir(parents=True, exist_ok=True)
        arr = np.stack([np.resize(np.roll(pattern, int(rng.integers(0, 17))), 33) for _ in range(n)]).astype(np.uint32)
        if name == "train":
            np.save(root / "data" / name / "shard_000.npy", arr)
            (root / "data" / name / "train_manifest.json").write_text(json.dumps({"row_len": 33, "shards": [{"name": "shard_000.npy", "rows": n}]}))
        else:
            np.save(root / "data" / name / "heldout_ids.npy", arr)
            (root / "data" / name / "heldout_meta.json").write_text(json.dumps({"domain_of_row": ["a"] * 4 + ["b"] * 4}))


def load_models(teacher_dir: str, student_dir: str, keep_ids: str | None, device: str, dtype):
    from transformers import AutoModelForCausalLM
    teacher = AutoModelForCausalLM.from_pretrained(teacher_dir, dtype=dtype, attn_implementation="sdpa").to(device).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    student = AutoModelForCausalLM.from_pretrained(student_dir, dtype=dtype, attn_implementation="sdpa").to(device)
    V = teacher.lm_head.weight.shape[0]
    keep = torch.tensor(json.loads(Path(keep_ids).read_text(encoding="utf-8")) if keep_ids else list(range(V)), dtype=torch.long)
    assert len(keep) == student.config.vocab_size, (len(keep), student.config.vocab_size)
    return student, TeacherView(teacher, keep)


def gate0(a) -> int:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(dir=out))
    try:
        make_tiny(work)
        base = parser().parse_args(["train", "--out", str(work / "o")])
        base.__dict__.update(t0=time.time(), rows=8, micro_rows=4, steps=60, total_steps=60, eval_every=60, ckpt_every=30, log_every=20, eval_len=33,
                             eval_batch=4, eval_rows=4, chunk=64, lr_scale=40.0, min_tok_s=0.0, abort_step=0, max_minutes=0.0, max_eur=0.0)

        def run(out_dir, steps, resume=None):
            torch.manual_seed(0)
            student, teacher = load_models(str(work / "teacher"), str(work / "student"), str(work / "keep.json"), dev, torch.bfloat16)
            base.steps, base.resume = steps, resume
            return run_train(base, student, teacher, work / "data", out_dir), student

        full, s_full = run(work / "full", 60)
        half, _ = run(work / "half", 30)
        res, s_res = run(work / "half", 30, str(work / "half"))
        diff = max(float((p.float() - q.float()).abs().max()) for p, q in zip(s_full.parameters(), s_res.parameters()))
        rep = {"device": dev, "kl0": full["kl0"], "kl_final": full["last_eval"]["kl"], "kl_reanudado": res["last_eval"]["kl"], "max_dif_pesos": diff,
               "learns": full["last_eval"]["kl"] <= 0.7 * full["kl0"], "resume_ok": abs(res["last_eval"]["kl"] - full["last_eval"]["kl"]) <= 0.02 * full["kl0"]}
        rep["pass"] = bool(rep["learns"] and rep["resume_ok"])
        (out / "gate0.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
        say("[gate0]", json.dumps(rep))
        return 0 if rep["pass"] else 1
    finally:
        shutil.rmtree(work, ignore_errors=True)


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cmd", choices=["train", "gate0"])
    ap.add_argument("--teacher")
    ap.add_argument("--student")
    ap.add_argument("--keep-ids")
    ap.add_argument("--data")
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", help="carpeta con pack_last.safetensors y resume.pt")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--steps", type=int, default=100000, help="pasos como máximo en ESTA ejecución")
    ap.add_argument("--total-steps", type=int, default=0, help="horizonte del coseno (0 = --steps)")
    ap.add_argument("--rows", type=int, default=32)
    ap.add_argument("--micro-rows", type=int, default=4)
    ap.add_argument("--chunk", type=int, default=512)
    ap.add_argument("--vocab-cols", type=int, default=0)
    ap.add_argument("--lr-scale", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--eval-len", type=int, default=512)
    ap.add_argument("--eval-batch", type=int, default=2)
    ap.add_argument("--eval-rows", type=int, default=3)
    ap.add_argument("--ckpt-every", type=int, default=300)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--probe", type=int, default=0, help="parar tras N pasos y dar tok/s y VRAM")
    ap.add_argument("--min-tok-s", type=float, default=1500.0)
    ap.add_argument("--abort-step", type=int, default=200)
    ap.add_argument("--abort-kl-ratio", type=float, default=0.8)
    ap.add_argument("--max-minutes", type=float, default=300.0)
    ap.add_argument("--max-eur", type=float, default=15.0)
    ap.add_argument("--rate-eur-h", type=float, default=2.8665)
    return ap


def main() -> int:
    a = parser().parse_args()
    a.t0 = time.time()
    if a.cmd == "gate0":
        return gate0(a)
    if not (a.teacher and a.student and a.data):
        raise SystemExit("train necesita --teacher, --student y --data")
    torch.manual_seed(a.seed)
    say("cargando profesor y alumno")
    student, teacher = load_models(a.teacher, a.student, a.keep_ids, a.device, torch.bfloat16)
    say(f"alumno: {sum(p.numel() for p in student.parameters()) / 1e9:.3f} B parámetros")
    fin = run_train(a, student, teacher, Path(a.data), Path(a.out))
    say("[final]", json.dumps(fin))
    return fin["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
