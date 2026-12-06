#!/usr/bin/env python
"""Healing Nivel 1 de Qwen4-9B-v2-BF16: entrenamiento (LoRA + tabla PLE + routers + HC) con CE por trozos y pesos maestros fp32.

  python heal_n1.py train --model <v2> --data <data_heal> --out <out> --with-gate0 --max-minutes 130     # Tanda 1 (en la H100)
  python heal_n1.py train --smoke --out <dir>                                                           # humo en CPU con el modelo diminuto

Salidas en --out: gate0.json, plan.json, train_log.jsonl, evals.jsonl, heal_state_best.safetensors, heal_state_last.safetensors
(solo los tensores entrenados, ~1,4 GB: es lo unico que hay que bajar), resume.pt (maestros + Adam, cada --ckpt-every pasos), final.json.
Codigos de salida: 0 = entrenamiento terminado (cualquier regla de parada, ver final.json), 3 = Gate 0 abortado, 2 = error de entradas.
Nunca imprime ni guarda credenciales.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402
import torch  # noqa: E402

import gate0 as G  # noqa: E402
import heal_lib as H  # noqa: E402


def jlog(path: Path, rec: dict):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load_inputs(data: Path):
    held = torch.from_numpy(np.load(data / "heldout_ids.npy").astype(np.int64))
    doms = json.loads((data / "heldout_meta.json").read_text(encoding="utf-8"))["domains"]
    ref = json.loads((data / "reference.json").read_text(encoding="utf-8")) if (data / "reference.json").exists() else None
    return held, doms, ref


def train_step(sess: H.Session, opt: H.MasterAdamW, step: int, total: int, rows: torch.Tensor, micro_rows: int) -> dict:
    cfg = sess.cfg
    micros = H.split_micro(rows, micro_rows)
    n_tok = sum(m.shape[0] * (m.shape[1] - 1) for m in micros)
    ce_s = aux_s = 0.0
    for m in micros:
        m = m.to(sess.device)
        frac = m.shape[0] * (m.shape[1] - 1) / n_tok
        loss, ce, aux = H.lm_loss(sess.model, m, cfg, sess.aux)
        (loss * frac).backward()
        ce_s += float(ce) * frac
        aux_s += (float(aux) if aux is not None else 0.0) * frac
    gn = H.clip_group_norms(sess.groups, cfg.clip_norm)
    lrf = H.lr_factor(step, total, cfg.warmup_steps, cfg.lr_floor)
    opt.step(lrf)
    opt.zero_grad()
    return {"loss": ce_s, "aux": aux_s, "gn": gn, "lr_factor": lrf, "tokens": n_tok}


def run_gate0(sess, args, data, held, doms, ref, out: Path) -> tuple[dict, dict | None]:
    rows = H.PackedRows(data / "train_ids.npy", args.seed)
    micro = args.micro_rows
    tokens_micro = micro * (rows.row_len - 1)
    checks = [G.check_env(args, sess.device), G.check_equivalence(sess, held, doms, ref) if not args.smoke else G._rec("equivalence_gpu_vs_cpu", "skip", reason="smoke")]
    snap = H.snapshot(sess)
    ids_a = rows.step_rows(0, micro)[:micro]
    checks.append(G.check_packing(sess, held))
    checks.append(G.check_fwd_bwd(sess, ids_a.to(sess.device)))
    opt = H.MasterAdamW(sess.groups, sess.cfg)
    checks.append(G.check_learning(sess, opt, ids_a.to(sess.device)))
    H.restore(sess, snap)
    opt = H.MasterAdamW(sess.groups, sess.cfg)
    real = [rows.step_rows(i + 1, micro)[:micro].to(sess.device) for i in range(15)]
    synth = [torch.randint(2, sess.model.config.vocab_size, (micro, rows.row_len), device=sess.device) for _ in range(5)]
    thr = G.check_throughput(sess, opt, real, synth, tokens_micro)
    checks.append(thr)
    checks.append(G.check_memory(sess, args.mem_est_gib))
    H.restore(sess, snap)
    checks.append(G.check_save_restore(sess, out / "gate0_state.tmp"))
    H.restore(sess, snap)
    failed = [c for c in checks if c["status"] == "fail"]
    plan = None
    if not failed:
        tok_s = thr.get("tok_s") if thr["status"] == "pass" else None
        steps = args.steps if tok_s is None else G.plan_steps(tok_s, args.rows, rows.row_len, args.max_minutes * 60, args.steps)
        eq = next((c for c in checks if c["check"] == "equivalence_gpu_vs_cpu" and c["status"] == "pass"), None)
        plan = {"tok_s": tok_s, "steps": steps, "rows_per_step": args.rows, "micro_rows": micro, "reduced": bool(thr.get("reduced_steps")),
                "proxy_bias": eq["bias"] if eq else None}
    report = {"passed": not failed, "checks": checks, "plan": plan}
    (out / "gate0.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    for c in checks:
        say(f"[gate0] {c['status'].upper():5s} {c['check']}: " + json.dumps({k: v for k, v in c.items() if k not in ('check', 'status')})[:300])
    return report, plan


def train(args) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.smoke:
        from tiny_model import build_tiny_checkpoint, build_tiny_data
        model_dir = build_tiny_checkpoint(out / "tiny_ckpt", torch.float32)
        data = build_tiny_data(out / "tiny_data", rows=args.rows * 3, row_len=48, heldout_len=32)
        args.model, args.data = str(model_dir), str(data)
        if args.device in ("auto", "cpu"):   # `--smoke --device cuda --dtype bfloat16` prueba la ruta de GPU con el modelo diminuto
            args.dtype, args.device = "float32", "cpu"
        args.steps, args.micro_rows = (args.steps if args.steps < 364 else 8), min(args.micro_rows, 2)
        args.eval_every, args.full_eval_every, args.ckpt_every = 2, 4, 4
    data = Path(args.data)
    dev = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = {"bfloat16": torch.bfloat16, "float32": torch.float32}[args.dtype]
    if dev == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    held, doms, ref = load_inputs(data)
    say(f"carga del modelo {args.model} ({args.dtype}) en {dev}")
    model = H.load_model(args.model, dtype, dev)
    cfg = H.HealConfig()
    for kv in args.lr or []:
        g, v = kv.split("=")
        cfg.lr[g] = float(v)
    sess = H.make_session(model, cfg, dev)
    counts = H.group_counts(sess.groups)
    say("parametros entrenables por grupo:", json.dumps(counts), "| total", f"{sum(counts.values()):,}")
    (out / "groups.json").write_text(json.dumps({"counts": counts, "lr": cfg.lr}, indent=1), encoding="utf-8")

    plan = None
    if args.plan:
        plan = json.loads(Path(args.plan).read_text())
    if args.with_gate0 or args.gate0_only:
        report, plan = run_gate0(sess, args, data, held, doms, ref, out)
        if not report["passed"]:
            say("GATE 0 ABORTADO: no se entrena.")
            return 3
        (out / "plan.json").write_text(json.dumps(plan, indent=1), encoding="utf-8")
        if args.gate0_only:
            return 0
    steps = int(plan["steps"]) if plan else args.steps
    rows_ds = H.PackedRows(data / "train_ids.npy", args.seed)
    tok_step = args.rows * (rows_ds.row_len - 1)
    say(f"entrenamiento: {steps} pasos x {args.rows} filas x {rows_ds.row_len} tokens = {steps * tok_step / 1e6:.1f} M tokens; micro-batch {args.micro_rows} filas")

    base8_ref = (ref or {}).get("v2_bf16_fp32_cpu", {}).get("base8") or (H.eval_heldout(model, held, doms, light=True)["base8"])
    bias = (plan or {}).get("proxy_bias") or {"base8": 1.0, "all16": 1.0}
    stop = H.StopController(H.StopCfg(ref_base8=base8_ref, max_seconds=args.max_minutes * 60, rate_eur_h=args.rate_eur_h, max_eur=args.max_eur,
                                      bias_base8=bias["base8"], bias_all16=bias["all16"],
                                      **({"abort_step": 10**9, "plateau_after_step": 10**9} if args.smoke else {})))
    say(f"sesgo del proxy GPU/CPU (de Gate 0): base8 x{bias['base8']} all16 x{bias['all16']} -> exito si base8 <= {stop.c.success_base8:.2f} y all16 <= {stop.c.success_all16:.2f} (proxy)")
    opt = H.MasterAdamW(sess.groups, cfg)
    start = 0
    if args.resume:
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        opt.load_state_dict(ck["opt_state"])
        start = ck["step"]
        say(f"reanudado desde el paso {start}")
    t0 = H.now()
    ema, tps_ema = None, None
    saved_best = (float("inf"), None)
    decision = None
    last_meta = {}
    meta = lambda step: {"step": step, "tokens": step * tok_step, "lora_scale": cfg.lora_alpha_over_r, "ranks": [cfg.r_attn, cfg.r_deltanet, cfg.r_experts, cfg.r_shared],  # noqa: E731
                         "lr": cfg.lr, "base": "Qwen4-9B-v2-BF16"}

    work = Path(args.work_dir) if args.work_dir else out / "work"
    work.mkdir(parents=True, exist_ok=True)

    def save_checkpoints(step: int, ev: dict | None, final: bool = False, write_last: bool = False):
        """Cada --ckpt-every pasos (evaluacion completa): `best` si mejora + estado de reanudacion (maestros + Adam, ~8,6 GB) en work/,
        que NO se sube al bucket. El estado `last` solo se escribe al terminar (si es el que se exporta o no hay `best`)."""
        nonlocal saved_best
        if ev is not None and ev["base8"] < saved_best[0]:
            saved_best = (ev["base8"], step)
            H.save_weights(out / "heal_state_best.safetensors.part", sess.model, sess.groups, {**meta(step), "base8": ev["base8"]})
            (out / "heal_state_best.safetensors.part").replace(out / "heal_state_best.safetensors")
        if write_last:
            H.save_weights(out / "heal_state_last.safetensors.part", sess.model, sess.groups, meta(step))
            (out / "heal_state_last.safetensors.part").replace(out / "heal_state_last.safetensors")
        if step % args.ckpt_every == 0 or final:
            torch.save({"opt_state": opt.state_dict(), "step": step}, work / "resume.pt.part")
            (work / "resume.pt.part").replace(work / "resume.pt")

    step = start
    while step < steps and decision is None:
        ts = H.now()
        rows = rows_ds.step_rows(step, args.rows)
        r = train_step(sess, opt, step, steps, rows, args.micro_rows)
        step += 1
        dt = H.now() - ts
        ema = r["loss"] if ema is None else 0.9 * ema + 0.1 * r["loss"]
        tps = r["tokens"] / dt
        tps_ema = tps if tps_ema is None else 0.9 * tps_ema + 0.1 * tps
        jlog(out / "train_log.jsonl", {"step": step, "loss": round(r["loss"], 5), "aux": round(r["aux"], 5), "lr_factor": round(r["lr_factor"], 4),
                                       "tok_s": round(tps), "step_s": round(dt, 2), "gn": {k: round(v, 4) for k, v in r["gn"].items()},
                                       "mem": {k: round(v, 2) for k, v in H.gpu_mem_gib().items()}, "elapsed_min": round((H.now() - t0) / 60, 2)})
        if step % args.log_every == 0 or step == 1:
            say(f"paso {step}/{steps} loss {r['loss']:.4f} (ema {ema:.4f}) aux {r['aux']:.3f} | {tps:,.0f} tok/s | {dt:.1f}s/paso | gn {json.dumps({k: round(v, 3) for k, v in r['gn'].items()})}")
        decision = stop.on_step(step, r["loss"], r["gn"]) or stop.on_time(H.now() - t0)
        if decision:
            break
        full = step % args.full_eval_every == 0
        if full or step % args.eval_every == 0:
            ev = H.eval_heldout(sess.model, held, doms, light=not full)
            kind = "full" if full else "light"
            jlog(out / "evals.jsonl", {"step": step, "kind": kind, **{k: v for k, v in ev.items() if k != "per_chunk"}, "loss_ema": round(ema, 5)})
            say(f"eval {kind} paso {step}: " + json.dumps({k: v for k, v in ev.items() if k != "per_chunk"}))
            decision = stop.on_eval(step, ev, kind, ema)
            last_meta = ev
            if full:
                save_checkpoints(step, ev)
    if decision is None:
        decision = H.Decision("completed", f"{step} pasos completados", "last")
    say(f"PARADA [{decision.rule}] {decision.reason}")
    want_best = decision.export == "best" and (out / "heal_state_best.safetensors").exists()
    save_checkpoints(step, None, final=True, write_last=not want_best)   # `last` solo si es lo que se exporta (o no hay `best`)
    export = "heal_state_best.safetensors" if want_best else "heal_state_last.safetensors"
    final_ev = H.eval_heldout(sess.model, held, doms)
    final = {"rule": decision.rule, "reason": decision.reason, "steps_done": step, "steps_planned": steps, "tokens": step * tok_step,
             "export": export, "best_base8_saved": saved_best[0] if saved_best[1] is not None else None, "best_step": saved_best[1],
             "final_eval_last_weights": {k: v for k, v in final_ev.items() if k != "per_chunk"}, "elapsed_min": round((H.now() - t0) / 60, 2),
             "est_train_eur": round((H.now() - t0) / 3600 * args.rate_eur_h, 2), "tok_s_ema": round(tps_ema or 0),
             "gate": {"base8_max": round(stop.c.gate_base8, 3), "all16_max": round(stop.c.gate_all16, 3)}}
    (out / "final.json").write_text(json.dumps(final, indent=1), encoding="utf-8")
    say("final:", json.dumps(final))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--model")
    t.add_argument("--data")
    t.add_argument("--out", required=True)
    t.add_argument("--plan", help="plan.json de un Gate 0 previo (pasos)")
    t.add_argument("--steps", type=int, default=364)
    t.add_argument("--rows", type=int, default=32, help="filas de 2.048 tokens por paso (32 = 65.536 tokens)")
    t.add_argument("--micro-rows", type=int, default=8, help="filas por micro-batch (8 = 16.384 tokens en H100)")
    t.add_argument("--max-minutes", type=float, default=130.0, help="ventana de ENTRENAMIENTO (sin arranque)")
    t.add_argument("--rate-eur-h", type=float, default=2.8665)
    t.add_argument("--max-eur", type=float, default=6.5, help="tope de gasto estimado del entrenamiento (para el criterio de presupuesto)")
    t.add_argument("--eval-every", type=int, default=25, help="evaluacion ligera (base8)")
    t.add_argument("--full-eval-every", type=int, default=100, help="evaluacion completa (16 chunks) + checkpoint")
    t.add_argument("--ckpt-every", type=int, default=100)
    t.add_argument("--log-every", type=int, default=5)
    t.add_argument("--lr", action="append", help="grupo=valor (p. ej. ple_table=5e-4); repetible")
    t.add_argument("--resume")
    t.add_argument("--work-dir", help="estado de reanudacion (resume.pt); fuera de --out para que no se suba al bucket")
    t.add_argument("--seed", type=int, default=1234)
    t.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    t.add_argument("--device", default="auto")
    t.add_argument("--with-gate0", action="store_true")
    t.add_argument("--gate0-only", action="store_true")
    t.add_argument("--require-gpu", action="store_true")
    t.add_argument("--require-fla", action="store_true")
    t.add_argument("--mem-est-gib", type=float, default=55.5, help="estimacion de VRAM de healing_budget.py para 8 filas x 2.048 tokens")
    t.add_argument("--smoke", action="store_true", help="modelo diminuto + datos de juguete en CPU")
    a = ap.parse_args()
    if not a.smoke and not (a.model and a.data):
        print("faltan --model y --data", file=sys.stderr)
        return 2
    return train(a)


if __name__ == "__main__":
    sys.exit(main())
