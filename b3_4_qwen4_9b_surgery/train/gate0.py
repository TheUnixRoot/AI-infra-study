"""Gate 0 del healing Nivel 1: humo de forward + backward y de rendimiento, con aborto inmediato (exit != 0).

Se ejecuta DENTRO de `heal_n1.py train --with-gate0`, con el modelo ya cargado, y usa micro-batches (no pasos con acumulacion) para
que la ventana de computo quede en <= ~3 min. Cada comprobacion devuelve pass | fail | skip | info; cualquier `fail` aborta.
En CPU (pruebas) las comprobaciones que dependen de la GPU o de las cifras de referencia se marcan `skip`, no `fail`.

Umbrales (diseno §6.1): equivalencia base8/all16 +-5 % y por chunk +-10 % frente a la CPU fp32 (reference.json; el cociente medido
calibra los umbrales de exito del bucle); memoria <= 85 % de la
VRAM y +-25 % de la estimacion; rendimiento: >= 2.500 tok/s continua, 2.000-2.500 continua recortando pasos, < 2.000 aborta; objetivo
real > 8.000 tok/s (solo se informa); senal de aprendizaje: perdida del paso 10 <= la del paso 1 + 0,05 repitiendo el MISMO micro-batch.
"""
from __future__ import annotations

import importlib
import math
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F

import heal_lib as H

TOK_S_FLOOR = 2000.0       # suelo duro de aborto
TOK_S_REDUCE = 2500.0      # por debajo se recorta el numero de pasos
TOK_S_TARGET = 8000.0      # objetivo real (informativo; ~23 % de MFU en H100)


def _rec(name, status, **detail):
    return {"check": name, "status": status, **detail}


def _cuda(sess) -> bool:
    return str(sess.device).startswith("cuda")


def check_env(args, device: str = "cuda") -> dict:
    on_gpu = str(device).startswith("cuda") and torch.cuda.is_available()
    d = {"torch": torch.__version__, "cuda": on_gpu}
    try:
        import transformers
        d["transformers"] = transformers.__version__
    except Exception as e:  # noqa: BLE001
        d["transformers"] = f"ERROR {e}"
    try:
        fla = importlib.import_module("fla")
        d["fla"] = getattr(fla, "__version__", "importado")
    except Exception as e:  # noqa: BLE001
        d["fla"] = f"no disponible ({type(e).__name__})"
    d["grouped_mm_in_torch"] = hasattr(torch, "_grouped_mm")
    d["USE_HUB_KERNELS"] = os.environ.get("USE_HUB_KERNELS")
    if on_gpu:
        p = torch.cuda.get_device_properties(0)
        d.update(device=p.name, total_gib=round(p.total_memory / 2**30, 2), capability=f"sm_{p.major}{p.minor}")
    if args.require_gpu and not on_gpu:
        return _rec("env", "fail", reason="sin CUDA", **d)
    if args.require_fla and not str(d["fla"]).replace(".", "").isalnum():
        return _rec("env", "fail", reason="flash-linear-attention no disponible: la ruta PyTorch de DeltaNet no es viable", **d)
    if on_gpu and args.require_gpu and not d["grouped_mm_in_torch"]:
        return _rec("env", "fail", reason="torch._grouped_mm ausente: los expertos caerian al bucle eager", **d)
    return _rec("env", "pass", **d)


def check_equivalence(sess, held, doms, ref, tol=0.05, tol_chunk=0.10) -> dict:
    """La GPU (bf16, kernels fla) debe reproducir el PPL de v2 medido en CPU fp32. Un fallo de kernel da desviaciones > 20 %;
    la deriva normal de bf16 es de pocos %. El cociente medido (sesgo) calibra los umbrales de exito del bucle de entrenamiento."""
    if not ref or "v2_bf16_fp32_cpu" not in ref:
        return _rec("equivalence_gpu_vs_cpu", "skip", reason="sin reference.json con las cifras de v2")
    ev = H.eval_heldout(sess.model, held, doms)
    r = ref["v2_bf16_fp32_cpu"]
    d = {"measured": {k: ev[k] for k in ("base8", "all16")}, "reference": {"base8": r["base8"], "all16": r["all16"]},
         "bias": {"base8": round(ev["base8"] / r["base8"], 4), "all16": round(ev["all16"] / r["all16"], 4)}}
    errs = {k: abs(ev[k] / r[k] - 1) for k in ("base8", "all16")}
    d["rel_err"] = {k: round(v, 4) for k, v in errs.items()}
    ok = all(v <= tol for v in errs.values())
    d["per_chunk_max_rel_err"] = None
    cpu_chunks = r.get("per_chunk_ppl_8") or ref.get("per_chunk_ppl_8")
    if cpu_chunks:
        d["per_chunk_max_rel_err"] = round(max(abs(a / b - 1) for a, b in zip(ev["per_chunk"][:8], cpu_chunks)), 4)
        ok = ok and d["per_chunk_max_rel_err"] <= tol_chunk
    return _rec("equivalence_gpu_vs_cpu", "pass" if ok else "fail", tolerance=tol, **d)


@torch.no_grad()
def check_packing(sess, held) -> dict:
    """Informativo: cuanto cambian los estados del 2.o documento al ir detras de otro en la misma fila (DeltaNet y atencion no se enmascaran)."""
    dev = sess.device
    a, b = held[0:1].to(dev), held[1:2].to(dev)
    T = a.shape[1]
    sess.model.eval()
    h_alone = sess.model.model(input_ids=b, use_cache=False).last_hidden_state
    eos = torch.full((1, 1), H.EOS if sess.eos is None else sess.eos, dtype=b.dtype, device=dev)
    h_pack = sess.model.model(input_ids=torch.cat([a, eos, b], 1), use_cache=False).last_hidden_state[:, T + 1:]
    cos = F.cosine_similarity(h_alone.float().reshape(-1, h_alone.shape[-1]), h_pack.float().reshape(-1, h_pack.shape[-1]), dim=-1)
    sess.model.train()
    return _rec("packing_leakage", "info", mean_cos=round(float(cos.mean()), 5), min_cos=round(float(cos.min()), 5), note="el entrenamiento empaqueta con EOS sin enmascarar entre documentos (practica estandar)")


def _micro(sess, ids, ce_chunk):
    loss, ce, aux = H.lm_loss(sess.model, ids, sess.cfg, sess.aux)
    loss.backward()
    return float(ce)


def check_fwd_bwd(sess, ids) -> dict:
    sess.opt_zero()
    ce = _micro(sess, ids, sess.cfg.ce_chunk)
    bad, dead = [], []
    for g, ps in sess.groups.items():
        for name, p in ps:
            if p.grad is None:
                dead.append(name)
            elif not torch.isfinite(p.grad).all():
                bad.append(name)
    norms = {g: float(torch.sqrt(sum((p.grad.float() ** 2).sum() for _, p in ps if p.grad is not None))) if any(p.grad is not None for _, p in ps) else 0.0
             for g, ps in sess.groups.items()}
    # al inicio B = 0: los LoRA A no reciben gradiente (dL/dA = B^T ...) y los B si; el grupo no esta muerto mientras haya algun grad > 0
    dead_groups = [g for g, n in norms.items() if g != "lora" and not n > 0] + (["lora"] if not norms.get("lora", 0) > 0 else [])
    sess.opt_zero()
    ok = math.isfinite(ce) and not bad and not dead_groups
    return _rec("forward_backward", "pass" if ok else "fail", loss=round(ce, 4), grad_norm_by_group={k: round(v, 5) for k, v in norms.items()},
                nonfinite_grads=bad[:5], groups_without_grad=dead_groups, params_without_grad=len(dead))


def check_memory(sess, est_gib, frac_max=0.85, tol=0.25) -> dict:
    if not _cuda(sess):
        return _rec("memory", "skip", reason="CPU")
    m = H.gpu_mem_gib()
    d = {"peak_gib": round(m["max_allocated"], 2), "total_gib": round(m["total"], 2), "estimate_gib": est_gib}
    ok = m["max_allocated"] <= frac_max * m["total"]
    if est_gib:
        d["vs_estimate"] = round(m["max_allocated"] / est_gib - 1, 3)
        ok = ok and abs(m["max_allocated"] / est_gib - 1) <= tol
    return _rec("memory", "pass" if ok else "fail", **d)


def _timed(sess, batches, optimizer=None, lr_f=0.0):
    sync = torch.cuda.synchronize if _cuda(sess) else (lambda: None)
    sync()
    t = H.now()
    losses = []
    for ids in batches:
        losses.append(_micro(sess, ids, sess.cfg.ce_chunk))
        if optimizer is not None:
            H.clip_group_norms(sess.groups, sess.cfg.clip_norm)
            optimizer.step(lr_f)
            optimizer.zero_grad()
        else:
            sess.opt_zero()
    sync()
    return H.now() - t, losses


def check_learning(sess, optimizer, ids, steps=10) -> dict:
    """10 pasos de optimizador sobre el MISMO micro-batch con el calendario real (calentamiento): la perdida no debe subir."""
    losses = []
    for s in range(steps):
        _, l = _timed(sess, [ids], optimizer, H.lr_factor(s, 364, sess.cfg.warmup_steps, sess.cfg.lr_floor))
        losses.append(l[0])
    ok = all(math.isfinite(x) for x in losses) and losses[-1] <= losses[0] + 0.05
    return _rec("learning_signal", "pass" if ok else "fail", loss_first=round(losses[0], 4), loss_last=round(losses[-1], 4), delta=round(losses[-1] - losses[0], 4))


def check_throughput(sess, optimizer, real_batches, synth_batches, tokens_micro, warm=5) -> dict:
    # calentamiento + medida con lote real; luego lote sintetico para comprobar que los datos no estrangulan la GPU
    _timed(sess, real_batches[:warm], optimizer, 0.0)
    t_real, _ = _timed(sess, real_batches[warm:], optimizer, 0.0)
    n_real = len(real_batches) - warm
    t_syn, _ = _timed(sess, synth_batches, optimizer, 0.0)
    tok_s = n_real * tokens_micro / t_real
    syn_s = len(synth_batches) * tokens_micro / t_syn
    d = {"tok_s": round(tok_s), "tok_s_synthetic": round(syn_s), "real_vs_synthetic": round(syn_s / tok_s, 3),
         "floor": TOK_S_FLOOR, "reduce_below": TOK_S_REDUCE, "target": TOK_S_TARGET, "meets_target": tok_s >= TOK_S_TARGET}
    try:
        d["gpu_util_pct"] = torch.cuda.utilization() if _cuda(sess) else None
    except Exception:  # noqa: BLE001
        d["gpu_util_pct"] = None
    if not _cuda(sess):
        return _rec("throughput", "skip", reason="CPU: no se aplican los umbrales de la GPU", **d)
    if tok_s < TOK_S_FLOOR:
        return _rec("throughput", "fail", reason=f"{tok_s:.0f} tok/s < suelo duro de {TOK_S_FLOOR:.0f}", **d)
    d["reduced_steps"] = tok_s < TOK_S_REDUCE
    d["data_bound"] = d["real_vs_synthetic"] > 1.10
    return _rec("throughput", "pass", **d)


def check_save_restore(sess, path: Path) -> dict:
    import safetensors.torch as st
    meta = {"lora_scale": sess.cfg.lora_alpha_over_r, "gate0": True}
    n = H.save_weights(path, sess.model, sess.groups, meta)
    ref = {name: p.detach().clone() for ps in sess.groups.values() for name, p in ps}
    with torch.no_grad():
        for ps in sess.groups.values():
            for _, p in ps:
                p.add_(1.0)
    H.load_weights(path, sess.model, sess.groups)
    bad = [name for ps in sess.groups.values() for name, p in ps if not torch.equal(p, ref[name])]
    size = path.stat().st_size
    path.unlink()
    return _rec("save_restore", "pass" if not bad else "fail", tensors=n, bytes=size, mismatched=bad[:3])


def plan_steps(tok_s: float, rows: int, row_len: int, max_seconds: float, steps_max: int) -> int:
    return int(min(steps_max, math.floor(0.95 * max_seconds * tok_s / (rows * (row_len - 1)))))
