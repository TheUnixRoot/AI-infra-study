#!/usr/bin/env python3
"""Entrenador KL-QAT de Gemma 4 E2B -> ternario PQ2_0 (Fase B). Solo codigo + tests sinteticos: NO se ha ejecutado en GPU de pago.

  python gemma4_klqat_train.py train --teacher-gguf F16.gguf --student-gguf F16-N3A15.gguf --data DATA --out OUT [--resume-from OUT/resume.pt]
  python gemma4_klqat_train.py gate0 --out OUT                     # modelo sintetico, CPU o GPU, segundos
  python gemma4_klqat_train.py estimate --gguf F16.gguf            # estimacion analitica de VRAM y tiempo (supuestos impresos, NO medicion)

Es el entrenador de Qwen (`klqat_train.py`) con otro modelo: MISMA perdida (0,85*T^2*KL(student||teacher) + 0,15*CE, T=2, KL por trozos), MISMAS reglas de
parada (`StopController`, importado, no copiado), mismo calendario (calentamiento lineal + coseno), mismo muestreo determinista de filas, mismo AdamW por grupos
con recorte por grupo y mismo `resume.pt`. Lo que cambia:
  * profesor = `Gemma4Ref` F16 sin rotar, congelado y con todos los pesos residentes en el dispositivo (fp32); estudiante = `Gemma4Student` (latentes fp32 en la
    base rotada + escalas por grupo de 128, STE exacto a PQ2_0). Ambos calculan en fp32 con TF32 en CUDA (`--no-tf32` lo apaga; `--autocast bf16` es EXPERIMENTAL).
  * checkpoint por capa en el estudiante (`hidden_states(ckpt=True)`): el KV compartido de las 20 capas finales viaja como entrada/salida del checkpoint.
  * entrenables: SOLO los 205 lineales del decoder (latentes + escalas). Embeddings, PLE y normas no se entrenan: se quedan como en el F16. Los 73 protegidos van a
    Q6_K en el despliegue; este entrenador los usa en F16 salvo que se pase `--protected-pack` (round-trip ya aplicado), y esa diferencia queda registrada en plan.json.
  * sin fla/V-order/embd: Gemma 4 no tiene capas gated-DeltaNet.
Salidas: plan.json, gate0.json, gate_minute2.json, evals.jsonl, train_log.jsonl, pack_best/pack_last.safetensors (formato `gemma4-klqat-pack-v1`, lo consume
`gemma4_export.py`), resume.pt, final.json. Codigos de salida: 0 terminado (cualquier regla de parada, ver final.json), 3 gate 0 / gate del minuto 2, 2 entradas malas.
Nunca imprime ni guarda credenciales.
"""
from __future__ import annotations

import os

os.environ.setdefault("USE_HUB_KERNELS", "NO")
os.environ.setdefault("PYTHONUTF8", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import argparse  # noqa: E402
import contextlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "b3_1_hadamard_bonsai" / "artifacts" / "qat_handoff_2b_4b"))

from klqat_paths import ensure_paths  # noqa: E402

ensure_paths()
from klqat_train import (EXIT_BAD_INPUT, EXIT_GATE, EXIT_OK, Decision, PackedRows, StopCfg, StopController,  # noqa: E402
                         clip_group_norms, jlog, lr_factor, make_optimizer, say)

from gemma4_export import save_student_pack  # noqa: E402
from gemma4_ref import Gemma4Ref  # noqa: E402
from gemma4_student import GROUP, Gemma4Student, hidden_states_fn, kl_ce_loss, read_block, read_signs  # noqa: E402
from gguf_io import is_gemma4_decoder_linear  # noqa: E402

GROUPS = ("latent", "scales")
DEFAULT_LR = {"scales": 1e-4, "latent": 5e-5}          # los de Qwen (puntos de partida, NO ajustados para Gemma)
PLE_TABLE = "per_layer_token_embd.weight"               # 4,4 GiB en F16: se lee por filas del mmap, nunca residente


# ------------------------------------------------------------------------------------------ construccion
class LazyRot:
    """Mapping perezoso nombre -> peso rotado (numpy fp32) leido del GGUF rotado: el constructor del estudiante toma un tensor cada vez (RAM maxima = 1 lineal)."""

    def __init__(self, path: Path):
        self.ref = Gemma4Ref(Path(path), "cpu")
        self.names = {n for n in self.ref.tinfo if is_gemma4_decoder_linear(n)}

    def __contains__(self, k) -> bool:
        return k in self.names

    def __getitem__(self, k) -> np.ndarray:
        return self.ref.w(k).numpy()


def load_protected(path: Path | None, device) -> dict[str, torch.Tensor] | None:
    if path is None:
        return None
    from safetensors.torch import load_file
    return {k: v.float() for k, v in load_file(str(path)).items()}


def build_student(teacher_gguf: Path, student_gguf: Path, device: str, grid: str, protected: dict | None = None) -> Gemma4Student:
    """Estudiante desde el warm start: topologia y protegidos del F16 ORIGINAL (teacher_gguf), pesos y base rotada (signos + bloque) del GGUF rotado ya cuantizado."""
    signs, block = read_signs(Path(student_gguf)), read_block(Path(student_gguf))
    return Gemma4Student(Path(teacher_gguf), LazyRot(student_gguf), signs, device, grid=grid, block=block, quant=True, protected=protected)


def make_resident(m: Gemma4Ref, skip: tuple[str, ...] = (PLE_TABLE,)) -> dict:
    """Sube al dispositivo (fp32) todo tensor que no sea un latente ni la tabla PLE. Sin esto cada `w()` relee el mmap y reconvierte (varios GiB por forward)."""
    latents = getattr(m, "latents", {})
    n = nbytes = 0
    for name in m.tinfo:
        if name in skip or name in latents or name in m.override:
            continue
        t = m.w(name)
        m.override[name] = t
        n += 1
        nbytes += t.numel() * 4
    return {"resident_tensors": n, "resident_gib": nbytes / 2 ** 30}


def param_groups(st: Gemma4Student) -> dict[str, list[tuple[str, torch.nn.Parameter]]]:
    return {"latent": sorted(st.latents.items()), "scales": sorted(st.scales.items())}


def head_w(m: Gemma4Ref) -> torch.Tensor:
    return m.w("token_embd.weight" if m.tied_output else "output.weight")


def warm_start_stats(st: Gemma4Student) -> dict:
    """Idempotencia del warm start: STE(latente) debe reproducir el latente (la GPTQ ya dejo los grupos sobre {-d,0,+d}). Error relativo maximo y medio por tensor."""
    rels = []
    with torch.no_grad():
        for n in sorted(st.latents):
            w = st.latents[n]
            e = st.effective_rot(n)
            rels.append(float((e - w).norm() / w.norm().clamp_min(1e-30)))
    return {"tensors": len(rels), "max_rel_err": max(rels) if rels else None, "mean_rel_err": float(np.mean(rels)) if rels else None}


# ------------------------------------------------------------------------------------------ un micro-lote / un paso
def amp_ctx(a):
    if getattr(a, "autocast", "none") == "bf16":
        return torch.autocast(device_type=str(a.device).split(":")[0], dtype=torch.bfloat16)
    return contextlib.nullcontext()


def micro_fwd_bwd(student: Gemma4Student, teacher: Gemma4Ref, ids: torch.Tensor, a, weight: float = 1.0) -> tuple[float, float, float, int]:
    """ids [B, L]: entradas ids[:, :-1], objetivos ids[:, 1:]; la perdida se multiplica por `weight` antes del backward."""
    x, y = ids[:, :-1], ids[:, 1:]
    with torch.no_grad(), amp_ctx(a):
        ht = hidden_states_fn(teacher, x)
        Wt = head_w(teacher)
    with amp_ctx(a):
        hs = student.hidden_states(x, ckpt=a.grad_ckpt)
        Ws = student.head_weight()
        H = hs.shape[-1]
        loss, kl, ce = kl_ce_loss(hs.reshape(-1, H), Ws, ht.reshape(-1, H), Wt, y.reshape(-1), a.temperature, a.kl_weight, a.ce_chunk, student.softcap)
    (loss * weight).backward()
    return float(loss.detach()), float(kl.detach()), float(ce.detach()), int(y.numel())


def train_step(student, teacher, groups, opt, rows: np.ndarray, step: int, total: int, a, device) -> dict:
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
    opt.step()
    opt.zero_grad(set_to_none=True)
    for p in student.parameters():
        p.grad = None
    return {"loss": loss, "kl": kl, "ce": ce, "tokens": ntok, "lr_factor": lrf, "gn": gn}


# ------------------------------------------------------------------------------------------ evaluacion (KL en las dos direcciones + PPL)
def _softcap(x: torch.Tensor, cap: float) -> torch.Tensor:
    return torch.tanh(x / cap) * cap if cap else x


@torch.no_grad()
def eval_terms(hs, Ws, ht, Wt, y, chunk: int, cap: float) -> dict:
    """hs/ht [N,H]; y [N] (-100 = no puntuar). Sumas (no medias): nll, KL(s||t), KL(t||s) y numero de tokens puntuados. T=1."""
    tot = {"nll": 0.0, "kl_s_t": 0.0, "kl_t_s": 0.0, "n": 0}
    for s in range(0, hs.shape[0], chunk):
        ls = _softcap(F.linear(hs[s:s + chunk], Ws).float(), cap)
        lt = _softcap(F.linear(ht[s:s + chunk], Wt).float(), cap)
        lps, lpt = F.log_softmax(ls, -1), F.log_softmax(lt, -1)
        yy = y[s:s + chunk]
        valid = (yy != -100).float()
        tot["nll"] += float(F.cross_entropy(ls, yy, reduction="sum", ignore_index=-100))
        tot["kl_s_t"] += float(((lps.exp() * (lps - lpt)).sum(-1) * valid).sum())
        tot["kl_t_s"] += float(((lpt.exp() * (lpt - lps)).sum(-1) * valid).sum())
        tot["n"] += int(valid.sum())
    return tot


def _finish(acc: dict) -> dict:
    n = max(1, acc["n"])
    return {"tokens": acc["n"], "ppl": math.exp(acc["nll"] / n), "nll": acc["nll"] / n, "kl_s_t": acc["kl_s_t"] / n, "kl_t_s": acc["kl_t_s"] / n}


@torch.no_grad()
def eval_split(student: Gemma4Student, teacher: Gemma4Ref | None, ids: torch.Tensor, batch: int = 4, chunk: int = 512, score_from: int = 1,
               domains: list[str] | None = None) -> dict:
    """ids [R, L]: la fila es la ventana de contexto; el objetivo j (token j+1) se puntua si j >= score_from-1. teacher=None -> solo la PPL del estudiante."""
    dev = student.device
    tot = {"nll": 0.0, "kl_s_t": 0.0, "kl_t_s": 0.0, "n": 0}
    by_dom: dict[str, dict] = {}
    cap = student.softcap
    Ws = student.head_weight()
    Wt = head_w(teacher) if teacher is not None else Ws
    for r0 in range(0, ids.shape[0], batch):
        rows = ids[r0:r0 + batch].to(dev)
        x, y = rows[:, :-1], rows[:, 1:].clone()
        y[:, :max(0, score_from - 1)] = -100
        hs = student.hidden_states(x)
        ht = hidden_states_fn(teacher, x) if teacher is not None else hs
        H = hs.shape[-1]
        for i in range(rows.shape[0]):
            t = eval_terms(hs[i].reshape(-1, H), Ws, ht[i].reshape(-1, H), Wt, y[i].reshape(-1), chunk, cap)
            for k in tot:
                tot[k] += t[k]
            if domains is not None:
                d = by_dom.setdefault(domains[r0 + i], {"nll": 0.0, "kl_s_t": 0.0, "kl_t_s": 0.0, "n": 0})
                for k in d:
                    d[k] += t[k]
    out = {"all": _finish(tot)}
    if by_dom:
        out["by_domain"] = {k: _finish(v) for k, v in sorted(by_dom.items())}
    return out


# ------------------------------------------------------------------------------------------ guardado / reanudacion
def save_pack(path: Path, student: Gemma4Student, meta: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    save_student_pack(student, tmp, extra_meta=meta)
    os.replace(tmp, path)


def save_resume(path: Path, student: Gemma4Student, opt, ctl: StopController, step: int, extra: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    torch.save({"schema": 1, "signs_sha": student.signs_sha, "grid": student.grid,
                "latents": {n: p.detach().cpu() for n, p in student.latents.items()},
                "scales": {n: p.detach().cpu() for n, p in student.scales.items()},
                "opt": opt.state_dict() if opt is not None else None, "step": step, "stop": ctl.state(), "extra": extra}, tmp)
    os.replace(tmp, path)


def load_resume(path: Path, student: Gemma4Student, opt, ctl: StopController) -> dict:
    sd = torch.load(path, map_location="cpu", weights_only=True)
    if sd["schema"] != 1:
        raise ValueError(f"{path}: schema {sd['schema']} != 1")
    if sd["signs_sha"] != student.signs_sha or sd["grid"] != student.grid:
        raise ValueError("resume.pt es de otra base rotada o de otra rejilla de escalas: no se mezcla")
    if set(sd["latents"]) != set(student.latents) or set(sd["scales"]) != set(student.scales):
        raise ValueError("resume.pt no cubre los mismos lineales que el estudiante")
    with torch.no_grad():
        for n, p in student.latents.items():
            if tuple(sd["latents"][n].shape) != tuple(p.shape):
                raise ValueError(f"resume.pt: forma de {n}")
            p.copy_(sd["latents"][n])
        for n, p in student.scales.items():
            p.copy_(sd["scales"][n])
    if sd["opt"] is not None:
        opt.load_state_dict(sd["opt"])
    ctl.load_state(sd["stop"])
    return {"step": int(sd["step"]), "extra": sd["extra"], "has_opt": sd["opt"] is not None}


def check_data(train_a, held: torch.Tensor, ood: torch.Tensor, vocab: int, ood_score_from: int, hdom: list | None, chunk: int = 4096) -> str | None:
    """Validacion de los datos ANTES de gastar nada: ids en [0, vocab) en TODAS las filas de train (por trozos sobre el memmap), longitudes utiles y metadatos
    de dominio alineados. Devuelve el motivo del rechazo o None."""
    lo = hi = None
    for s in range(0, int(train_a.shape[0]), chunk):
        blk = np.asarray(train_a[s:s + chunk])
        lo = int(blk.min()) if lo is None else min(lo, int(blk.min()))
        hi = int(blk.max()) if hi is None else max(hi, int(blk.max()))
    for name, t in (("heldout", held), ("ood", ood)):
        lo, hi = min(lo, int(t.min())), max(hi, int(t.max()))
    if lo < 0 or hi >= vocab:
        return f"ids fuera de [0, {vocab}): min {lo}, max {hi} (¿tokenizador equivocado?)"
    if train_a.ndim != 2 or train_a.shape[1] < 3 or held.ndim != 2 or held.shape[1] < 3:
        return "train/heldout deben ser matrices [filas, longitud >= 3]"
    if ood.ndim != 2 or ood.shape[1] <= ood_score_from + 1:
        return f"las filas OOD ({tuple(ood.shape)}) deben ser mas largas que --ood-score-from {ood_score_from}: no se puntuaria ningun token"
    if hdom is not None and len(hdom) != held.shape[0]:
        return f"heldout_meta.json trae {len(hdom)} dominios para {held.shape[0]} filas"
    return None


def run_fingerprint(a, train_a) -> dict:
    """Lo que debe coincidir entre una corrida y su reanudacion para que el calendario y el muestreo sean los mismos (el lr SI puede cambiarse a proposito)."""
    return {"steps": int(a.steps), "rows": int(a.rows), "seed": int(a.seed), "warmup": int(a.warmup), "train_shape": [int(x) for x in train_a.shape]}


def resume_gib_estimate(st: Gemma4Student, lite: bool) -> float:
    n = sum(p.numel() for p in st.parameters())
    return n * 4 * (1 if lite else 3) / 2 ** 30                         # latentes + escalas fp32 (+ m y v de Adam)


# ------------------------------------------------------------------------------------------ gates
def check_env(device: str) -> dict:
    d = {"check": "env", "torch": torch.__version__, "USE_HUB_KERNELS": os.environ.get("USE_HUB_KERNELS"), "status": "pass"}
    if device.startswith("cuda") and not torch.cuda.is_available():
        d.update(status="fail", reason="CUDA pedida pero no disponible")
    return d


def check_ste_exact(student: Gemma4Student, seed: int = 0) -> dict:
    """Tras perturbar latentes y escalas (para que los grupos NO esten ya sobre los niveles): el peso efectivo == q*d bit a bit, cada valor en {-d,0,+d} por grupo
    de 128 y d exactamente representable en fp16."""
    g = torch.Generator().manual_seed(seed)
    bad, n = [], 0
    with torch.no_grad():
        for name in sorted(student.latents):
            w, d = student.latents[name], student.scales[name]
            w.add_(0.3 * w.std() * torch.randn(w.shape, generator=g).to(w.device))
            d.mul_(1.0 + 0.2 * torch.rand(d.shape, generator=g).to(d.device))
            eff = student.effective_rot(name)
            q, dr = student.levels(name)
            ok = torch.equal(dr.half().float(), dr)
            ref = (q.float().view(*dr.shape, -1) * dr[..., None]).view_as(eff)
            ok &= torch.equal(eff, ref)
            gv = eff.view(*dr.shape, -1)
            ok &= bool(((gv == 0) | (gv.abs() == dr[..., None])).all())
            n += 1
            if not ok:
                bad.append(name)
    return {"check": "ste_exact", "status": "pass" if not bad else "fail", "tensors": n, "bad": bad[:5]}


def check_ckpt_equivalence(student: Gemma4Student, ids: torch.Tensor, tol: float = 1e-4) -> dict:
    """hidden_states con y sin checkpoint por capa: mismo estado final y mismos gradientes en TODOS los latentes (incluido el KV compartido: donantes)."""
    x = ids[:, :-1].to(student.device)
    res = {}
    for mode in (False, True):
        for p in student.parameters():
            p.grad = None
        h = student.hidden_states(x, ckpt=mode)
        (h.pow(2).mean()).backward()
        res[mode] = (h.detach().clone(), {n: p.grad.detach().clone() if p.grad is not None else None for n, p in student.latents.items()})
    for p in student.parameters():
        p.grad = None
    dh = float((res[True][0] - res[False][0]).abs().max())
    worst, missing = 0.0, []
    for n in student.latents:
        a, b = res[False][1][n], res[True][1][n]
        if a is None or b is None:
            missing.append(n)
            continue
        worst = max(worst, float((a - b).abs().max() / a.abs().max().clamp_min(1e-30)))
    ok = dh < tol and worst < 1e-3 and not missing
    return {"check": "ckpt_equivalence", "status": "pass" if ok else "fail", "hidden_maxdiff": dh, "grad_rel_maxdiff": worst, "no_grad": missing[:5]}


def check_fwd_bwd(student, teacher, groups, ids: torch.Tensor, a) -> dict:
    for p in student.parameters():
        p.grad = None
    loss, kl, ce, _ = micro_fwd_bwd(student, teacher, ids.to(student.device), a)
    bad, zero, no_grad_tensors = [], [], []
    for g, ps in groups.items():
        gr = [p.grad for _, p in ps if p.grad is not None]
        no_grad_tensors += [n for n, p in ps if p.grad is None]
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
    ok = math.isfinite(loss) and not bad and not zero and not no_grad_tensors
    return {"check": "fwd_bwd", "status": "pass" if ok else "fail", "loss": loss, "kl": kl, "ce": ce, "nonfinite_groups": bad, "zero_grad_groups": zero,
            "tensors_without_grad": no_grad_tensors[:5]}


def check_learning(student, teacher, groups, ids: torch.Tensor, a, device, steps: int = 10) -> dict:
    """El mismo micro-lote `steps` veces: loss(ultima) <= loss(primera) + 0.05 (diagnostico de backward + optimizador)."""
    opt = make_optimizer(groups, {g: v * a.gate_lr_mult for g, v in DEFAULT_LR.items()}, torch.device(device), fused=False)
    ids = ids.to(device)
    ls = []
    for _ in range(steps):
        l, *_ = micro_fwd_bwd(student, teacher, ids, a)
        clip_group_norms(groups, a.clip)
        opt.step()
        opt.zero_grad(set_to_none=True)
        for p in student.parameters():
            p.grad = None
        ls.append(l)
    ok = all(math.isfinite(x) for x in ls) and ls[-1] <= ls[0] + 0.05
    return {"check": "learning_signal", "status": "pass" if ok else "fail", "first": ls[0], "last": ls[-1]}


def gate0_tiny(work: Path, device: str, a) -> list[dict]:
    """Gate 0: todo lo que puede fallar barato, sobre el modelo Gemma sintetico (segundos). Cualquier 'fail' aborta (exit 3)."""
    from gemma4_tiny import V, make_tiny_gguf
    work.mkdir(parents=True, exist_ok=True)
    recs = [check_env(device)]
    if recs[0]["status"] == "fail":
        return recs
    try:
        path = work / "g0_tiny.gguf"
        make_tiny_gguf(path, 0)
        rng = np.random.default_rng(1)
        signs = {w: rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=w) for w in (512, 1024)}
        ids = torch.from_numpy(np.random.default_rng(2).integers(0, V, size=(2, 41))).long()      # 40 entradas > ventana SWA (16)
        teacher = Gemma4Ref(path, device)
        student = Gemma4Student.from_original(path, signs, device=device, quant=True)
        make_resident(teacher)
        make_resident(student)
        groups = param_groups(student)
        recs.append(check_ckpt_equivalence(student, ids))
        recs.append(check_fwd_bwd(student, teacher, groups, ids, a))
        recs.append(check_learning(student, teacher, groups, ids, a, device))
        recs.append(check_ste_exact(student))            # al final: perturba los pesos
    except Exception as e:  # noqa: BLE001
        recs.append({"check": "gate0_tiny", "status": "fail", "error": f"{type(e).__name__}: {e}"[:300]})
    return recs


def zero_lr_step(opt, groups) -> None:
    """Un paso de optimizador con lr = 0 sobre un estado VACIO: reserva el estado de Adam (m, v: ~2x los latentes en fp32) para medir el pico de VRAM REAL, deja los
    pesos intactos y descarta el estado (la corrida real arranca con Adam a cero). Solo se llama sin estado previo (si se reanuda, el estado ya esta cargado)."""
    saved = [pg["lr"] for pg in opt.param_groups]
    for pg in opt.param_groups:
        pg["lr"] = 0.0
    opt.step()
    for pg, lr in zip(opt.param_groups, saved):
        pg["lr"] = lr
    opt.state.clear()
    opt.zero_grad(set_to_none=True)


def minute2_gate(student, teacher, ids_np: np.ndarray, a, device, out_path: Path, opt=None, groups=None) -> dict:
    """Gate de abortar: un fwd+bwd de forma real debe salir finito y el rendimiento medido alcanzar `--tok-s-floor`, todo en `--gate-seconds`. Un hilo vigilante
    mata el proceso (exit 3) si un paso se cuelga. Con `opt` y sin estado previo mide ademas la VRAM con el estado de Adam (`zero_lr_step`)."""
    t0 = time.time()

    def _kill():
        out_path.write_text(json.dumps({"check": "minute2", "status": "fail", "reason": "timeout/hang"}) + "\n", encoding="utf-8")
        os._exit(EXIT_GATE)

    timer = threading.Timer(a.gate_seconds + 30, _kill)
    timer.daemon = True
    timer.start()
    rec: dict = {"check": "minute2", "floor_tok_s": a.tok_s_floor, "status": "pass"}
    try:
        ids = torch.from_numpy(ids_np[:a.micro_rows]).long().to(device)
        sync = torch.cuda.synchronize if str(device).startswith("cuda") else (lambda: None)
        loss, *_ = micro_fwd_bwd(student, teacher, ids, a)         # calentamiento (asignador, kernels)
        sync()
        if not math.isfinite(loss):
            raise RuntimeError("perdida no finita en el primer forward/backward")
        for p in student.parameters():
            p.grad = None
        t1, tok = time.time(), 0
        for _ in range(a.gate_micro_steps):
            _, _, _, nt = micro_fwd_bwd(student, teacher, ids, a)
            tok += nt
            for p in student.parameters():
                p.grad = None
        sync()
        rec["tok_s"] = tok / max(1e-9, time.time() - t1)
        if opt is not None and not opt.state:                       # medir tambien con el estado de Adam alojado (lo que ocurrira en el paso 1)
            micro_fwd_bwd(student, teacher, ids, a)
            zero_lr_step(opt, groups)
            sync()
            rec["adam_state_measured"] = True
        rec["elapsed_s"] = time.time() - t0
        if rec["tok_s"] < a.tok_s_floor:
            rec.update(status="fail", reason=f"rendimiento {rec['tok_s']:.0f} tok/s < suelo {a.tok_s_floor}")
        elif rec["elapsed_s"] > a.gate_seconds:
            rec.update(status="fail", reason=f"el gate tardo {rec['elapsed_s']:.0f}s > {a.gate_seconds}s")
        if str(device).startswith("cuda"):
            rec["peak_vram_gib"] = torch.cuda.max_memory_allocated() / 2 ** 30
    except Exception as e:  # noqa: BLE001
        rec.update(status="fail", reason=f"{type(e).__name__}: {e}"[:300])
    finally:
        timer.cancel()
    return rec


# ------------------------------------------------------------------------------------------ estimacion analitica (NO mediciones)
def estimate(gguf: Path, micro_rows: int = 2, seq: int = 2048, ce_chunk: int = 512, peak_tflops: float = 378.0, mfus: tuple = (0.15, 0.25, 0.35),
             tokens: float = 50e6) -> dict:
    """VRAM y tiempo ANALITICOS a partir de la cabecera del GGUF (formas reales). Los MFU y el pico (TF32 denso de una H100 PCIe) son SUPUESTOS."""
    ref = Gemma4Ref(Path(gguf), "cpu")
    GiB = 2 ** 30
    numel = {n: int(math.prod(t["dims"])) for n, t in ref.tinfo.items()}
    lin = {n: v for n, v in numel.items() if is_gemma4_decoder_linear(n)}
    n_lat = sum(lin.values())
    n_scales = n_lat // GROUP
    non_lat_resident = sum(v for n, v in numel.items() if n not in lin and n != PLE_TABLE)
    teacher_res = (sum(v for n, v in numel.items() if n != PLE_TABLE)) * 4
    state = n_lat * (4 + 4 + 8) + n_scales * (4 + 4 + 8)            # latente + grad + Adam(m, v) ; escalas igual
    student_res = non_lat_resident * 4
    E, V, T, B = ref.n_embd, int(ref.tinfo["token_embd.weight"]["dims"][1]), seq, micro_rows
    ckpt = ref.n_layer * B * T * E * 4
    per_layer_w, work = [], []
    for il in range(ref.n_layer):
        p = f"blk.{il}."
        w = sum(v for n, v in lin.items() if n.startswith(p))
        per_layer_w.append(w * 4 * 2)                               # peso efectivo en base rotada + des-rotado (fp32), recomputados en el backward
        ff, nh, hd = int(ref.n_ff[il]), int(ref.n_head[il]), ref.head_dim(il)
        work.append(B * T * (6 * ff + 4 * nh * hd + 10 * E) * 4 + 3 * B * nh * T * T * 4)
    logits = ce_chunk * V * 4 * 6
    base = state + teacher_res + student_res + ckpt + max(work) + max(per_layer_w) + logits + 2 * GiB
    flops_tok = 10.0 * (n_lat + V * E)                              # estudiante fwd + recomputacion + bwd (8N) + profesor fwd (2N); sin atencion
    rows = {f"mfu_{m:.2f}": {"tok_s": m * peak_tflops * 1e12 / flops_tok, "hours_for_tokens": tokens / (m * peak_tflops * 1e12 / flops_tok) / 3600} for m in mfus}
    return {"gguf": Path(gguf).name, "micro_rows": B, "seq": T, "decoder_linear_params": n_lat, "decoder_linear_tensors": len(lin),
            "vram_gib": {"student_latents_grads_adam_scales": state / GiB, "teacher_resident_fp32": teacher_res / GiB, "student_nonlatent_resident_fp32": student_res / GiB,
                         "ckpt_boundaries": ckpt / GiB, "layer_working_set_max": max(work) / GiB, "layer_weights_transient_max": max(per_layer_w) / GiB,
                         "ce_chunk_logits": logits / GiB, "cuda_context_and_slack": 2.0, "total_before_fragmentation": base / GiB,
                         "total_with_15pct_fragmentation": base * 1.15 / GiB},
            "time_assumptions": {"flops_per_token": flops_tok, "peak_tflops_tf32_dense": peak_tflops, "tokens": tokens,
                                 "note": "10N FLOPs/token (8N estudiante con recomputacion + 2N profesor); atencion ignorada; MFU = SUPUESTOS, no mediciones"},
            "time": rows, "status": "ESTIMACION (se verifica con el pico medido en gate_minute2.json / train_log.jsonl)"}


# ------------------------------------------------------------------------------------------ main
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--teacher-gguf", type=Path, required=True, help="F16 ORIGINAL sin rotar (profesor y fuente de los protegidos)")
    t.add_argument("--student-gguf", type=Path, required=True, help="F16 rotado N3A-1.5 ya cuantizado (warm start; de el salen los signos y el bloque)")
    t.add_argument("--data", type=Path, required=True)
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--resume-from", type=Path, default=None)
    t.add_argument("--protected-pack", type=Path, default=None, help="safetensors nombre->tensor con los protegidos ya redondeados a Q6_K (opcional)")
    t.add_argument("--with-gate0", action="store_true")
    t.add_argument("--require-gpu", action="store_true")
    t.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    t.add_argument("--grid", default="fp16", choices=["fp16"], help="rejilla de escalas: fp16 (la de PQ2_0; el estudiante exige latentes fp32)")
    t.add_argument("--no-tf32", dest="tf32", action="store_false")
    t.add_argument("--autocast", default="none", choices=["none", "bf16"], help="EXPERIMENTAL: matmuls en bf16; sin validar en el E2B real")
    t.add_argument("--steps", type=int, default=400, help="pasos TOTALES del calendario (constantes entre microtandas)")
    t.add_argument("--rows", type=int, default=32, help="filas (secuencias) por paso de optimizador")
    t.add_argument("--micro-rows", type=int, default=2)
    t.add_argument("--temperature", type=float, default=2.0)
    t.add_argument("--kl-weight", type=float, default=0.85)
    t.add_argument("--ce-chunk", type=int, default=512)
    t.add_argument("--clip", type=float, default=1.0)
    t.add_argument("--warmup", type=int, default=20)
    t.add_argument("--lr-floor", type=float, default=0.1)
    for g, v in DEFAULT_LR.items():
        t.add_argument(f"--lr-{g}", type=float, default=v)
    t.add_argument("--no-grad-ckpt", dest="grad_ckpt", action="store_false")
    t.add_argument("--seed", type=int, default=1234)
    t.add_argument("--eval-every", type=int, default=25)
    t.add_argument("--full-eval-every", type=int, default=100)
    t.add_argument("--light-rows", type=int, default=16)
    t.add_argument("--eval-batch", type=int, default=2)
    t.add_argument("--ood-score-from", type=int, default=256)
    t.add_argument("--ckpt-every", type=int, default=50)
    t.add_argument("--max-steps-this-run", type=int, default=0, help="microtanda: parar tras N pasos y guardar resume.pt (0 = sin limite)")
    t.add_argument("--max-minutes", type=float, default=0.0)
    t.add_argument("--rate-eur-h", type=float, default=None)
    t.add_argument("--max-eur", type=float, default=None)
    t.add_argument("--resume-lite", action="store_true", help="resume.pt sin estado del optimizador (3x menor; Adam reinicia, NO es continuo bit a bit)")
    t.add_argument("--tok-s-floor", type=float, default=1000.0, help="suelo del gate del minuto 2: detecta caminos lentos, no es una afirmacion de rendimiento")
    t.add_argument("--gate-seconds", type=float, default=180.0)
    t.add_argument("--gate-micro-steps", type=int, default=3)
    t.add_argument("--gate-lr-mult", type=float, default=1.0)
    t.add_argument("--abort-step", type=int, default=100)
    t.add_argument("--success-kl-ratio", type=float, default=0.5)
    t.add_argument("--success-ood-ppl", type=float, default=None)
    t.add_argument("--fused", type=int, default=-1, help="-1 auto (fused en CUDA), 0/1 forzar")
    t.add_argument("--probe", action="store_true", help="SONDA de rendimiento (Tanda 0): sin evaluacion completa del paso 0 y sin guardar resume.pt/pack al final (solo final.json y el log); mide tok/s y VRAM, no entrena de verdad")
    g = sub.add_parser("gate0")
    g.add_argument("--out", type=Path, required=True)
    g.add_argument("--device", default="cpu")
    g.add_argument("--clip", type=float, default=1.0)
    g.add_argument("--temperature", type=float, default=2.0)
    g.add_argument("--kl-weight", type=float, default=0.85)
    g.add_argument("--ce-chunk", type=int, default=64)
    g.add_argument("--gate-lr-mult", type=float, default=10.0)
    g.add_argument("--autocast", default="none", choices=["none", "bf16"])
    e = sub.add_parser("estimate")
    e.add_argument("--gguf", type=Path, required=True)
    e.add_argument("--micro-rows", type=int, default=2)
    e.add_argument("--seq", type=int, default=2048)
    e.add_argument("--tokens", type=float, default=50e6)
    return ap


def cmd_train(a) -> int:
    t_start = time.time()
    a.out.mkdir(parents=True, exist_ok=True)
    need = [a.teacher_gguf, a.student_gguf, a.data / "train_ids.npy", a.data / "heldout_ids.npy", a.data / "ood_ids.npy"]
    miss = [p.name for p in need if not p.exists()]
    if miss:
        say("faltan entradas:", miss)
        return EXIT_BAD_INPUT
    if a.require_gpu and not (a.device.startswith("cuda") and torch.cuda.is_available()):
        say("--require-gpu pero no hay CUDA")
        return EXIT_GATE
    device = torch.device(a.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = bool(a.tf32)
        torch.backends.cudnn.allow_tf32 = bool(a.tf32)
    env = check_env(a.device)
    if env["status"] == "fail":
        say("fallo el chequeo de entorno:", env)
        return EXIT_GATE
    if a.with_gate0 and not a.resume_from:
        g0 = gate0_tiny(a.out / "gate0_tmp", a.device, a)
        (a.out / "gate0.json").write_text(json.dumps(g0, indent=1) + "\n", encoding="utf-8", newline="\n")
        say("gate0:", {r["check"]: r["status"] for r in g0})
        if any(r["status"] == "fail" for r in g0):
            return EXIT_GATE
    say(f"cargando profesor + estudiante (tf32={a.tf32 and device.type == 'cuda'}, autocast={a.autocast})")
    teacher = Gemma4Ref(a.teacher_gguf, a.device)
    res_t = make_resident(teacher)
    prot = load_protected(a.protected_pack, device)
    student = build_student(a.teacher_gguf, a.student_gguf, a.device, a.grid, prot)
    res_s = make_resident(student)
    if student.n_layer != teacher.n_layer or int(student.tinfo["token_embd.weight"]["dims"][1]) != int(teacher.tinfo["token_embd.weight"]["dims"][1]):
        say("profesor y estudiante no tienen la misma topologia")
        return EXIT_BAD_INPUT
    vocab = int(teacher.tinfo["token_embd.weight"]["dims"][1])
    held = torch.from_numpy(np.load(a.data / "heldout_ids.npy").astype(np.int64))
    ood = torch.from_numpy(np.load(a.data / "ood_ids.npy").astype(np.int64))
    train = PackedRows(a.data / "train_ids.npy", a.seed)
    hmeta = a.data / "heldout_meta.json"
    hdom = json.loads(hmeta.read_text(encoding="utf-8")).get("domains") if hmeta.exists() else None
    bad = check_data(train.a, held, ood, vocab, a.ood_score_from, hdom)
    if bad:
        say("datos no validos:", bad)
        return EXIT_BAD_INPUT
    groups = param_groups(student)
    lr = {g: getattr(a, f"lr_{g}") for g in GROUPS}
    opt = make_optimizer(groups, lr, device, None if a.fused < 0 else bool(a.fused))
    scfg = StopCfg(abort_step=a.abort_step, success_kl_ratio=a.success_kl_ratio, success_ood_ppl=a.success_ood_ppl,
                   max_seconds=(a.max_minutes * 60 if a.max_minutes > 0 else 1e12), rate_eur_h=a.rate_eur_h, max_eur=a.max_eur)
    ctl = StopController(scfg)
    plan = {k: (v.name if isinstance(v, Path) else v) for k, v in vars(a).items()}
    plan.update(n_layers=student.n_layer, signs_sha256=student.signs_sha, block=student.block, warm_start=warm_start_stats(student),
                resident={"teacher": res_t, "student": res_s}, protected_source="Q6_K round-trip (--protected-pack)" if prot else "F16 (sin round-trip Q6_K)",
                trainable={g: sum(p.numel() for _, p in ps) for g, ps in groups.items()})
    plan["resume_file_gib_estimate"] = resume_gib_estimate(student, lite=a.resume_lite)
    free = shutil.disk_usage(a.out).free / 2 ** 30
    plan["out_free_gib"] = free
    plan["disk_warning"] = bool(free < 2 * plan["resume_file_gib_estimate"])     # solo aviso: guardar resume.pt escribe un .tmp antes del os.replace
    if plan["disk_warning"]:
        say(f"AVISO: {free:.1f} GiB libres en la salida; resume.pt ocupara ~{plan['resume_file_gib_estimate']:.1f} GiB y se escribe junto al anterior")
    (a.out / "plan.json").write_text(json.dumps(plan, indent=1, sort_keys=True, default=str) + "\n", encoding="utf-8", newline="\n")
    fp = run_fingerprint(a, train.a)

    step0, loss_ema = 0, None
    if a.resume_from:
        info = load_resume(a.resume_from, student, opt, ctl)
        if info["extra"].get("fp") != fp:
            say("resume.pt es de otra corrida (pasos/filas/semilla/datos distintos):", info["extra"].get("fp"), "!=", fp)
            return EXIT_BAD_INPUT
        step0, loss_ema = info["step"], info["extra"].get("loss_ema")
        say(f"reanudado en el paso {step0} (estado del optimizador: {info['has_opt']})")
    m2 = minute2_gate(student, teacher, train.step_rows(step0, a.micro_rows), a, device, a.out / "gate_minute2.json", opt, groups)
    (a.out / "gate_minute2.json").write_text(json.dumps(m2, indent=1) + "\n", encoding="utf-8", newline="\n")
    say("gate del minuto 2:", m2)
    if m2["status"] != "pass":
        return EXIT_GATE
    for p in student.parameters():
        p.grad = None                                                # el gate no consumio ningun paso de optimizador

    def do_eval(step: int, kind: str) -> dict:
        light = eval_split(student, teacher, held[:a.light_rows], a.eval_batch)["all"]
        ev = {"kl": light["kl_t_s"], "kl_s_t": light["kl_s_t"], "ppl": light["ppl"]}
        if kind == "full":
            full = eval_split(student, teacher, held, a.eval_batch, domains=hdom)
            o = eval_split(student, teacher, ood, a.eval_batch, score_from=a.ood_score_from)["all"]
            ev.update(ood_ppl=o["ppl"], ood_kl_t_s=o["kl_t_s"], heldout_full=full)
        jlog(a.out / "evals.jsonl", {"step": step, "kind": kind, **ev})
        return ev

    if step0 == 0 and not a.probe:
        ev0 = do_eval(0, "full")
        ctl.on_eval(0, ev0, "full", None)
        ctl.full_hist.append((0, ev0["ood_ppl"], float("inf")))
        say(f"paso 0: KL(t||s) held-out={ev0['kl']:.4f} ppl={ev0['ppl']:.3f} ood_ppl={ev0['ood_ppl']:.3f}")
    decision: Decision | None = None
    last_step = step0
    for step in range(step0, a.steps):
        te = time.time()
        r = train_step(student, teacher, groups, opt, train.step_rows(step, a.rows), step, a.steps, a, device)
        last_step = step + 1
        loss_ema = r["loss"] if loss_ema is None else 0.9 * loss_ema + 0.1 * r["loss"]
        jlog(a.out / "train_log.jsonl", {"step": step + 1, "loss": r["loss"], "kl": r["kl"], "ce": r["ce"], "lr_factor": r["lr_factor"],
                                          "tok_s": r["tokens"] / max(1e-9, time.time() - te), "gn": r["gn"]})
        decision = ctl.on_step(step + 1, r["loss"], r["gn"]) or ctl.on_time(time.time() - t_start)
        if decision is None and (step + 1) % a.eval_every == 0:
            kind = "full" if (step + 1) % a.full_eval_every == 0 else "light"
            ev = do_eval(step + 1, kind)
            decision = ctl.on_eval(step + 1, ev, kind, loss_ema)
            if kind == "full" and ctl.best[1] == step + 1:
                save_pack(a.out / "pack_best.safetensors", student, {"step": step + 1, "kl": ev["kl"]})
        if decision is not None:
            break
        if (step + 1) % a.ckpt_every == 0 and not a.probe:
            save_resume(a.out / "resume.pt", student, None if a.resume_lite else opt, ctl, step + 1, {"loss_ema": loss_ema, "fp": fp})
        if a.max_steps_this_run and (step + 1 - step0) >= a.max_steps_this_run and step + 1 < a.steps:
            decision = Decision("tanda_end", f"microtanda de {a.max_steps_this_run} pasos hecha; seguir con --resume-from", "last")
            break
    if decision is None:
        decision = Decision("completed", f"{a.steps} pasos hechos", "last")
    if decision.rule != "divergence" and not a.probe:                    # con pesos divergidos se conserva el ultimo resume.pt BUENO (el periodico); una sonda no guarda nada
        save_resume(a.out / "resume.pt", student, None if a.resume_lite else opt, ctl, last_step, {"loss_ema": loss_ema, "fp": fp})
    if decision.rule not in ("tanda_end", "divergence") and not a.probe:   # nunca se exportan pesos divergidos
        if decision.export == "last" or not (a.out / "pack_best.safetensors").exists():
            save_pack(a.out / "pack_last.safetensors", student, {"step": last_step})
    final = {"rule": decision.rule, "reason": decision.reason, "export": decision.export, "step": last_step, "exit_code": EXIT_OK,
             "seconds": round(time.time() - t_start, 1), "best": list(ctl.best), "init_kl": ctl.init_kl, "done": decision.rule != "tanda_end"}
    (a.out / "final.json").write_text(json.dumps(final, indent=1) + "\n", encoding="utf-8", newline="\n")
    say("final:", final)
    return EXIT_OK


def cmd_gate0(a) -> int:
    a.grad_ckpt = True
    recs = gate0_tiny(a.out, a.device, a)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "gate0.json").write_text(json.dumps(recs, indent=1) + "\n", encoding="utf-8", newline="\n")
    for r in recs:
        print(r["status"].upper(), r["check"], flush=True)
    return EXIT_GATE if any(r["status"] == "fail" for r in recs) else EXIT_OK


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    if a.cmd == "estimate":
        print(json.dumps(estimate(a.gguf, a.micro_rows, a.seq, tokens=a.tokens), indent=1))
        return 0
    return cmd_gate0(a) if a.cmd == "gate0" else cmd_train(a)


if __name__ == "__main__":
    raise SystemExit(main())
