#!/usr/bin/env python3
"""Verificacion OFFLINE (0 EUR) de la Fase 1: poda + healing de Gemma 4 MoE sobre un modelo DUMMY (2 capas, 16 -> 8 expertos, top_k 4, vocabulario 262.144).

    python verify_offline.py [--skip-gguf] [--work DIR] [--report verify_offline_report.json]

Test 1  calibracion + poda 16 -> 8: sin NaN/Inf, formas y config.json exactos, parametros retirados = (16-8) x parametros por indice, y el modelo podado == el original con los
        expertos podados ENMASCARADOS en el router (prueba numerica de que no hay que reescalar nada al podar).
Test 2  forward + backward y `paso 1 -> optimizer.step(lr=0) -> paso 2` con AdamW8bit (estado residente, descartado y optimizador reconstruido, pesos intactos), guardado/carga de
        `training_state/` con --resume-from (el resultado reanudado coincide con el continuo) y fusion LoRA -> checkpoint HF equivalente.
Test 3  convert_hf_to_gguf.py (llama.cpp oficial, mismo commit que los binarios `bin-upstream`) + metadatos `expert_count` reducido + router en F32 + paridad de logits llama.cpp vs
        transformers sobre el GGUF podado (Docker) + llama-quantize y generacion real con el binario oficial.
Mas: py_compile de todos los scripts y ninguna ruta local ni credencial en ellos. El informe JSON se escribe siempre.
"""
from __future__ import annotations

import os

os.environ.setdefault("USE_HUB_KERNELS", "NO")
os.environ.setdefault("PYTHONUTF8", "1")

import argparse  # noqa: E402
import json  # noqa: E402
import py_compile  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
import calibrate_and_prune_gemma4_moe as CP  # noqa: E402
import dummy_moe  # noqa: E402
import heal_gemma4_moe as HEAL  # noqa: E402
from moe_common import load_text_causal_lm  # noqa: E402

TOK_DIR = REPO / "b3_2_gemma4_edge" / ".tmp" / "gemma_tok"
CONVERTER = next(iter((REPO / ".tmp" / "llama_upstream").glob("*/convert_hf_to_gguf.py")), None)
IMAGE = "ai-infra-study:llama-cuda12.6"
SCRIPTS = ["dummy_moe.py", "moe_common.py", "calibrate_and_prune_gemma4_moe.py", "calib_tokens.py", "heal_gemma4_moe.py", "verify_offline.py", "phase0_anatomy.py"]
E, K, TOPK = 16, 8, 4


def rel(p: Path) -> str:
    return Path(p).resolve().relative_to(REPO).as_posix()


def rows_for(n: int, ctx: int, seed: int) -> np.ndarray:
    r = np.random.default_rng(seed).integers(3, 262144, size=(n, ctx)).astype(np.int32)
    r[:, 0] = 2
    return r


def finite_all(path: Path) -> bool:
    from safetensors import safe_open
    ok = True
    for sh in sorted(Path(path).glob("*.safetensors")):
        with safe_open(str(sh), framework="pt") as f:
            for k in f.keys():
                t = f.get_tensor(k)
                if t.is_floating_point() and not bool(torch.isfinite(t.float()).all()):
                    ok = False
    return ok


# ------------------------------------------------------------------------------------------------------------------------------ test 1
def test1(work: Path) -> dict:
    full = work / "full16"
    dummy_moe.build(full, E, TOPK, seed=0, tokenizer_dir=TOK_DIR if TOK_DIR.exists() else None)
    rows = rows_for(16, 32, 1)
    model = load_text_causal_lm(full, torch.float32, "cpu")
    stats = CP.calibrate(model, rows, 4, "cpu")
    counts_ok = all(sum(l["count"]) == stats["tokens_processed"] * TOPK for l in stats["layers"].values())
    plan = CP.make_plan(stats, K, "reap", TOPK)
    try:
        CP.make_plan(stats, TOPK - 1, "reap")                      # menos expertos que top_k: debe rechazarse aunque no se pase top_k
        below_min_rejected = False
    except ValueError:
        below_min_rejected = True
    exactly_min_ok = len(CP.make_plan(stats, TOPK, "reap")["layers"]["0"]["keep"]) == TOPK
    (work / "pruning_plan.json").write_text(json.dumps(plan), encoding="utf-8")
    out = work / "pruned8_text"
    rep = CP.prune_checkpoint(full, plan, out, text_only=True)
    cfg = json.loads((out / "config.json").read_text(encoding="utf-8"))
    tc0 = dummy_moe.tiny_text_config(E, TOPK)
    per_index = 2 * (tc0["hidden_size"] * 2 * tc0["moe_intermediate_size"] + tc0["hidden_size"] * tc0["moe_intermediate_size"] + tc0["hidden_size"] + 1)
    shapes_ok = True
    pruned = load_text_causal_lm(out, torch.float32, "cpu")
    for l in pruned.model.layers:
        shapes_ok &= tuple(l.experts.gate_up_proj.shape)[0] == K and tuple(l.experts.down_proj.shape)[0] == K and tuple(l.router.proj.weight.shape)[0] == K
        shapes_ok &= tuple(l.router.per_expert_scale.shape) == (K,)
    # equivalencia: original con los expertos podados enmascarados en el router == modelo podado
    keep = {int(i): v["keep"] for i, v in plan["layers"].items()}
    orig = load_text_causal_lm(full, torch.float32, "cpu")
    for li, layer in enumerate(orig.model.layers):
        drop = torch.tensor([e for e in range(E) if e not in keep[li]])

        def masked_forward(self, hs, _drop=drop):
            h = self.norm(hs) * self.scale * self.scalar_root_size
            sc = self.proj(h)
            sc[:, _drop] = float("-inf")
            probs = torch.nn.functional.softmax(sc, dim=-1, dtype=torch.float32)
            w, idx = torch.topk(probs, k=self.config.top_k_experts, dim=-1)
            w = w / w.sum(-1, keepdim=True)
            return probs, w * self.per_expert_scale[idx], idx
        layer.router.forward = masked_forward.__get__(layer.router)
    ids = torch.from_numpy(rows_for(4, 32, 7)).long()
    with torch.no_grad():
        a, b = orig(input_ids=ids).logits, pruned(input_ids=ids).logits
    diff = float((a - b).abs().max())
    res = {"counts_equal_tokens_x_topk": counts_ok, "params_removed": rep["params_removed"], "params_removed_expected": (E - K) * per_index, "no_nan_inf": finite_all(out),
           "shapes_ok": shapes_ok, "config_num_experts": cfg["num_experts"], "config_top_k_experts": cfg["top_k_experts"], "config_architectures": cfg["architectures"],
           "vision_dropped_params": rep["non_text_params_dropped"], "max_abs_logit_diff_pruned_vs_masked_original": diff, "below_min_experts_rejected": below_min_rejected, "exactly_min_experts_ok": exactly_min_ok, "never_selected_experts": sum(len(v["never_selected"]) for v in plan["layers"].values())}
    res["passed"] = bool(counts_ok and shapes_ok and res["no_nan_inf"] and res["params_removed"] == res["params_removed_expected"] and cfg["num_experts"] == K and cfg["top_k_experts"] == TOPK
                         and cfg["architectures"] == ["Gemma4ForCausalLM"] and below_min_rejected and exactly_min_ok and rep["non_text_params_dropped"] > 0 and diff < 1e-4)
    full_out = work / "pruned8_full"                           # layout completo (con vision): se conserva el layout y se recorta igual
    CP.prune_checkpoint(full, plan, full_out, text_only=False)
    cfg2 = json.loads((full_out / "config.json").read_text(encoding="utf-8"))
    res["full_layout_keeps_vision_and_text_config"] = bool(cfg2["text_config"]["num_experts"] == K and cfg2["architectures"] == ["Gemma4ForConditionalGeneration"])
    res["passed"] = bool(res["passed"] and res["full_layout_keeps_vision_and_text_config"])
    return res


# ------------------------------------------------------------------------------------------------------------------------------ test 2
def run_train(work: Path, name: str, extra: list[str], dev: str, opt: str) -> tuple[int, Path]:
    out = work / name
    shutil.rmtree(out, ignore_errors=True)
    argv = ["train", "--model-dir", str(work / "pruned8_text"), "--teacher-cache", str(work / "cache"), "--tokens", str(work / "rows.npy"), "--out", str(out), "--device", dev, "--dtype", "fp32",
            "--optimizer", opt, "--rows-per-step", "4", "--micro-rows", "2", "--eval-rows", "4", "--chunk", "64", "--lr-lora", "5e-3", "--warmup", "1", "--ckpt-every", "2", "--eval-every", "2"] + extra
    rc = HEAL.main(argv)
    return rc, out


def trainable_of(state_dir: Path) -> dict:
    from safetensors.torch import load_file
    return load_file(str(state_dir / "trainable.safetensors"))


def test2(work: Path) -> dict:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    opt = "adamw8bit" if dev == "cuda" else "adamw_torch_fused"
    rows = rows_for(24, 32, 3)
    np.save(work / "rows.npy", rows)
    teacher = load_text_causal_lm(work / "full16", torch.float32, dev)
    HEAL.make_cache(teacher, rows, work / "cache", 16, 4, dev, stats_rows=8, stats_out=work / "stats_single.json")      # cache + estadisticas de expertos en UN solo pase
    sep = CP.calibrate(teacher, rows[:8], 4, dev)
    one = json.loads((work / "stats_single.json").read_text(encoding="utf-8"))
    stats_single_pass_equal = all(one["layers"][k]["count"] == sep["layers"][k]["count"] and one["layers"][k]["tokens"] == sep["layers"][k]["tokens"] for k in sep["layers"]) and one["top_k"] == sep["top_k"] == TOPK
    teacher_kl = CP.mask_eval(teacher, None, rows[:8], work / "cache", 2, dev, 64)
    del teacher
    res = {"device": dev, "optimizer": opt, "stats_single_pass_equal_to_separate_calibration": stats_single_pass_equal}
    # mask-eval (plan con router enmascarado, sin escribir nada) == KL del modelo realmente podado
    plan = json.loads((work / "pruning_plan.json").read_text(encoding="utf-8"))
    full_m = load_text_causal_lm(work / "full16", torch.float32, dev)
    kl_masked = CP.mask_eval(full_m, plan, rows[:8], work / "cache", 2, dev, 64)
    del full_m
    pruned_m = load_text_causal_lm(work / "pruned8_text", torch.float32, dev)
    kl_pruned = CP.mask_eval(pruned_m, None, rows[:8], work / "cache", 2, dev, 64)
    del pruned_m
    res.update(kl_teacher_self=teacher_kl, kl_masked_plan=kl_masked, kl_really_pruned=kl_pruned, mask_eval_abs_diff=abs(kl_masked - kl_pruned))
    rc_a, out_a = run_train(work, "heal_a", ["--steps", "4"], dev, opt)
    gate = json.loads((out_a / "gate_minute2.json").read_text(encoding="utf-8"))
    audit = json.loads((out_a / "audit.json").read_text(encoding="utf-8"))
    final_a = json.loads((out_a / "final.json").read_text(encoding="utf-8"))
    res.update(rc=rc_a, gate_status=gate["status"], gate_optimizer_state_resident=gate.get("optimizer_state_resident"), gate_state_discarded=gate.get("optimizer_state_discarded"),
               gate_weights_unchanged=gate.get("weights_checksum_unchanged"), audit_status=audit["status"], trainable_params=audit["trainable_params"], frozen_params=audit["frozen_params"],
               final_rule=final_a["rule"], final_step=final_a["step"], init_kl=final_a["init_kl"], best_kl=final_a["best"][0], peak_gib=gate.get("peak_allocated_gib"))
    # aprendizaje real: sobreajustar 4 filas fijas debe bajar la perdida (la KL held-out de un dummy aleatorio no puede generalizar; esto prueba que hay gradiente util)
    mdl0 = load_text_causal_lm(work / "pruned8_text", torch.float32, dev)
    HEAL.apply_lora(mdl0, 16, 32.0)
    g0 = HEAL.mark_trainable(mdl0)
    opt0 = HEAL.make_optimizer(g0, {"lora": 1e-2, "router": 1e-3, "norms": 1e-3}, torch.device(dev), None, kind=opt)
    cache = HEAL.TeacherCache(work / "cache")
    fixed = np.arange(4)
    ids0 = torch.from_numpy(rows[fixed]).long().to(dev)
    ti, tl = cache.get(fixed, dev)
    softcap = getattr(mdl0.config, "final_logit_softcapping", None)
    first = last = None
    for _ in range(15):
        ce, _kl = HEAL.topk_kd_loss(mdl0.model(input_ids=ids0).last_hidden_state, mdl0.lm_head.weight, ti, tl, softcap, 64)
        ce.backward()
        opt0.step()
        for q in mdl0.parameters():
            q.grad = None
        first = float(ce) if first is None else first
        last = float(ce)
    res.update(overfit_ce_first=first, overfit_ce_last=last, overfit_ce_drop_pct=round((first - last) / first * 100, 2))
    del mdl0, opt0
    # mask-eval sobre las ULTIMAS filas con desplazamiento de la cache == el mismo calculo sobre todas las filas, recortado
    m_off = load_text_causal_lm(work / "full16", torch.float32, dev)
    kl_tail = CP.mask_eval(m_off, plan, rows[-8:], work / "cache", 2, dev, 64, row_offset=rows.shape[0] - 8)
    kl_all8 = CP.mask_eval(m_off, plan, rows[16:24], work / "cache", 2, dev, 64, row_offset=16)
    del m_off
    res.update(mask_eval_tail_kl=kl_tail, mask_eval_offset_kl_rows16_24=kl_all8, mask_eval_offset_finite=bool(np.isfinite(kl_tail) and np.isfinite(kl_all8)))
    # tope de reloj y guarda de divergencia
    rc_t, out_t = run_train(work, "heal_t", ["--steps", "400", "--max-minutes", "0.01"], dev, opt)
    fin_t = json.loads((out_t / "final.json").read_text(encoding="utf-8"))
    rc_d, out_d = run_train(work, "heal_d", ["--steps", "6", "--diverge-factor", "0.0001"], dev, opt)
    fin_d = json.loads((out_d / "final.json").read_text(encoding="utf-8"))
    res.update(time_cap_rule=fin_t["rule"], time_cap_step=fin_t["step"], time_cap_rc=rc_t, divergence_rule=fin_d["rule"], divergence_rc=rc_d, divergence_exported_state=(out_d / "training_state").exists())
    # reanudacion: 2 pasos + (--resume-from) 2 pasos == 4 pasos seguidos
    rc_b, out_b = run_train(work, "heal_b", ["--steps", "2"], dev, opt)
    rc_c, out_c = run_train(work, "heal_c", ["--steps", "4", "--resume-from", str(out_b / "training_state")], dev, opt)
    ta, tc = trainable_of(out_a / "training_state"), trainable_of(out_c / "training_state")
    worst = max(float((ta[k].float() - tc[k].float()).abs().max()) for k in ta)
    scale = max(float(ta[k].float().abs().max()) for k in ta)
    meta_c = json.loads((out_c / "training_state" / "meta.json").read_text(encoding="utf-8"))
    res.update(resume_rc=(rc_b, rc_c), resume_step=meta_c["step"], resume_max_abs_diff=worst, resume_param_scale=scale)
    # el optimizador de otro tipo NO se mezcla al reanudar
    other = "adamw_torch_fused" if opt == "adamw8bit" else "adamw8bit"
    try:
        _, _ = run_train(work, "heal_x", ["--steps", "3", "--resume-from", str(out_b / "training_state")], dev, other)
        res["resume_with_other_optimizer_refused"] = False
    except SystemExit:
        res["resume_with_other_optimizer_refused"] = True
    # fusion LoRA -> checkpoint HF equivalente
    merged = work / "merged"
    shutil.rmtree(merged, ignore_errors=True)
    rc_m, out_m = run_train(work, "heal_m", ["--steps", "2", "--export-merged", str(merged)], dev, opt)
    mdl = load_text_causal_lm(work / "pruned8_text", torch.float32, dev)
    HEAL.apply_lora(mdl, 16, 32.0)
    HEAL.mark_trainable(mdl)
    ts = trainable_of(out_m / "training_state")
    with torch.no_grad():
        for n, p in mdl.named_parameters():
            if n in ts:
                p.copy_(ts[n].to(p.device))
        ids = torch.from_numpy(rows[:2]).long().to(dev)
        lora_logits = mdl(input_ids=ids).logits
    mm = load_text_causal_lm(merged, torch.float32, dev)
    with torch.no_grad():
        merged_logits = mm(input_ids=ids).logits
    res["merged_max_abs_logit_diff"] = float((lora_logits - merged_logits).abs().max())
    res["merged_has_no_lora_tensors"] = not any("lora_" in k for sh in merged.glob("*.safetensors") for k in __import__("safetensors").safe_open(str(sh), framework="pt").keys())
    res["passed"] = bool(rc_a == 0 and gate["status"] == "pass" and gate.get("optimizer_state_resident") and gate.get("optimizer_state_discarded") and gate.get("weights_checksum_unchanged")
                         and audit["status"] == "pass" and final_a["rule"] == "completed" and final_a["step"] == 4 and rc_b == 0 and rc_c == 0 and meta_c["step"] == 4
                         and worst <= 1e-4 * max(1.0, scale) and res["resume_with_other_optimizer_refused"] and res["overfit_ce_drop_pct"] > 10.0 and res["stats_single_pass_equal_to_separate_calibration"] and res["mask_eval_offset_finite"] and res["time_cap_rule"] == "time" and res["time_cap_step"] < 400 and res["time_cap_rc"] == 0 and res["divergence_rule"] == "divergence" and res["divergence_rc"] == 0 and not res["divergence_exported_state"] and res["mask_eval_abs_diff"] < 1e-4 and res["kl_masked_plan"] > res["kl_teacher_self"] and res["merged_max_abs_logit_diff"] < 1e-3 and res["merged_has_no_lora_tensors"])
    return res


# ------------------------------------------------------------------------------------------------------------------------------ test 3
def docker(inner: str, cpu_only: bool = True) -> subprocess.CompletedProcess:
    cmd = ["docker", "run", "--rm", "--gpus", "all", "-v", f"{REPO}:/work"]
    if cpu_only:
        cmd += ["-e", "CUDA_VISIBLE_DEVICES=-1"]
    return subprocess.run(cmd + [IMAGE, "bash", "-lc", inner], capture_output=True, text=True, errors="replace")


def test3(work: Path) -> dict:
    if CONVERTER is None:
        return {"passed": False, "reason": "falta el convertidor oficial en .tmp/llama_upstream (se descarga con: tar de ggml-org/llama.cpp al commit de bin-upstream)"}
    res = {"converter": rel(CONVERTER)}
    out = work / "pruned8_f16.gguf"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1")
    p = subprocess.run([sys.executable, str(CONVERTER), str(work / "pruned8_text"), "--outfile", str(out), "--outtype", "f16"], capture_output=True, text=True, errors="replace", env=env)
    res["convert_rc"] = p.returncode
    if p.returncode != 0:
        res.update(passed=False, convert_tail=p.stderr[-600:])
        return res
    sys.path.insert(0, str(REPO / "b3_1_hadamard_bonsai"))
    from make_bonsai_ablation import read_gguf_header
    h = read_gguf_header(out)
    kv = {k: v for k, _, v in h["kv"] if not isinstance(v, (list, tuple, bytes))}
    tens = {t["name"]: t for t in h["tensors"]}
    res.update(expert_count=kv.get("gemma4.expert_count"), expert_used_count=kv.get("gemma4.expert_used_count"), moe_ffn_length=kv.get("gemma4.expert_feed_forward_length"),
               gate_up_exps_dims=tens["blk.0.ffn_gate_up_exps.weight"]["dims"], down_exps_dims=tens["blk.0.ffn_down_exps.weight"]["dims"],
               router_type=tens["blk.0.ffn_gate_inp.weight"]["type"], router_dims=tens["blk.0.ffn_gate_inp.weight"]["dims"], per_expert_scale_dims=tens["blk.0.ffn_down_exps.scale"]["dims"])
    # paridad de logits: llama.cpp (build PrismML, grafo gemma4 con MoE) vs transformers sobre el MISMO modelo podado
    n = 16
    toks = rows_for(1, n, 11)[0]
    tok_file, logit_file = work / "tokens.i32", work / "cpp_logits.f32"
    toks.astype(np.int32).tofile(tok_file)
    binary = work / "dump_logits_gemma4"
    src = REPO / "b3_2_gemma4_edge" / "dump_logits_gemma4.cpp"
    pr = "/work/b3_1_hadamard_bonsai/.build"
    c = docker(f"g++ -O2 -std=c++17 -I{pr}/tmp/prism-src/include -I{pr}/tmp/prism-src/ggml/include /work/{rel(src)} -L{pr}/bin-prism -Wl,-rpath,{pr}/bin-prism -lllama -lggml -o /work/{rel(binary)}")
    res["dump_build_rc"] = c.returncode
    c = docker(f"export LD_LIBRARY_PATH={pr}/bin-prism; /work/{rel(binary)} /work/{rel(out)} /work/{rel(tok_file)} /work/{rel(logit_file)}")
    res["dump_run_rc"] = c.returncode
    if c.returncode == 0:
        cpp = np.fromfile(logit_file, dtype=np.float32).reshape(n, -1)
        m = load_text_causal_lm(work / "pruned8_text", torch.float32, "cpu")
        with torch.no_grad():
            py = m(input_ids=torch.from_numpy(toks).long()[None]).logits[0].numpy()
        cos = (py * cpp).sum(-1) / (np.linalg.norm(py, axis=-1) * np.linalg.norm(cpp, axis=-1))
        res.update(parity_cos_min=float(cos.min()), parity_cos_mean=float(cos.mean()), parity_top1_agree_pct=float((py.argmax(-1) == cpp.argmax(-1)).mean() * 100),
                   parity_max_abs_logit_diff=float(np.abs(py - cpp).max()), parity_note="n_tokens <= sliding_window: la mascara SWA no se ejercita; pesos F16 del GGUF vs fp32 de torch")
    # PPL: el evaluador PyTorch (el que corre en la H100) == llama-perplexity (mismo esquema de puntuacion y misma tokenizacion) sobre el MISMO modelo y texto
    binp = REPO / "b3_8_gemma4_26b_moe_prune" / ".build" / "bin_eval"
    if (binp / "llama-perplexity").exists():
        val = work / "val_text.txt"
        val.write_bytes((REPO / "b3_1_hadamard_bonsai" / "data" / "wikitext-2-raw" / "wiki.test.raw").read_bytes()[:90000])
        be = "/work/b3_8_gemma4_26b_moe_prune/.build/bin_eval"
        cmd = ["docker", "run", "--rm", "--network", "none", "--memory", "6g", "-v", f"{REPO}:/work:ro", IMAGE, "bash", "-lc",
               f"export LD_LIBRARY_PATH={be} CUDA_VISIBLE_DEVICES=-1; {be}/llama-perplexity -m /work/{rel(out)} -f /work/{rel(val)} -c 512 -b 128 --chunks 6 -t 8 -ngl 0 2>&1 | tr '\\r' '\\n' | grep -E 'Final estimate'; "
               f"{be}/llama-tokenize -m /work/{rel(out)} -f /work/{rel(val)} --show-count --log-disable 2>&1 | tail -1"]
        o = subprocess.run(cmd, capture_output=True, text=True, errors="replace").stdout
        mp, mt = re.search(r"Final estimate: PPL = ([\d.]+)", o), re.search(r"Total number of tokens: (\d+)", o)
        if mp and mt:
            mm = load_text_causal_lm(work / "pruned8_text", torch.float32, "cpu")
            r_py = CP.text_bpb(mm, TOK_DIR / "tokenizer.json", val.read_text(encoding="utf-8"), 512, 6, "cpu")
            res.update(ppl_llamacpp=float(mp.group(1)), ppl_pytorch=r_py["ppl"], ppl_rel_diff=abs(r_py["ppl"] - float(mp.group(1))) / float(mp.group(1)),
                       tokens_llamacpp=int(mt.group(1)), tokens_pytorch=r_py["tokens_total"])
    # llama-quantize (oficial) + generacion real
    up = "/work/b3_1_hadamard_bonsai/.build/bin-upstream"
    q8 = work / "pruned8_q8_0.gguf"
    c = docker(f"export LD_LIBRARY_PATH={up}; {up}/llama-quantize /work/{rel(out)} /work/{rel(q8)} Q8_0")
    res["quantize_rc"] = c.returncode
    if c.returncode == 0:
        hq = read_gguf_header(q8)
        tq = {t["name"]: t for t in hq["tensors"]}
        res["router_type_after_quantize"] = tq["blk.0.ffn_gate_inp.weight"]["type"]
        res["per_expert_scale_type_after_quantize"] = tq["blk.0.ffn_down_exps.scale"]["type"]
        res["experts_type_after_quantize"] = tq["blk.0.ffn_gate_up_exps.weight"]["type"]
        c = docker(f"export LD_LIBRARY_PATH={up}; {up}/llama-cli -m /work/{rel(q8)} -p 'Hola' -n 8 --temp 0 -ngl 0 -st < /dev/null > /tmp/gen.txt 2>&1; rc=$?; grep -E 'Generation:' /tmp/gen.txt | tail -1; exit $rc")
        res["generate_rc"] = c.returncode
        res["generate_output_tail"] = (c.stdout or "")[-300:]
        res["generate_reports_speed"] = "Generation:" in (c.stdout or "")
    ok_par = res.get("parity_cos_min", 0) > 0.999 and res.get("parity_top1_agree_pct", 0) == 100.0
    ok_ppl = ("ppl_rel_diff" not in res) or (res["ppl_rel_diff"] < 1e-3 and res["tokens_llamacpp"] == res["tokens_pytorch"])     # sin el binario de evaluacion se omite
    res["passed"] = bool(res["convert_rc"] == 0 and res["expert_count"] == K and res["expert_used_count"] == TOPK and res["gate_up_exps_dims"][-1] == K and res["down_exps_dims"][-1] == K
                         and res["router_type"] == 0 and res["per_expert_scale_dims"] == [K] and res.get("dump_run_rc") == 0 and ok_par and ok_ppl and res.get("quantize_rc") == 0
                         and res.get("router_type_after_quantize") == 0 and res.get("generate_rc") == 0 and res.get("generate_reports_speed"))
    return res


# ------------------------------------------------------------------------------------------------------------------------------ runner
def find_bash() -> str | None:
    for c in (r"C:\Program Files\Git\bin\bash.exe", r"C:\Program Files\Git\usr\bin\bash.exe"):
        if Path(c).exists():
            return c
    w = shutil.which("bash")
    return w if w and "system32" not in w.lower() else None


def test_runner(work: Path) -> dict:
    """`bash -n` y el barrido ascendente con fail-fast (callback falso: el tamano 2 falla): resultados '1:0 2:1', fallo '2', omitido '4'; lista invalida -> rc 2."""
    bash = find_bash()
    if bash is None:
        return {"passed": None, "skipped": True, "reason": "no hay bash (Git Bash) en este equipo"}
    sh = (HERE / "run_gemma4_moe.sh").as_posix()
    syn = subprocess.run([bash, "-n", sh], capture_output=True, text=True, errors="replace")
    script = (f'MOE_SOURCE_ONLY=1; source "{sh}"; cb() {{ [ "$1" -ne 2 ]; }}; moe_run_sweep "4 1 2 1" cb >/dev/null; r=$?; '
              'echo "$r|$MOE_SWEEP_RESULTS|$MOE_SWEEP_FAILED|$MOE_SWEEP_SKIPPED"; moe_run_sweep "1 x" cb >/dev/null 2>&1; echo "$?"; moe_probe_rc_is_infra 2 && echo infra2; moe_probe_rc_is_infra 1 || echo data1')
    p = subprocess.run([bash, "-c", script], capture_output=True, text=True, errors="replace")
    lines = [l.strip() for l in (p.stdout or "").splitlines() if l.strip()]
    res = {"bash_n_rc": syn.returncode, "sweep_line": lines[0] if lines else None, "invalid_list_rc": lines[1] if len(lines) > 1 else None, "infra_rc2": "infra2" in lines, "data_rc1": "data1" in lines}
    res["passed"] = bool(syn.returncode == 0 and res["sweep_line"] == "1|1:0 2:1|2|4" and res["invalid_list_rc"] == "2" and res["infra_rc2"] and res["data_rc1"])
    return res


# ------------------------------------------------------------------------------------------------------------------------------ higiene
def hygiene() -> dict:
    bad, comp = [], {}
    rx = re.compile(r"[A-Za-z]:\\\\?(Users|APPS)|/(d|c)/(APPS|Users)|juanp|hf_[A-Za-z0-9]{30,}|SCW_(SECRET|ACCESS)")
    for s in SCRIPTS + ["run_gemma4_moe.sh"]:
        p = HERE / s
        if not p.exists():
            continue
        if s.endswith(".py"):
            try:
                py_compile.compile(str(p), doraise=True, cfile=str(Path(tempfile.gettempdir()) / (s + "c")))
                comp[s] = "ok"
            except py_compile.PyCompileError as e:
                comp[s] = f"ERROR {e}"[:200]
        if s == "verify_offline.py":                              # contiene el propio patron de busqueda
            continue
        if rx.search(p.read_text(encoding="utf-8")):
            bad.append(s)
    return {"py_compile": comp, "files_with_local_paths_or_secrets": bad, "passed": all(v == "ok" for v in comp.values()) and not bad}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skip-gguf", action="store_true")
    ap.add_argument("--work", type=Path, default=None)
    ap.add_argument("--report", type=Path, default=HERE / "verify_offline_report.json")
    a = ap.parse_args()
    work = a.work or (REPO / ".tmp" / "moe_verify")
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True, exist_ok=True)
    rep: dict = {"torch": torch.__version__, "cuda": torch.cuda.is_available(), "dummy": {"layers": 2, "experts": f"{E}->{K}", "top_k": TOPK, "vocab": 262144}}
    for name, fn, args in (("test1_calibrate_prune", test1, (work,)), ("test2_heal_adam8bit_resume", test2, (work,)), ("test3_gguf_llama_cpp", test3, (work,)), ("runner_sweep_failfast", test_runner, (work,)), ("hygiene", hygiene, ())):
        if name == "test3_gguf_llama_cpp" and a.skip_gguf:
            rep[name] = {"passed": None, "skipped": True}
            continue
        t0 = time.time()
        try:
            rep[name] = fn(*args)
        except Exception as e:  # noqa: BLE001
            rep[name] = {"passed": False, "error": f"{type(e).__name__}: {str(e)[:300]}", "tb": traceback.format_exc()[-800:]}
        rep[name]["seconds"] = round(time.time() - t0, 1)
        print(f"[{name}] {'PASS' if rep[name]['passed'] else ('SKIP' if rep[name]['passed'] is None else 'FAIL')} ({rep[name]['seconds']} s)", flush=True)
    results = [v["passed"] for k, v in rep.items() if isinstance(v, dict) and "passed" in v]
    rep["all_passed"] = all(r is True for r in results if r is not None) and any(r is True for r in results)
    a.report.write_text(json.dumps(rep, indent=1, default=str) + "\n", encoding="utf-8", newline="\n")
    print("ALL PASSED" if rep["all_passed"] else "FAILED (ver el informe)", "->", rel(a.report))
    return 0 if rep["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
