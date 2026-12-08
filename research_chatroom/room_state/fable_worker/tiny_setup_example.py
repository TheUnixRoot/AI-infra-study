import os, sys, json, tempfile
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
from pathlib import Path
PKG = Path(r"D:\APPS\AI-infra-study\b3_1_hadamard_bonsai\artifacts\qat_handoff_2b_4b")
sys.path.insert(0, str(PKG))
import numpy as np, torch
import klqat_train as K
from klqat_tiny import TinyDims, make_tiny_gguf, make_tiny_rotated_template, tiny_ids
import klqat_model as M

work = Path(r"D:\APPS\AI-infra-study\b3_1_hadamard_bonsai\.tmp\audit_probe"); work.mkdir(parents=True, exist_ok=True)
dims = TinyDims(k_heads=2, v_heads=4)
o = make_tiny_gguf(work / "t.gguf", dims, 0)
r = make_tiny_rotated_template(o, work / "t_rot.gguf")
M.set_gdn_backend("torch")
student, _ = M.load_student(r, "auto", "fp16", torch.float32, "cpu")
teacher = M.load_teacher(o, "auto", torch.float32, "cpu")
groups = M.param_groups(student)
lr = {g: v for g, v in K.DEFAULT_LR.items()}
opt = K.make_optimizer(groups, lr, torch.device("cpu"), False)
audit = K.startup_audit(student, teacher, groups, opt, "adamw_torch_fused")
print("AUDIT status:", audit["status"], audit["failures"])
print({k: audit[k] for k in ("trainable_params", "frozen_params", "teacher_params", "optimizer_params")})
print("est_gib:", {k: round(v, 6) for k, v in audit["est_gib"].items()})
# gate con optimizador
ns = K.build_parser().parse_args(["train", "--teacher-gguf", "a", "--student-gguf", "b", "--data", "c", "--out", "d", "--device", "cpu", "--dtype", "fp32",
                                  "--micro-rows", "1", "--tok-s-floor", "1", "--gate-seconds", "600", "--gate-micro-steps", "1", "--ce-chunk", "16", "--grid", "fp16"])
ids = tiny_ids(dims.vocab, 2, 65, 1)
before = {n: p.detach().clone() for g, ps in groups.items() for n, p in ps}
rec = K.minute2_gate(student, teacher, ids, ns, torch.device("cpu"), work / "m2.json", opt, groups)
print("GATE:", {k: rec.get(k) for k in ("status", "reason", "optimizer", "optimizer_state_resident", "optimizer_state_discarded", "weights_checksum_unchanged", "tok_s")})
after = {n: p.detach() for g, ps in groups.items() for n, p in ps}
print("weights identical:", all(torch.equal(before[n], after[n]) for n in before), "| opt.state empty:", len(opt.state) == 0)
# OOM simulado en el paso 2
orig = K.micro_fwd_bwd
calls = {"n": 0}
def boom(*a, **k):
    calls["n"] += 1
    if calls["n"] == 2:
        raise torch.OutOfMemoryError("CUDA out of memory (simulado)")
    return orig(*a, **k)
K.micro_fwd_bwd = boom
opt2 = K.make_optimizer(groups, lr, torch.device("cpu"), False)
rec2 = K.minute2_gate(student, teacher, ids, ns, torch.device("cpu"), work / "m2b.json", opt2, groups)
print("GATE OOM:", {k: rec2.get(k) for k in ("status", "reason", "oom", "oom_phase")})
K.micro_fwd_bwd = orig
