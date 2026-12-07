#!/usr/bin/env python3
"""Offline verification of the KL-QAT handoff (CPU, tiny random-weight models, seconds to ~2 min, < 1 GiB RAM).

    python verify_offline.py [--only substr,...] [--report verify_offline_report.json]

Every test prints PASS/FAIL; the exit code is 0 only when nothing failed. Nothing here is a measurement of the real
2B/4B models: all numbers come from tiny random fixtures built on the fly (README of AUDIT_HANDOFF.md lists what stays
NOT EXECUTED). No network, no GPU, no Docker. Temp files live under the TMP directory (b3_1_hadamard_bonsai/.tmp).
"""
from __future__ import annotations

import os

os.environ["USE_HUB_KERNELS"] = "NO"
os.environ.setdefault("PYTHONUTF8", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from klqat_paths import ensure_paths  # noqa: E402

HERE = ensure_paths()
import klqat_data as D  # noqa: E402
import klqat_export as X  # noqa: E402
import klqat_model as M  # noqa: E402
import klqat_train as T  # noqa: E402
import n3a1_config  # noqa: E402
from klqat_tiny import TinyDims, make_tiny_gguf, make_tiny_rotated_template, tiny_ids  # noqa: E402

torch.manual_seed(0)
np.random.seed(0)
torch.use_deterministic_algorithms(False)
TINY_VOCAB = TinyDims().vocab
DIMS = {"2b_like": TinyDims(k_heads=4, v_heads=4), "4b_like": TinyDims(k_heads=2, v_heads=4)}
RESULTS: list[dict] = []
TESTS: list = []
_FIX: dict = {}


def test(fn):
    TESTS.append(fn)
    return fn


def ns(**kw) -> argparse.Namespace:
    base = dict(temperature=2.0, kl_weight=0.85, ce_chunk=64, grad_ckpt=True, clip=1.0, gate_lr_mult=10.0)
    base.update(kw)
    return argparse.Namespace(**base)


def fixtures(work: Path) -> dict:
    if not _FIX:
        for tag, dims in DIMS.items():
            o = make_tiny_gguf(work / f"{tag}.gguf", dims, 0)
            r = make_tiny_rotated_template(o, work / f"{tag}_rot.gguf")
            _FIX[tag] = (o, r)
    return _FIX


def student_of(tag: str, work: Path, grid: str = "fp16", v_order: str = "auto"):
    o, r = fixtures(work)[tag]
    return M.load_student(r, v_order, grid, torch.float32, "cpu")[0]


def teacher_of(tag: str, work: Path, v_order: str = "auto"):
    o, r = fixtures(work)[tag]
    return M.load_teacher(o, v_order, torch.float32, "cpu")


# ------------------------------------------------------------------------------------------------ STE / levels / g128
@test
def ste_bit_exact_to_pq2_0_levels(work):
    """effective weights == q*d_fp16, every value in {-d,0,+d}, and the numpy port of the C quantizer is a fixed point."""
    out = {}
    for grid in ("fp16", "bf16"):
        for tag in DIMS:
            s = student_of(tag, work, grid)
            r = T.check_ste_exact(s)
            assert r["status"] == "pass", (grid, tag, r)
            with torch.no_grad():
                for name, kind, obj in s.named_gguf_tensors():
                    if kind != "quant" or name == "token_embd.weight":
                        continue
                    eff = obj.effective().numpy()
                    ref = X.pq2_0_reference_roundtrip(eff)
                    assert np.array_equal(ref, eff), f"{name}: PQ2_0 roundtrip of the STE weights is not a fixed point ({grid})"
            out[f"{grid}/{tag}"] = r["tensors"]
    return {"tensors_checked": out}


@test
def ste_matches_independent_numpy_definition(work):
    g = torch.Generator().manual_seed(5)
    w = torch.randn(8, 256, generator=g) * 0.05
    w[0, :128] = 0.0                                                   # an all-zero group
    d = torch.rand(8, 2, generator=g) * 0.08 + 1e-3
    q, dr = M.ternary_levels(w, d, 128, "fp16")
    dnp = d.numpy().astype(np.float16).astype(np.float32)
    assert np.array_equal(dr.numpy(), np.maximum(dnp, np.float32(2 ** -14)).astype(np.float16).astype(np.float32))
    r = w.numpy().reshape(8, 2, 128) / dr.numpy()[..., None]
    qn = np.clip(np.rint(r), -1, 1).astype(np.int8).reshape(8, 256)          # round-half-even, independent of torch
    assert np.array_equal(q.numpy(), qn)
    # half-way points: |r| = 0.5 rounds to 0 (half-even), |r| = 1.5 clamps to +-1
    wd = torch.tensor([[0.5, -0.5, 1.5, -1.5] + [0.0] * 124]) * 0.25
    q2, _ = M.ternary_levels(wd, torch.full((1, 1), 0.25), 128, "fp16")
    assert q2[0, :4].tolist() == [0, 0, 1, -1], q2[0, :4].tolist()
    # bf16 grid is a subset of fp16 (exact fp16 representability of what the bf16 matmul sees)
    _, db = M.ternary_levels(w, d, 128, "bf16")
    assert torch.equal(db.half().float(), db)
    # below fp16 min normal the scale is clamped (never a subnormal fp16 scale)
    _, dmin = M.ternary_levels(w, torch.full((8, 2), 1e-9), 128, "fp16")
    assert float(dmin.min()) >= 2 ** -14
    return {"half_even": True, "grid_fp16_exact": True}


@test
def ste_backward_formula_and_scale_grad_nonzero_at_warm_start(work):
    g = torch.Generator().manual_seed(6)
    w = (torch.randn(4, 256, generator=g) * 0.05).requires_grad_(True)
    d = (torch.rand(4, 2, generator=g) * 0.05 + 0.02).requires_grad_(True)
    up = torch.randn(4, 256, generator=g)
    eff = M.TernarySTE.apply(w, d, 128, "fp16")
    (eff * up).sum().backward()
    q, dr = M.ternary_levels(w.detach(), d.detach(), 128, "fp16")
    r = w.detach().view(4, 2, 128) / dr[..., None]
    gw = (up.view(4, 2, 128) * (r.abs() < 1.5)).view(4, 256)
    gd = (up.view(4, 2, 128) * q.float().view(4, 2, 128)).sum(-1)
    assert torch.allclose(w.grad, gw) and torch.allclose(d.grad, gd, atol=1e-6)
    # warm start: latent exactly on the levels -> an LSQ-style (q - w/d) estimator would give 0; ours must not
    s = student_of("2b_like", work)
    t = teacher_of("2b_like", work)
    groups = M.param_groups(s)
    ids = torch.from_numpy(tiny_ids(TINY_VOCAB, 2, 33, 1))
    r = T.check_fwd_bwd(s, t, groups, ids, ns())
    assert r["status"] == "pass", r
    return {"fwd_bwd": r["status"], "loss_finite": math.isfinite(r["loss"])}


@test
def pack_has_g128_exact_fp16_scales_and_levels(work):
    for grid in ("fp16", "bf16"):
        s = student_of("4b_like", work, grid)
        pack = M.model_to_pack(s)
        n = 0
        for k, v in pack.items():
            if k.endswith(".d"):
                assert v.dtype == torch.float16
                q = pack[k[:-2] + ".q"]
                assert q.dtype == torch.int8 and q.shape[1] == v.shape[1] * n3a1_config.GROUP_SIZE and q.shape[0] == v.shape[0]
                assert set(torch.unique(q).tolist()) <= {-1, 0, 1}
                if grid == "bf16":
                    assert torch.equal(v.bfloat16().half(), v)
                n += 1
        assert n == sum(1 for _, kd, _ in s.named_gguf_tensors() if kd == "quant")
    assert (n3a1_config.GROUP_SIZE, n3a1_config.HADAMARD_BLOCK, n3a1_config.HADAMARD_VERSION) == (128, 512, 2)
    return {"quant_tensors": n, "group": 128, "block": 512}


# ------------------------------------------------------------------------------------------------ trainable groups
@test
def param_groups_fp32_masters_and_tied_embedding(work):
    s = student_of("2b_like", work)
    gr = M.param_groups(s)
    assert set(gr) == set(M.GROUPS)
    names = {g: [n for n, _ in ps] for g, ps in gr.items()}
    assert "token_embd.weight" in names["embd"] and "token_embd.weight:d" in names["scales"]
    assert any(n.endswith("ssm_alpha.weight") for n in names["ssm"]) and any(n.endswith("ssm_beta.weight") for n in names["ssm"])
    assert not any(n.endswith(("ssm_dt.bias", "ssm_a")) or "conv1d" in n for n in names["ssm"])
    assert all("norm" in n for n in names["norms"]) and names["norms"]
    assert all(p.dtype == torch.float32 and p.requires_grad for ps in gr.values() for _, p in ps)
    n_frozen = sum(1 for p in s.parameters() if not p.requires_grad)
    assert n_frozen == 3 * sum(1 for b in s.blocks if b.recurrent), n_frozen         # dt_bias, ssm_a, conv1d per GDN layer
    gr2 = M.param_groups(s, embd_mode="scales")
    assert not gr2["embd"]
    gr3 = M.param_groups(s, train_ssm_misc=True)
    assert any(n.endswith("ssm_a") for n, _ in gr3["ssm"]) and any(n.endswith("ssm_dt.bias") for n, _ in gr3["ssm"])
    return {"groups": {g: len(v) for g, v in gr.items()}}


@test
def per_group_lr_and_per_group_clipping(work):
    s = student_of("2b_like", work)
    gr = M.param_groups(s)
    lr = {g: 1e-4 * (i + 1) for i, g in enumerate(M.GROUPS)}
    opt = T.make_optimizer(gr, lr, torch.device("cpu"))
    assert {pg["group"]: pg["lr"] for pg in opt.param_groups} == lr
    for g, ps in gr.items():
        for _, p in ps:
            p.grad = torch.full_like(p, 3.0 if g == "scales" else 1e-9)
    n0 = T.clip_group_norms(gr, 1.0)
    for g, ps in gr.items():
        n = math.sqrt(sum(float((p.grad.float() ** 2).sum()) for _, p in ps))
        if g == "scales":
            assert abs(n - 1.0) < 1e-3 and n0[g] > 1.0                     # clipped to max_norm
        else:
            assert n < 1.0 and abs(n - n0[g]) < 1e-12                      # untouched
    assert T.lr_factor(0, 100, 10, 0.1) == 0.1 and abs(T.lr_factor(99, 100, 10, 0.1) - 0.1) < 0.01
    return {"pre_clip_norms_scales": n0["scales"]}


# ------------------------------------------------------------------------------------------------ losses
@test
def chunked_kl_ce_equals_full_reference(work):
    g = torch.Generator().manual_seed(11)
    N, H, V = 37, 16, 53
    for chunk in (1, 8, 37, 100):
        hs = torch.randn(N, H, generator=g).requires_grad_(True)
        ht = torch.randn(N, H, generator=g)
        Ws = torch.randn(V, H, generator=g).requires_grad_(True)
        Wt = torch.randn(V, H, generator=g)
        y = torch.randint(0, V, (N,), generator=g)
        y[::5] = -100
        for T_ in (1.0, 2.0):
            res = []
            for fn in ("ref", "chunk", "chunk_nockpt"):
                hs.grad = Ws.grad = None
                if fn == "ref":
                    kl, ce = M.full_kl_ce_reference(hs, Ws, ht, Wt, y, T_)
                else:
                    kl, ce = M.chunked_kl_ce(hs, Ws, ht, Wt, y, T_, chunk, grad_ckpt=(fn == "chunk"))
                (0.85 * T_ ** 2 * kl + 0.15 * ce).backward()
                res.append((float(kl), float(ce), hs.grad.clone(), Ws.grad.clone()))
            for r in res[1:]:
                assert abs(r[0] - res[0][0]) < 1e-5 and abs(r[1] - res[0][1]) < 1e-5, (chunk, T_, r[:2], res[0][:2])
                assert torch.allclose(r[2], res[0][2], atol=1e-5) and torch.allclose(r[3], res[0][3], atol=1e-5)
    loss, kl, ce = M.kl_ce_loss(hs, Ws, ht, Wt, y, 2.0, 0.85, 8)
    assert abs(float(loss) - (0.85 * 4 * float(kl) + 0.15 * float(ce))) < 1e-5
    ev = M.chunked_eval_terms(hs.detach(), Ws.detach(), ht, Wt, y, 8)
    assert ev["n"] == int((y != -100).sum()) and ev["kl_t_s"] >= 0 and ev["kl_s_t"] >= 0
    return {"chunks": [1, 8, 37, 100], "temperatures": [1.0, 2.0], "max_atol": 1e-5}


# ------------------------------------------------------------------------------------------------ V-head order (A1 amendment 2)
@test
def v_head_layout_switch_tiled_vs_grouped(work):
    # explicit mapping semantics of the two layouts
    x = torch.arange(2.0).view(1, 1, 2, 1)                                  # K heads 0,1
    assert M.expand_heads(x, 2, tiled=True).flatten().tolist() == [0, 1, 0, 1]      # head t -> k group t % Hk
    assert M.expand_heads(x, 2, tiled=False).flatten().tolist() == [0, 0, 1, 1]     # head t -> k group t // rep
    assert M.expand_heads(x, 1, tiled=True).equal(x)
    perm = M.v_head_perm(2, 4)
    assert sorted(perm.tolist()) == [0, 1, 2, 3] and perm.tolist() == [0, 2, 1, 3]
    # config auto-switch: equal heads -> grouped path unchanged (2B); 16/32-style -> tiled (4B)
    s2, s4 = student_of("2b_like", work), student_of("4b_like", work)
    assert s2.cfg.v_tiled is False and s4.cfg.v_tiled is True
    assert student_of("4b_like", work, v_order="grouped").cfg.v_tiled is False
    # model-level equivalence on the un-rotated teacher (fp32): grouped(orig) == tiled(permuted); tiled(orig) != grouped(orig)
    r4 = T.check_v_order(fixtures(work)["4b_like"][0], "cpu")
    assert r4["status"] == "pass", r4
    r2 = T.check_v_order(fixtures(work)["2b_like"][0], "cpu")
    assert r2["status"] == "skip", r2
    # equal-head model: the switch has no effect on the student forward (2B behaviour unchanged)
    ids = torch.from_numpy(tiny_ids(TINY_VOCAB, 1, 40, 2))
    a = student_of("2b_like", work, v_order="grouped")
    b = student_of("2b_like", work, v_order="tiled")
    with torch.no_grad():
        ha, _ = a(ids)
        hb, _ = b(ids)
    assert torch.equal(ha, hb)
    # 4B-like student: the switch changes the forward (it is not a no-op), and training runs in both layouts
    g4 = student_of("4b_like", work, v_order="grouped")
    with torch.no_grad():
        h_t, _ = s4(ids)
        h_g, _ = g4(ids)
    assert float((h_t - h_g).abs().max()) > 1e-4
    t4 = teacher_of("4b_like", work)
    for st in (s4, g4):
        rr = T.check_fwd_bwd(st, t4, M.param_groups(st), ids[:, :33].repeat(2, 1), ns())
        assert rr["status"] == "pass", rr
    return {"v_order": {"4b_like_unpermuted_maxdiff": r4["tiled_vs_grouped_unpermuted_maxdiff"],
                        "4b_like_permuted_maxdiff": r4["tiled_permuted_vs_grouped_maxdiff"]}, "2b_like": r2["status"]}


@test
def hadamard_fold_roundtrip_and_blocks(work):
    s = student_of("2b_like", work)
    f = s.fold
    assert f.block == 512
    for w in f.signs:
        assert w % 512 == 0
        x = torch.randn(3, w)
        assert torch.allclose(f.unfold_rows(f.fold(x)), x, atol=1e-4)
    return {"widths": sorted(int(w) for w in f.signs)}


# ------------------------------------------------------------------------------------------------ hook / checkpoint recompute safety
@test
def hooks_and_activation_checkpointing_recompute_safe(work):
    t = teacher_of("2b_like", work)
    ids = torch.from_numpy(tiny_ids(TINY_VOCAB, 2, 33, 3))
    res = {}
    for ck in (False, True):
        s = student_of("2b_like", work)
        groups = M.param_groups(s)
        M.set_checkpointing(s, ck)
        st = M.ActStats(s)
        s.train()
        T.micro_fwd_bwd(s, t, ids, ns())
        st.remove()
        res[ck] = (dict(st.rms), st.calls, {n: p.grad.clone() for g in groups.values() for n, p in g})
    assert res[False][0] == res[True][0], "ActStats overwrote different values after recompute"
    nb = len(s.blocks)
    # non-reentrant checkpointing may stop the recompute early, so a hook runs between nb and 2*nb times; the stored values must not care
    assert res[False][1] == nb and nb <= res[True][1] <= 2 * nb, (res[False][1], res[True][1])
    s.eval()
    st2 = M.ActStats(s)
    with torch.no_grad():
        s(ids)
        first = dict(st2.rms)
        s(ids)
    assert st2.rms == first and st2.calls == 2 * nb, "hook is not idempotent under repeated forwards"
    st2.remove()
    worst = max(float((res[False][2][n] - res[True][2][n]).abs().max()) for n in res[False][2])
    assert worst < 1e-5, worst
    return {"hook_calls_no_ckpt": res[False][1], "hook_calls_ckpt": res[True][1], "blocks": nb, "max_grad_diff": worst}


# ------------------------------------------------------------------------------------------------ StopController
def _ctl(**kw):
    return T.StopController(T.StopCfg(**kw))


@test
def stop_controller_all_branches(work):
    seen = {}
    c = _ctl()
    seen["div_nan"] = c.on_step(1, float("nan")).rule
    c = _ctl()
    d = None
    for i in range(1, 30):
        d = c.on_step(i, 1.0 if i <= 3 else 5.0) or d
    seen["div_loss"] = d.rule
    c = _ctl()
    d = None
    for i in range(1, 40):
        d = c.on_step(i, 1.0, {"scales": 1.0 if i < 30 else 500.0}) or d
    seen["div_gn"] = d.rule
    c = _ctl(abort_step=100)
    c.on_eval(0, {"kl": 1.0}, "light")
    seen["abort"] = c.on_eval(100, {"kl": 0.99}, "light").rule
    c = _ctl(abort_step=100)
    c.on_eval(0, {"kl": 1.0}, "light")
    assert c.on_eval(100, {"kl": 0.9}, "light") is None
    c = _ctl()
    c.on_eval(0, {"kl": 1.0}, "light")
    c.on_eval(25, {"kl": 0.5}, "light")
    c.on_eval(50, {"kl": 0.6}, "light")
    seen["worsen"] = c.on_eval(75, {"kl": 0.7}, "light").rule
    c = _ctl(abort_step=10)
    c.on_eval(0, {"kl": 1.0, "ood_ppl": 9.0}, "full")
    assert c.on_eval(100, {"kl": 0.4, "ood_ppl": 9.0}, "full") is None
    dd = c.on_eval(200, {"kl": 0.3, "ood_ppl": 9.0}, "full")
    seen["success"] = dd.rule
    assert dd.export == "last"
    c = _ctl(abort_step=10, success_kl_ratio=0.0001)
    c.on_eval(0, {"kl": 1.0, "ood_ppl": 9.0}, "full")
    c.full_hist.append((0, 9.0, 5.0))
    c.on_eval(25, {"kl": 0.9, "ood_ppl": 9.5}, "full", 4.0)
    seen["overfit"] = c.on_eval(50, {"kl": 0.85, "ood_ppl": 10.0}, "full", 3.0).rule
    c = _ctl(abort_step=10)
    c.on_eval(0, {"kl": 1.0}, "light")
    c.on_eval(50, {"kl": 0.5}, "light")
    c.on_eval(100, {"kl": 0.4999}, "light")
    c.on_eval(160, {"kl": 0.4998}, "light")
    seen["plateau"] = c.on_eval(200, {"kl": 0.4997}, "light").rule
    c = _ctl(max_seconds=60)
    assert c.on_time(10) is None
    seen["budget_time"] = c.on_time(61).rule
    c = _ctl(rate_eur_h=3.0, max_eur=1.0)
    assert c.on_time(60) is None
    seen["budget_eur"] = c.on_time(0.34 * 3600).rule
    c.on_eval(0, {"kl": 1.0}, "light")
    c.on_step(1, 2.0, {"scales": 1.0})
    c2 = _ctl()
    c2.load_state(json.loads(json.dumps(c.state())))
    assert c2.state() == c.state()                                         # state round-trips through JSON
    assert set(seen.values()) == {"divergence", "abort_step100", "worsen", "success", "overfit", "plateau", "budget_time", "budget_eur"}
    assert seen["div_nan"] == seen["div_loss"] == seen["div_gn"] == "divergence"
    return seen


# ------------------------------------------------------------------------------------------------ special tokens
@test
def special_tokens_asserted_everywhere(work):
    assert sorted(n3a1_config.SPECIAL_TOKENS) == [248045, 248046, 248068, 248069]
    o, r = fixtures(work)["2b_like"]
    st = M.GGUFTensorStore(r)
    try:
        toks = {k: v for k, _, v in st.hdr["kv"]}["tokenizer.ggml.tokens"][1]
        n3a1_config.assert_special_tokens_in_vocab(toks)
        bad = list(toks)
        bad[248046] = b"<|oops|>"
        try:
            n3a1_config.assert_special_tokens_in_vocab(bad)
            raise RuntimeError("vocab assert did not fire")
        except AssertionError:
            pass
    finally:
        st.close()
    D.assert_special_tokens(D.FakeByteTokenizer())

    class Broken(D.FakeByteTokenizer):
        def token_to_id(self, s):
            return 5 if s == "<|im_end|>" else super().token_to_id(s)

    try:
        D.assert_special_tokens(Broken())
        raise RuntimeError("tokenizer assert did not fire")
    except AssertionError:
        pass
    rows = np.array([[1, 2, 3, 248045, 248046, 248068, 248069]])
    n3a1_config.assert_special_tokens_in_calib(rows)
    try:
        n3a1_config.assert_special_tokens_in_calib(rows[:, :5])
        raise RuntimeError("calib assert did not fire")
    except AssertionError:
        pass
    return {"ids": sorted(n3a1_config.SPECIAL_TOKENS)}


@test
def env_hub_kernels_guard(work):
    assert os.environ["USE_HUB_KERNELS"] == "NO"
    M.assert_no_hub_kernels()

    class Cfg:
        use_kernels = True

    try:
        M.assert_no_hub_kernels(Cfg())
        raise RuntimeError("use_kernels guard did not fire")
    except AssertionError:
        pass
    Cfg.use_kernels = False
    M.assert_no_hub_kernels(Cfg())
    env = T.check_env("cpu", require_fla=False)
    assert env["status"] == "pass"
    try:
        import fla  # noqa: F401
        have = True
    except Exception:  # noqa: BLE001
        have = False
    req = T.check_env("cpu", require_fla=True)
    assert (req["status"] == "pass") == have, req            # fla mandatory: hard fail when missing
    return {"fla_importable_here": have, "causal_conv1d": env["causal_conv1d"][:7]}


# ------------------------------------------------------------------------------------------------ runner
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", default="", help="comma separated substrings of test names")
    ap.add_argument("--report", type=Path, default=HERE / "verify_offline_report.json")
    ap.add_argument("--keep", action="store_true", help="keep the temp dir")
    a = ap.parse_args(argv)
    import verify_offline_io as IO
    IO.bind(sys.modules[__name__])
    tests = TESTS + IO.TESTS
    sel = [s for s in a.only.split(",") if s]
    if sel:
        tests = [t for t in tests if any(s in t.__name__ for s in sel)]
    base = Path(os.environ.get("TMP") or tempfile.gettempdir())
    base.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="klqat_verify_", dir=str(base)))
    t00 = time.time()
    fails = 0
    try:
        for fn in tests:
            t0 = time.time()
            rec = {"test": fn.__name__}
            try:
                rec["detail"] = fn(work)
                rec["status"] = "PASS"
            except BaseException as e:  # noqa: BLE001
                rec.update(status="FAIL", error=f"{type(e).__name__}: {e}"[:600], trace=traceback.format_exc()[-900:])
                fails += 1
            rec["seconds"] = round(time.time() - t0, 2)
            RESULTS.append(rec)
            print(f"{rec['status']}  {rec['test']}  ({rec['seconds']}s)", flush=True)
            if rec["status"] == "FAIL":
                print("   ", rec["error"], flush=True)
    finally:
        if not a.keep:
            shutil.rmtree(work, ignore_errors=True)
    summary = {"passed": sum(r["status"] == "PASS" for r in RESULTS), "failed": fails, "total": len(RESULTS),
               "seconds": round(time.time() - t00, 1), "torch": torch.__version__, "device": "cpu",
               "scope": "tiny random-weight fixtures only; NOT a measurement of the real 2B/4B models"}
    a.report.write_text(json.dumps({"summary": summary, "results": RESULTS}, indent=1, sort_keys=True, default=str) + "\n",
                        encoding="utf-8", newline="\n")
    print(json.dumps(summary))
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())