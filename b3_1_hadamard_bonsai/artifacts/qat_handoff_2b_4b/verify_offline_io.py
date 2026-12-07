"""Second half of verify_offline: data pipeline, GGUF export round-trip, CLI end-to-end (resume determinism, gates).

Imported by verify_offline.py (`bind()` hands over its helpers). Not meant to be run on its own.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import torch

import klqat_data as D
import klqat_export as X
import klqat_model as M
import klqat_train as T
import n3a1_config

V = None          # verify_offline module (helpers: fixtures, student_of, ns, TINY_VOCAB, DIMS)
TESTS: list = []


def bind(mod) -> None:
    global V
    V = mod


def test(fn):
    TESTS.append(fn)
    return fn


# ------------------------------------------------------------------------------------------------ data
@test
def data_chat_template_ngram_dedup_and_packing(work):
    r = D.ChatRenderer()
    txt = r.render([{"role": "system", "content": "be brief"}, {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": "hello"}])
    assert txt.startswith("<|im_start|>system\nbe brief<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"), txt[:120]
    assert txt.rstrip().endswith("hello<|im_end|>"), txt[-60:]
    ids = D.FakeByteTokenizer().encode_batch([txt])[0]
    assert {248045, 248046}.issubset(set(ids))
    assert D.clean_messages([{"role": "user", "content": "a<|im_end|>b"}, {"role": "assistant", "content": "x"}]) is None
    assert D.clean_messages([{"role": "user", "content": "q"}]) is None                      # must end with assistant
    rng = np.random.default_rng(0)
    held = rng.integers(0, 50000, 300)
    idx = D.GramIndex(32)
    idx.add(held)
    train_bad = np.concatenate([rng.integers(0, 50000, 100), held[100:132], rng.integers(0, 50000, 100)])   # exactly 32 shared
    train_ok = np.concatenate([rng.integers(0, 50000, 100), held[100:131], rng.integers(0, 50000, 100)])    # only 31 shared
    assert idx.hit(train_bad) and not idx.hit(train_ok)
    sm = D.GramIndex(8)
    sm.add(np.arange(100, 120))
    one = np.concatenate([[7, 8, 9], np.arange(100, 108), [5, 6, 4]])           # exactly one shared window (8 tokens)
    run = np.concatenate([[7, 8, 9], np.arange(100, 109), [5, 6, 4]])           # shared run of 9 tokens = 2 windows
    assert sm.hit(one) and sm.hit(run) and not sm.hit(one, 2) and sm.hit(run, 2)
    h = D.ngram_hashes(np.arange(40), 32)
    assert h.shape == (9,) and len(np.unique(h)) == 9
    rows, used = D.pack_rows([np.arange(30), np.arange(50), np.arange(70)], 64, 10, 4096)
    assert rows.shape[1] == 64 and rows.dtype == np.int32 and rows.shape[0] >= 2 and len(used) == 3
    small = D.GramIndex(8)
    a = np.arange(20)
    small.add(a)
    bp = np.arange(1000, 1020)
    small.add(bp)
    small.remove_hashes(D.ngram_hashes(bp, 8))
    assert small.hit(np.concatenate([[999], a[:8]])) and not small.hit(bp)
    return {"template_prefix_ok": True, "gram32_boundary": "32 hit / 31 no hit"}


_ALNUM = np.array(list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"))


def _words(rng, n, vocab=None):
    """n pseudo-words of 6 random alphanumerics (fresh each call: no accidental 8-gram collisions at byte level)."""
    ch = rng.choice(_ALNUM, size=(n, 6))
    return " ".join("".join(r) for r in ch)


def make_mirror(root: Path, seed: int = 0) -> dict:
    """Tiny local parquet mirror of every source of klqat_data.SOURCES/OOD_SOURCES (random words, no real data)."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    rng = np.random.default_rng(seed)
    vocab = [f"w{i}x" for i in range(3000)]

    def put(src, path, table):
        p = root / src.repo.replace("/", "__") / path
        p.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, str(p))

    docs = {}
    for s in D.SOURCES:
        for which, path in (("train", s.train_file), ("held", s.held_file)):
            n = 60
            if s.kind == "text":
                col = [_words(rng, 400, vocab) for _ in range(n)]
                put(s, path, pa.table({"text": col}))
            elif s.kind == "code":
                col = [_words(rng, 400, vocab) for _ in range(n)]
                put(s, path, pa.table({"code": col, "license": ["mit" if i % 4 else "gpl-3.0" for i in range(n)]}))
            elif s.kind == "chat":
                col = [[{"role": "user", "content": _words(rng, 4)}, {"role": "assistant", "content": _words(rng, 6)}]
                       for _ in range(n)]
                put(s, path, pa.table({"messages": col}))
            else:
                put(s, path, pa.table({"problem": [_words(rng, 4) for _ in range(n)],
                                       "generated_solution": [_words(rng, 6) for _ in range(n)]}))
            docs[(s.name, which)] = col if s.kind != "qa" else None
    for s in D.OOD_SOURCES:
        if s.kind == "text":
            put(s, s.ood_file, pa.table({"text": [_words(rng, 120, vocab) for _ in range(60)]}))
        else:
            put(s, s.ood_file, pa.table({"question": [_words(rng, 4) for _ in range(60)],
                                         "answer": [_words(rng, 6) for _ in range(60)]}))
    # leakage plant: copy the first 3 held-out fineweb docs into the train shard (must be dropped by the 32-gram check)
    sw = D.SOURCES[0]
    held = pq.read_table(str(root / sw.repo.replace("/", "__") / sw.held_file)).to_pydict()["text"]
    tr_p = root / sw.repo.replace("/", "__") / sw.train_file
    tr = pq.read_table(str(tr_p)).to_pydict()["text"]
    pq.write_table(pa.table({"text": held[:3] + tr}), str(tr_p))
    return {"planted_docs": 3}


@test
def data_build_end_to_end_with_fake_tokenizer_and_planted_leak(work):
    mirror = work / "mirror"
    plant = make_mirror(mirror)
    out = work / "data"
    rc = D.main(["build", "--fake-tokenizer", "--local-root", str(mirror), "--out", str(out), "--seq", "64", "--train-tokens", "5200",
                 "--heldout-rows-per-domain", "4", "--ood-rows-per-source", "4", "--ood-len", "512", "--max-doc-tokens", "2048"])
    assert rc == 0, rc
    man = json.loads((out / "data_manifest.json").read_text(encoding="utf-8"))
    # only held-out docs that actually fed the held-out ROWS (the first one at this size) are indexed, so >= 1 planted doc must go
    assert man["dedup"]["text"]["dropped_32gram"] >= 1, man["dedup"]["text"]
    assert man["dedup_policy"]["policy_8gram_ok"] is True
    assert D.main(["verify-disjoint", "--data", str(out)]) == 0
    tr = np.load(out / "train_ids.npy")
    assert tr.shape[1] == 65 and set(json.loads((out / "train_meta.json").read_text())["domains"]) == {"text", "code", "chat", "reason"}
    assert {248045, 248046}.issubset(set(np.unique(tr).tolist()))
    assert man["special_tokens"]["special_ids"] == [248045, 248046, 248068, 248069]
    # independent re-check: chat/reason domains carry the 4 special ids in the HELD-OUT rows
    n3a1_config.assert_special_tokens_in_calib(np.load(out / "heldout_ids.npy"))
    # remap ids into the tiny vocab for the training e2e (test-only; real runs use the real tokenizer ids)
    tiny = work / "data_tiny"
    tiny.mkdir()
    for n in ("train", "heldout", "ood"):
        np.save(tiny / f"{n}_ids.npy", (np.load(out / f"{n}_ids.npy").astype(np.int64) % V.TINY_VOCAB).astype(np.int32))
        (tiny / f"{n}_meta.json").write_text((out / f"{n}_meta.json").read_text(encoding="utf-8"), encoding="utf-8", newline="\n")
    return {"train_rows": man["counts"]["train_rows"], "planted_docs_dropped_32gram": man["dedup"]["text"]["dropped_32gram"],
            "frac_8gram": man["dedup_policy"]["frac_8gram"]}


# ------------------------------------------------------------------------------------------------ GGUF export round trip
def _reader_fields(path: Path) -> dict:
    import gguf
    rd = gguf.GGUFReader(str(path))
    return rd, {k: f for k, f in rd.fields.items()}


def _raw(f) -> bytes:
    return b"".join(bytes(f.parts[i]) for i in f.data)


@test
def gguf_export_roundtrip_zero_leak_and_metadata(work):
    import gguf
    from safetensors.torch import save_file
    o, rot = V.fixtures(work)["4b_like"]
    s = V.student_of("4b_like", work)
    t = V.teacher_of("4b_like", work)
    groups = M.param_groups(s)
    ids = torch.from_numpy(np.random.default_rng(1).integers(0, V.TINY_VOCAB, (2, 65)))
    T.check_learning(s, t, groups, ids, V.ns(), "cpu", steps=10)           # move latents/scales so the pack is NOT the warm start
    gen = torch.Generator().manual_seed(9)
    with torch.no_grad():                                                     # force off-grid latents/scales: levels must move
        for _, kd, obj in s.named_gguf_tensors():
            if kd == "quant":
                obj.weight.add_(0.5 * obj.weight.std() * torch.randn(obj.weight.shape, generator=gen))
                obj.d.mul_(0.7 + 0.6 * torch.rand(obj.d.shape, generator=gen))
    pack = M.model_to_pack(s)
    changed = sum(int((pack[k] != M.model_to_pack(V.student_of("4b_like", work))[k]).any()) for k in pack if k.endswith(".q"))
    assert changed > 0, "training did not change any level (test would be vacuous)"
    pp = work / "pack.safetensors"
    save_file(pack, str(pp))
    out = work / "exported.gguf"
    rep = X.export(pp, rot, out, work / "export_report.json")
    leak = rep["leak_self_check"]
    assert leak["zero_leak"] and leak["groups_with_leak"] == 0 and leak["max_abs_roundtrip_diff"] == 0.0, leak
    r_t, f_t = _reader_fields(rot)
    r_o, f_o = _reader_fields(out)
    p_t = {k: _raw(v) for k, v in f_t.items() if k.startswith("prism.hadamard.")}
    p_o = {k: _raw(v) for k, v in f_o.items() if k.startswith("prism.hadamard.")}
    assert p_t and p_t == p_o, "prism.hadamard.* changed"
    assert int(f_o["prism.hadamard.version"].parts[f_o["prism.hadamard.version"].data[0]][0]) == 2
    assert int(f_o["prism.hadamard.block_size"].parts[f_o["prism.hadamard.block_size"].data[0]][0]) == 512
    assert bool(f_o["prism.hadamard.tied_output"].parts[f_o["prism.hadamard.tied_output"].data[0]][0]) is True
    non_p_t = {k: _raw(v) for k, v in f_t.items() if not k.startswith("prism.") and not k.startswith("GGUF.")}
    non_p_o = {k: _raw(v) for k, v in f_o.items() if not k.startswith("prism.") and not k.startswith("GGUF.")}
    assert non_p_t == non_p_o, "non-prism metadata changed"
    toks = f_o["tokenizer.ggml.tokens"]
    for tid, text in n3a1_config.SPECIAL_TOKENS.items():
        assert bytes(toks.parts[toks.data[tid]]).decode("utf-8") == text, tid
    names = {x.name: x for x in r_o.tensors}
    assert "output.weight" not in names
    for n, x in names.items():
        if n.endswith(("ssm_alpha.weight", "ssm_beta.weight", "ssm_a", "ssm_dt.bias", "ssm_conv1d.weight", "norm.weight")):
            assert x.tensor_type == gguf.GGMLQuantizationType.F32, (n, x.tensor_type)
    q_names = [n for n in names if n.endswith(".weight") and "norm" not in n and "ssm_alpha" not in n and "ssm_beta" not in n
               and "conv1d" not in n]
    assert all(names[n].tensor_type == gguf.GGMLQuantizationType.F16 for n in q_names) and len(q_names) > 5
    # independent leak check straight from the file bytes (not through the exporter's own store): PQ2_0 fixed point
    worst = 0.0
    for n in q_names:
        w = np.asarray(names[n].data, dtype=np.float16)
        w2 = w.reshape(w.shape[0], -1).astype(np.float32)
        worst = max(worst, float(np.abs(X.pq2_0_reference_roundtrip(w2) - w2).max()))
        g = w2.reshape(w2.shape[0], -1, 128)
        assert ((g == 0) | (np.abs(g) == np.abs(g).max(-1, keepdims=True))).all(), f"{n}: more than 3 levels per group"
    assert worst == 0.0
    # negative cases: the exporter must refuse bad packs
    bad = dict(pack)
    k0 = next(k for k in bad if k.endswith(".q"))
    bq = bad[k0].clone()
    bq.view(-1)[0] = 2
    bad[k0] = bq
    save_file(bad, str(work / "bad_q.safetensors"))
    try:
        X.export(work / "bad_q.safetensors", rot, work / "bad.gguf")
        raise RuntimeError("exporter accepted q outside {-1,0,1}")
    except AssertionError:
        pass
    bad = dict(pack)
    kd = k0[:-2] + ".d"
    bad[kd] = bad[kd].float()
    save_file(bad, str(work / "bad_d.safetensors"))
    try:
        X.export(work / "bad_d.safetensors", rot, work / "bad2.gguf")
        raise RuntimeError("exporter accepted a float32 d")
    except AssertionError:
        pass
    return {"ternary_tensors": rep["ternary_tensors"], "levels_changed_vs_warm_start_tensors": changed,
            "groups": leak["groups"], "prism_keys": len(p_o), "max_roundtrip_diff_numpy_port": worst,
            "note": "numpy port of quantize_row_pq2_0_ref; the real llama-quantize + PPL leak is NOT EXECUTED"}


# ------------------------------------------------------------------------------------------------ CLI end-to-end
def _train_args(work: Path, out: Path, extra=()):
    o, rot = V.fixtures(work)["4b_like"]
    return ["train", "--teacher-gguf", str(o), "--student-gguf", str(rot), "--data", str(work / "data_tiny"), "--out", str(out),
            "--device", "cpu", "--dtype", "fp32", "--grid", "fp16", "--gdn-backend", "torch", "--steps", "4", "--rows", "2",
            "--micro-rows", "1", "--warmup", "1", "--ckpt-every", "1", "--eval-every", "1000", "--full-eval-every", "1000",
            "--light-rows", "4", "--eval-batch", "2", "--ce-chunk", "64", "--tok-s-floor", "0", "--abort-step", "1000",
            "--lr-scales", "1e-3", "--lr-latent", "1e-3", *extra]


def _load_pack(p: Path) -> dict:
    from safetensors.torch import load_file
    return load_file(str(p))


@test
def cli_resume_from_is_deterministic_micro_tandas(work):
    # Diagnosis (A2): two UNINTERRUPTED runs already differ in token_embd (233/524288 values, ~4e-11) with the default multi-threaded CPU
    # reductions (embedding/head backward), i.e. thread-order float non-associativity, not a resume bug. With 1 intra-op thread two
    # uninterrupted runs are bit-identical, so the comparison below stays strictly bitwise under a deterministic backend.
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        return _resume_determinism_body(work)
    finally:
        torch.set_num_threads(prev_threads)


def _resume_determinism_body(work):
    a, b = work / "run_a", work / "run_b"
    assert T.main(_train_args(work, a)) == 0
    fa = json.loads((a / "final.json").read_text())
    assert fa["rule"] == "completed" and fa["step"] == 4 and fa["done"] is True, fa
    assert T.main(_train_args(work, b, ["--max-steps-this-run", "2"])) == 0
    f1 = json.loads((b / "final.json").read_text())
    assert f1["rule"] == "tanda_end" and f1["step"] == 2 and f1["done"] is False and (b / "resume.pt").exists(), f1
    assert not (b / "pack_last.safetensors").exists()
    assert T.main(_train_args(work, b, ["--resume-from", str(b / "resume.pt")])) == 0
    f2 = json.loads((b / "final.json").read_text())
    assert f2["rule"] == "completed" and f2["step"] == 4, f2
    pa, pb = _load_pack(a / "pack_last.safetensors"), _load_pack(b / "pack_last.safetensors")
    assert pa.keys() == pb.keys()
    bad = [k for k in pa if not torch.equal(pa[k], pb[k])]
    assert not bad, f"resume not bit-identical: {bad[:4]}"
    la = [json.loads(x) for x in (a / "train_log.jsonl").read_text().splitlines()]
    lb = [json.loads(x) for x in (b / "train_log.jsonl").read_text().splitlines()]
    assert [x["loss"] for x in la] == [x["loss"] for x in lb], "per-step losses differ after resume"
    sa = torch.load(a / "resume.pt", map_location="cpu", weights_only=True)
    sb = torch.load(b / "resume.pt", map_location="cpu", weights_only=True)
    badm = [k for k in sa["model"] if not torch.equal(sa["model"][k], sb["model"][k])]
    assert not badm, f"resume.pt model state differs: {badm[:4]}"
    ok_opt = all(torch.equal(sa["opt"]["state"][i][k], sb["opt"]["state"][i][k]) for i in sa["opt"]["state"] for k in ("exp_avg", "exp_avg_sq"))
    assert ok_opt, "Adam moments differ after resume"
    return {"steps": 4, "tandas": "2+2", "bit_identical_pack": True, "bit_identical_adam_state": True, "losses": [x["loss"] for x in la]}


@test
def cli_minute2_gate_and_fla_requirement_abort(work):
    out = work / "run_gate"
    rc = T.main(_train_args(work, out, ["--tok-s-floor", "1e12"]))
    assert rc == T.EXIT_GATE
    g = json.loads((out / "gate_minute2.json").read_text())
    assert g["status"] == "fail" and "throughput" in g["reason"], g
    assert not (out / "resume.pt").exists() and not (out / "pack_last.safetensors").exists()    # aborted before any optimiser step
    try:
        import fla  # noqa: F401
        have = True
    except Exception:  # noqa: BLE001
        have = False
    res = {"minute2_abort": g["reason"][:60]}
    if not have:
        out2 = work / "run_nofla"
        rc2 = T.main(_train_args(work, out2, ["--require-fla"]))
        assert rc2 == T.EXIT_GATE
        res["require_fla_without_fla"] = "exit 3"
    return res


@test
def cli_gate0_on_tiny_models(work):
    out = work / "gate0_out"
    rc = T.main(["gate0", "--out", str(out), "--device", "cpu", "--grid", "fp16"])
    recs = json.loads((out / "gate0.json").read_text())
    assert rc == 0 and not [r for r in recs if r["status"] == "fail"], recs
    done = {(r["check"], r.get("model")): r["status"] for r in recs}
    for key in (("ste_exact", "2b_like"), ("ste_exact", "4b_like"), ("v_order", "4b_like"), ("fwd_bwd", "4b_like"),
                ("learning_signal", "2b_like")):
        assert done[key] == "pass", (key, done)
    return {"checks": {f"{c}/{m}": s for (c, m), s in done.items()}}


@test
def eval_and_export_clis_on_trained_pack(work):
    a = work / "run_a"
    if not (a / "pack_last.safetensors").exists():
        raise RuntimeError("needs cli_resume_from_is_deterministic_micro_tandas to run first")
    o, rot = V.fixtures(work)["4b_like"]
    outg = work / "cli_export.gguf"
    from klqat_export import main as xmain
    assert xmain(["--pack", str(a / "pack_last.safetensors"), "--template-gguf", str(rot), "--out", str(outg),
                  "--report", str(work / "cli_export.json")]) == 0
    rep = json.loads((work / "cli_export.json").read_text())
    assert rep["leak_self_check"]["zero_leak"] is True
    from klqat_eval import main as emain
    assert emain(["--teacher-gguf", str(o), "--student-gguf", str(outg), "--data", str(work / "data_tiny"), "--out", str(work / "eval.json"),
                  "--device", "cpu", "--dtype", "fp32", "--grid", "fp16", "--gdn-backend", "torch", "--batch", "2"]) == 0
    ev = json.loads((work / "eval.json").read_text())
    for sp in ("heldout", "ood"):
        allv = ev["splits"][sp]["all"]
        assert all(np.isfinite(allv[k]) for k in ("ppl", "kl_t_s", "kl_s_t")) and allv["kl_t_s"] >= 0
    return {"splits": sorted(ev["splits"]), "heldout_kl_finite": True,
            "note": "tiny random model: numbers are not meaningful, only that the pipeline runs"}


@test
def estimate_cli_runs_for_2b_and_4b(work):
    r2 = T.estimate("2b")
    r4 = T.estimate("4b")
    assert r2["params"]["layers"] == 24 and r2["params"]["gdn"] == 18 and r2["params"]["full"] == 6
    assert r4["params"]["layers"] == 32 and r4["params"]["gdn"] == 24 and r4["params"]["full"] == 8
    assert r4["vram_gib"]["total_with_15pct_fragmentation"] > r2["vram_gib"]["total_with_15pct_fragmentation"]
    assert "ESTIMATE" in r4["status"]
    return {"layers_2b_4b": [r2["params"]["layers"], r4["params"]["layers"]], "gdn_2b_4b": [r2["params"]["gdn"], r4["params"]["gdn"]]}
