"""Offline tests for b3_6 pruning pipeline on a TINY random Qwen3 (analog of prelude-base: d = Q*head_dim, GQA group 4).

teacher analog: L=6, d=128, ffn=384, Q=8, KV=2, head_dim=16, vocab=101 (real: 36/4096/12288/32/8/128/262145)
student analog "tiny": L=5, d=64, ffn=192, Q=4, KV=1, vocab=128 (real 2B: 30/2048/6144/16/4/262272), block 16 instead of 512.
"""
import os

os.environ["USE_HUB_KERNELS"] = "NO"

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "b3_6_prelude_prune_n3a1" / "scripts"))
import apply_plan_in_ram as AP  # noqa: E402
import check_pruned_model as CK  # noqa: E402
import eval_step0_kl as EV  # noqa: E402
import prune_lib as P  # noqa: E402
import prune_pass1_importance as P1  # noqa: E402
import prune_pass2_materialize as P2  # noqa: E402

TMP = tempfile.TemporaryDirectory()
BASE = Path(TMP.name)
TEACHER = BASE / "teacher"


def tearDownModule():
    TMP.cleanup()


def make_teacher():
    from safetensors.torch import save_file
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=101, hidden_size=128, intermediate_size=384, num_hidden_layers=6, num_attention_heads=8,
                      num_key_value_heads=2, head_dim=16, tie_word_embeddings=False, initializer_range=0.15, pad_token_id=100,
                      max_position_embeddings=256)
    m = Qwen3ForCausalLM(cfg)
    with torch.no_grad():  # non-trivial norm gains so channel scores are not degenerate
        for n, p in m.named_parameters():
            if "norm" in n:
                p.copy_(1.0 + 0.5 * torch.rand_like(p))
    m = m.to(torch.bfloat16)
    TEACHER.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in m.state_dict().items()}, str(TEACHER / "model.safetensors"))
    d = json.loads(cfg.to_json_string())
    d["architectures"] = ["Qwen3ForCausalLM"]  # as in the real prelude-base config
    (TEACHER / "config.json").write_text(json.dumps(d), encoding="utf-8")
    return m


def pass1(spec="tiny", tag="a", **kw):
    argv = ["--source", str(TEACHER / "model.safetensors"), "--spec", spec, "--out", str(BASE / f"plan_{tag}.json"),
            "--work-dir", str(BASE / f"work_{tag}"), "--synthetic-seqs", "8", "--seq-len", "16", "--chunk-seqs", "3", "--seed", "7"]
    for k, v in kw.items():
        argv += [f"--{k.replace('_', '-')}"] + ([] if v is True else [str(v)])
    return P1.run_pass1(P1.parse(argv))


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (TEACHER / "model.safetensors").exists():
            cls.model = make_teacher()
        cls.cfg = json.loads((TEACHER / "config.json").read_text())
        cls.td = P.teacher_dims(cls.cfg)


class TestMath(Base):
    def test_layer_sweep_matches_hf(self):
        from safetensors.torch import load_file
        state = load_file(str(TEACHER / "model.safetensors"))
        hf = P.model_from_state(self.cfg, state, dtype=torch.float32)
        ids = torch.randint(0, 101, (4, 16), generator=torch.Generator().manual_seed(3))
        with torch.no_grad():
            ref = hf.model(input_ids=ids).last_hidden_state.reshape(-1, 128)
            src = P.StateDictSource(state)
            x = src.get("model.embed_tokens.weight").float()[ids.reshape(-1)].contiguous()
            for l in range(6):
                x = P.forward_layer(x, P.load_layer_weights(src, l, "cpu"), self.td, 16, 3, "cpu")
            x = P.rms_norm(x, state["model.norm.weight"].float(), self.td["eps"])
        self.assertLess(float((x - ref).abs().max()), 2e-4)

    def test_choose_drop_constraints(self):
        bi = [0.0, 0.0, 0.5, 0.1, 0.1, 0.1, 0.1, 0.9, 0.0, 0.0]
        d = P.choose_drop(bi, 3)
        self.assertFalse({0, 1, 8, 9} & set(d))
        self.assertEqual(d, [3, 4, 6])  # 5 skipped: would create a run of 4,5,6 > 2 adjacent
        self.assertEqual(P.topk_sorted([1, 1, 1, 0], 2), [0, 1])

    def test_chunked_kl_zero_and_positive(self):
        h, W = torch.randn(10, 8), torch.randn(20, 8)
        self.assertAlmostEqual(EV.chunked_kl(h, W, h, W, 15, chunk=3), 0.0, places=5)
        self.assertGreater(EV.chunked_kl(h, W, torch.randn(10, 8), W, 15, chunk=3), 0.0)


class TestPipeline(Base):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.plan = pass1("tiny", "a")
        cls.out = BASE / "student"
        cls.p2 = P2.materialize(TEACHER / "model.safetensors", BASE / "plan_a.json", cls.out)

    def test_plan_deterministic_and_tiny(self):
        pass1("tiny", "b")
        self.assertEqual((BASE / "plan_a.json").read_bytes(), (BASE / "plan_b.json").read_bytes())
        self.assertLess((BASE / "plan_a.json").stat().st_size, 100_000)
        self.assertNotIn(b"\r\n", (BASE / "plan_a.json").read_bytes())
        P.load_plan(BASE / "plan_a.json")

    def test_plan_structure_and_divisibility_analog(self):
        t = self.plan["target"]
        self.assertEqual((t["L"], t["d"], t["ffn"], t["Q"], t["KV"], t["vocab"], t["tied"]), (5, 64, 192, 4, 1, 128, True))
        for v in (t["d"], t["ffn"], t["Q"] * t["head_dim"], t["KV"] * t["head_dim"]):
            self.assertEqual(v % t["block"], 0)
        self.assertEqual(len(self.plan["layer_map"]), 5)
        self.assertEqual(len(self.plan["layer_drop"]["dropped"]), 1)
        self.assertIn(self.plan["layer_drop"]["dropped"][0], (2, 3))  # edge layers 0,1,4,5 protected
        self.assertEqual(self.plan["calibration"]["kind"], "synthetic_random_SMOKE_ONLY")
        self.assertEqual(self.plan["res_idx"], sorted(set(self.plan["res_idx"])))
        for s in self.plan["layer_map"]:
            ly = self.plan["layers"][str(s)]
            self.assertEqual(ly["q_heads"], [h for g in ly["kv_groups"] for h in range(g * 4, g * 4 + 4)])

    def test_pass2_output_shapes_tied(self):
        from safetensors.torch import load_file
        st = load_file(str(self.out / "model.safetensors"))
        cfg = json.loads((self.out / "config.json").read_text())
        self.assertTrue(cfg["tie_word_embeddings"])
        self.assertEqual(cfg["vocab_size"], 128)
        self.assertNotIn("lm_head.weight", st)
        self.assertEqual(tuple(st["model.embed_tokens.weight"].shape), (128, 64))
        self.assertEqual(set(st), {n for n, _ in P.student_specs(self.plan)})
        for n, s in P.student_specs(self.plan):
            self.assertEqual(tuple(st[n].shape), tuple(s))
            self.assertEqual(st[n].dtype, torch.bfloat16)
        m = P.model_from_state(cfg, st, dtype=torch.float32)
        self.assertIs(m.lm_head.weight, m.model.embed_tokens.weight)
        with torch.no_grad():
            lg = m(input_ids=torch.randint(0, 101, (2, 16))).logits
        self.assertEqual(tuple(lg.shape), (2, 16, 128))
        self.assertTrue(torch.isfinite(lg).all())

    def test_gather_semantics_against_teacher(self):
        from safetensors.torch import load_file
        st, tc = load_file(str(self.out / "model.safetensors")), load_file(str(TEACHER / "model.safetensors"))
        res = torch.as_tensor(self.plan["res_idx"])
        s = self.plan["layer_map"][2]
        ly = self.plan["layers"][str(s)]
        ffn = torch.as_tensor(ly["ffn_idx"])
        self.assertTrue(torch.equal(st["model.layers.2.mlp.down_proj.weight"], tc[f"model.layers.{s}.mlp.down_proj.weight"][res][:, ffn]))
        self.assertTrue(torch.equal(st["model.embed_tokens.weight"][:101], tc["model.embed_tokens.weight"][:, res]))
        g = ly["kv_groups"][0]
        self.assertTrue(torch.equal(st["model.layers.2.self_attn.k_proj.weight"], tc[f"model.layers.{s}.self_attn.k_proj.weight"][g * 16:(g + 1) * 16][:, res]))

    def test_extra_vocab_rows_are_mean_and_ignored_by_kl(self):
        from safetensors.torch import load_file
        st = load_file(str(self.out / "model.safetensors"))
        E = st["model.embed_tokens.weight"]
        self.assertTrue(torch.equal(E[101], E[127]))
        self.assertLess(float((E[101].float() - E[:101].float().mean(0)).abs().max()), 0.05 * float(E.float().abs().max()) + 1e-3)
        cfg = json.loads((self.out / "config.json").read_text())
        ids = np.random.default_rng(0).integers(0, 101, (4, 16))
        a = P.model_from_state(cfg, st, dtype=torch.float32)
        st2 = {k: v.clone() for k, v in st.items()}
        st2["model.embed_tokens.weight"][101:] = 50.0
        b = P.model_from_state(cfg, st2, dtype=torch.float32)
        ht = EV.hidden_of(a, ids, "cpu")  # same inputs (ids < 101) so only the extra output rows differ
        W = a.lm_head.weight.detach().float()
        self.assertAlmostEqual(EV.chunked_kl(ht, W, ht, b.lm_head.weight.detach().float(), 101), 0.0, places=6)

    def test_parity_pass2_vs_in_ram(self):
        from safetensors.torch import load_file
        plan = P.load_plan(self.out / "pruning_plan.json")
        self.assertIsNotNone(plan["parity"])
        state = AP.load_teacher_state(TEACHER)
        out, scfg = AP.apply_plan(state, self.cfg, plan, verify=True)
        ref = load_file(str(self.out / "model.safetensors"))
        self.assertEqual(set(ref), set(out))
        for k in ref:
            self.assertEqual(P.tensor_bytes(ref[k]), P.tensor_bytes(out[k]), k)
        self.assertEqual(scfg, json.loads((self.out / "config.json").read_text()))
        self.assertEqual(AP.main(["--teacher-dir", str(TEACHER), "--plan", str(self.out / "pruning_plan.json"), "--compare-dir", str(self.out)]), 0)

    def test_parity_detects_difference(self):
        plan = P.load_plan(self.out / "pruning_plan.json")
        state = {k: v.clone() for k, v in AP.load_teacher_state(TEACHER).items()}
        s = plan["layer_map"][1]
        state[f"model.layers.{s}.mlp.up_proj.weight"] += 1
        with self.assertRaises(AssertionError):
            AP.apply_plan(state, self.cfg, plan, verify=True)

    def test_streaming_reader_equals_safetensors(self):
        from safetensors.torch import load_file
        ref = load_file(str(TEACHER / "model.safetensors"))
        src = P.open_source(TEACHER / "model.safetensors")
        for k in ref:
            self.assertTrue(torch.equal(src.get(k), ref[k]), k)
        self.assertTrue(torch.equal(src.read_rows("lm_head.weight", 5, 17), ref["lm_head.weight"][5:17]))
        self.assertTrue(torch.equal(src.rows_by_ids("lm_head.weight", [3, 99, 7]), ref["lm_head.weight"][[3, 99, 7]]))

    def test_check_pruned_model(self):
        np.save(BASE / "held.npy", np.random.default_rng(1).integers(0, 101, (3, 16)).astype(np.int32))
        rep = CK.check_model_dir(self.out, block=16, heldout=BASE / "held.npy", teacher_vocab=101)
        self.assertTrue(rep["ok"], rep["checks"])
        self.assertEqual(rep["stats"]["nonfinite_count"], 0)
        self.assertTrue(np.isfinite(rep["stats"]["initial_ppl"]["value"]))
        self.assertEqual(rep["stats"]["extra_rows"]["max_abs_diff_between_rows"], 0.0)
        bad = CK.check_model_dir(self.out, block=64, teacher_vocab=101)  # q_dim/kv_dim not multiples of 64
        self.assertFalse(bad["checks"]["divisibility_block"])

    def test_check_detects_nan(self):
        from safetensors.torch import load_file, save_file
        d = BASE / "student_nan"
        d.mkdir(exist_ok=True)
        st = load_file(str(self.out / "model.safetensors"))
        st["model.norm.weight"] = st["model.norm.weight"].clone()
        st["model.norm.weight"][0] = float("nan")
        save_file(st, str(d / "model.safetensors"))
        (d / "config.json").write_text((self.out / "config.json").read_text())
        rep = CK.check_model_dir(d, block=16, teacher_vocab=101)
        self.assertFalse(rep["checks"]["zero_nan_inf"])

    def test_tied_modes_norm_rescale_and_step0(self):
        state = AP.load_teacher_state(TEACHER)
        base, _ = AP.apply_plan(state, self.cfg, P.plan_variant(self.plan), verify=False)
        for mode in "BC":
            o, _ = AP.apply_plan(state, self.cfg, P.plan_variant(self.plan, tied_mode=mode), verify=False)
            self.assertFalse(torch.equal(o["model.embed_tokens.weight"], base["model.embed_tokens.weight"]))
            self.assertTrue(torch.isfinite(o["model.embed_tokens.weight"].float()).all())
        o, _ = AP.apply_plan(state, self.cfg, P.plan_variant(self.plan, norm_rescale="candidate"), verify=False)
        self.assertFalse(torch.equal(o["model.norm.weight"], base["model.norm.weight"]))
        self.assertTrue(all(v > 0 for v in self.plan["norm_rescale_candidate"].values()))
        ids = np.random.default_rng(2).integers(0, 101, (4, 16))
        res = EV.evaluate(state, self.cfg, self.plan, ids, drop_sets=[[2], [3]], log=lambda *_: None)
        names = {r["name"] for r in res}
        self.assertTrue({"baseline", "drop=[2]", "drop=[3]", "tied=B", "tied=C", "norm_rescale=candidate"} <= names)
        self.assertTrue(all(np.isfinite(r["kl_nats_per_token"]) and r["kl_nats_per_token"] >= -1e-6 for r in res))
        with self.assertRaises(AssertionError):
            P.plan_variant(self.plan, drop=[1, 2])  # wrong number of dropped layers

    def test_plan_variant_drop_changes_layer_map_only(self):
        other = [i for i in (2, 3) if i != self.plan["layer_drop"]["dropped"][0]][0]
        v = P.plan_variant(self.plan, drop=[other])
        self.assertNotIn(other, v["layer_map"])
        self.assertEqual(len(v["layer_map"]), 5)
        P.validate_plan(v, self.cfg)


class TestResume(Base):
    def test_resume_identical(self):
        full = pass1("tiny", "full")
        pass1("tiny", "res", stop_after_layer=2)
        self.assertTrue((BASE / "work_res" / "state.json").exists())
        self.assertFalse((BASE / "plan_res.json").exists())
        with self.assertRaises(SystemExit):  # previous state present, no --resume
            pass1("tiny", "res")
        res = pass1("tiny", "res", resume=True)
        self.assertEqual((BASE / "plan_full.json").read_bytes(), (BASE / "plan_res.json").read_bytes())
        self.assertEqual(full, res)

    def test_resume_with_sparse_checkpoints(self):
        pass1("tiny", "sp_full")
        pass1("tiny", "sp", stop_after_layer=3, ckpt_every=4)
        pass1("tiny", "sp", resume=True, ckpt_every=4)
        self.assertEqual((BASE / "plan_sp_full.json").read_bytes(), (BASE / "plan_sp.json").read_bytes())

    def test_resume_refuses_other_inputs(self):
        pass1("tiny", "fp", stop_after_layer=1)
        with self.assertRaises(SystemExit):
            pass1("tiny", "fp", resume=True, lm_head_weight=0.5)


class TestExtraHeads(Base):
    def test_group5_extra_head_wiring_and_zero_o(self):
        plan = pass1("tinyA", "ta", extra_q_zero_o=True)
        t = plan["target"]
        self.assertEqual((t["L"], t["Q"], t["KV"]), (6, 5, 1))
        self.assertEqual(plan["layer_drop"]["dropped"], [])
        for ly in plan["layers"].values():
            self.assertEqual(len(ly["q_heads"]), 5)
            g = ly["kv_groups"][0]
            native = set(range(g * 4, g * 4 + 4))
            self.assertEqual(len(ly["extra_q"]), 1)
            self.assertNotIn(ly["extra_q"][0], native)
            self.assertEqual(len(set(ly["q_heads"]) & native), 4)
        out = BASE / "student_a"
        P2.materialize(TEACHER / "model.safetensors", BASE / "plan_ta.json", out)
        from safetensors.torch import load_file
        st = load_file(str(out / "model.safetensors"))
        ly = plan["layers"]["0"]
        pos = ly["q_heads"].index(ly["extra_q"][0])
        o = st["model.layers.0.self_attn.o_proj.weight"]
        self.assertEqual(float(o[:, pos * 16:(pos + 1) * 16].abs().max()), 0.0)
        self.assertGreater(float(o[:, :16].abs().max() + o[:, 16:32].abs().max()), 0.0)
        state = AP.load_teacher_state(TEACHER)
        AP.apply_plan(state, self.cfg, P.load_plan(out / "pruning_plan.json"), verify=True)
        rep = CK.check_model_dir(out, block=16, teacher_vocab=101)
        self.assertTrue(rep["ok"], rep["checks"])

    def test_select_heads_policy_unit(self):
        sc = np.array([5, 5, 5, 5, 1, 1, 1, 1, 0, 0, 0, 0, 3, 0, 0, 0], dtype=float)  # 4 groups of 4, keep 2, group size 5
        km = np.eye(4, 8)
        kv, q, extra = P.select_heads(sc, km, 4, 2, 10)
        self.assertEqual(kv, [0, 1])  # group scores 20, 4, 0, 3
        self.assertEqual(len(q), 10)
        self.assertEqual(len(extra), 2)
        self.assertIn(12, extra)  # best dropped head
        self.assertTrue(all(h // 4 in (2, 3) for h in extra))


if __name__ == "__main__":
    unittest.main()
