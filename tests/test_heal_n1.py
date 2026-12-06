"""Pruebas (CPU, sin red, sin GPU, modelo diminuto) de los entregables previos del healing Nivel 1:
datos (dedup/empaquetado), LoRA propio, grupos y LR, optimizador con maestros fp32, CE por trozos, criterios de parada,
humo de entrenamiento + Gate 0, fusion sobre v2 (paridad numerica) y sondas de infraestructura (-Stage en seco, guard de coste).

    python -m unittest tests.test_heal_n1 -v        (o: python -m unittest discover -s tests -v)
"""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
SURG = ROOT / "b3_4_qwen4_9b_surgery"
sys.path[:0] = [str(SURG / "train"), str(SURG / "scripts")]

import heal_lib as H  # noqa: E402
import merge_heal_n1 as M  # noqa: E402
from tiny_model import build_tiny_checkpoint, build_tiny_data, build_tiny_model  # noqa: E402

torch.set_num_threads(2)


def tiny_session(dtype=torch.float32, seed=0, checkpoint=False, cfg=None):
    m = build_tiny_model(dtype, seed)
    return H.make_session(m, cfg or H.HealConfig(), "cpu", checkpointing=checkpoint)


def randomize_lora(sess, std=0.05, seed=1):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for _, p in sess.groups["lora"]:
            p.copy_(torch.randn(p.shape, generator=g) * std)


class TestDataUtils(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import heal_n1_data as D
        cls.D = D

    def test_rolling_hash_matches_windows(self):
        a = np.arange(40, dtype=np.int64)
        h = self.D.rolling_hashes(a, 8)
        self.assertEqual(len(h), 33)
        self.assertEqual(len(set(h.tolist())), 33)
        b = np.concatenate([np.full(5, 99), a[10:18], np.full(5, 98)])
        self.assertIn(self.D.rolling_hashes(a, 8)[10], self.D.rolling_hashes(b, 8))

    def test_ngram_hits_detects_planted_ngram_and_crossing_rows(self):
        rng = np.random.default_rng(0)
        held = rng.integers(0, 50000, (4, 64)).astype(np.int32)
        train = rng.integers(0, 50000, (10, 128)).astype(np.uint32)
        self.assertEqual(self.D.ngram_hits(train, held, 16), 0)
        train[3, 100:116] = held[2, 20:36]                # 16-grama plantado dentro de una fila
        self.assertEqual(self.D.ngram_hits(train, held, 16), 1)
        train[5, 120:128] = held[1, 0:8]                  # un 16-grama que cruza el limite entre filas 5 y 6
        train[6, 0:8] = held[1, 8:16]
        self.assertEqual(self.D.ngram_hits(train, held, 16), 2)

    def test_ngram_hit_stats_separates_boilerplate_from_rare_windows(self):
        rng = np.random.default_rng(1)
        held = rng.integers(0, 50000, (3, 64)).astype(np.int32)
        train = rng.integers(0, 50000, (60, 128)).astype(np.uint32)
        for r in range(0, 60, 2):                          # la misma ventana (cabecera de plantilla) en 30 filas
            train[r, :16] = held[0, :16]
        train[7, 50:66] = held[1, 10:26]                   # una ventana rara, una sola vez
        s = self.D.ngram_hit_stats(train, held, 16, boilerplate_min=20)
        self.assertEqual((s["boilerplate_hits"], s["boilerplate_distinct"]), (30, 1))
        self.assertEqual((s["suspect_hits"], s["suspect_distinct"]), (1, 1))
        self.assertEqual(self.D.ngram_hit_stats(train, held, 32)["hits"], 0)   # ninguna ventana de 32 tokens compartida

    def test_dedup_policy_constants(self):
        D = self.D
        self.assertLess(D.STRICT_MAX_OVERLAP, 1e-6)
        self.assertEqual(D.TEMPLATED_MAX_OVERLAP, 0.02)
        self.assertEqual(set(D.TEMPLATED_SOURCES), {"openr1_think", "ultrachat"})
        self.assertEqual(D.MAX_CHUNK_COVERAGE, 0.05)

    def test_pack_rows_uses_eos_and_drops_remainder(self):
        docs = [[5] * 10, [6] * 7, [7] * 20]
        rows = self.D.pack_rows(docs, row=8, eos=1)
        self.assertEqual(rows.shape, (5, 8))   # (10+7+20 + 3 EOS) = 40 tokens = 5 filas
        flat = rows.reshape(-1).tolist()
        self.assertEqual(flat.count(1), 3)
        self.assertEqual(flat[10], 1)
        self.assertEqual(flat[18], 1)

    def test_corpus_plan_matches_design(self):
        self.assertEqual(sum(v[1] for v in self.D.PLAN.values()), 24_000_000)
        by = {}
        for dom, n in self.D.PLAN.values():
            by[dom] = by.get(dom, 0) + n
        self.assertEqual({k: round(v / 24e6, 2) for k, v in by.items()}, {"en": 0.35, "es": 0.2, "code": 0.2, "think": 0.2, "chat": 0.05})
        self.assertEqual(self.D.ROW, 2048)


class TestLoss(unittest.TestCase):
    def test_chunked_ce_equals_full_ce_value_and_grads(self):
        torch.manual_seed(0)
        h = torch.randn(37, 16, requires_grad=True)
        W = torch.randn(50, 16, requires_grad=True)
        y = torch.randint(0, 50, (37,))
        y[[3, 20]] = -100
        a = H.chunked_ce(h, W, y, chunk=8)
        gh, gW = torch.autograd.grad(a, [h, W])
        b = F.cross_entropy(F.linear(h, W), y, ignore_index=-100)
        bh, bW = torch.autograd.grad(b, [h, W])
        self.assertAlmostEqual(float(a), float(b), places=5)
        self.assertTrue(torch.allclose(gh, bh, atol=1e-6) and torch.allclose(gW, bW, atol=1e-6))

    def test_load_balance_is_one_for_uniform_routing(self):
        logits = torch.zeros(64, 8)
        self.assertAlmostEqual(float(H.load_balance(logits, 2)), 1.0, places=5)


class TestLoRA(unittest.TestCase):
    def test_zero_init_is_identity_and_lora_changes_output(self):
        m = build_tiny_model()
        ids = torch.randint(2, 512, (2, 24))
        with torch.no_grad():
            base = m(input_ids=ids).logits
        sess = H.make_session(m, H.HealConfig(), "cpu", checkpointing=False)
        with torch.no_grad():
            self.assertTrue(torch.equal(m(input_ids=ids).logits, base))
        randomize_lora(sess)
        with torch.no_grad():
            self.assertGreater(float((m(input_ids=ids).logits - base).abs().max()), 1e-4)

    def test_lora_linear_equals_explicit_merge(self):
        base = torch.nn.Linear(12, 20, bias=False)
        l = H.LoRALinear(base, 4, 2.0)
        torch.nn.init.normal_(l.lora_B, std=0.1)
        x = torch.randn(5, 12)
        W = base.weight + l.delta()
        self.assertTrue(torch.allclose(l(x), F.linear(x, W), atol=1e-5))

    def test_expert_parametrization_equals_explicit_merge_and_has_grads(self):
        sess = tiny_session()
        randomize_lora(sess)
        exp = sess.model.model.layers[0].mlp.experts
        d = exp.parametrizations.gate_up_proj[0]
        want = exp.parametrizations.gate_up_proj.original.float() + d.delta()
        self.assertTrue(torch.allclose(exp.gate_up_proj, want, atol=1e-6))
        ids = torch.randint(2, 512, (2, 24))
        sess.model(input_ids=ids, labels=ids).loss.backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for _, p in sess.groups["lora"] if "parametrizations" in _))

    def test_lora_param_count_matches_formula(self):
        sess = tiny_session()
        cfg = H.HealConfig()
        cnt = H.group_counts(sess.groups)["lora"]
        lin = 0
        mc = sess.model.config
        for path, kind in sess.reg["linears"].items():
            mod = sess.model.get_submodule(path)
            lin += (mod.in_features + mod.out_features) * mod.r
        E, hdim, I = mc.num_experts, mc.hidden_size, mc.moe_intermediate_size
        exp = mc.num_hidden_layers * E * ((2 * I + hdim) * cfg.r_experts + (hdim + I) * cfg.r_experts)
        self.assertEqual(cnt, lin + exp)


class TestGroups(unittest.TestCase):
    def test_groups_are_disjoint_complete_and_frozen_rest(self):
        sess = tiny_session()
        names = [n for ps in sess.groups.values() for n, _ in ps]
        self.assertEqual(len(names), len(set(names)))
        trainable = {n for n, p in sess.model.named_parameters() if p.requires_grad}
        self.assertEqual(trainable, set(names))
        for must_freeze in ("lm_head.weight", "model.embed_tokens.weight"):
            self.assertNotIn(must_freeze, trainable)
        self.assertFalse(any("indexer" in n or "A_log" in n or "dt_bias" in n or "linear_attn.conv1d" in n for n in trainable))
        self.assertFalse(any(n.endswith(".base.weight") or ".original" in n for n in trainable))
        g = {k: {n for n, _ in v} for k, v in sess.groups.items()}
        self.assertTrue(all("ngram_embedding.weight" in n for n in g["ple_table"]) and len(g["ple_table"]) == 1)
        self.assertTrue(any("shared_expert_gate" in n for n in g["routers"]) and any(n.endswith("mlp.gate.weight") for n in g["routers"]))
        self.assertTrue(any("hyper_connection_mixer" in n for n in g["hc"]))
        self.assertTrue(all("lora" in n or "parametrizations" in n for n in g["lora"]))

    def test_lr_policy_separates_table_lora_and_conservative_shared_groups(self):
        lr = H.LR_POLICY
        conservative = [lr["ple_proj"], lr["routers"], lr["hc"], lr["norms"]]
        self.assertGreaterEqual(lr["ple_table"], 10 * max(conservative))
        self.assertGreater(lr["lora"], max(conservative))
        self.assertLess(lr["lora"], lr["ple_table"])
        self.assertLessEqual(lr["hc"], lr["routers"] + 1e-12)
        self.assertEqual(set(lr), {g for g, _ in H.GROUP_PATTERNS})

    def test_clip_group_norms_clips_each_group_separately(self):
        p1, p2 = torch.nn.Parameter(torch.zeros(4)), torch.nn.Parameter(torch.zeros(4))
        p1.grad, p2.grad = torch.full((4,), 5.0), torch.full((4,), 0.1)
        norms = H.clip_group_norms({"a": [("p1", p1)], "b": [("p2", p2)]}, 1.0)
        self.assertAlmostEqual(norms["a"], 10.0, places=4)
        self.assertAlmostEqual(float(p1.grad.norm()), 1.0, places=3)
        self.assertTrue(torch.allclose(p2.grad, torch.full((4,), 0.1)))   # el otro grupo no se toca


class TestOptimizer(unittest.TestCase):
    def test_master_adamw_matches_fp32_reference_and_keeps_bf16_params(self):
        torch.manual_seed(0)
        cfg = H.HealConfig()
        cfg.lr = {"lora": 1e-2, "hc": 3e-3}
        p = torch.nn.Parameter(torch.randn(6, 5).to(torch.bfloat16))
        q = torch.nn.Parameter(torch.randn(4).to(torch.bfloat16))
        opt = H.MasterAdamW({"lora": [("p", p)], "hc": [("q", q)]}, cfg, fused=False)
        ref = {"p": p.detach().float().clone().requires_grad_(True), "q": q.detach().float().clone().requires_grad_(True)}
        ropt = torch.optim.AdamW([{"params": [ref["p"]], "lr": 1e-2}, {"params": [ref["q"]], "lr": 3e-3}], betas=cfg.betas, eps=cfg.eps, weight_decay=0.0)
        for i in range(6):
            gp, gq = torch.randn(6, 5).to(torch.bfloat16), torch.randn(4).to(torch.bfloat16)
            p.grad, q.grad = gp.clone(), gq.clone()
            ref["p"].grad, ref["q"].grad = gp.float(), gq.float()
            f = H.lr_factor(i, 6, 2, 0.1)
            opt.step(f)
            for pg, base in zip(ropt.param_groups, (1e-2, 3e-3)):
                pg["lr"] = base * f
            ropt.step()
        masters = {name: m for _, name, _, m in opt.entries}
        for k in ("p", "q"):
            self.assertTrue(torch.allclose(masters[k].detach(), ref[k].detach(), atol=1e-7))
        self.assertEqual(p.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(p.detach(), masters["p"].detach().to(torch.bfloat16)))

    def test_lr_schedule_warmup_cosine_floor(self):
        self.assertAlmostEqual(H.lr_factor(0, 366, 20, 0.1), 1 / 20)
        self.assertAlmostEqual(H.lr_factor(19, 366, 20, 0.1), 1.0)
        self.assertAlmostEqual(H.lr_factor(20, 366, 20, 0.1), 1.0)
        self.assertAlmostEqual(H.lr_factor(366, 366, 20, 0.1), 0.1)
        self.assertTrue(0.1 < H.lr_factor(200, 366, 20, 0.1) < 1.0)


class TestStopController(unittest.TestCase):
    def ctl(self, **kw):
        return H.StopController(H.StopCfg(**kw))

    def test_gate_numbers(self):
        c = H.StopCfg()
        self.assertAlmostEqual(c.gate_base8, 17.305, places=3)
        self.assertAlmostEqual(c.success_base8, 16.786, places=2)
        self.assertAlmostEqual(c.success_all16, 18.06, places=1)

    def test_proxy_bias_scales_success_and_abort_thresholds(self):
        c = H.StopCfg(bias_base8=1.04, bias_all16=1.04)
        self.assertAlmostEqual(c.success_base8, 16.786 * 1.04, places=2)
        ctl = H.StopController(c)
        # 19.9 en el proxy = 19.13 en unidades CPU (< 19.5): no aborta; con sesgo 1,0 abortaria
        self.assertIsNone(ctl.on_eval(100, {"base8": 19.9, "all16": 33.0, "en_extra": 55.0}, "full", 3.0))
        self.assertEqual(H.StopController(H.StopCfg()).on_eval(100, {"base8": 19.9}, "light").rule, "abort_step100")

    def test_abort_at_step_100_without_clear_improvement(self):
        c = self.ctl()
        self.assertIsNone(c.on_eval(25, {"base8": 20.6}, "light"))
        d = c.on_eval(100, {"base8": 19.8, "all16": 33.0, "en_extra": 55.0}, "full", 3.0)
        self.assertEqual(d.rule, "abort_step100")

    def test_no_abort_when_improving(self):
        c = self.ctl()
        self.assertIsNone(c.on_eval(100, {"base8": 19.0, "all16": 31.0, "en_extra": 50.0}, "full", 3.0))

    def test_success_needs_two_consecutive_full_evals(self):
        c = self.ctl()
        ev = {"base8": 16.5, "all16": 17.9, "en_extra": 40.0}
        self.assertIsNone(c.on_eval(200, ev, "full", 2.5))
        d = c.on_eval(300, dict(ev, base8=16.4), "full", 2.4)
        self.assertEqual((d.rule, d.export), ("success", "last"))
        c2 = self.ctl()
        c2.on_eval(200, ev, "full", 2.5)
        self.assertIsNone(c2.on_eval(300, {"base8": 17.2, "all16": 18.0, "en_extra": 40.0}, "full", 2.4))   # la racha se rompe

    def test_divergence_rules(self):
        c = self.ctl()
        self.assertEqual(c.on_step(1, float("nan")).rule, "divergence")
        c = self.ctl()
        for i in range(3):
            self.assertIsNone(c.on_step(i, 3.0))
        out = [c.on_step(10 + i, 5.0) for i in range(10)]
        self.assertIsNone(out[8])
        self.assertEqual(out[9].rule, "divergence")
        c = self.ctl()
        for i in range(25):
            self.assertIsNone(c.on_step(i, 3.0, {"hc": 1.0}))
        self.assertEqual(c.on_step(26, 3.0, {"hc": 80.0}).rule, "divergence")

    def test_worsen_after_two_consecutive_bad_evals(self):
        c = self.ctl()
        c.on_eval(25, {"base8": 18.0}, "light")
        self.assertIsNone(c.on_eval(50, {"base8": 19.0}, "light"))
        self.assertEqual(c.on_eval(75, {"base8": 19.2}, "light").rule, "worsen")

    def test_overfit_en_extra_up_while_train_loss_down(self):
        c = self.ctl()
        self.assertIsNone(c.on_eval(100, {"base8": 18.0, "all16": 30.0, "en_extra": 50.0}, "full", 3.0))
        self.assertIsNone(c.on_eval(200, {"base8": 17.7, "all16": 29.0, "en_extra": 51.0}, "full", 2.9))
        d = c.on_eval(300, {"base8": 17.4, "all16": 28.0, "en_extra": 52.0}, "full", 2.8)
        self.assertEqual(d.rule, "overfit")

    def test_plateau_after_step_150_above_gate(self):
        c = self.ctl()
        c.on_eval(50, {"base8": 18.5}, "light")
        c.on_eval(100, {"base8": 18.4}, "light")
        c.on_eval(150, {"base8": 18.35}, "light")
        c.on_eval(175, {"base8": 18.3}, "light")
        d = c.on_eval(200, {"base8": 18.3}, "light")
        self.assertEqual(d.rule, "plateau")

    def test_no_plateau_when_already_under_gate(self):
        c = self.ctl()
        for s, v in ((50, 17.1), (100, 17.0), (150, 17.0), (200, 17.0), (250, 17.0)):
            self.assertIsNone(c.on_eval(s, {"base8": v}, "light"))

    def test_budget_rules(self):
        c = self.ctl(max_seconds=100, rate_eur_h=3.6, max_eur=0.05)
        self.assertIsNone(c.on_time(10))
        self.assertEqual(c.on_time(60).rule, "budget_eur")
        self.assertEqual(self.ctl(max_seconds=100).on_time(101).rule, "budget_time")


class TestTrainingSmoke(unittest.TestCase):
    def one_batch_losses(self, steps=12, lr=None, checkpoint=False, seed=0):
        import heal_n1 as T
        cfg = H.HealConfig()
        cfg.lr = lr or {"ple_table": 5e-3, "lora": 2e-2, "ple_proj": 1e-3, "routers": 1e-3, "hc": 1e-3, "norms": 1e-3}
        sess = tiny_session(seed=seed, checkpoint=checkpoint, cfg=cfg)
        opt = H.MasterAdamW(sess.groups, cfg, fused=False)
        torch.manual_seed(7)
        ids = torch.randint(2, 512, (4, 48))
        losses = [T.train_step(sess, opt, s, 30, ids, 2)["loss"] for s in range(steps)]
        return sess, opt, losses

    def test_loss_decreases_overfitting_one_batch(self):
        _, _, losses = self.one_batch_losses()
        self.assertTrue(all(math.isfinite(x) for x in losses))
        self.assertLess(losses[-1], losses[0] - 0.05, losses)

    def test_gradient_checkpointing_does_not_change_the_gradients(self):
        import heal_n1 as T
        res = []
        for ck in (False, True):
            cfg = H.HealConfig()
            sess = tiny_session(seed=3, checkpoint=ck, cfg=cfg)
            randomize_lora(sess, 0.03, seed=5)
            torch.manual_seed(1)
            ids = torch.randint(2, 512, (2, 40))
            loss, ce, aux = H.lm_loss(sess.model, ids, cfg, sess.aux)
            loss.backward()
            res.append((float(ce), H.clip_group_norms(sess.groups, 1e9)))
        self.assertAlmostEqual(res[0][0], res[1][0], places=5)
        for g in res[0][1]:
            self.assertAlmostEqual(res[0][1][g], res[1][1][g], delta=1e-3 * max(1e-3, res[0][1][g]) + 1e-5, msg=g)

    def test_router_aux_loss_reaches_router_weights(self):
        cfg = H.HealConfig()
        sess = tiny_session(cfg=cfg)
        ids = torch.randint(2, 512, (2, 40))
        h = sess.model.model(input_ids=ids, use_cache=False)  # sin aux
        sess.aux.enabled = True
        sess.model.model(input_ids=ids, use_cache=False)
        sess.aux.enabled = False
        a = sess.aux.pop()
        self.assertIsNotNone(a)
        a.backward()
        g = sess.model.model.layers[0].mlp.gate.weight.grad
        self.assertIsNotNone(g)
        self.assertGreater(float(g.abs().sum()), 0)
        self.assertIsNone(sess.model.model.layers[0].mlp.shared_expert_gate.weight.grad)

    def test_resume_is_deterministic(self):
        import heal_n1 as T
        torch.manual_seed(7)
        ids = torch.randint(2, 512, (4, 48))
        cfg = H.HealConfig()
        cfg.lr = {"ple_table": 5e-3, "lora": 2e-2, "ple_proj": 1e-3, "routers": 1e-3, "hc": 1e-3, "norms": 1e-3}
        s1 = tiny_session(seed=0, cfg=cfg)
        o1 = H.MasterAdamW(s1.groups, cfg, fused=False)
        for s in range(4):
            T.train_step(s1, o1, s, 30, ids, 2)
        s2 = tiny_session(seed=0, cfg=cfg)
        o2 = H.MasterAdamW(s2.groups, cfg, fused=False)
        for s in range(2):
            T.train_step(s2, o2, s, 30, ids, 2)
        sd = o2.state_dict()
        w = {n: p.detach().clone() for ps in s2.groups.values() for n, p in ps}
        s3 = tiny_session(seed=0, cfg=cfg)
        with torch.no_grad():
            for ps in s3.groups.values():
                for n, p in ps:
                    p.copy_(w[n])
        o3 = H.MasterAdamW(s3.groups, cfg, fused=False)
        o3.load_state_dict(sd)
        for s in range(2, 4):
            T.train_step(s3, o3, s, 30, ids, 2)
        for ps in s1.groups.values():
            for n, p in ps:
                q = dict(s3.groups[[k for k, v in s3.groups.items() if any(n == m for m, _ in v)][0]])[n]
                self.assertTrue(torch.allclose(p, q, atol=1e-6), n)

    def test_cli_smoke_with_gate0_runs_end_to_end(self):
        with tempfile.TemporaryDirectory() as td:
            r = subprocess.run([sys.executable, str(SURG / "train" / "heal_n1.py"), "train", "--smoke", "--out", td, "--rows", "4", "--with-gate0"],
                               capture_output=True, text=True, timeout=600)
            self.assertEqual(r.returncode, 0, r.stdout[-2000:] + r.stderr[-1500:])
            g = json.loads((Path(td) / "gate0.json").read_text())
            self.assertTrue(g["passed"])
            st = {c["check"]: c["status"] for c in g["checks"]}
            self.assertEqual(st["forward_backward"], "pass")
            self.assertEqual(st["learning_signal"], "pass")
            self.assertEqual(st["save_restore"], "pass")
            self.assertEqual(st["throughput"], "skip")
            fin = json.loads((Path(td) / "final.json").read_text())
            self.assertEqual(fin["steps_done"], fin["steps_planned"])
            self.assertTrue((Path(td) / "heal_state_last.safetensors").exists() or (Path(td) / "heal_state_best.safetensors").exists())
            self.assertFalse((Path(td) / "resume.pt").exists())   # el estado de reanudacion NO va a --out (no se sube al bucket)
            self.assertTrue((Path(td) / "work" / "resume.pt").exists())


class TestHubKernels(unittest.TestCase):
    """Regresion de la Tanda 1 (intento 1): con el paquete `kernels` instalado, transformers activa los kernels del Hub y `model.train()`
    intenta DESCARGARLOS (fallo con HF_HUB_OFFLINE=1). heal_lib los desactiva (USE_HUB_KERNELS=NO) antes de importar transformers."""

    def test_heal_lib_disables_hub_kernels_before_transformers(self):
        self.assertEqual(os.environ.get("USE_HUB_KERNELS"), "NO")

    def test_session_has_no_hub_kernels_even_if_the_kernels_package_exists(self):
        m = build_tiny_model()
        sess = H.make_session(m, H.HealConfig(), "cpu", checkpointing=False)
        self.assertFalse(getattr(m, "use_kernels", False))
        m.train()
        m.eval()
        m.train()
        self.assertFalse(getattr(m, "use_kernels", False))

    def test_run_heal_exports_the_switch_and_does_not_rely_on_the_hub(self):
        sh = (SURG / "train" / "run_heal.sh").read_text(encoding="utf-8")
        self.assertIn("USE_HUB_KERNELS=NO", sh)
        self.assertIn("HF_HUB_OFFLINE=1", sh)


class TestGate0Math(unittest.TestCase):
    def test_plan_steps(self):
        import gate0 as G
        self.assertEqual(G.plan_steps(4000, 32, 2048, 130 * 60, 366), 366)
        self.assertEqual(G.plan_steps(2800, 32, 2048, 130 * 60, 366), 316)
        self.assertLess(G.plan_steps(2000, 32, 2048, 130 * 60, 366), 366)
        self.assertEqual((G.TOK_S_FLOOR, G.TOK_S_REDUCE, G.TOK_S_TARGET), (2000.0, 2500.0, 8000.0))

    def test_target_throughput_is_above_the_planning_mfu_range(self):
        # 8.000 tok/s x 21,3 GFLOP/token / 756 TFLOPS = 22,6 % de MFU: por encima del 8-20 % del presupuesto
        import gate0 as G
        self.assertGreater(G.TOK_S_TARGET * 21.322e9 / 756e12, 0.20)


class TestMergeParity(unittest.TestCase):
    def run_parity(self, dtype, rounding="nearest"):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            base = build_tiny_checkpoint(td / "Qwen4-9B-v2-tiny", dtype, seed=0)
            model = H.load_model(base, dtype, "cpu")
            sess = H.make_session(model, H.HealConfig(), "cpu", checkpointing=False)
            randomize_lora(sess, 0.03, seed=11)
            g = torch.Generator().manual_seed(12)
            with torch.no_grad():   # el resto de grupos entrenados tambien cambian
                for gname in ("ple_table", "ple_proj", "routers", "hc", "norms"):
                    for _, p in sess.groups[gname]:
                        p.mul_(1.0 + 0.05 * torch.randn(p.shape, generator=g).to(p.dtype))
            ids = torch.randint(2, 512, (2, 40), generator=torch.Generator().manual_seed(13))
            with torch.no_grad():
                trained = model(input_ids=ids).logits.float()
            noise_cos = None
            if dtype != torch.float32:   # suelo de ruido de calcular el MISMO modelo entrenado en bf16 frente a fp32
                import copy
                with torch.no_grad():
                    ref32 = copy.deepcopy(model).float()
                    l32 = ref32(input_ids=ids).logits.float()
                noise_cos = float(F.cosine_similarity(trained.reshape(-1, trained.shape[-1]), l32.reshape(-1, l32.shape[-1]), dim=-1).min())
            state = td / "state.safetensors"
            H.save_weights(state, model, sess.groups, {"lora_scale": sess.cfg.lora_alpha_over_r, "step": 5})
            prov = M.merge(base, state, td / "Qwen4-9B-v3-tiny", rounding=rounding, log=lambda *a: None)
            merged = H.load_model(td / "Qwen4-9B-v3-tiny", dtype, "cpu")
            with torch.no_grad():
                got = merged(input_ids=ids).logits.float()
            cos = float(F.cosine_similarity(trained.reshape(-1, trained.shape[-1]), got.reshape(-1, got.shape[-1]), dim=-1).min())
            maxdiff = float((trained - got).abs().max())
            from safetensors import safe_open
            with safe_open(str(base / "model-00001-of-00001.safetensors"), "pt") as fb, safe_open(str(td / "Qwen4-9B-v3-tiny" / "model-00001-of-00001.safetensors"), "pt") as fo:
                self.assertEqual(set(fb.keys()), set(fo.keys()))
                untouched = [k for k in fb.keys() if "indexer" in k or k in ("lm_head.weight", "model.embed_tokens.weight") or "A_log" in k]
                self.assertTrue(untouched)
                for k in untouched:
                    self.assertTrue(torch.equal(fb.get_tensor(k), fo.get_tensor(k)), k)
            n_lin = len(sess.reg["linears"])
            n_exp = 2 * len(sess.reg["experts"])
            n_full = sum(len(v) for k, v in sess.groups.items() if k != "lora")
            self.assertEqual(prov["tensors_changed"], {"lin": n_lin, "exp": n_exp, "full": n_full})
            return cos, maxdiff, float(trained.abs().mean()), noise_cos

    def test_fp32_merge_is_numerically_equivalent(self):
        cos, maxdiff, scale, _ = self.run_parity(torch.float32)
        self.assertGreater(cos, 0.99999)
        self.assertLess(maxdiff, 1e-3 * max(1.0, scale))

    def test_bf16_merge_parity_is_measured_and_close(self):
        cos, maxdiff, scale, noise = self.run_parity(torch.bfloat16)
        print(f"\n[paridad bf16, redondeo nearest] min cos fusionado-vs-entrenado {cos:.5f} | max|dlogit| {maxdiff:.4f} (escala {scale:.3f}) | suelo de ruido bf16-vs-fp32 {noise:.5f}")
        self.assertGreater(cos, 0.98)
        self.assertGreater(cos, noise - 0.02)     # la fusion no es peor que el ruido de calcular el mismo modelo en bf16

    def test_bf16_stochastic_rounding_also_close(self):
        cos, maxdiff, scale, noise = self.run_parity(torch.bfloat16, "stochastic")
        print(f"\n[paridad bf16, redondeo estocastico] min cos {cos:.5f} | max|dlogit| {maxdiff:.4f} | suelo de ruido {noise:.5f}")
        self.assertGreater(cos, 0.98)
        self.assertGreater(cos, noise - 0.02)

    def test_stochastic_round_is_unbiased_and_exact_on_representable_values(self):
        x = torch.full((200000,), 1.0 + 3e-3)             # entre dos valores bf16 (ULP = 7,8e-3): la media debe conservarse
        r = M.stochastic_round(x, torch.bfloat16, 0).float()
        self.assertAlmostEqual(float(r.mean()), 1.0 + 3e-3, delta=2e-4)
        y = torch.tensor([1.0, -2.5, 0.0, 3.0])
        self.assertTrue(torch.equal(M.stochastic_round(y, torch.bfloat16, 1).float(), y))

    def test_refuses_to_overwrite_v1_v2_or_the_base(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            base = build_tiny_checkpoint(td / "base", torch.float32)
            for name in ("Qwen4-9B-v2-BF16", "Qwen4-9B-BF16"):
                with self.assertRaises(SystemExit):
                    M.merge(base, td / "nope.safetensors", td / name)
            with self.assertRaises(SystemExit):
                M.merge(base, td / "nope.safetensors", base)

    def test_classify_maps_state_names_to_checkpoint_keys(self):
        keys = ["model.layers.3.self_attn.q_proj.lora_A", "model.layers.3.self_attn.q_proj.lora_B",
                "model.layers.0.mlp.experts.parametrizations.gate_up_proj.0.A", "model.layers.0.mlp.experts.parametrizations.gate_up_proj.0.B",
                "model.layers.1.ple.ple_embedding.ngram_embedding.weight", "model.layers.0.mlp.gate.weight"]
        lin, exp, full = M.classify(keys)
        self.assertEqual(list(lin), ["model.layers.3.self_attn.q_proj"])
        self.assertEqual(list(exp), [("model.layers.0.mlp.experts", "gate_up_proj")])
        self.assertEqual(full["model.layers.1.ple.ple_embedding.ngram_embedding.weight"], "model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight")
        self.assertEqual(full["model.layers.0.mlp.gate.weight"], "model.layers.0.mlp.gate.weight")


def _powershell():
    return shutil.which("powershell") or shutil.which("pwsh")


@unittest.skipUnless(_powershell(), "sin PowerShell")
class TestInfra(unittest.TestCase):
    INFRA = ROOT / "infra" / "scaleway-train"

    def ps(self, command, timeout=120):
        return subprocess.run([_powershell(), "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", command], capture_output=True, text=True, timeout=timeout, cwd=self.INFRA)

    def test_run_ps1_parses(self):
        r = self.ps("$e=$null; [void][System.Management.Automation.Language.Parser]::ParseFile('run.ps1',[ref]$null,[ref]$e); $e.Count")
        self.assertEqual(r.stdout.strip(), "0", r.stdout + r.stderr)

    def test_stage_dry_run_checks_inputs_and_needs_no_credentials(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            model = td / "Qwen4-9B-v2-BF16"
            build_tiny_checkpoint(model, torch.float32)
            data = build_tiny_data(td / "data_heal")
            cmd = f"Remove-Item Env:SCW_SECRET_KEY -ErrorAction SilentlyContinue; .\\run.ps1 -Stage -DryRun -Tanda tanda1_heal -ModelDir '{model}' -DataDir '{data}'"
            r = self.ps(cmd)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertIn("[DryRun] no se ha hecho nada", r.stdout)
            self.assertIn("terraform apply -target=random_id.suffix", r.stdout)
            self.assertIn("VERIFICA EN LA CONSOLA", r.stdout)
            # sin corpus verificado: se niega
            meta = json.loads((data / "train_meta.json").read_text())
            meta["verification"] = {"pass": False}
            (data / "train_meta.json").write_text(json.dumps(meta))
            r2 = self.ps(cmd)
            self.assertNotEqual(r2.returncode, 0)
            self.assertIn("no esta verificado", r2.stdout + r2.stderr)
            # solo la semilla v2: sin v2_provenance.json se niega
            meta["verification"] = {"pass": True}
            (data / "train_meta.json").write_text(json.dumps(meta))
            (model / "v2_provenance.json").unlink()
            r3 = self.ps(cmd)
            self.assertNotEqual(r3.returncode, 0)
            self.assertIn("v2_provenance.json", r3.stdout + r3.stderr)

    @unittest.skipUnless(shutil.which("terraform"), "sin terraform")
    def test_terraform_validates_and_worst_case_is_per_minute(self):
        r = subprocess.run(["terraform", "validate"], capture_output=True, text=True, cwd=self.INFRA, timeout=120)
        self.assertIn("valid", (r.stdout + r.stderr).lower(), r.stdout + r.stderr)
        def tf(expr, *extra):   # `terraform console` solo imprime el ultimo resultado de una entrada por stdin: una llamada por expresion
            c = subprocess.run(["terraform", "console", "-var-file=tandas/tanda1_heal.tfvars", *extra], input=expr + "\n", capture_output=True, text=True, cwd=self.INFRA, timeout=120)
            return float(c.stdout.strip().splitlines()[-1])
        worst = tf("local.worst_case_eur")
        self.assertAlmostEqual(worst, 2.8665 * 175 / 60, places=3)               # 8,36 EUR: por minuto, no por horas completas
        self.assertEqual(tf("local.billed_minutes"), 175.0)
        self.assertEqual(tf("var.billing_granularity_minutes"), 1.0)
        self.assertLessEqual(worst, 8.5)                                          # cabe en max_eur de la Tanda 1
        self.assertAlmostEqual(tf("local.worst_case_eur", "-var", "billing_granularity_minutes=60"), 2.8665 * 3, places=3)   # por horas: 3 h = 8,60 > 8,5


@unittest.skipUnless(_powershell(), "sin PowerShell")
class TestDestroyRules(unittest.TestCase):
    """`run.ps1 -Destroy`: el computo se destruye SIEMPRE (y se verifica por API); el bucket + proyecto solo si todo fue bien.
    Se ejecuta el script REAL con las costuras de prueba (HEAL_TEST_DIR): terraform destroy y la API de Scaleway se registran en
    calls.log en vez de llamarse, y `aws` es tests/fake_aws contra un directorio local. No hay red, credenciales ni recursos reales."""
    INFRA = ROOT / "infra" / "scaleway-train"
    TANDA = "_test_destroy"
    NAME = "testdestroy"
    COMPUTE = ["scaleway_instance_server.train", "scaleway_instance_ip.train", "scaleway_instance_security_group.train", "scaleway_iam_application.train",
               "scaleway_iam_policy.train", "scaleway_iam_api_key.train", "scaleway_object.bundle"]
    STAGE = ["random_id.suffix", "scaleway_account_project.train", "scaleway_object_bucket.train"]
    VOLS = "block_v1alpha1_zones_fr-par-2_volumes_project_id_proj-test.json"
    SRVS = "instance_v1_zones_fr-par-2_servers_project_proj-test_per_page_100.json"

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.tf = self.INFRA / "tandas" / f"{self.TANDA}.tfvars"
        self.tf.write_text(f'tanda = "{self.NAME}"\n', encoding="utf-8")
        self.res = self.INFRA / "results" / self.NAME
        shutil.rmtree(self.res, ignore_errors=True)
        (self.tmp / "state.txt").write_text("\n".join(self.COMPUTE + self.STAGE), encoding="utf-8")
        self.bucket = self.tmp / "bucket"
        self.bucket.mkdir()

    def tearDown(self):
        self.tf.unlink(missing_ok=True)
        shutil.rmtree(self.res, ignore_errors=True)
        shutil.rmtree(self.tmp, ignore_errors=True)

    def results(self, rule=None, exit_code="0", export="heal_state_last.safetensors", write_export=True, gate0_only=False):
        heal = self.res / "heal"
        heal.mkdir(parents=True)
        (self.res / "exit_code.txt").write_text(exit_code)
        if gate0_only:
            (heal / "gate0.json").write_text('{"passed": false}')
            return
        if rule:
            (heal / "final.json").write_text(json.dumps({"rule": rule, "reason": f"test {rule}", "export": export}))
        if write_export:
            (heal / export).write_bytes(b"x" * 100)

    def env(self):
        env = dict(os.environ, HEAL_TEST_DIR=str(self.tmp), FAKE_BUCKET=str(self.bucket), FAKE_AWS_PY=sys.executable,
                   PATH=str(ROOT / "tests" / "fake_aws") + os.pathsep + os.environ["PATH"])
        env.pop("SCW_SECRET_KEY", None)
        return env

    def ps(self, *args):
        r = subprocess.run([_powershell(), "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "run.ps1", *args, "-Tanda", self.TANDA],
                           capture_output=True, text=True, cwd=self.INFRA, env=self.env(), timeout=120)
        return r.returncode, r.stdout + r.stderr

    def run_ps(self, *flags):
        return self.ps("-Destroy", *flags)

    def calls(self):
        f = self.tmp / "calls.log"
        return f.read_text().splitlines() if f.exists() else []

    def destroys(self):
        tf = [c for c in self.calls() if c.startswith("terraform destroy")]
        return [c for c in tf if "-target=" in c], [c for c in tf if "-target=" not in c]

    def assert_compute_destroyed_but_not_stage(self):
        targeted, _ = self.destroys()
        self.assertEqual(len(targeted), 1)
        for a in self.COMPUTE:
            self.assertIn(f"-target={a}", targeted[0])
        for a in self.STAGE:
            self.assertNotIn(f"-target={a}", targeted[0])           # la frontera de -Stage: nunca se apunta a random_id/proyecto/bucket

    # (a) fallo / aborto: computo fuera, bucket conservado
    def test_gate0_abort_destroys_compute_and_keeps_bucket(self):
        self.results(exit_code="3", gate0_only=True)
        (self.tmp / self.VOLS).write_text(json.dumps({"volumes": [{"id": "vol-1", "name": "root"}]}))
        rc, out = self.run_ps()
        self.assertEqual(rc, 0, out)
        self.assert_compute_destroyed_but_not_stage()
        self.assertEqual(self.destroys()[1], [])                      # NO hay destroy completo
        self.assertIn("Delete https://api.scaleway.com/block/v1alpha1/zones/fr-par-2/volumes/vol-1", self.calls())
        self.assertIn("0 servidores, 0 volumenes, 0 IPs", out)        # verificado por API tras borrar el huerfano
        self.assertIn("BUCKET CONSERVADO", out)
        self.assertIn("no hay final.json descargado", out)

    def test_failed_or_aborted_rules_keep_bucket(self):
        for rule in ("divergence", "abort_step100", "worsen", "overfit", "plateau", "budget_time"):
            shutil.rmtree(self.res, ignore_errors=True)
            (self.tmp / "calls.log").unlink(missing_ok=True)
            self.results(rule=rule)
            rc, out = self.run_ps()
            self.assertEqual(rc, 0, out)
            self.assertIn("BUCKET CONSERVADO", out, rule)
            self.assertEqual(self.destroys()[1], [], rule)

    def test_nonzero_exit_code_keeps_bucket_even_with_final_json(self):
        self.results(rule="success", exit_code="1")
        rc, out = self.run_ps()
        self.assertIn("BUCKET CONSERVADO", out)
        self.assertIn("exit_code del entrenamiento = 1", out)

    def test_success_without_the_exported_state_downloaded_keeps_bucket(self):
        self.results(rule="success", write_export=False)
        rc, out = self.run_ps()
        self.assertIn("BUCKET CONSERVADO", out)
        self.assertIn("falta en local el estado exportado", out)

    # (b) exito verificado: todo fuera, incluido el bucket
    def test_verified_success_destroys_everything_including_bucket(self):
        for rule in ("success", "completed"):
            shutil.rmtree(self.res, ignore_errors=True)
            (self.tmp / "calls.log").unlink(missing_ok=True)
            self.results(rule=rule)
            rc, out = self.run_ps()
            self.assertEqual(rc, 0, out)
            self.assert_compute_destroyed_but_not_stage()
            self.assertEqual(len(self.destroys()[1]), 1, rule)         # luego un destroy COMPLETO (bucket + proyecto + random_id)
            self.assertIn("Bucket y proyecto destruidos", out)
            self.assertNotIn("BUCKET CONSERVADO", out)

    # (c) overrides manuales
    def test_keep_bucket_override_keeps_it_even_after_success(self):
        self.results(rule="success")
        rc, out = self.run_ps("-KeepBucket")
        self.assertEqual(rc, 0, out)
        self.assertIn("BUCKET CONSERVADO", out)
        self.assertIn("-KeepBucket explicito", out)
        self.assert_compute_destroyed_but_not_stage()
        self.assertEqual(self.destroys()[1], [])

    def test_purge_bucket_override_destroys_it_after_a_failure(self):
        self.results(exit_code="3", gate0_only=True)
        rc, out = self.run_ps("-PurgeBucket")
        self.assertEqual(rc, 0, out)
        self.assert_compute_destroyed_but_not_stage()
        self.assertEqual(len(self.destroys()[1]), 1)
        self.assertIn("Bucket y proyecto destruidos", out)

    def test_purge_bucket_refuses_to_lose_an_unfetched_trained_state_unless_forced(self):
        remote = self.bucket / "out" / self.NAME / "heal"
        remote.mkdir(parents=True)
        (remote / "heal_state_best.safetensors").write_bytes(b"x" * 100)
        rc, out = self.run_ps("-PurgeBucket")
        self.assertNotEqual(rc, 0)
        self.assertIn("SIN descargar", out)
        self.assertEqual(self.calls(), [])                              # no se destruyo NADA
        rc, out = self.run_ps("-PurgeBucket", "-Force")
        self.assertEqual(rc, 0, out)
        self.assertEqual(len(self.destroys()[1]), 1)

    def test_keep_and_purge_are_mutually_exclusive(self):
        rc, out = self.run_ps("-KeepBucket", "-PurgeBucket")
        self.assertNotEqual(rc, 0)
        self.assertIn("excluyentes", out)
        self.assertEqual(self.calls(), [])

    # verificacion por API: si queda computo, NO se toca el bucket y sale con error
    def test_leftover_server_stops_before_touching_the_bucket(self):
        self.results(rule="success")
        (self.tmp / self.SRVS).write_text(json.dumps({"servers": [{"name": "train-healn1", "state": "running"}]}))
        rc, out = self.run_ps()
        self.assertEqual(rc, 1, out)
        self.assertIn("QUEDA servidor train-healn1", out)
        self.assertIn("NO se toca el bucket", out)
        self.assertEqual(self.destroys()[1], [])

    def test_orphan_volume_is_deleted_then_verified(self):
        self.results(rule="success")
        (self.tmp / self.VOLS).write_text(json.dumps({"volumes": [{"id": "vol-9", "name": "root"}]}))
        rc, out = self.run_ps()
        self.assertEqual(rc, 0, out)
        self.assertIn("Borrando volumen huerfano root", out)
        self.assertIn("0 servidores, 0 volumenes, 0 IPs", out)

    def test_dry_run_prints_the_decision_and_does_nothing(self):
        self.results(rule="success")
        rc, out = self.run_ps("-DryRun")
        self.assertEqual(rc, 0, out)
        self.assertIn("SE DESTRUYEN", out)
        self.assertIn("[DryRun] no se ha destruido nada", out)
        self.assertEqual(self.calls(), [])
        shutil.rmtree(self.res, ignore_errors=True)
        rc, out = self.run_ps("-DryRun")
        self.assertIn("SE CONSERVAN", out)
        self.assertEqual(self.calls(), [])

    def test_clear_out_needs_fetched_results_and_leaves_input_alone(self):
        (self.bucket / "out" / self.NAME / "heal").mkdir(parents=True)
        (self.bucket / "out" / self.NAME / "heal" / "final.json").write_text("{}")
        (self.bucket / "input" / "model").mkdir(parents=True)
        (self.bucket / "input" / "model" / "m.safetensors").write_bytes(b"x")
        rc, out = self.ps("-ClearOut")
        self.assertNotEqual(rc, 0)
        self.assertTrue((self.bucket / "out" / self.NAME / "heal" / "final.json").exists())   # sin resultados locales no se borra nada
        self.results(rule="success")
        rc, out = self.ps("-ClearOut")
        self.assertEqual(rc, 0, out)
        self.assertFalse((self.bucket / "out" / self.NAME).exists())
        self.assertTrue((self.bucket / "input" / "model" / "m.safetensors").exists())


if __name__ == "__main__":
    unittest.main()
