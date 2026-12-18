"""Tests offline (CPU pura, sin red) del pipeline LoRA Paso 2, export PEFT/GGUF, paridad de logits, reanudado y score_gen."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open


def _load_st(path: Path) -> dict[str, torch.Tensor]:
    with safe_open(str(path), "pt") as f:
        return {k: f.get_tensor(k).clone() for k in f.keys()}

REPO = Path(__file__).resolve().parents[1]
B35 = REPO / "b3_5_qwen4_ladder"
B34_TRAIN = REPO / "b3_4_qwen4_9b_surgery" / "train"
for p in (B35, B35 / "train", B35 / "scripts", B34_TRAIN):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import export_lora as EL  # noqa: E402
import heal_lib as H  # noqa: E402
import lora_train as LT  # noqa: E402
import mc_eval as ME  # noqa: E402
import score_gen as SG  # noqa: E402
from tiny_model import build_tiny_checkpoint, build_tiny_model  # noqa: E402

torch.set_num_threads(2)


class TestPaso2LoRA(unittest.TestCase):
    def test_only_attn_and_exps_trainable_no_gate_no_aux(self):
        m = build_tiny_model()
        cfg = LT.build_lora_config(r=4)
        sess = LT.make_lora_session(m, cfg, "cpu", mode="lora", include_shared=False, checkpointing=False)
        self.assertIsNone(sess.aux)
        names = [n for n, _ in sess.groups["lora"]]
        trainable = {n for n, p in m.named_parameters() if p.requires_grad}
        self.assertEqual(trainable, set(names))
        self.assertFalse(any("mlp.gate." in n for n in trainable))
        self.assertFalse(any("shared_expert" in n for n in trainable))
        self.assertFalse(any("ple" in n or "hyper_connection" in n or "lm_head" in n or "embed_tokens" in n for n in trainable))
        self.assertTrue(any("self_attn" in n for n in trainable))
        self.assertTrue(any("linear_attn" in n for n in trainable))
        self.assertTrue(any("mlp.experts.parametrizations" in n for n in trainable))

    def test_masked_loss_ignores_prompt_labels(self):
        m = build_tiny_model()
        cfg = LT.build_lora_config(r=4)
        ids = torch.randint(2, 512, (2, 24))
        labs_a = ids.clone()
        labs_a[:, :12] = -100
        labs_b = ids.clone()
        labs_b[:, :12] = -100
        # Modificar los tokens de respuesta enmascarados en :12 en un input ficticio no cambia nada porque valen -100
        loss_a, ce_a, aux_a = LT.masked_lm_loss(m, ids, labs_a, cfg, aux=None)
        self.assertIsNone(aux_a)
        # Enmascarar TODO excepto 1 token cambia el CE a la perdida exacta de ese token
        labs_one = torch.full_like(ids, -100)
        labs_one[:, 15] = ids[:, 15]
        with torch.no_grad():
            logits = m(input_ids=ids).logits
            want = torch.nn.functional.cross_entropy(logits[:, 14, :].float(), ids[:, 15], reduction="mean")
        got, _, _ = LT.masked_lm_loss(m, ids, labs_one, cfg, aux=None)
        self.assertAlmostEqual(float(got), float(want), places=5)

    def test_qwen4_template_masking_with_and_without_think(self):
        tok_dir = REPO / "b3_4_qwen4_9b_surgery" / "models" / "qwen4_35b_meta"
        if not tok_dir.is_dir():
            self.skipTest("tokenizer local ausente")
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(str(tok_dir), trust_remote_code=True)
        m_qa = [{"role": "user", "content": "Pregunta X"}, {"role": "assistant", "content": "Respuesta Y"}]
        ids1, labs1 = LT.encode_messages_masked(m_qa, tok, 64, 248044)
        dec1 = tok.decode([x for x in labs1 if x != -100])
        self.assertTrue(dec1.startswith("Respuesta Y"), dec1)
        self.assertNotIn("Pregunta X", dec1)

        m_cot = [{"role": "user", "content": "Calcula"}, {"role": "assistant", "content": "<think>\npaso 1\n</think>\n42"}]
        ids2, labs2 = LT.encode_messages_masked(m_cot, tok, 64, 248044)
        dec2 = tok.decode([x for x in labs2 if x != -100])
        self.assertIn("paso 1", dec2)
        self.assertIn("42", dec2)
        self.assertNotIn("Calcula", dec2)

    def test_export_peft_official_keys_and_logit_parity(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            base_m = build_tiny_model(torch.float32, seed=0)
            cfg = LT.build_lora_config(r=4, alpha_over_r=2.0)
            sess = LT.make_lora_session(base_m, cfg, "cpu", mode="lora", checkpointing=False)
            g = torch.Generator().manual_seed(9)
            with torch.no_grad():
                for _, p in sess.groups["lora"]:
                    p.copy_(torch.randn(p.shape, generator=g) * 0.05)
            state_p = t / "lora_state.safetensors"
            H.save_weights(state_p, sess.model, sess.groups, {"r": 4, "lora_scale": 2.0})
            peft_dir = EL.export_peft(state_p, t / "peft", "Theunixroot/tiny")

            ad = _load_st(peft_dir / "adapter_model.safetensors")
            acfg = json.loads((peft_dir / "adapter_config.json").read_text())
            self.assertEqual((acfg["r"], acfg["lora_alpha"]), (4, 8))
            self.assertTrue(any(k.startswith("base_model.model.model.language_model.layers.0.linear_attn.") for k in ad))
            self.assertTrue(any(k.startswith("base_model.model.model.language_model.layers.0.mlp.experts.0.gate_proj.") for k in ad))
            self.assertTrue(any(k.startswith("base_model.model.model.language_model.layers.0.mlp.experts.0.up_proj.") for k in ad))
            self.assertTrue(any(k.startswith("base_model.model.model.language_model.layers.0.mlp.experts.0.down_proj.") for k in ad))
            self.assertFalse(any("mlp.gate." in k for k in ad))

            clean_base = build_tiny_model(torch.float32, seed=0)
            merged = EL.merge_peft_into_model(clean_base, peft_dir)
            x = torch.randint(2, 512, (2, 16))
            par = EL.check_logit_parity(sess.model, merged, x)
            self.assertLess(par["max_abs_diff"], 1e-4, par)
            self.assertLess(par["kl"], 1e-8, par)

    def test_smoke_gate0_and_kill_resume_parity(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            ckpt_dir = build_tiny_checkpoint(t / "ckpt", torch.float32, seed=0)
            tp, vp = LT.build_smoke_masked_npz(t / "data", rows=12, row_len=32)

            # 1) Gate 0 + smoke sin interrupcion (4 pasos)
            out_full = t / "full"
            r_full = subprocess.run([
                sys.executable, str(B35 / "train" / "lora_train.py"),
                "--model", str(ckpt_dir), "--train-data", str(tp), "--val-data", str(vp),
                "--out", str(out_full), "--device", "cpu", "--dtype", "float32",
                "--r", "4", "--steps", "4", "--rows", "4", "--micro-rows", "2",
                "--eval-every", "2", "--ckpt-every", "2", "--with-gate0",
            ], capture_output=True, text=True)
            self.assertEqual(r_full.returncode, 0, r_full.stderr[-800:])
            self.assertTrue(json.loads((out_full / "gate0.json").read_text())["passed"])

            # 2) Preemption simulada en paso 2 (rc=17) y reanudacion hasta paso 4
            out_res = t / "resumed"
            r1 = subprocess.run([
                sys.executable, str(B35 / "train" / "lora_train.py"),
                "--model", str(ckpt_dir), "--train-data", str(tp), "--val-data", str(vp),
                "--out", str(out_res), "--device", "cpu", "--dtype", "float32",
                "--r", "4", "--steps", "4", "--rows", "4", "--micro-rows", "2",
                "--eval-every", "2", "--ckpt-every", "2", "--kill-at", "2",
            ], capture_output=True, text=True)
            self.assertEqual(r1.returncode, 17, r1.stderr[-500:])
            r2 = subprocess.run([
                sys.executable, str(B35 / "train" / "lora_train.py"),
                "--model", str(ckpt_dir), "--train-data", str(tp), "--val-data", str(vp),
                "--out", str(out_res), "--device", "cpu", "--dtype", "float32",
                "--r", "4", "--steps", "4", "--rows", "4", "--micro-rows", "2",
                "--eval-every", "2", "--ckpt-every", "2", "--auto-resume",
            ], capture_output=True, text=True)
            self.assertEqual(r2.returncode, 0, r2.stderr[-800:])

            s_full = _load_st(out_full / "lora_state_last.safetensors")
            s_res = _load_st(out_res / "lora_state_last.safetensors")
            self.assertEqual(set(s_full), set(s_res))
            for k in s_full:
                self.assertTrue(torch.allclose(s_full[k], s_res[k], atol=1e-6), k)

    def test_gguf_lora_export(self):
        llama_dir = REPO.parent / "llama.cpp"
        bin_qwen4 = REPO / "b3_4_qwen4_9b_surgery" / "bin-qwen4"
        if not (llama_dir / "convert_lora_to_gguf.py").is_file() or not (bin_qwen4 / "gguf-py").is_dir():
            self.skipTest("llama.cpp o gguf-py no presente")
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            base_m = build_tiny_model(torch.float32, seed=0)
            cfg = LT.build_lora_config(r=4, alpha_over_r=2.0)
            sess = LT.make_lora_session(base_m, cfg, "cpu", mode="lora", checkpointing=False)
            state_p = t / "lora_state.safetensors"
            H.save_weights(state_p, sess.model, sess.groups, {"r": 4, "lora_scale": 2.0})
            peft_dir = EL.export_peft(state_p, t / "peft", "tiny")

            base_cfg_dir = t / "base_cfg"
            base_cfg_dir.mkdir()
            tc = base_m.config.to_dict()
            (base_cfg_dir / "config.json").write_text(json.dumps({
                "architectures": ["Qwen4MoeForConditionalGeneration"],
                "model_type": "qwen4_moe",
                "text_config": tc,
            }), encoding="utf-8")
            tok_src = REPO / "b3_4_qwen4_9b_surgery" / "models" / "qwen4_35b_meta"
            for fn in ("tokenizer_config.json", "tiktoken.model", "tokenization_qwen4.py"):
                if (tok_src / fn).is_file():
                    (base_cfg_dir / fn).write_bytes((tok_src / fn).read_bytes())
            gguf_out = t / "adapter.gguf"
            EL.export_gguf(peft_dir, base_cfg_dir, gguf_out, outtype="f32",
                           llama_cpp_dir=llama_dir, bin_qwen4_dir=bin_qwen4)
            self.assertTrue(gguf_out.is_file() and gguf_out.stat().st_size > 0)


class TestScoreGen(unittest.TestCase):
    def test_extractors_and_code_execution(self):
        self.assertEqual(SG.extract_mc_letter("<think>hmm</think>\nC) opcion", 4), "C")
        self.assertEqual(SG.extract_mc_letter("Respuesta: H", 10), "H")
        self.assertTrue(SG.score_numeric("Total is $1,234.50", "1235"))
        self.assertTrue(SG.score_numeric("(45.2)", "-45.2"))
        self.assertFalse(SG.score_numeric("100", "120"))

        he_item = {"id": "he:0", "suite": "humaneval", "kind": "code_humaneval", "lang": "en", "domain": "CODIFICACION",
                   "extra": {"prompt": "def add1(x):\n", "test": "def check(fn):\n    assert fn(2) == 3\n", "entry_point": "add1"}}
        self.assertTrue(SG.score_code_item(he_item, "```python\ndef add1(x):\n    return x + 1\n```"))
        self.assertFalse(SG.score_code_item(he_item, "```python\ndef add1(x):\n    return x + 2\n```"))
        self.assertFalse(SG.score_code_item(he_item, "```python\ndef add1(x):\n    while True: pass\n```", timeout_s=0.4))

    def test_score_single_and_paired(self):
        pack = [
            {"id": "m1", "suite": "headqa_es", "kind": "mc", "lang": "es", "domain": "CIENCIA", "gold": "A", "extra": {"n_options": 4}},
            {"id": "m2", "suite": "headqa_es", "kind": "mc", "lang": "es", "domain": "CIENCIA", "gold": "B", "extra": {"n_options": 4}},
            {"id": "n1", "suite": "finqa", "kind": "numeric", "lang": "en", "domain": "FINANZAS", "gold": "10.0", "extra": {}},
            {"id": "w1", "suite": "escritura", "kind": "writing", "lang": "es", "domain": "ESCRITURA", "gold": "", "extra": {}},
        ]
        pred_a = {"m1": "A", "m2": "B", "n1": "10.05", "w1": "Texto variado sin repeticiones exageradas"}
        pred_b = {"m1": "C", "m2": "B", "n1": "20.0", "w1": "la la la la la la la la la la"}
        ra = SG.score_single(pack, pred_a)
        rb = SG.score_single(pack, pred_b)
        self.assertEqual(ra["macro_qa"], 100.0)
        self.assertEqual(rb["macro_qa"], 25.0)
        self.assertEqual(rb["writing_auto"]["loops_gt_02"], 1)
        paired = SG.compare_paired(ra, rb, resamples=200)
        self.assertEqual(paired["macro_qa_paired"]["delta"], 75.0)
        self.assertEqual(SG.blind_pair_verdict("A", "B"), "A")
        self.assertEqual(SG.blind_pair_verdict("A", "A"), "tie")


class TestMcEval(unittest.TestCase):
    def test_selftest(self):
        self.assertEqual(ME.selftest(), 0)


if __name__ == "__main__":
    unittest.main()
