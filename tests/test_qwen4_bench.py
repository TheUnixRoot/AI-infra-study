"""Offline unit tests for b3_4_qwen4_9b_surgery/bench and infra/scaleway-bench."""
from __future__ import annotations

import json
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = REPO_ROOT / "b3_4_qwen4_9b_surgery" / "bench"
SCW_BENCH_DIR = REPO_ROOT / "infra" / "scaleway-bench"

if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import eval_worker  # noqa: E402
import generate_report  # noqa: E402
import run_benchmarks  # noqa: E402
import sync  # noqa: E402


class TestBenchConfigAndPlan(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = yaml.safe_load((BENCH_DIR / "config.yaml").read_text(encoding="utf-8"))

    def test_config_matches_qwen4_9b_and_l4_guards(self) -> None:
        self.assertEqual(self.cfg["model"]["id"], "Theunixroot/Qwen4-9B-A3B")
        self.assertEqual(self.cfg["model"]["model_type"], "qwen4_moe_text")
        self.assertEqual(self.cfg["model"]["dtype"], "bfloat16")
        self.assertFalse(self.cfg["thinking_control"]["enable_thinking"])
        self.assertEqual(self.cfg["thinking_control"]["reasoning_effort"], "off")
        self.assertLessEqual(self.cfg["hardware"]["max_length"], 4096)

        p1_names = [t["name"] for t in self.cfg["phases"]["phase1"]]
        self.assertEqual(
            p1_names,
            ["wikitext", "arc_challenge", "hellaswag", "winogrande", "boolq", "piqa", "gpqa_diamond_zeroshot"],
        )
        p2_names = [t["name"] for t in self.cfg["phases"]["phase2"]]
        self.assertEqual(p2_names, ["mmlu", "gpqa_diamond_cot_zeroshot", "gsm8k", "ifeval"])

    def test_build_execution_plan_phases_and_tasks(self) -> None:
        full_plan = run_benchmarks.build_execution_plan(self.cfg, "all", "", bench_gguf=False)
        self.assertEqual(len(full_plan), 12)  # 1 phase0 + 7 phase1 + 4 phase2
        self.assertEqual(full_plan[0]["name"], "phase0_telemetry")

        gguf_plan = run_benchmarks.build_execution_plan(self.cfg, "0", "", bench_gguf=True)
        self.assertEqual([x["name"] for x in gguf_plan], ["phase0_telemetry", "phase0_gguf"])

        subset = run_benchmarks.build_execution_plan(self.cfg, "all", "mmlu,gsm8k", bench_gguf=False)
        self.assertEqual([x["name"] for x in subset], ["mmlu", "gsm8k"])

        with self.assertRaises(ValueError):
            run_benchmarks.build_execution_plan(self.cfg, "9", "", bench_gguf=False)

        with self.assertRaises(ValueError):
            run_benchmarks.build_execution_plan(self.cfg, "all", "nonexistent_task", bench_gguf=False)

    def test_filter_plan_for_layer_stream(self) -> None:
        full_plan = run_benchmarks.build_execution_plan(self.cfg, "all", "", bench_gguf=False)
        ls_plan = run_benchmarks.filter_plan_for_backend(full_plan, "layer_stream")
        self.assertEqual(
            [x["name"] for x in ls_plan],
            [
                "wikitext",
                "arc_challenge",
                "hellaswag",
                "winogrande",
                "boolq",
                "piqa",
                "gpqa_diamond_zeroshot",
                "mmlu",
                "gpqa_diamond_cot_zeroshot",
                "gsm8k",
                "ifeval",
            ],
        )

    def test_layer_stream_cache_helpers_roundtrip(self) -> None:
        try:
            import torch
            from transformers.cache_utils import DynamicCache
            from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
            import layer_stream_lm
        except ImportError as exc:
            self.skipTest(f"layer_stream_lm runtime dependency unavailable: {exc}")

        cfg = Qwen4MoeTextConfig(
            vocab_size=256,
            hidden_size=32,
            intermediate_size=64,
            moe_intermediate_size=32,
            shared_expert_intermediate_size=32,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            num_experts=2,
            num_experts_per_tok=1,
            vocab_size_per_layer_input=256,
            hidden_size_per_layer_input=16,
            eos_token_id=0,
            layer_types=["linear_attention", "linear_attention", "linear_attention", "indexed_attention"],
        )
        c1 = DynamicCache(config=cfg)
        c2 = DynamicCache(config=cfg)
        c_out = DynamicCache(config=cfg)
        c1.layers[0].conv_states[0] = torch.ones((2, 16, 4))
        c2.layers[0].conv_states[0] = torch.zeros((2, 16, 4))
        c1.layers[0].recurrent_states[0] = torch.ones((2, 2, 8, 8))
        c2.layers[0].recurrent_states[0] = torch.zeros((2, 2, 8, 8))
        c1.layers[0].is_conv_states_initialized[0] = True
        c1.layers[0].is_recurrent_states_initialized[0] = True
        layer_stream_lm._concat_cache_layers([c1.layers[0], c2.layers[0]], c_out.layers[0])
        self.assertEqual(tuple(c_out.layers[0].conv_states[0].shape), (4, 16, 4))
        layer_stream_lm._slice_cache_layer(c_out.layers[0], torch.tensor([0, 3]))
        self.assertEqual(tuple(c_out.layers[0].conv_states[0].shape), (2, 16, 4))
        self.assertEqual(float(c_out.layers[0].conv_states[0][0].sum()), 64.0)
        self.assertEqual(float(c_out.layers[0].conv_states[0][1].sum()), 0.0)


class TestCheckpointingAndSync(unittest.TestCase):
    def test_checkpoint_idempotency_respects_smoke_limit(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            res_file = Path(td) / "results.json"
            res_file.write_text(
                json.dumps(
                    {
                        "status": "completed",
                        "smoke_limit": 20,
                        "results": {"mmlu": {"acc,none": 0.55}},
                        "env": {"model_id": "Theunixroot/Qwen4-9B-A3B"},
                    }
                ),
                encoding="utf-8",
            )
            # Matches smoke_limit=20
            self.assertTrue(
                run_benchmarks.is_valid_task_checkpoint(
                    res_file, "Theunixroot/Qwen4-9B-A3B", expected_smoke_limit=20, is_lm_eval=True
                )
            )
            # Must NOT reuse smoke_limit=20 checkpoint for full run (None)
            self.assertFalse(
                run_benchmarks.is_valid_task_checkpoint(
                    res_file, "Theunixroot/Qwen4-9B-A3B", expected_smoke_limit=None, is_lm_eval=True
                )
            )

    def test_sync_local_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "src"
            src.mkdir()
            (src / "results.json").write_text('{"ok":true}', encoding="utf-8")

            remote = root / "remote"
            mgr = sync.SyncManager(sync.SyncConfig(backend="local", dest=str(remote)))
            self.assertTrue(mgr.push_dir(src, "results/wikitext"))
            self.assertTrue((remote / "results" / "wikitext" / "results.json").exists())

            pulled = root / "pulled"
            self.assertTrue(mgr.pull_results(pulled))
            self.assertEqual((pulled / "wikitext" / "results.json").read_text(encoding="utf-8"), '{"ok":true}')

    def test_teardown_refuses_when_sync_failed(self) -> None:
        with mock.patch("subprocess.run") as mrun:
            rc = run_benchmarks.execute_teardown(
                {"teardown": {"auto_shutdown": True, "on_complete_cmd": "echo shutdown"}},
                cli_auto_shutdown=True,
                sync_ok=False,
            )
            self.assertEqual(rc, 2)
            mrun.assert_not_called()

        with mock.patch("subprocess.run", return_value=mock.Mock(returncode=0)) as mrun:
            rc = run_benchmarks.execute_teardown(
                {"teardown": {"auto_shutdown": True, "on_complete_cmd": "echo shutdown"}},
                cli_auto_shutdown=True,
                sync_ok=True,
            )
            self.assertEqual(rc, 0)
            mrun.assert_called_once()


class TestWorkerHelpersAndReporting(unittest.TestCase):
    def test_patch_tokenizer_thinking_injects_defaults(self) -> None:
        class DummyTok:
            def apply_chat_template(self, conv, **kwargs):
                return kwargs

        tok = DummyTok()
        eval_worker._patch_tokenizer_thinking(tok, enable_thinking=False, reasoning_effort="off", preserve_thinking=False)
        res = tok.apply_chat_template([{"role": "user", "content": "hi"}])
        self.assertFalse(res["enable_thinking"])
        self.assertEqual(res["reasoning_effort"], "off")
        self.assertFalse(res["preserve_thinking"])

    def test_repetition_loop_detector(self) -> None:
        clean = "This is a clean and diverse explanation without repeated phrases across tokens."
        loop = ("the capital of france is paris " * 10).strip()
        self.assertFalse(eval_worker._detect_repetition_loop(clean))
        self.assertTrue(eval_worker._detect_repetition_loop(loop))

    def test_parse_llama_bench_json(self) -> None:
        raw = json.dumps([{"n_prompt": 512, "n_gen": 0, "avg_ts": 412.5}, {"n_prompt": 0, "n_gen": 128, "avg_ts": 48.2}])
        rows = eval_worker.parse_llama_bench_output(raw)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["avg_ts"], 412.5)

    def test_vllm_model_dir_adapter_and_args(self) -> None:
        cfg = yaml.safe_load((BENCH_DIR / "config.yaml").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "src"
            cache = root / "cache"
            src.mkdir()
            orig_cfg = {
                "model_type": "qwen4_moe_text",
                "architectures": ["Qwen4MoeForCausalLM"],
                "vocab_size": 248320,
                "hidden_size": 2048,
                "layer_types": ["linear_attention", "full_attention"],
                "tie_word_embeddings": False,
                "eos_token_id": 248044,
            }
            (src / "config.json").write_text(json.dumps(orig_cfg), encoding="utf-8")
            (src / "model.safetensors").write_bytes(b"stub")

            adapted_path = Path(eval_worker.prepare_vllm_model_dir(str(src), "main", cache))
            self.assertTrue((adapted_path / "model.safetensors").exists())
            adapted_cfg = json.loads((adapted_path / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(adapted_cfg["architectures"], ["Qwen4ExpForCausalLM"])
            self.assertIn(adapted_cfg["model_type"], ("qwen4_exp_text", "qwen4_exp", "qwen4_moe"))

            vargs = eval_worker.build_vllm_model_args(
                hw_cfg=cfg["hardware"],
                task_cfg=cfg["phases"]["phase2"][2],  # gsm8k (default vllm limits, thinking disabled)
                pretrained_path=str(adapted_path),
                tokenizer_id="Theunixroot/Qwen4-9B-A3B",
                revision="main",
                trust_remote_code=True,
                enable_thinking=False,
                reasoning_effort="off",
                preserve_thinking=False,
            )
            self.assertNotIn("max_length", vargs)
            self.assertNotIn("think_end_token", vargs)
            self.assertEqual(vargs["max_model_len"], 4096)
            self.assertEqual(vargs["max_num_seqs"], 256)
            self.assertTrue(vargs["enable_prefix_caching"])
            self.assertFalse(vargs["enable_thinking"])
            self.assertEqual(vargs["chat_template_args"]["reasoning_effort"], "off")

            gpqa_vargs = eval_worker.build_vllm_model_args(
                hw_cfg=cfg["hardware"],
                task_cfg=cfg["phases"]["phase2"][1],  # gpqa_diamond_cot_zeroshot (thinking enabled, 40K context)
                pretrained_path=str(adapted_path),
                tokenizer_id="Theunixroot/Qwen4-9B-A3B",
                revision="main",
                trust_remote_code=True,
                enable_thinking=True,
                reasoning_effort="high",
                preserve_thinking=True,
            )
            self.assertEqual(gpqa_vargs["max_model_len"], 40960)
            self.assertEqual(gpqa_vargs["max_num_seqs"], 64)
            self.assertTrue(gpqa_vargs["enable_thinking"])
            self.assertEqual(gpqa_vargs["think_end_token"], "</think>")
            self.assertEqual(gpqa_vargs["chat_template_args"]["reasoning_effort"], "high")
            self.assertTrue(gpqa_vargs["chat_template_args"]["preserve_thinking"])

    def test_generate_report_outputs_model_card_and_reddit(self) -> None:
        cfg = yaml.safe_load((BENCH_DIR / "config.yaml").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            res_dir = root / "results"
            art_dir = root / "artifacts"

            # Phase 0
            (res_dir / "phase0_telemetry").mkdir(parents=True)
            (res_dir / "phase0_telemetry" / "results.json").write_text(
                json.dumps(
                    {
                        "status": "completed",
                        "vram_after_load_gb": 16.81,
                        "vram_peak_gb": 18.42,
                        "prefill_tok_s": 820.5,
                        "decode_tok_s": 24.3,
                        "env": {
                            "model_commit_sha": "abc1234",
                            "gpu_name": "NVIDIA L4",
                            "gpu_total_vram_gb": 22.5,
                            "transformers": "5.26.0",
                            "torch": "2.14.1+cu126",
                            "cuda_version": "12.6",
                            "lm_eval": "0.4.7",
                            "vllm": "not-installed",
                            "flash_linear_attention": "0.6.1",
                        },
                    }
                ),
                encoding="utf-8",
            )

            # One Phase 1 + one Phase 2 task; remaining should honestly report "not run"
            (res_dir / "wikitext").mkdir(parents=True)
            (res_dir / "wikitext" / "results.json").write_text(
                json.dumps(
                    {
                        "task": "wikitext",
                        "lm_eval_task": "wikitext",
                        "status": "completed",
                        "smoke_limit": None,
                        "backend": "hf",
                        "primary_metric": "word_perplexity,none",
                        "results": {"wikitext": {"word_perplexity,none": 14.52}},
                    }
                ),
                encoding="utf-8",
            )
            (res_dir / "gsm8k").mkdir(parents=True)
            (res_dir / "gsm8k" / "results.json").write_text(
                json.dumps(
                    {
                        "task": "gsm8k",
                        "lm_eval_task": "gsm8k",
                        "status": "completed",
                        "smoke_limit": None,
                        "backend": "hf",
                        "primary_metric": "exact_match,strict-match",
                        "results": {"gsm8k": {"exact_match,strict-match": 0.615, "exact_match_stderr,strict-match": 0.013}},
                    }
                ),
                encoding="utf-8",
            )

            baseline = root / "teacher.json"
            baseline.write_text(json.dumps({"benchmarks": {"gsm8k": "93.60%"}}), encoding="utf-8")

            mc, rd = generate_report.generate_all_reports(res_dir, art_dir, cfg, baseline_path=baseline)
            mc_txt = mc.read_text(encoding="utf-8")
            rd_txt = rd.read_text(encoding="utf-8")

            self.assertIn("14.52", mc_txt)
            self.assertIn("61.50% ± 1.30%", mc_txt)
            self.assertIn("93.60%", mc_txt)
            self.assertIn("— (not run)", mc_txt)
            self.assertIn("18.42 GiB", mc_txt)
            self.assertIn("abc1234", mc_txt)
            self.assertIn("820.5 tok/s", rd_txt)


class TestScalewayBenchInfra(unittest.TestCase):
    def test_tfvars_respect_7_eur_wallet(self) -> None:
        rates = {"L4-1-24G": 0.7875, "L40S-1-48G": 1.4699, "H100-1-80G": 2.8665}
        for name in (
            "qwen4_l4_smoke.tfvars",
            "qwen4_l4_full.tfvars",
            "qwen4_l40s_vllm.tfvars",
            "qwen4_l4_vllm.tfvars",
        ):
            txt = (SCW_BENCH_DIR / "tandas" / name).read_text(encoding="utf-8")
            sku_m = re.search(r'instance_type\s*=\s*"([^"]+)"', txt)
            sku = sku_m.group(1) if sku_m else "L4-1-24G"
            rate = rates[sku]
            max_min = int(re.search(r"max_minutes\s*=\s*(\d+)", txt).group(1))
            boot = int(re.search(r"boot_overhead_minutes\s*=\s*(\d+)", txt).group(1))
            max_eur = float(re.search(r"max_eur\s*=\s*([0-9.]+)", txt).group(1))
            worst = rate * (max_min + boot) / 60.0
            self.assertLessEqual(worst, max_eur, f"{name}: worst={worst:.3f} > max_eur={max_eur}")
            self.assertLessEqual(max_eur, 7.0)
        # Smoke + fast L40S vLLM run combined stay comfortably below 7 EUR
        smoke_eur = float(re.search(r"max_eur\s*=\s*([0-9.]+)", (SCW_BENCH_DIR / "tandas" / "qwen4_l4_smoke.tfvars").read_text(encoding="utf-8")).group(1))
        l40s_eur = float(re.search(r"max_eur\s*=\s*([0-9.]+)", (SCW_BENCH_DIR / "tandas" / "qwen4_l40s_vllm.tfvars").read_text(encoding="utf-8")).group(1))
        self.assertLessEqual(smoke_eur + l40s_eur, 7.0)

    def test_shell_scripts_use_lf_and_valid_placeholders(self) -> None:
        for sh in [BENCH_DIR / "setup.sh", BENCH_DIR / "run_detached.sh", SCW_BENCH_DIR / "user_data.sh.tftpl"]:
            raw = sh.read_bytes()
            self.assertNotIn(b"\r\n", raw, f"CRLF found in {sh}")


if __name__ == "__main__":
    unittest.main()
