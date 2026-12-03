"""Tests offline (sin GPU ni Docker) para b3_3_qwen35_4b_mix y minimización KLD en orchestrator."""

from __future__ import annotations

import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from b3_3_qwen35_4b_mix import eval_heldout_mix, eval_sealed_mix, mix_common, recipe_qwen35_4b_mix  # noqa: E402
from research_chatroom import orchestrator as orch  # noqa: E402


class TestRecipeAndCliGeneration(unittest.TestCase):
    def test_default_recipe_valid_and_builds_flags(self) -> None:
        recipe = recipe_qwen35_4b_mix.get_quant_recipe()
        clean = recipe_qwen35_4b_mix.validate_recipe(recipe, tied_embeddings=True)
        self.assertIn(clean["base_type"], recipe_qwen35_4b_mix.ALLOWED_BASE_TYPES)
        self.assertTrue(clean["use_imatrix"])

        custom = {
            "base_type": "IQ2_XS",
            "token_embd_type": "Q4_K",
            "output_type": "Q4_K",
            "tensor_rules": [
                (r"blk\.0\..*", "IQ3_XXS"),
                (r"ffn_down\.weight", "Q3_K"),
            ],
            "use_imatrix": True,
        }
        args = recipe_qwen35_4b_mix.build_llama_quantize_args(
            custom,
            "/work/in.gguf",
            "/work/out.gguf",
            "/work/imatrix.dat",
            nthreads=4,
            tied_embeddings=True,
        )
        self.assertEqual(
            args,
            [
                "--imatrix",
                "/work/imatrix.dat",
                "--token-embedding-type",
                "Q4_K",
                "--tensor-type",
                r"blk\.0\..*=IQ3_XXS",
                "--tensor-type",
                r"ffn_down\.weight=Q3_K",
                "/work/in.gguf",
                "/work/out.gguf",
                "IQ2_XS",
                "4",
            ],
        )

    def test_rejects_unsupported_type_invalid_regex_and_tied_mismatch(self) -> None:
        with self.assertRaises(ValueError):
            recipe_qwen35_4b_mix.validate_recipe(
                {
                    "base_type": "Q4_K_M",  # no permitido como base_type en 2 GB
                    "token_embd_type": "Q4_K",
                    "output_type": "Q4_K",
                    "tensor_rules": [],
                    "use_imatrix": True,
                }
            )
        with self.assertRaises(ValueError):
            recipe_qwen35_4b_mix.validate_recipe(
                {
                    "base_type": "IQ2_S",
                    "token_embd_type": "FAKE_QUANT",
                    "output_type": "FAKE_QUANT",
                    "tensor_rules": [],
                    "use_imatrix": True,
                }
            )
        with self.assertRaises(ValueError):
            recipe_qwen35_4b_mix.validate_recipe(
                {
                    "base_type": "IQ2_S",
                    "token_embd_type": "Q4_K",
                    "output_type": "Q5_K",  # viola tied_embeddings=True
                    "tensor_rules": [],
                    "use_imatrix": True,
                },
                tied_embeddings=True,
            )
        with self.assertRaises(ValueError):
            recipe_qwen35_4b_mix.validate_recipe(
                {
                    "base_type": "IQ2_S",
                    "token_embd_type": "Q4_K",
                    "output_type": "Q4_K",
                    "tensor_rules": [("[unclosed", "Q3_K")],
                    "use_imatrix": True,
                }
            )


class TestPhysicalGuardsAndEvalJson(unittest.TestCase):
    def test_parse_offload_and_oom(self) -> None:
        oom_log = "CUDA error: out of memory\nllama_init_from_model: failed to allocate CUDA0"
        st_oom = mix_common.parse_offload_and_oom(oom_log)
        self.assertTrue(st_oom["oom"])

        partial_log = "llm_load_tensors: offloaded 29/33 layers to GPU\nblk.30.ffn_down.weight assigned to device CPU"
        st_partial = mix_common.parse_offload_and_oom(partial_log)
        self.assertFalse(st_partial["oom"])
        self.assertFalse(st_partial["offload_ok"])
        self.assertEqual(st_partial["offloaded_layers"], (29, 33))

        ok_log = "llm_load_tensors: offloaded 33/33 layers to GPU\nCUDA0 model buffer size = 1420.0 MiB"
        st_ok = mix_common.parse_offload_and_oom(ok_log)
        self.assertFalse(st_ok["oom"])
        self.assertTrue(st_ok["offload_ok"])

    def test_quality_gate_limits(self) -> None:
        self.assertTrue(
            mix_common.compute_quality_gate(
                vram_peak_mib=1850.0, tg128=24.5, mean_kld=0.12, same_top=82.0, oom=False, offload_ok=True
            )
        )
        # VRAM > 1900 MiB falla
        self.assertFalse(
            mix_common.compute_quality_gate(
                vram_peak_mib=1901.0, tg128=24.5, mean_kld=0.12, same_top=82.0, oom=False, offload_ok=True
            )
        )
        # tg128 < 18.0 falla
        self.assertFalse(
            mix_common.compute_quality_gate(
                vram_peak_mib=1850.0, tg128=17.9, mean_kld=0.12, same_top=82.0, oom=False, offload_ok=True
            )
        )
        # SameTop < 60% falla
        self.assertFalse(
            mix_common.compute_quality_gate(
                vram_peak_mib=1850.0, tg128=24.5, mean_kld=0.12, same_top=59.9, oom=False, offload_ok=True
            )
        )
        # OOM / NaN KLD falla
        self.assertFalse(
            mix_common.compute_quality_gate(
                vram_peak_mib=1850.0, tg128=24.5, mean_kld=float("nan"), same_top=82.0, oom=False, offload_ok=True
            )
        )
        self.assertFalse(
            mix_common.compute_quality_gate(
                vram_peak_mib=1850.0, tg128=24.5, mean_kld=0.12, same_top=82.0, oom=True, offload_ok=True
            )
        )

    def test_eval_sealed_mix_json_output_and_vram_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            asset_dir = tpath / "b3_3_qwen35_4b_mix"
            (asset_dir / "data").mkdir(parents=True)
            (asset_dir / "logits").mkdir(parents=True)
            (asset_dir / "tmp").mkdir(parents=True)
            (asset_dir / "data" / "dev_wikitext.txt").write_text("sample", encoding="utf-8")
            (asset_dir / "logits" / "dev_base.kld").write_bytes(b"kld")
            cand = asset_dir / "tmp" / "candidate.gguf"
            cand.write_bytes(b"0" * 1024)

            fake_bin = tpath / "bin"
            fake_bin.mkdir()
            for name in ("llama-bench", "llama-perplexity", "llama-cli", "llama-quantize"):
                (fake_bin / name).write_text("", encoding="utf-8")

            class FakeMonitor:
                def __init__(self, peak: float) -> None:
                    self.peak_mib = peak

                def __enter__(self) -> "FakeMonitor":
                    return self

                def __exit__(self, *_: object) -> None:
                    return None

            def fake_docker(_repo: Path, cmd: str, **_kw: object) -> subprocess.CompletedProcess[str]:
                if "llama-cli" in cmd:
                    return subprocess.CompletedProcess(cmd, 0, "ok", "offloaded 33/33 layers to GPU")
                if "llama-bench" in cmd:
                    return subprocess.CompletedProcess(
                        cmd,
                        0,
                        json.dumps([{"n_prompt": 128, "n_gen": 128, "avg_ts": 25.4}]),
                        "offloaded 33/33 layers to GPU",
                    )
                return subprocess.CompletedProcess(
                    cmd,
                    0,
                    "Final estimate: PPL = 14.8500\nMean    KLD:   0.095000 ± 0.001\n"
                    "Median  KLD:   0.088000\nSame top p: 83.200 ± 0.4 %\n",
                    "offloaded 33/33 layers to GPU",
                )

            buf = io.StringIO()
            with (
                patch.object(eval_sealed_mix, "resolve_repo_and_asset_dir", return_value=(tpath, asset_dir)),
                patch.object(
                    eval_sealed_mix,
                    "load_candidate_recipe",
                    return_value=(recipe_qwen35_4b_mix.get_quant_recipe(), "deadbeef", True),
                ),
                patch.object(eval_sealed_mix, "wait_gpu_cooldown", return_value=52.0),
                patch.object(eval_sealed_mix, "query_gpu_stats", return_value={"temp_c": 56.0}),
                patch.object(eval_sealed_mix, "ensure_quantized_candidate", return_value=(cand, 1520.0)),
                patch.object(eval_sealed_mix, "select_cuda_bin_dir", return_value=fake_bin),
                patch.object(eval_sealed_mix, "select_quantize_bin_dir", return_value=fake_bin),
                patch.object(eval_sealed_mix, "run_docker_cmd", side_effect=fake_docker),
                patch.object(eval_sealed_mix, "VramPeakMonitor", return_value=FakeMonitor(1945.0)),
                patch.object(sys, "argv", ["eval_sealed_mix.py"]),
                redirect_stdout(buf),
            ):
                rc = eval_sealed_mix.main()

            self.assertEqual(rc, 1)  # vram_peak_mib=1945 > 1900 debe fallar
            payload = json.loads(buf.getvalue().strip().splitlines()[-1])
            self.assertFalse(payload["quality_gate"])
            self.assertFalse(payload["higher_is_better"])
            self.assertEqual(payload["binary_sha256"], "deadbeef")
            self.assertEqual(payload["details"]["vram_peak_mib"], 1945.0)
            self.assertEqual(payload["details"]["tg128"], 25.4)
            self.assertFalse(cand.exists())  # debe limpiar tmp/candidate.gguf

    def test_heldout_prompt_checker(self) -> None:
        ok_json, _ = eval_heldout_mix._check_prompt_response("json_strict", '{"status": "ok", "value": 42}')
        self.assertTrue(ok_json)
        bad_loop, _ = eval_heldout_mix._check_prompt_response("logic_short", "no " * 15)
        self.assertFalse(bad_loop)


class TestOrchestratorKldMinimization(unittest.TestCase):
    def test_kld_minimization_gain_ratchet_and_program_file(self) -> None:
        # 0.200 -> 0.160 es mejora +20% cuando higher_is_better=False
        passed, gain = orch.passes_ratchet({"metric": 0.160, "quality_gate": True, "higher_is_better": False}, 0.200, 2.5)
        self.assertTrue(passed)
        self.assertAlmostEqual(gain, 20.0, places=5)

        # Empeorar KLD (0.200 -> 0.220) es -10% y falla ratchet
        passed_bad, gain_bad = orch.passes_ratchet(
            {"metric": 0.220, "quality_gate": True, "higher_is_better": False}, 0.200, 2.5
        )
        self.assertFalse(passed_bad)
        self.assertAlmostEqual(gain_bad, -10.0, places=5)

    def test_run_single_experiment_minimizes_kld_with_custom_program_and_heldout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            room = repo / "research_chatroom"
            (room / "room_state").mkdir(parents=True)
            (room / "program.md").write_text("# Default\n", encoding="utf-8")
            custom_prog = repo / "custom_program.md"
            custom_prog.write_text("# Custom Qwen3.5 KLD Min\nMinimizar mean_kld.\n", encoding="utf-8")
            (repo / "target.py").write_text("KLD = 0.200\n", encoding="utf-8")
            (repo / "eval_kld.py").write_text(
                "import json, pathlib\n"
                "ns = {}\n"
                "exec(pathlib.Path('target.py').read_text(encoding='utf-8'), ns)\n"
                "print(json.dumps({'metric': float(ns['KLD']), 'higher_is_better': False, "
                "'quality_gate': True, 'binary_sha256': 'sha_kld', 'gpu_temp_c': 55.0}))\n",
                encoding="utf-8",
            )
            (repo / "heldout_ok.py").write_text("print('{\"heldout_kld\": 0.151}')\n", encoding="utf-8")

            subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)
            champ_before = orch.ensure_champion_branch(repo)

            client = MagicMock()
            client.messages.create.side_effect = [
                SimpleNamespace(
                    usage=SimpleNamespace(input_tokens=500, cache_creation_input_tokens=0, cache_read_input_tokens=0, output_tokens=50),
                    content=[
                        SimpleNamespace(type="text", text="Hipótesis: bajar KLD a 0.150"),
                        SimpleNamespace(type="tool_use", id="w1", name="write_target_file", input={"content": "KLD = 0.150\n"}),
                    ],
                ),
                SimpleNamespace(
                    usage=SimpleNamespace(input_tokens=0, cache_creation_input_tokens=0, cache_read_input_tokens=500, output_tokens=20),
                    content=[SimpleNamespace(type="tool_use", id="w2", name="run_sealed_eval", input={})],
                ),
                SimpleNamespace(
                    usage=SimpleNamespace(input_tokens=0, cache_creation_input_tokens=0, cache_read_input_tokens=500, output_tokens=20),
                    content=[SimpleNamespace(type="text", text="KLD reducido a 0.150.")],
                ),
                SimpleNamespace(
                    usage=SimpleNamespace(input_tokens=400, cache_creation_input_tokens=0, cache_read_input_tokens=0, output_tokens=60),
                    content=[
                        SimpleNamespace(
                            type="text",
                            text=json.dumps(
                                {
                                    "verdict": "APPROVE",
                                    "risk_flags": [],
                                    "reason": "KLD bajó 25% y heldout consistente",
                                    "lesson": "Proteger capas sensibles reduce KLD",
                                }
                            ),
                        )
                    ],
                ),
            ]
            ledger = orch.BudgetLedger(spend_path=room / "room_state" / "spend.json", max_eur=5.0)
            status, new_metric, champ_after = orch.run_single_experiment(
                exp_id=1,
                repo_root=repo,
                room_dir=room,
                worktrees_root=room / ".worktrees",
                target_rel="target.py",
                eval_cmd=f"{sys.executable} eval_kld.py",
                heldout_cmd=f"{sys.executable} heldout_ok.py",
                eval_timeout=30,
                max_turns=6,
                min_gain_pct=2.5,
                baseline_metric=0.200,
                champion_sha=champ_before,
                client=client,
                model=orch.DEFAULT_MODEL,
                worker_effort="medium",
                auditor_effort="high",
                max_output_tokens=4096,
                ledger=ledger,
                failure_counts={},
                program_path=custom_prog,
            )
            self.assertEqual(status, "KEEP")
            self.assertAlmostEqual(new_metric, 0.150, places=5)
            self.assertNotEqual(champ_after, champ_before)
            auditor_msg = client.messages.create.call_args_list[-1].kwargs["messages"][0]["content"]
            self.assertIn("Custom Qwen3.5 KLD Min", auditor_msg)
            self.assertIn("heldout_kld", auditor_msg)


if __name__ == "__main__":
    unittest.main()
