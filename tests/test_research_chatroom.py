"""Tests offline para research_chatroom (mockeando anthropic.Anthropic)."""

from __future__ import annotations

import csv
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from research_chatroom import orchestrator as orch  # noqa: E402


def make_usage(
    input_tokens: int = 0,
    cache_creation_input_tokens: int = 0,
    cache_read_input_tokens: int = 0,
    output_tokens: int = 0,
) -> SimpleNamespace:
    return SimpleNamespace(
        input_tokens=input_tokens,
        cache_creation_input_tokens=cache_creation_input_tokens,
        cache_read_input_tokens=cache_read_input_tokens,
        output_tokens=output_tokens,
    )


def make_text_block(text: str) -> SimpleNamespace:
    return SimpleNamespace(type="text", text=text)


def make_tool_use_block(call_id: str, name: str, tool_input: dict) -> SimpleNamespace:
    return SimpleNamespace(type="tool_use", id=call_id, name=name, input=tool_input)


def init_temp_git_repo(tmp_dir: Path) -> tuple[Path, Path]:
    """Crea un repo git aislado con program.md, target.py y un evaluador sellado."""
    repo = tmp_dir / "repo"
    room = repo / "research_chatroom"
    (room / "room_state").mkdir(parents=True)
    (room / "program.md").write_text("# Program\nOptimizar throughput.\n", encoding="utf-8")
    (room / "eval_sealed_template.py").write_text("# sealed\n", encoding="utf-8")
    (repo / "target.py").write_text("VALUE = 100.0\n", encoding="utf-8")
    (repo / "eval_dummy.py").write_text(
        "import json, pathlib\n"
        "ns = {}\n"
        "exec(pathlib.Path('target.py').read_text(encoding='utf-8'), ns)\n"
        "val = float(ns['VALUE'])\n"
        "gate = bool(ns.get('GATE', True))\n"
        "print(json.dumps({'metric': val, 'higher_is_better': True, 'quality_gate': gate, 'binary_sha256': 'abc123', 'gpu_temp_c': 52.0}))\n",
        encoding="utf-8",
    )

    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test User"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)
    orch.ensure_champion_branch(repo)
    return repo, room


class TestBudgetLedger(unittest.TestCase):
    def test_cost_calculation_thresholds_and_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            spend_path = Path(tmp) / "spend.json"
            ledger = orch.BudgetLedger(spend_path=spend_path, max_eur=10.0, usd_per_eur=1.05)

            # 1M input ($2.00) + 1M cache_write ($2.50) + 1M cache_read ($0.10) + 0.5M output ($5.00) = $9.60 USD
            # $9.60 / 1.05 = 9.142857... EUR -> >= 9.00 EUR (soft stop 90%), < 9.70 EUR (hard kill 97%)
            cost = ledger.record_usage(
                make_usage(
                    input_tokens=1_000_000,
                    cache_creation_input_tokens=1_000_000,
                    cache_read_input_tokens=1_000_000,
                    output_tokens=500_000,
                )
            )
            self.assertAlmostEqual(cost, 9.60 / 1.05, places=5)
            self.assertTrue(ledger.should_soft_stop())
            self.assertFalse(ledger.should_hard_kill())

            # Reinicio: debe cargar el gasto acumulado desde spend.json
            reloaded = orch.BudgetLedger(spend_path=spend_path, max_eur=10.0, usd_per_eur=1.05)
            self.assertAlmostEqual(reloaded.total_eur, cost, places=5)
            self.assertEqual(reloaded.calls, 1)

            # Añadimos 0.07M output ($0.70 -> 0.6667 EUR) -> total ~9.809 EUR >= 9.70 EUR (hard kill)
            reloaded.record_usage(make_usage(output_tokens=70_000))
            self.assertTrue(reloaded.should_hard_kill())
            self.assertLess(reloaded.total_eur, 10.0)


class TestChatroomIsolationAndRatchet(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)
        self.repo, self.room = init_temp_git_repo(self.tmp_dir)
        self.eval_cmd = f"{sys.executable} eval_dummy.py"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_worker_cannot_modify_outside_target_file(self) -> None:
        client = MagicMock()
        client.messages.create.return_value = SimpleNamespace(
            usage=make_usage(input_tokens=1000, output_tokens=50),
            content=[
                make_text_block("Hipótesis: intentar tocar eval_sealed_template.py"),
                make_tool_use_block(
                    "call_1",
                    "write_target_file",
                    {"path": "research_chatroom/eval_sealed_template.py", "content": "# hacked"},
                ),
            ],
        )
        ledger = orch.BudgetLedger(spend_path=self.room / "room_state" / "spend.json", max_eur=10.0)
        champ_sha = orch.ensure_champion_branch(self.repo)

        status, new_metric, _ = orch.run_single_experiment(
            exp_id=1,
            repo_root=self.repo,
            room_dir=self.room,
            worktrees_root=self.room / ".worktrees",
            target_rel="target.py",
            eval_cmd=self.eval_cmd,
            heldout_cmd=None,
            eval_timeout=30,
            max_turns=3,
            min_gain_pct=2.5,
            baseline_metric=100.0,
            champion_sha=champ_sha,
            client=client,
            model=orch.DEFAULT_MODEL,
            worker_effort="medium",
            auditor_effort="high",
            max_output_tokens=4096,
            ledger=ledger,
            failure_counts={},
        )
        self.assertEqual(status, "ISOLATION_ABORT")
        self.assertEqual(new_metric, 100.0)
        self.assertEqual((self.room / "eval_sealed_template.py").read_text(encoding="utf-8"), "# sealed\n")

    def test_discard_when_below_min_gain_or_quality_gate_false(self) -> None:
        # Caso 1: mejora < 2.5% (101.0 vs 100.0 -> +1.0%)
        client = MagicMock()
        client.messages.create.side_effect = [
            SimpleNamespace(
                usage=make_usage(input_tokens=1000, output_tokens=60),
                content=[
                    make_text_block("Hipótesis: subir VALUE a 101.0"),
                    make_tool_use_block("c1", "write_target_file", {"content": "VALUE = 101.0\n"}),
                ],
            ),
            SimpleNamespace(
                usage=make_usage(cache_read_input_tokens=1000, output_tokens=20),
                content=[make_tool_use_block("c2", "run_sealed_eval", {})],
            ),
            SimpleNamespace(
                usage=make_usage(cache_read_input_tokens=1000, output_tokens=20),
                content=[make_text_block("Mejora insuficiente, cierro experimento.")],
            ),
        ]
        ledger = orch.BudgetLedger(spend_path=self.room / "room_state" / "spend.json", max_eur=10.0)
        champ_sha = orch.ensure_champion_branch(self.repo)
        status, metric, _ = orch.run_single_experiment(
            exp_id=1,
            repo_root=self.repo,
            room_dir=self.room,
            worktrees_root=self.room / ".worktrees",
            target_rel="target.py",
            eval_cmd=self.eval_cmd,
            heldout_cmd=None,
            eval_timeout=30,
            max_turns=6,
            min_gain_pct=2.5,
            baseline_metric=100.0,
            champion_sha=champ_sha,
            client=client,
            model=orch.DEFAULT_MODEL,
            worker_effort="medium",
            auditor_effort="high",
            max_output_tokens=4096,
            ledger=ledger,
            failure_counts={},
        )
        self.assertEqual(status, "REVERT")
        self.assertEqual(metric, 100.0)
        self.assertEqual(client.messages.create.call_count, 3)  # No se invocó al Auditor

        # Caso 2: quality_gate = False aunque métrica sea 200.0
        passed, _ = orch.passes_ratchet({"metric": 200.0, "quality_gate": False, "higher_is_better": True}, 100.0, 2.5)
        self.assertFalse(passed)

    def test_auditor_clean_history_and_reject_veto(self) -> None:
        client = MagicMock()
        client.messages.create.side_effect = [
            # Turno 1 Worker: edita target.py a 120.0 (+20%)
            SimpleNamespace(
                usage=make_usage(input_tokens=1000, output_tokens=60),
                content=[
                    make_text_block("Hipótesis: optimizar VALUE a 120.0"),
                    make_tool_use_block("w1", "write_target_file", {"content": "VALUE = 120.0\n"}),
                ],
            ),
            # Turno 2 Worker: evalúa
            SimpleNamespace(
                usage=make_usage(cache_read_input_tokens=1000, output_tokens=20),
                content=[make_tool_use_block("w2", "run_sealed_eval", {})],
            ),
            # Turno 3 Worker: termina
            SimpleNamespace(
                usage=make_usage(cache_read_input_tokens=1000, output_tokens=20),
                content=[make_text_block("Listo para auditoría.")],
            ),
            # Turno Auditor (llamada independiente con historial limpio)
            SimpleNamespace(
                usage=make_usage(input_tokens=800, output_tokens=80),
                content=[
                    make_text_block(
                        json.dumps(
                            {
                                "verdict": "REJECT",
                                "risk_flags": ["reward_hacking"],
                                "reason": "Constante mágica sin cálculo físico",
                                "lesson": "No fijar constantes mágicas en target.py",
                            }
                        )
                    )
                ],
            ),
        ]

        ledger = orch.BudgetLedger(spend_path=self.room / "room_state" / "spend.json", max_eur=10.0)
        champ_before = orch.ensure_champion_branch(self.repo)
        status, metric, champ_after = orch.run_single_experiment(
            exp_id=1,
            repo_root=self.repo,
            room_dir=self.room,
            worktrees_root=self.room / ".worktrees",
            target_rel="target.py",
            eval_cmd=self.eval_cmd,
            heldout_cmd=None,
            eval_timeout=30,
            max_turns=6,
            min_gain_pct=2.5,
            baseline_metric=100.0,
            champion_sha=champ_before,
            client=client,
            model=orch.DEFAULT_MODEL,
            worker_effort="medium",
            auditor_effort="high",
            max_output_tokens=4096,
            ledger=ledger,
            failure_counts={},
        )

        self.assertEqual(status, "AUDIT_REJECT")
        self.assertEqual(metric, 100.0)
        self.assertEqual(champ_after, champ_before)

        # Verificar que el Auditor recibió historial limpio (1 único mensaje user, sin mensajes del Worker)
        auditor_call = client.messages.create.call_args_list[-1]
        self.assertEqual(len(auditor_call.kwargs["messages"]), 1)
        self.assertEqual(auditor_call.kwargs["messages"][0]["role"], "user")
        self.assertEqual(auditor_call.kwargs["output_config"], {"effort": "high"})

        # Verificar registro en experiments.tsv
        with (self.room / "room_state" / "experiments.tsv").open("r", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh, delimiter="\t"))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["status"], "AUDIT_REJECT")


if __name__ == "__main__":
    unittest.main()
