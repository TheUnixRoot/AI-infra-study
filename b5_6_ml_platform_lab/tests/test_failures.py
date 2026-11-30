"""EJERCICIO 3: clasificación de fallos y política de reintentos."""
from __future__ import annotations

import unittest

from _target import LabTestCase

from mlp.failures import Decision, FailureClass, classify_exit, retry_decision

F = FailureClass


class TestClassify(LabTestCase):
    def test_exit_codes(self):
        cases = [(0, F.NONE), (1, F.USER), (2, F.USER), (75, F.INFRA), (-15, F.PREEMPTED), (143, F.PREEMPTED),
                 (-9, F.INFRA), (137, F.INFRA), (-7, F.INFRA), (135, F.INFRA), (-11, F.USER), (139, F.USER),
                 (None, F.INFRA)]
        for code, expected in cases:
            with self.subTest(exit_code=code):
                self.assertIs(classify_exit(code), expected)

    def test_reason_wins_over_exit_code(self):
        self.assertIs(classify_exit(137, "OOMKilled"), F.USER)               # se repetiría al reintentar
        self.assertIs(classify_exit(143, "PreemptionByScheduler"), F.PREEMPTED)
        self.assertIs(classify_exit(1, "Preempted"), F.PREEMPTED)            # Workload Evicted/Preempted (Kueue)
        self.assertIs(classify_exit(1, "DeletionByTaintManager"), F.INFRA)   # taint NoExecute (nodo malo)
        self.assertIs(classify_exit(1, "Xid"), F.INFRA)
        self.assertIs(classify_exit(1, "AlgoDesconocido"), F.USER)           # reason desconocido -> exit code


class TestRetryDecision(LabTestCase):
    def test_table(self):
        self.assertIs(retry_decision(F.NONE, 1, 2), Decision.SUCCEED)
        self.assertIs(retry_decision(F.USER, 1, 2), Decision.FAIL)           # el usuario no gasta GPUs reintentando
        self.assertIs(retry_decision(F.INFRA, 1, 2), Decision.RETRY)
        self.assertIs(retry_decision(F.INFRA, 2, 2), Decision.RETRY)
        self.assertIs(retry_decision(F.INFRA, 3, 2), Decision.FAIL)          # max_retries=2 -> 3 intentos
        self.assertIs(retry_decision(F.INFRA, 1, 0), Decision.FAIL)
        self.assertIs(retry_decision(F.PREEMPTED, 99, 0), Decision.REQUEUE)  # no gasta reintentos


if __name__ == "__main__":
    unittest.main()
