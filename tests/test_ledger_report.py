"""ledger_report.py con una fila `panel_total` en el ledger (no lleva `gpu`)."""
import contextlib
import io
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "infra" / "modal-train"))

import ledger_report  # noqa: E402

ENTRIES = [
    {"month": "2026-12", "job": "a", "gpu": "L4", "worst_case_usd": 0.5},
    {"month": "2026-12", "job": "panel_total", "actual_usd": 17.29},
    {"month": "2026-12", "job": "b", "gpu": "L40S", "worst_case_usd": 1.0},
]


class LedgerReportTest(unittest.TestCase):
    def test_panel_total_no_es_un_lanzamiento(self):
        with mock.patch.object(ledger_report.B, "ledger_entries", return_value=ENTRIES):
            rows = [r for r in ledger_report.rows("2026-12") if r[0] == "A"]
        self.assertEqual([r[1] for r in rows], ["a", "b"])

    def test_el_informe_completo_no_falla(self):
        out = io.StringIO()
        with mock.patch.object(ledger_report.B, "ledger_entries", return_value=ENTRIES), \
                mock.patch.object(sys, "argv", ["ledger_report.py", "--month", "2026-12"]), \
                contextlib.redirect_stdout(out):
            self.assertEqual(ledger_report.main(), 0)
        self.assertIn("panel_total", out.getvalue())


if __name__ == "__main__":
    unittest.main()
