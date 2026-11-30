"""JobSpec y cuota (no son ejercicio: pasan con cualquier MLP_TARGET)."""
from __future__ import annotations

import unittest

from _target import LabTestCase, spec_dict, tenants_cfg
from pydantic import ValidationError

from mlp.quota import QuotaManager, UnknownTenant
from mlp.spec import JobSpec


class TestJobSpec(LabTestCase):
    def test_valid_and_resources(self):
        s = JobSpec(**spec_dict(num_workers=4, gpus_per_worker=2, cpu=1.5))
        self.assertEqual(s.resources(), {"cpu": 6.0, "gpu": 8.0})
        self.assertEqual(s.priority_value, 1000)

    def test_extra_field_is_rejected(self):
        with self.assertRaises(ValidationError):
            JobSpec(**spec_dict(gpu=8))           # typo de gpus_per_worker: no se ignora en silencio

    def test_invalid_values(self):
        for bad in ({"tenant": "Team_A"}, {"num_workers": 0}, {"memory": "16GB"}, {"framework": "jax"},
                    {"priority_class": "inference-critical"}, {"entrypoint": []}):
            with self.subTest(bad=bad), self.assertRaises(ValidationError):
                JobSpec(**spec_dict(**bad))

    def test_fingerprint(self):
        a, b = JobSpec(**spec_dict()), JobSpec(**dict(reversed(list(spec_dict().items()))))
        self.assertEqual(a.fingerprint(), b.fingerprint())          # el orden de las claves no importa
        self.assertNotEqual(a.fingerprint(), JobSpec(**spec_dict(num_workers=3)).fingerprint())


class TestQuota(LabTestCase):
    def setUp(self):
        self.q = QuotaManager.from_config(tenants_cfg())     # cohorte: cpu 6, gpu 16

    def test_nominal_then_borrow_then_ceiling(self):
        self.assertTrue(self.q.try_admit("team-a", {"cpu": 4, "gpu": 8}))    # su nominal
        self.assertTrue(self.q.try_admit("team-a", {"cpu": 2, "gpu": 8}))    # presta de team-b (libre)
        self.assertFalse(self.q.try_admit("team-a", {"cpu": 0, "gpu": 1}))   # techo nominal + préstamo
        self.assertFalse(self.q.try_admit("team-b", {"cpu": 1, "gpu": 0}))   # la cohorte está llena de cpu
        self.q.release("team-a", {"cpu": 2, "gpu": 8})
        self.assertTrue(self.q.try_admit("team-b", {"cpu": 2, "gpu": 8}))
        self.assertEqual(self.q.usage()["team-b"], {"cpu": 2.0, "gpu": 8.0})

    def test_gang_all_or_nothing(self):
        self.assertFalse(self.q.try_admit("team-b", {"cpu": 1, "gpu": 9}))   # gpu no cabe -> no reserva cpu
        self.assertEqual(self.q.usage()["team-b"], {"cpu": 0.0, "gpu": 0.0})

    def test_never_fits(self):
        self.assertIsNone(self.q.never_fits("team-a", {"cpu": 6, "gpu": 16}))
        self.assertIn("gpu", self.q.never_fits("team-a", {"cpu": 1, "gpu": 17}))
        self.assertIn("cpu", self.q.never_fits("team-b", {"cpu": 3, "gpu": 0}))   # team-b no puede prestar
        with self.assertRaises(UnknownTenant):
            self.q.never_fits("team-z", {"cpu": 1})


if __name__ == "__main__":
    unittest.main()
