"""EJERCICIO 6: JobSpec -> RayJob ray.io/v1 para Kueue (solo render; reglas de KubeRay v1.8.0 y de Kueue)."""
from __future__ import annotations

import unittest

import yaml
from _target import LAB_DIR, LabTestCase, spec_dict

from mlp.kuberay import MAX_RAYJOB_NAME, KubeRayRenderer
from mlp.spec import JobSpec


def ray_spec(**over) -> JobSpec:
    return JobSpec(**spec_dict(**{"framework": "ray", "gpus_per_worker": 1, **over}))


class TestKubeRayRenderer(LabTestCase):
    def setUp(self):
        self.r = KubeRayRenderer()

    def test_kueue_fields(self):
        labels, fields = self.r.kueue_fields(ray_spec(priority_class="batch-low"))
        self.assertEqual(labels, {"kueue.x-k8s.io/queue-name": "team-a-lq", "kueue.x-k8s.io/priority-class": "batch-low"})
        self.assertIs(fields["suspend"], True)
        self.assertIs(fields["shutdownAfterJobFinishes"], True)
        self.assertEqual(fields["backoffLimit"], 0)
        self.assertGreater(fields["ttlSecondsAfterFinished"], 0)

    def test_render_round_trips_through_yaml(self):
        m = yaml.safe_load(self.r.to_yaml(self.r.render_spec(ray_spec(num_workers=3), "job-7", attempt=2)))
        self.assertEqual((m["apiVersion"], m["kind"]), ("ray.io/v1", "RayJob"))
        self.assertEqual((m["metadata"]["name"], m["metadata"]["namespace"]), ("demo-job-7", "team-a"))
        self.assertEqual(m["metadata"]["labels"]["kueue.x-k8s.io/queue-name"], "team-a-lq")
        spec = m["spec"]
        self.assertEqual(spec["entrypoint"], "python train.py")
        # Reglas de validación de KubeRay v1.8.0 (validation.go)
        self.assertTrue(spec["shutdownAfterJobFinishes"])         # suspend exige shutdownAfterJobFinishes
        self.assertNotIn("clusterSelector", spec)                 # Kueue no admite un RayCluster existente
        wg = spec["rayClusterSpec"]["workerGroupSpecs"]
        self.assertLessEqual(len(wg), 17)                         # Kueue: <= 18 PodSets (head + 17 grupos)
        self.assertEqual((wg[0]["replicas"], wg[0]["minReplicas"], wg[0]["maxReplicas"]), (3, 3, 3))
        res = wg[0]["template"]["spec"]["containers"][0]["resources"]
        self.assertEqual(res["limits"]["nvidia.com/gpu"], "1")
        self.assertNotIn("nvidia.com/gpu", res["requests"])
        self.assertEqual(yaml.safe_load(spec["runtimeEnvYAML"])["env_vars"]["MLP_ATTEMPT"], "2")

    def test_cpu_only_has_no_gpu_and_torch_is_rejected(self):
        m = self.r.render_spec(ray_spec(gpus_per_worker=0), "job-1")
        lim = m["spec"]["rayClusterSpec"]["workerGroupSpecs"][0]["template"]["spec"]["containers"][0]["resources"]["limits"]
        self.assertNotIn("nvidia.com/gpu", lim)
        with self.assertRaises(ValueError):
            self.r.render_spec(JobSpec(**spec_dict()), "job-1")

    def test_name_limit(self):
        long_name = "x" * 30
        with self.assertRaises(ValueError):
            self.r.render_spec(ray_spec(name=long_name), "job-123456789012345")   # 30 + 1 + 20 > 47
        self.assertEqual(MAX_RAYJOB_NAME, 47)

    def test_committed_sample_matches_renderer(self):
        """k8s/40-rayjob-sample.yaml es la salida de tools/render_rayjob.py: si cambias el renderer, regénéralo."""
        import sys
        sys.path.insert(0, str(LAB_DIR / "tools"))
        import render_rayjob
        for fname, job_id, kwok in (("40-rayjob-sample.yaml", "job-1", False), ("41-rayjob-kwok.yaml", "job-2", True)):
            with self.subTest(file=fname):
                expected = render_rayjob.render(LAB_DIR / "examples" / "job_ray.yaml", job_id, kwok)
                committed = (LAB_DIR / "k8s" / fname).read_text(encoding="utf-8")
                self.assertEqual(yaml.safe_load(committed), yaml.safe_load(expected))
        sub = yaml.safe_load((LAB_DIR / "k8s" / "41-rayjob-kwok.yaml").read_text(encoding="utf-8"))
        self.assertEqual(sub["spec"]["submitterPodTemplate"]["spec"]["nodeSelector"], {"type": "kwok"})


if __name__ == "__main__":
    unittest.main()
