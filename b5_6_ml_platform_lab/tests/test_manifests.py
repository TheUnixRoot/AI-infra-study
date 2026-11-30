"""Coherencia de los YAML del laboratorio (no es ejercicio): Kueue v1beta2, colas por tenant, ejemplos válidos."""
from __future__ import annotations

import unittest

import yaml
from _target import LAB_DIR, LabTestCase

from mlp.spec import JobSpec

KUEUE_API = "kueue.x-k8s.io/v1beta2"


def docs(path):
    return [d for d in yaml.safe_load_all(path.read_text(encoding="utf-8")) if d]


class TestManifests(LabTestCase):
    def test_all_yaml_parse(self):
        files = sorted(p for p in LAB_DIR.rglob("*.y*ml") if ".runs" not in p.parts)
        self.assertGreaterEqual(len(files), 6)
        for f in files:
            with self.subTest(file=f.name):
                docs(f)

    def test_examples_are_valid_jobspecs(self):
        for f in sorted((LAB_DIR / "examples").glob("*.yaml")):
            with self.subTest(file=f.name):
                JobSpec(**yaml.safe_load(f.read_text(encoding="utf-8")))

    def test_queues_wire_up(self):
        objs = [d for f in sorted((LAB_DIR / "k8s").glob("*.yaml")) for d in docs(f)]
        by_kind = {}
        for o in objs:
            by_kind.setdefault(o["kind"], []).append(o)
        cqs = {o["metadata"]["name"]: o for o in by_kind["ClusterQueue"]}
        nss = {o["metadata"]["name"]: o for o in by_kind["Namespace"]}
        for o in by_kind["ClusterQueue"] + by_kind["LocalQueue"] + by_kind.get("Cohort", []):
            self.assertEqual(o["apiVersion"], KUEUE_API)
        for lq in by_kind["LocalQueue"]:
            ns = lq["metadata"]["namespace"]
            self.assertEqual(lq["metadata"]["name"], f"{ns}-lq")          # convención del renderer
            cq = cqs[lq["spec"]["clusterQueue"]]
            sel = cq["spec"]["namespaceSelector"]["matchLabels"]
            self.assertTrue(set(sel.items()) <= set(nss[ns]["metadata"]["labels"].items()), ns)
        sample = docs(LAB_DIR / "k8s" / "40-rayjob-sample.yaml")[0]
        self.assertIn(sample["metadata"]["namespace"], nss)
        lqs = {(o["metadata"]["namespace"], o["metadata"]["name"]) for o in by_kind["LocalQueue"]}
        self.assertIn((sample["metadata"]["namespace"], sample["metadata"]["labels"]["kueue.x-k8s.io/queue-name"]), lqs)


if __name__ == "__main__":
    unittest.main()
