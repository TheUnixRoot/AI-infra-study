"""Tests de la fontanería común y del simulador (pasan con cualquier K8S_LAB_TARGET: no son el ejercicio)."""
from __future__ import annotations

import math
import unittest

import _target  # noqa: F401  (añade remediation_controller/ y gpu_fault_simulator/ al sys.path)
import exporter
import faultstate
import inventory
from remediation_common import parse_prometheus_text


class TestParser(unittest.TestCase):
    def test_parses_labels_with_escapes_and_special_values(self):
        text = (
            "# HELP x help\n# TYPE x gauge\n"
            'x{a="1",msg="say \\"hi\\"",path="C:\\\\tmp"} 3\n'
            "y 1.5e+09\n"
            'z{a="b"} NaN\n'
        )
        s = parse_prometheus_text(text)
        self.assertEqual([x.name for x in s], ["x", "y", "z"])
        self.assertEqual(s[0].labels, {"a": "1", "msg": 'say "hi"', "path": "C:\\tmp"})
        self.assertEqual(s[1].value, 1.5e9)
        self.assertTrue(math.isnan(s[2].value))

    def test_rejects_garbage(self):
        with self.assertRaises(ValueError):
            parse_prometheus_text("not a metric line at all {")


class TestSimulator(unittest.TestCase):
    def test_inventory_shape(self):
        self.assertEqual(len(inventory.NODES), 8)
        self.assertEqual(inventory.total_gpus_by_model(), {"NVIDIA H100 80GB HBM3": 32, "NVIDIA L40S": 16})
        uuids = [g.uuid for g in inventory.all_gpus()]
        self.assertEqual(len(uuids), len(set(uuids)))

    def test_render_is_deterministic_and_complete(self):
        st = faultstate.empty_state()
        for schema, temp_name in (("current", "DCGM_FI_DEV_GPU_TEMP_CELSIUS"), ("legacy", "DCGM_FI_DEV_GPU_TEMP")):
            a = exporter.render_metrics(st, now=1234.0, seed=1, schema=schema)
            self.assertEqual(a, exporter.render_metrics(st, now=1234.0, seed=1, schema=schema))
            temps = [x for x in parse_prometheus_text(a) if x.name == temp_name]
            self.assertEqual(len(temps), 48, schema)
            for x in temps:
                self.assertTrue({"gpu", "UUID", "pci_bus_id", "device", "modelName", "hostname"} <= set(x.labels))

    def test_default_schema_is_dcgm_exporter_4_9_names_and_units(self):
        s = parse_prometheus_text(exporter.render_metrics(faultstate.empty_state(), now=1.0))
        names = {x.name for x in s}
        self.assertTrue({"DCGM_FI_DEV_GPU_UTIL_RATIO", "DCGM_FI_DEV_GPU_TEMP_CELSIUS", "DCGM_FI_DEV_XID_ERROR",
                         "DCGM_FI_DEV_SM_CLOCK_HERTZ", "DCGM_FI_DEV_BOARD_POWER_WATTS"} <= names)
        self.assertFalse({"DCGM_FI_DEV_GPU_UTIL", "DCGM_FI_DEV_GPU_TEMP", "DCGM_FI_DEV_XID_ERRORS"} & names)
        self.assertTrue(all(0 <= x.value <= 1 for x in s if x.name == "DCGM_FI_DEV_GPU_UTIL_RATIO"))
        self.assertTrue(all(x.value > 1e8 for x in s if x.name == "DCGM_FI_DEV_SM_CLOCK_HERTZ"))

    def test_xid79_hides_readings_and_counts_total(self):
        st = faultstate.apply_fault(faultstate.empty_state(), "kwok-h100-02", 0, "xid", xid=79, now=0)
        samples = parse_prometheus_text(exporter.render_metrics(st, now=10.0))
        on_gpu = [x for x in samples if x.labels.get("hostname") == "kwok-h100-02" and x.labels.get("gpu") == "0"]
        names = {x.name for x in on_gpu}
        self.assertIn("DCGM_FI_DEV_XID_ERROR", names)
        self.assertNotIn("DCGM_FI_DEV_GPU_TEMP_CELSIUS", names)
        xid = [x for x in on_gpu if x.name == "DCGM_FI_DEV_XID_ERROR"][0]
        self.assertEqual((xid.value, xid.labels["err_code"]), (79.0, "79"))
        total = [x for x in on_gpu if x.name == "DCGM_EXP_XID_ERRORS_TOTAL"]
        self.assertEqual([(x.labels["xid"], x.value) for x in total], [("79", 1.0)])

    def test_thermal_and_clear(self):
        st = faultstate.apply_fault(faultstate.empty_state(), "kwok-l40s-01", 2, "thermal", now=100.0)

        def pick(samples, name):
            return [x.value for x in samples if x.name == name and x.labels["hostname"] == "kwok-l40s-01" and x.labels["gpu"] == "2"]
        cur = parse_prometheus_text(exporter.render_metrics(st, now=160.0, tick_seconds=0))
        leg = parse_prometheus_text(exporter.render_metrics(st, now=160.0, tick_seconds=0, schema="legacy"))
        self.assertEqual(pick(cur, "DCGM_FI_DEV_GPU_TEMP_CELSIUS"), [exporter.THERMAL_TEMP_C])
        self.assertEqual(pick(cur, "DCGM_FI_DEV_GPU_THERMAL_THROTTLE_SECONDS_TOTAL"), [60.0])
        self.assertEqual(pick(leg, "DCGM_FI_DEV_THERMAL_VIOLATION"), [60e9])
        self.assertEqual(pick(cur, "DCGM_FI_DEV_SM_CLOCK_HERTZ")[0] / 1e6, pick(leg, "DCGM_FI_DEV_SM_CLOCK")[0])
        faultstate.apply_fault(st, "kwok-l40s-01", None, "clear", now=200.0)
        self.assertEqual(st["faults"], {})

    def test_invalid_requests(self):
        with self.assertRaises(faultstate.FaultError):
            faultstate.apply_fault(faultstate.empty_state(), "kwok-h100-09", 0, "xid", xid=79)
        with self.assertRaises(faultstate.FaultError):
            faultstate.apply_fault(faultstate.empty_state(), "kwok-l40s-01", 4, "thermal")
        with self.assertRaises(faultstate.FaultError):
            faultstate.apply_fault(faultstate.empty_state(), "kwok-h100-01", 0, "xid", xid=0)


if __name__ == "__main__":
    unittest.main()
