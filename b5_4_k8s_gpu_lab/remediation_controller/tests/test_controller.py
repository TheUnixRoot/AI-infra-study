"""Tests de la lógica de remediación (B5.4). Sin clúster: muestras sintéticas y un cliente falso.

    python -m unittest discover -s remediation_controller/tests -v                          # tu plantilla
    K8S_LAB_TARGET=solutions python -m unittest discover -s remediation_controller/tests -v  # auditoría
"""
from __future__ import annotations

import unittest
from datetime import datetime, timezone

from _target import LabTestCase
from fakes import FakeKubeAPI
from remediation_common import Finding, NodeView, Policy, Sample, parse_prometheus_text

import exporter
import faultstate

NOW = datetime(2026, 11, 29, 3, 0, 0, tzinfo=timezone.utc)
POLICY = Policy()
GPU_TAINT = {"key": "nvidia.com/gpu", "value": "present", "effect": "NoSchedule"}
KWOK_TAINT = {"key": "kwok.x-k8s.io/node", "value": "fake", "effect": "NoSchedule"}


def S(name: str, node: str | None, gpu: int, value: float, **labels) -> Sample:
    lab = {"gpu": str(gpu), "UUID": f"GPU-{node}-{gpu}", "modelName": "NVIDIA H100 80GB HBM3", **labels}
    if node is not None:
        lab.setdefault("hostname", node)
    return Sample(name, lab, float(value))


def healthy_samples(nodes=("kwok-h100-01", "kwok-h100-02"), gpus=2) -> list[Sample]:
    out = []
    for n in nodes:
        for g in range(gpus):
            out += [S("DCGM_FI_DEV_GPU_UTIL_RATIO", n, g, 0.93), S("DCGM_FI_DEV_GPU_TEMP_CELSIUS", n, g, 61),
                    S("DCGM_FI_DEV_XID_ERROR", n, g, 0, err_code="0"),
                    S("DCGM_FI_DEV_ECC_DBE_VOL_TOTAL", n, g, 0),
                    S("DCGM_EXP_CLOCK_EVENTS_COUNT", n, g, 0, window_size_in_ms="30000")]
    return out


def fleet(*names: str, **overrides) -> dict[str, NodeView]:
    out = {n: NodeView(n, False, [dict(KWOK_TAINT), dict(GPU_TAINT)]) for n in names}
    out.update(overrides)
    return out


def crit(node: str, gpu: int = 0, code: int | None = 79, kind: str = "xid") -> Finding:
    return Finding(node, str(gpu), kind, code, "critical", "")


class TestDetectFaults(LabTestCase):
    def test_healthy_fleet_has_no_findings(self):
        self.assertEqual(self.call("detect_faults", healthy_samples(), POLICY), {})

    def test_xid79_is_critical(self):
        samples = healthy_samples() + [S("DCGM_FI_DEV_XID_ERROR", "kwok-h100-02", 1, 79, err_code="79")]
        got = self.call("detect_faults", samples, POLICY)
        self.assertEqual(list(got), ["kwok-h100-02"])
        (f,) = got["kwok-h100-02"]
        self.assertEqual((f.node, f.gpu, f.kind, f.code, f.severity), ("kwok-h100-02", "1", "xid", 79, "critical"))

    def test_application_xid_is_only_a_warning(self):
        got = self.call("detect_faults", [S("DCGM_FI_DEV_XID_ERROR", "kwok-h100-01", 0, 13)], POLICY)
        (f,) = got["kwok-h100-01"]
        self.assertEqual((f.kind, f.code, f.severity), ("xid", 13, "warning"))

    def test_custom_policy_changes_criticality(self):
        policy = Policy(critical_xids=frozenset({13}))
        got = self.call("detect_faults", [S("DCGM_FI_DEV_XID_ERROR", "kwok-h100-01", 0, 13)], policy)
        self.assertEqual(got["kwok-h100-01"][0].severity, "critical")

    def test_ecc_dbe_is_critical(self):
        got = self.call("detect_faults", [S("DCGM_FI_DEV_ECC_DBE_VOL_TOTAL", "kwok-h100-03", 4, 2)], POLICY)
        (f,) = got["kwok-h100-03"]
        self.assertEqual((f.gpu, f.kind, f.code, f.severity), ("4", "ecc_dbe", None, "critical"))

    def test_thermal_throttle_is_warning_and_zero_series_ignored(self):
        samples = [
            S("DCGM_EXP_CLOCK_EVENTS_COUNT", "kwok-l40s-01", 2, 30, clock_event="hw_thermal"),
            S("DCGM_EXP_CLOCK_EVENTS_COUNT", "kwok-l40s-01", 1, 0, clock_event="hw_thermal"),
            S("DCGM_EXP_CLOCK_EVENTS_COUNT", "kwok-l40s-02", 0, 12, clock_event="power_cap"),
            S("DCGM_EXP_CLOCK_EVENTS_COUNT", "kwok-l40s-03", 0, 0),
        ]
        got = self.call("detect_faults", samples, POLICY)
        self.assertEqual(list(got), ["kwok-l40s-01"])
        (f,) = got["kwok-l40s-01"]
        self.assertEqual((f.gpu, f.kind, f.severity), ("2", "thermal", "warning"))

    def test_legacy_metric_name_and_old_hostname_label(self):
        samples = [Sample("DCGM_FI_DEV_XID_ERRORS", {"gpu": "3", "Hostname": "kwok-h100-04"}, 95.0)]
        got = self.call("detect_faults", samples, POLICY)
        self.assertEqual(got["kwok-h100-04"][0].code, 95)

    def test_samples_without_hostname_are_ignored(self):
        samples = [Sample("DCGM_FI_DEV_XID_ERROR", {"gpu": "0"}, 79.0)]
        self.assertEqual(self.call("detect_faults", samples, POLICY), {})

    def test_findings_are_sorted_by_gpu_index(self):
        samples = [S("DCGM_FI_DEV_ECC_DBE_VOL_TOTAL", "kwok-h100-01", 10, 1),
                   S("DCGM_FI_DEV_XID_ERROR", "kwok-h100-01", 2, 79),
                   S("DCGM_FI_DEV_ECC_DBE_VOL_TOTAL", "kwok-h100-01", 2, 1)]
        got = self.call("detect_faults", samples, POLICY)
        self.assertEqual([(f.gpu, f.kind) for f in got["kwok-h100-01"]], [("2", "ecc_dbe"), ("2", "xid"), ("10", "ecc_dbe")])

    def test_end_to_end_with_simulator_output_both_schemas(self):
        state = faultstate.empty_state()
        faultstate.apply_fault(state, "kwok-h100-02", 0, "xid", xid=79, now=0)
        faultstate.apply_fault(state, "kwok-h100-03", 5, "ecc_dbe", now=0)
        for schema in ("current", "legacy"):
            text = exporter.render_metrics(state, now=1000.0, seed=7, schema=schema)
            got = self.call("detect_faults", parse_prometheus_text(text), POLICY)
            self.assertEqual(sorted(got), ["kwok-h100-02", "kwok-h100-03"], schema)
            self.assertIn(("0", "xid", 79), [(f.gpu, f.kind, f.code) for f in got["kwok-h100-02"]])
            kinds = sorted((f.kind, f.code) for f in got["kwok-h100-03"])
            self.assertEqual(kinds, [("ecc_dbe", None), ("xid", 48)], schema)


class TestTaintsAndEvents(LabTestCase):
    def test_xid_wins_over_ecc(self):
        findings = [crit("n", 1, None, "ecc_dbe"), crit("n", 3, 79)]
        self.assertEqual(self.call("choose_taint", findings, POLICY),
                         {"key": "gpu-health", "value": "xid79", "effect": "NoSchedule"})

    def test_ecc_only_taint(self):
        self.assertEqual(self.call("choose_taint", [crit("n", 0, None, "ecc_dbe")], POLICY)["value"], "ecc-dbe")

    def test_no_critical_raises_value_error(self):
        warn = Finding("n", "0", "thermal", None, "warning", "")
        with self.assertRaises(ValueError):
            self.call("choose_taint", [warn], POLICY)

    def test_event_shape(self):
        taint = {"key": "gpu-health", "value": "xid79", "effect": "NoSchedule"}
        ev = self.call("build_event", "kwok-h100-02", [crit("kwok-h100-02", 0, 79)], taint, POLICY, NOW)
        self.assertEqual((ev["apiVersion"], ev["kind"], ev["type"], ev["reason"]), ("v1", "Event", "Warning", "GpuHardwareFault"))
        self.assertEqual(ev["involvedObject"], {"apiVersion": "v1", "kind": "Node", "name": "kwok-h100-02"})
        self.assertEqual(ev["metadata"]["namespace"], "default")
        self.assertTrue(ev["metadata"]["generateName"].startswith("kwok-h100-02."))
        self.assertEqual(ev["source"]["component"], POLICY.component)
        self.assertEqual(ev["firstTimestamp"], "2026-11-29T03:00:00Z")
        self.assertEqual(ev["lastTimestamp"], ev["firstTimestamp"])
        self.assertEqual(ev["count"], 1)
        self.assertRegex(ev["message"], r"XID 79")
        self.assertIn("gpu-health=xid79:NoSchedule", ev["message"])

    def test_merge_appends_and_does_not_mutate(self):
        existing = [dict(KWOK_TAINT), dict(GPU_TAINT)]
        snapshot = [dict(t) for t in existing]
        new = {"key": "gpu-health", "value": "xid79", "effect": "NoSchedule"}
        merged = self.call("merge_taints", existing, new)
        self.assertEqual(existing, snapshot)
        self.assertEqual(merged, snapshot + [new])

    def test_merge_is_idempotent(self):
        new = {"key": "gpu-health", "value": "xid79", "effect": "NoSchedule"}
        once = self.call("merge_taints", [dict(GPU_TAINT)], new)
        twice = self.call("merge_taints", once, new)
        self.assertEqual(once, twice)

    def test_merge_replaces_same_key_and_effect_only(self):
        existing = [{"key": "gpu-health", "value": "ecc-dbe", "effect": "NoSchedule"},
                    {"key": "gpu-health", "value": "x", "effect": "NoExecute"}]
        new = {"key": "gpu-health", "value": "xid79", "effect": "NoSchedule"}
        merged = self.call("merge_taints", existing, new)
        self.assertEqual(merged, [existing[1], new])


class TestPlan(LabTestCase):
    def test_single_xid_cordon_taint_event(self):
        plan = self.call("plan_remediation", {"kwok-h100-02": [crit("kwok-h100-02")]},
                         fleet("kwok-h100-01", "kwok-h100-02"), POLICY, NOW)
        self.assertEqual([(a.kind, a.node) for a in plan.actions],
                         [("cordon", "kwok-h100-02"), ("taint", "kwok-h100-02"), ("event", "kwok-h100-02")])
        self.assertEqual(plan.actions[1].payload["taint"]["value"], "xid79")
        self.assertEqual(plan.actions[2].payload["event"]["involvedObject"]["name"], "kwok-h100-02")
        self.assertFalse(plan.page_human)
        self.assertEqual(plan.skipped, {})

    def test_already_tainted_node_is_idempotent(self):
        tainted = NodeView("kwok-h100-02", True, [dict(GPU_TAINT), {"key": "gpu-health", "value": "xid79", "effect": "NoSchedule"}])
        plan = self.call("plan_remediation", {"kwok-h100-02": [crit("kwok-h100-02")]},
                         fleet("kwok-h100-01", **{"kwok-h100-02": tainted}), POLICY, NOW)
        self.assertEqual(plan.actions, [])
        self.assertEqual(plan.skipped, {"kwok-h100-02": "already-remediated"})

    def test_rate_limit_pages_a_human(self):
        names = ("kwok-h100-03", "kwok-h100-01", "kwok-h100-02")
        plan = self.call("plan_remediation", {n: [crit(n)] for n in names}, fleet(*names), POLICY, NOW)
        touched = sorted({a.node for a in plan.actions})
        self.assertEqual(touched, ["kwok-h100-01", "kwok-h100-02"])
        self.assertEqual(plan.skipped, {"kwok-h100-03": "rate-limited"})
        self.assertTrue(plan.page_human)

    def test_existing_quarantine_consumes_budget(self):
        quarantined = NodeView("kwok-l40s-04", True, [{"key": "gpu-health", "value": "ecc-dbe", "effect": "NoSchedule"}])
        names = ("kwok-h100-01", "kwok-h100-02")
        nodes = fleet(*names, **{"kwok-l40s-04": quarantined})
        plan = self.call("plan_remediation", {n: [crit(n)] for n in names}, nodes, Policy(max_remediated_nodes=2), NOW)
        self.assertEqual({a.node for a in plan.actions}, {"kwok-h100-01"})
        self.assertEqual(plan.skipped, {"kwok-h100-02": "rate-limited"})
        self.assertTrue(plan.page_human)

    def test_manually_cordoned_node_gets_taint_and_event_only(self):
        cordoned = NodeView("kwok-h100-02", True, [dict(GPU_TAINT)])
        plan = self.call("plan_remediation", {"kwok-h100-02": [crit("kwok-h100-02")]},
                         fleet(**{"kwok-h100-02": cordoned}), POLICY, NOW)
        self.assertEqual([a.kind for a in plan.actions], ["taint", "event"])

    def test_warnings_only_produce_no_actions(self):
        w1 = Finding("kwok-l40s-02", "3", "thermal", None, "warning", "")
        w0 = Finding("kwok-l40s-01", "1", "xid", 13, "warning", "")
        plan = self.call("plan_remediation", {"kwok-l40s-02": [w1], "kwok-l40s-01": [w0]},
                         fleet("kwok-l40s-01", "kwok-l40s-02"), POLICY, NOW)
        self.assertEqual(plan.actions, [])
        self.assertEqual(plan.warnings, [w0, w1])
        self.assertFalse(plan.page_human)

    def test_unknown_node_is_skipped(self):
        plan = self.call("plan_remediation", {"ghost-node": [crit("ghost-node")]}, fleet("kwok-h100-01"), POLICY, NOW)
        self.assertEqual(plan.actions, [])
        self.assertEqual(plan.skipped, {"ghost-node": "unknown-node"})


class TestExecute(LabTestCase):
    def test_execute_and_second_reconcile_is_noop(self):
        nodes = fleet("kwok-h100-01", "kwok-h100-02")
        api = FakeKubeAPI(nodes)
        findings = {"kwok-h100-02": [crit("kwok-h100-02")]}
        plan = self.call("plan_remediation", findings, api.list_nodes(), POLICY, NOW)
        log = self.call("execute_plan", plan, api, api.list_nodes())
        self.assertEqual(log, ["cordon kwok-h100-02", "taint kwok-h100-02", "event kwok-h100-02"])
        node = api.nodes["kwok-h100-02"]
        self.assertTrue(node.unschedulable)
        self.assertEqual(node.taints, [KWOK_TAINT, GPU_TAINT, {"key": "gpu-health", "value": "xid79", "effect": "NoSchedule"}])
        self.assertEqual(len(api.events), 1)
        # Segunda pasada con el mismo XID todavía visible: no debe repetir nada (idempotencia de extremo a extremo).
        plan2 = self.call("plan_remediation", findings, api.list_nodes(), POLICY, NOW)
        self.assertEqual(plan2.actions, [])
        self.assertEqual(self.call("execute_plan", plan2, api, api.list_nodes()), [])
        self.assertEqual(len(api.events), 1)

    def test_api_error_on_one_node_does_not_stop_the_others(self):
        names = ("kwok-h100-01", "kwok-h100-02")
        api = FakeKubeAPI(fleet(*names), fail_on={("cordon", "kwok-h100-01")})
        plan = self.call("plan_remediation", {n: [crit(n)] for n in names}, api.list_nodes(), POLICY, NOW)
        log = self.call("execute_plan", plan, api, api.list_nodes())
        self.assertTrue(log[0].startswith("error kwok-h100-01"), log)
        self.assertEqual(log[1:], ["cordon kwok-h100-02", "taint kwok-h100-02", "event kwok-h100-02"])
        self.assertNotIn(("set_taints", "kwok-h100-01"), api.calls)
        self.assertTrue(api.nodes["kwok-h100-02"].unschedulable)
        self.assertFalse(api.nodes["kwok-h100-01"].unschedulable)


if __name__ == "__main__":
    unittest.main()
