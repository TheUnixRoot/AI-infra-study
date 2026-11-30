"""Platform (store + cuota + executor) con un FakeExecutor: cola, cuota retenida hasta que paran los procesos,
reintentos por clase de fallo, cancelación y expropiación. Sin HTTP ni procesos reales."""
from __future__ import annotations

import unittest

from _target import LabTestCase, spec_dict, tenants_cfg

from mlp.controller import Platform, SubmitRejected
from mlp.executors import FakeExecutor
from mlp.quota import QuotaManager
from mlp.spec import JobSpec
from mlp.store import JobStore


class TestPlatform(LabTestCase):
    def setUp(self):
        self.ex = FakeExecutor()
        self.p = Platform(JobStore(), QuotaManager.from_config(tenants_cfg()), self.ex)

    def submit(self, key=None, **over):
        return self.p.submit(JobSpec(**spec_dict(**over)), key)[0]

    def state(self, jid):
        return self.p.get(jid).state

    def test_queue_until_quota_is_free(self):
        a = self.submit(cpu=3)                         # team-a: 6 cpu (4 nominales + 2 prestadas)
        b = self.submit(cpu=1)                         # 2 cpu más: no cabe (techo 6)
        self.assertEqual((self.state(a.id), self.state(b.id)), ("RUNNING", "PENDING"))
        self.ex.complete(a.id, 0)
        self.assertEqual((self.state(a.id), self.state(b.id)), ("SUCCEEDED", "RUNNING"))

    def test_priority_order_when_quota_frees(self):
        a = self.submit(cpu=3)
        low = self.submit(cpu=1, priority_class="batch-low")
        high = self.submit(cpu=1)
        self.ex.complete(a.id, 0)
        self.assertEqual((self.state(high.id), self.state(low.id)), ("RUNNING", "RUNNING"))
        self.assertEqual([j for j, _, _ in self.ex.launched][1:], [high.id, low.id])   # primero la prioridad alta

    def test_infra_failure_relaunches_and_user_failure_does_not(self):
        a = self.submit(max_retries=1)
        self.ex.complete(a.id, 75)                     # EX_TEMPFAIL -> reintento inmediato
        self.assertEqual((self.state(a.id), self.p.get(a.id).attempt), ("RUNNING", 2))
        self.ex.complete(a.id, 1)                      # error de usuario
        self.assertEqual(self.state(a.id), "FAILED")
        self.assertEqual([(t, att) for _, t, att in self.ex.launched], [(1, 1), (2, 2)])

    def test_cancel_running_holds_quota_until_processes_exit(self):
        a = self.submit(cpu=3)
        b = self.submit(cpu=1)
        self.assertEqual(self.p.cancel(a.id).state, "CANCELLING")
        self.assertEqual(self.ex.stopped, [(a.id, 1)])
        self.assertEqual(self.state(b.id), "PENDING")  # las CPUs de a siguen ocupadas
        self.ex.complete(a.id, 1)                      # los procesos paran (el exit code da igual)
        self.assertEqual((self.state(a.id), self.state(b.id)), ("CANCELLED", "RUNNING"))
        self.assertEqual(self.p.cancel(a.id).state, "CANCELLED")   # idempotente

    def test_cancel_pending_frees_nothing_and_is_immediate(self):
        self.submit(cpu=3)
        b = self.submit(cpu=1)
        self.assertEqual(self.p.cancel(b.id).state, "CANCELLED")
        self.assertEqual(self.ex.stopped, [])

    def test_preempt_requeues_without_spending_retries(self):
        a = self.submit(cpu=3, max_retries=0)
        self.assertEqual(self.p.preempt(a.id).state, "PENDING")
        self.assertEqual(len(self.ex.launched), 1)     # no se relanza hasta que el intento viejo libere la cuota
        self.ex.complete(a.id, -15)
        job = self.p.get(a.id)
        self.assertEqual((job.state, job.attempt, job.preemptions), ("RUNNING", 1, 1))
        self.ex.complete(a.id, 0)
        self.assertEqual(self.state(a.id), "SUCCEEDED")

    def test_rejections(self):
        with self.assertRaises(SubmitRejected):
            self.submit(num_workers=4, gpus_per_worker=8)     # 32 GPUs > 16 (nominal + préstamo)
        with self.assertRaises(SubmitRejected):
            self.submit(tenant="team-z")
        self.assertEqual(self.p.list(), [])

    def test_idempotent_submit_does_not_launch_twice(self):
        a = self.submit("run-1")
        b = self.submit("run-1")
        self.assertEqual(a.id, b.id)
        self.assertEqual(len(self.ex.launched), 1)


if __name__ == "__main__":
    unittest.main()
