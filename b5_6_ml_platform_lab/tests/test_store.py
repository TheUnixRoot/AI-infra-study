"""EJERCICIOS 1 y 2: submit idempotente y cancelación en dos fases (más el resto de la máquina de estados)."""
from __future__ import annotations

import threading
import unittest

from _target import LabTestCase, spec_dict

from mlp.failures import FailureClass
from mlp.spec import JobSpec
from mlp.store import IdempotencyConflict, InvalidTransition, JobNotFound, JobStore

F = FailureClass


def S(**over) -> JobSpec:
    return JobSpec(**spec_dict(**over))


class TestIdempotentSubmit(LabTestCase):
    def setUp(self):
        self.st = JobStore()

    def test_same_key_same_spec_returns_same_job(self):
        a, created_a = self.st.submit(S(), "run-42")
        b, created_b = self.st.submit(S(), "run-42")
        self.assertEqual((a.id, created_a), ("job-1", True))
        self.assertEqual((b.id, created_b), ("job-1", False))
        self.assertEqual(len(self.st.list()), 1)

    def test_replay_works_in_any_state(self):
        a, _ = self.st.submit(S(), "k")
        self.st.admit(a.id), self.st.start(a.id), self.st.finish(a.id, F.NONE, 0)
        b, created = self.st.submit(S(), "k")
        self.assertEqual((b.id, created, b.state), (a.id, False, "SUCCEEDED"))

    def test_same_key_other_spec_conflicts(self):
        self.st.submit(S(), "run-42")
        with self.assertRaises(IdempotencyConflict):
            self.st.submit(S(num_workers=4), "run-42")
        self.assertEqual(len(self.st.list()), 1)

    def test_key_is_scoped_per_tenant_and_optional(self):
        a, _ = self.st.submit(S(), "k")
        b, created = self.st.submit(S(tenant="team-b"), "k")
        self.assertTrue(created)
        self.assertNotEqual(a.id, b.id)
        c, _ = self.st.submit(S())
        d, _ = self.st.submit(S())
        self.assertNotEqual(c.id, d.id)                       # sin clave, cada envío es un job nuevo
        self.assertEqual([j.id for j in self.st.list()], ["job-1", "job-2", "job-3", "job-4"])

    def test_concurrent_retries_create_one_job(self):
        ids, errors, barrier = [], [], threading.Barrier(8)

        def worker():
            barrier.wait()
            try:
                ids.append(self.st.submit(S(), "same")[0].id)
            except Exception as e:  # noqa: BLE001 - se relanza en el hilo del test
                errors.append(e)
        ts = [threading.Thread(target=worker) for _ in range(8)]
        [t.start() for t in ts]
        [t.join() for t in ts]
        if errors:
            raise errors[0]
        self.assertEqual(set(ids), {"job-1"})
        self.assertEqual(len(self.st.list()), 1)


class TestTwoPhaseCancel(LabTestCase):
    def setUp(self):
        self.st = JobStore()
        self.id = self.st.submit(S())[0].id

    def test_cancel_pending_is_immediate(self):
        job, prev = self.st.cancel(self.id)
        self.assertEqual((prev, job.state), ("PENDING", "CANCELLED"))

    def test_cancel_admitted_is_immediate(self):
        self.st.admit(self.id)
        job, prev = self.st.cancel(self.id)
        self.assertEqual((prev, job.state), ("ADMITTED", "CANCELLED"))

    def test_cancel_running_waits_for_processes(self):
        self.st.admit(self.id), self.st.start(self.id)
        job, prev = self.st.cancel(self.id)
        self.assertEqual((prev, job.state), ("RUNNING", "CANCELLING"))
        job, prev = self.st.cancel(self.id)                  # idempotente
        self.assertEqual((prev, job.state), ("CANCELLING", "CANCELLING"))
        job = self.st.finish(self.id, F.USER, 1)              # los procesos paran (con el código que sea)
        self.assertEqual(job.state, "CANCELLED")
        self.assertEqual(self.st.cancel(self.id)[0].state, "CANCELLED")   # terminal: no-op
        self.assertEqual([h["state"] for h in job.history], ["PENDING", "ADMITTED", "RUNNING", "CANCELLING", "CANCELLED"])

    def test_preempt_while_cancelling_ends_cancelled(self):
        self.st.admit(self.id), self.st.start(self.id), self.st.cancel(self.id)
        self.assertEqual(self.st.preempt(self.id).state, "CANCELLED")

    def test_cancel_unknown(self):
        with self.assertRaises(JobNotFound):
            self.st.cancel("job-999")


class TestLifecycle(LabTestCase):
    """Resto de la máquina de estados (depende de submit y de retry_decision)."""

    def setUp(self):
        self.st = JobStore()

    def run_attempt(self, job_id, failure, code):
        self.st.admit(job_id), self.st.start(job_id)
        return self.st.finish(job_id, failure, code)

    def test_p36_like_sequence(self):
        jid = self.st.submit(S(max_retries=1), "run-42")[0].id
        self.assertEqual(self.run_attempt(jid, F.INFRA, 75).state, "PENDING")      # reintento: attempt 2
        self.st.admit(jid)
        self.assertEqual(self.st.preempt(jid).preemptions, 1)                     # no gasta reintento
        job = self.run_attempt(jid, F.NONE, 0)
        self.assertEqual((job.state, job.attempt, job.preemptions, job.exit_code), ("SUCCEEDED", 2, 1, 0))
        self.assertEqual([h["state"] for h in job.history],
                         ["PENDING", "ADMITTED", "RUNNING", "PENDING", "ADMITTED", "PENDING", "ADMITTED", "RUNNING",
                          "SUCCEEDED"])

    def test_infra_retries_exhaust_then_fail(self):
        jid = self.st.submit(S(max_retries=2))[0].id
        states = [self.run_attempt(jid, F.INFRA, 75).state for _ in range(3)]
        self.assertEqual(states, ["PENDING", "PENDING", "FAILED"])
        self.assertEqual(self.st.get(jid).attempt, 3)

    def test_user_error_fails_without_retry(self):
        jid = self.st.submit(S(max_retries=2))[0].id
        job = self.run_attempt(jid, F.USER, 1)
        self.assertEqual((job.state, job.attempt, job.failure_class), ("FAILED", 1, "user"))

    def test_preemption_requeues_forever_without_spending(self):
        jid = self.st.submit(S(max_retries=0))[0].id
        for _ in range(5):
            self.assertEqual(self.run_attempt(jid, F.PREEMPTED, -15).state, "PENDING")
        self.assertEqual((self.st.get(jid).attempt, self.st.get(jid).preemptions), (1, 5))

    def test_invalid_transitions_do_not_change_state(self):
        jid = self.st.submit(S())[0].id
        for op in (self.st.start, lambda j: self.st.finish(j, F.NONE, 0), self.st.preempt):
            with self.assertRaises(InvalidTransition):
                op(jid)
        self.assertEqual(self.st.get(jid).state, "PENDING")
        self.run_attempt(jid, F.NONE, 0)
        with self.assertRaises(InvalidTransition):
            self.st.admit(jid)

    def test_list_filters_and_copies(self):
        a = self.st.submit(S())[0].id
        self.st.submit(S(tenant="team-b"))
        self.st.admit(a)
        self.assertEqual([j.id for j in self.st.list(state="ADMITTED")], [a])
        self.assertEqual([j.id for j in self.st.list(tenant="team-b")], ["job-2"])
        self.st.get(a).history.append({"state": "HACK"})       # devuelve copias: no se puede corromper el store
        self.assertNotIn("HACK", [h["state"] for h in self.st.get(a).history])
        with self.assertRaises(ValueError):
            self.st.list(state="DONE")


if __name__ == "__main__":
    unittest.main()
