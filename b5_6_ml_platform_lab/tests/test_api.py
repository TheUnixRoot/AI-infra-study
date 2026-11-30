"""API HTTP /v1 con FastAPI TestClient y FakeExecutor (+ el SDK hablando con la API real en memoria)."""
from __future__ import annotations

import unittest

from _target import LabTestCase, skip_unless, spec_dict, tenants_cfg


@skip_unless("fastapi", "httpx")
class TestAPI(LabTestCase):
    def setUp(self):
        from fastapi.testclient import TestClient

        from mlp.app import create_app
        from mlp.controller import Platform
        from mlp.executors import FakeExecutor
        from mlp.quota import QuotaManager
        from mlp.store import JobStore
        self.ex = FakeExecutor()
        self.app = create_app(Platform(JobStore(), QuotaManager.from_config(tenants_cfg()), self.ex))
        self.c = TestClient(self.app)

    def post(self, key=None, as_tenant=None, **over):
        headers = {k: v for k, v in (("Idempotency-Key", key), ("X-Tenant", as_tenant)) if v}
        return self.c.post("/v1/jobs", json=spec_dict(**over), headers=headers)

    def test_submit_and_idempotent_replay(self):
        r1 = self.post("run-42")
        self.assertEqual(r1.status_code, 201)
        self.assertEqual(r1.headers["location"], "/v1/jobs/job-1")
        self.assertEqual(r1.json()["state"], "RUNNING")
        r2 = self.post("run-42")
        self.assertEqual((r2.status_code, r2.json()["id"], r2.headers.get("idempotent-replayed")), (200, "job-1", "true"))
        r3 = self.post("run-42", num_workers=3)
        self.assertEqual(r3.status_code, 409)
        self.assertEqual(len(self.c.get("/v1/jobs").json()), 1)

    def test_validation_and_quota_rejection(self):
        self.assertEqual(self.c.post("/v1/jobs", json={**spec_dict(), "gpu": 1}).status_code, 422)
        r = self.post(num_workers=4, gpus_per_worker=8)
        self.assertEqual(r.status_code, 422)
        self.assertIn("gpu", r.json()["detail"])

    def test_cancel_two_phase_over_http(self):
        jid = self.post().json()["id"]
        r = self.c.post(f"/v1/jobs/{jid}:cancel")
        self.assertEqual((r.status_code, r.json()["state"]), (202, "CANCELLING"))
        self.ex.complete(jid, 1)
        self.assertEqual(self.c.get(f"/v1/jobs/{jid}").json()["state"], "CANCELLED")
        self.assertEqual(self.c.post(f"/v1/jobs/{jid}:cancel").json()["state"], "CANCELLED")
        self.assertEqual(self.c.post("/v1/jobs/job-404:cancel").status_code, 404)

    def test_list_filters_and_tenant_isolation(self):
        a = self.post(as_tenant="team-a").json()["id"]
        self.post(as_tenant="team-b", tenant="team-b")
        self.assertEqual(self.post(as_tenant="team-b").status_code, 403)          # spec de team-a desde team-b
        self.assertEqual([j["id"] for j in self.c.get("/v1/jobs", params={"tenant": "team-b"}).json()], ["job-2"])
        self.assertEqual([j["id"] for j in self.c.get("/v1/jobs", headers={"X-Tenant": "team-b"}).json()], ["job-2"])
        self.assertEqual(self.c.get(f"/v1/jobs/{a}", headers={"X-Tenant": "team-b"}).status_code, 404)
        self.assertEqual(self.c.post(f"/v1/jobs/{a}:cancel", headers={"X-Tenant": "team-b"}).status_code, 404)
        self.assertEqual(len(self.c.get("/v1/jobs", params={"state": "RUNNING"}).json()), 2)
        self.assertEqual(self.c.get("/v1/jobs", params={"state": "DONE"}).status_code, 422)

    def test_manifest(self):
        ray = self.post(framework="ray", gpus_per_worker=1).json()["id"]
        m = self.c.get(f"/v1/jobs/{ray}/manifest").json()
        self.assertEqual((m["kind"], m["spec"]["suspend"]), ("RayJob", True))
        torch = self.post().json()["id"]
        self.assertEqual(self.c.get(f"/v1/jobs/{torch}/manifest").status_code, 422)

    def test_sdk_against_real_api(self):
        """El SDK sobre el transporte del TestClient: misma clave en el reintento -> mismo job."""
        from sdk import ConflictError, MLPClient
        import httpx

        def bridge(req: httpx.Request) -> httpx.Response:     # httpx.Client del SDK -> TestClient (ASGI en memoria)
            r = self.c.request(req.method, req.url.path, params=req.url.params, content=req.content,
                               headers=dict(req.headers))
            return httpx.Response(r.status_code, headers=r.headers, content=r.content)

        with MLPClient("http://testserver", transport=httpx.MockTransport(bridge), sleep=lambda s: None) as cli:
            a = cli.submit(spec_dict(), idempotency_key="sdk-1")
            b = cli.submit(spec_dict(), idempotency_key="sdk-1")
            self.assertEqual(a["id"], b["id"])
            with self.assertRaises(ConflictError):
                cli.submit(spec_dict(num_workers=1), idempotency_key="sdk-1")
            self.assertEqual(cli.cancel(a["id"])["state"], "CANCELLING")
            self.ex.complete(a["id"], 1)
            self.assertEqual(cli.wait(a["id"], timeout=1)["state"], "CANCELLED")
            self.assertEqual([j["id"] for j in cli.list(state="CANCELLED")], [a["id"]])


if __name__ == "__main__":
    unittest.main()
