"""SDK: reintentos con backoff ante fallos de red apoyados en la clave de idempotencia (transporte falso, sin servidor).

No es un ejercicio con TODO: pasa con cualquier MLP_TARGET.
"""
from __future__ import annotations

import json
import unittest

from _target import LabTestCase, skip_unless, spec_dict


class FakeServer:
    """Servidor en memoria con idempotencia, y "red" que falla según un guion.

    ``script`` es una lista de fallos para las siguientes peticiones: ``"connect"`` (la petición no llega),
    ``"lost"`` (el servidor la PROCESA pero la respuesta se pierde: ReadTimeout), un entero (código HTTP) o ``None``.
    """

    def __init__(self, script=()):
        import httpx
        self.httpx, self.script, self.jobs, self.keys, self.requests = httpx, list(script), {}, {}, 0

    def process(self, request):
        if request.method == "POST" and request.url.path == "/v1/jobs":
            body, key = json.loads(request.content), request.headers.get("Idempotency-Key")
            if key in self.keys:
                jid = self.keys[key]
                return (200 if self.jobs[jid]["spec"] == body else 409), self.jobs[jid]
            jid = f"job-{len(self.jobs) + 1}"
            self.jobs[jid] = {"id": jid, "state": "PENDING", "spec": body}
            self.keys[key] = jid
            return 201, self.jobs[jid]
        jid = request.url.path.split("/")[-1]
        return (200, self.jobs[jid]) if jid in self.jobs else (404, {"detail": "no existe"})

    def handler(self, request):
        self.requests += 1
        fault = self.script.pop(0) if self.script else None
        if fault == "connect":
            raise self.httpx.ConnectError("conexión rechazada", request=request)
        if isinstance(fault, int):
            return self.httpx.Response(fault, json={"detail": "upstream"})
        status, body = self.process(request)
        if fault == "lost":
            raise self.httpx.ReadTimeout("respuesta perdida", request=request)
        return self.httpx.Response(status, json=body)


@skip_unless("httpx")
class TestSDKRetries(LabTestCase):
    def client(self, server, **kw):
        import httpx

        from sdk import MLPClient
        self.sleeps = []
        return MLPClient("http://mlp.test", transport=httpx.MockTransport(server.handler),
                         sleep=self.sleeps.append, rng=lambda: 1.0, **kw)

    def test_lost_response_does_not_duplicate_the_job(self):
        srv = FakeServer(["lost", "connect"])          # 1º: creado pero sin respuesta; 2º: no llega; 3º: ok
        job = self.client(srv).submit(spec_dict())
        self.assertEqual(job["id"], "job-1")
        self.assertEqual((len(srv.jobs), srv.requests), (1, 3))
        self.assertEqual(self.sleeps, [0.2, 0.4])      # backoff exponencial (rng=1 -> techo del jitter)

    def test_without_idempotency_the_same_failure_duplicates(self):
        """Contraejemplo: si cada reintento llevase una clave nueva, la respuesta perdida crearía 2 jobs."""
        import uuid
        srv = FakeServer(["lost"])
        cli = self.client(srv, max_attempts=1)
        for _ in range(2):
            try:
                cli.submit(spec_dict(), idempotency_key=str(uuid.uuid4()))
            except Exception:  # noqa: BLE001 - el primer intento "falla" (ReadTimeout)
                pass
        self.assertEqual(len(srv.jobs), 2)

    def test_retry_on_503_and_gives_up_after_max_attempts(self):
        import httpx
        srv = FakeServer([503, 502])
        self.assertEqual(self.client(srv).submit(spec_dict())["id"], "job-1")
        self.assertEqual((srv.requests, self.sleeps), (3, [0.2, 0.4]))
        srv2 = FakeServer(["connect"] * 3)
        with self.assertRaises(httpx.ConnectError):
            self.client(srv2, max_attempts=3).submit(spec_dict())
        self.assertEqual((srv2.requests, self.sleeps), (3, [0.2, 0.4]))      # 3 intentos -> 2 esperas

    def test_conflict_and_not_found_are_not_retried(self):
        from sdk import ConflictError, NotFoundError
        srv = FakeServer()
        cli = self.client(srv)
        cli.submit(spec_dict(), idempotency_key="k")
        with self.assertRaises(ConflictError):
            cli.submit(spec_dict(num_workers=9), idempotency_key="k")
        with self.assertRaises(NotFoundError):
            cli.get("job-9")
        self.assertEqual(srv.requests, 3)
        self.assertEqual(self.sleeps, [])

    def test_backoff_is_capped(self):
        from sdk import MLPClient
        c = MLPClient(backoff_base=1, backoff_max=5, rng=lambda: 1.0)
        self.assertEqual([c._backoff(i) for i in range(1, 6)], [1, 2, 4, 5, 5])
        c.close()


if __name__ == "__main__":
    unittest.main()
