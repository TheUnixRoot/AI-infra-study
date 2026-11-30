"""CLI de la plataforma (desde b5_6_ml_platform_lab/):

    python -m sdk submit examples/job_torch_local.yaml --wait
    python -m sdk submit examples/job_torch_local.yaml --key run-42     # repetir = mismo job
    python -m sdk get job-1 · python -m sdk list --state RUNNING · python -m sdk cancel job-1 · python -m sdk wait job-1

URL por ``--url`` o la variable ``MLP_URL`` (por defecto http://127.0.0.1:8080). Salida en JSON.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from .client import MLPClient, MLPError

SUMMARY = ("id", "tenant", "name", "state", "attempt", "max_retries", "preemptions", "exit_code", "failure_class", "message")


def summary(job: dict) -> dict:
    return {k: job.get(k) for k in SUMMARY}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m sdk", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default=os.environ.get("MLP_URL", "http://127.0.0.1:8080"))
    ap.add_argument("--tenant", default=os.environ.get("MLP_TENANT"), help="cabecera X-Tenant")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("submit")
    s.add_argument("spec")
    s.add_argument("--key", help="Idempotency-Key (por defecto, un UUID nuevo)")
    s.add_argument("--wait", action="store_true")
    s.add_argument("--timeout", type=float, default=600)
    for name in ("get", "cancel", "manifest"):
        sub.add_parser(name).add_argument("job_id")
    w = sub.add_parser("wait")
    w.add_argument("job_id")
    w.add_argument("--timeout", type=float, default=600)
    ls = sub.add_parser("list")
    ls.add_argument("--state")
    ls.add_argument("--of-tenant", dest="of_tenant")
    a = ap.parse_args(argv)

    with MLPClient(a.url, tenant=a.tenant) as c:
        try:
            if a.cmd == "submit":
                job = c.submit(a.spec, idempotency_key=a.key)
                print(json.dumps(summary(job), ensure_ascii=False), flush=True)
                if not a.wait:
                    return 0
                job = c.wait(job["id"], timeout=a.timeout)
            elif a.cmd == "wait":
                job = c.wait(a.job_id, timeout=a.timeout)
            elif a.cmd == "list":
                print(json.dumps([summary(j) for j in c.list(a.of_tenant, a.state)], indent=2, ensure_ascii=False))
                return 0
            elif a.cmd == "manifest":
                print(json.dumps(c.manifest(a.job_id), indent=2, ensure_ascii=False))
                return 0
            else:
                job = getattr(c, a.cmd)(a.job_id)
        except MLPError as e:
            print(json.dumps({"error": e.status, "detail": e.detail}, ensure_ascii=False), file=sys.stderr)
            return 1
        print(json.dumps(summary(job), indent=2, ensure_ascii=False))
        return 0 if job["state"] != "FAILED" else 1


if __name__ == "__main__":
    sys.exit(main())
