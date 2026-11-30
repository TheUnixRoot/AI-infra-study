"""Arranca la API de la plataforma con el LocalExecutor (los jobs se ejecutan de verdad en esta máquina, en CPU).

    python platform/serve.py --port 8080 --workdir .runs          # desde b5_6_ml_platform_lab/
    MLP_TARGET=solutions python platform/serve.py                  # con la solución de referencia

Luego, en otra terminal: ``python -m sdk --url http://127.0.0.1:8080 submit examples/job_torch_local.yaml --wait``.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import uvicorn  # noqa: E402
import yaml  # noqa: E402

from mlp.app import create_app  # noqa: E402
from mlp.controller import Platform  # noqa: E402
from mlp.executors import LocalExecutor  # noqa: E402
from mlp.quota import QuotaManager  # noqa: E402
from mlp.store import JobStore  # noqa: E402


def build_platform(tenants_file: Path, workdir: Path) -> Platform:
    cfg = yaml.safe_load(tenants_file.read_text(encoding="utf-8"))
    return Platform(JobStore(), QuotaManager.from_config(cfg), LocalExecutor(workdir))


def main() -> int:
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--tenants", type=Path, default=here / "tenants.yaml")
    ap.add_argument("--workdir", type=Path, default=here.parent / ".runs")
    a = ap.parse_args()
    app = create_app(build_platform(a.tenants, a.workdir.resolve()))
    uvicorn.run(app, host=a.host, port=a.port, log_level="info")
    return 0


if __name__ == "__main__":
    sys.exit(main())
