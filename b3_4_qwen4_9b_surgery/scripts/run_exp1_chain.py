#!/usr/bin/env python
"""Experiment 1 chain (0 EUR): wait for / resume the PLE statistics sweep, then run the variants evaluator. Log: .tmp/exp1_chain.log"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TMP = ROOT / ".tmp"
LOG = TMP / "exp1_chain.log"
PY = sys.executable
env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8", TMP=str(TMP), TEMP=str(TMP), TMPDIR=str(TMP),
           HF_HOME=str(TMP / "hf_cache"), HF_HUB_CACHE=str(TMP / "hf_cache"))
env.pop("ANTHROPIC_API_KEY", None)


def log(m: str) -> None:
    line = f"{time.strftime('%F %T')} {m}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def alive(pattern: str) -> bool:
    ps = ("(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { $_.CommandLine -match '" + pattern +
          f"' -and $_.ProcessId -ne {os.getpid()} }} | Measure-Object).Count")
    r = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True)
    return r.stdout.strip().isdigit() and int(r.stdout.strip()) > 0


def run(name: str, args: list[str]) -> int:
    lp = TMP / f"exp1_{name}.log"
    log(f"RUN {name}")
    with open(lp, "a", encoding="utf-8") as fh:
        p = subprocess.run([PY, *args], stdout=fh, stderr=subprocess.STDOUT, env=env, cwd=str(ROOT.parent))
    log(f"END {name} rc={p.returncode}")
    return p.returncode


def main() -> int:
    final = TMP / "ple_stats_v2" / "final.npz"
    for attempt in range(4):
        while alive("extract_ple_stats_v2"):
            time.sleep(60)
        if final.is_file():
            break
        log(f"barrido no terminado (intento {attempt + 1}/4): lo reanudo")
        run("sweep", [str(HERE / "extract_ple_stats_v2.py"), "--resume", "--workers", "2"])
    if not final.is_file():
        log("FALLO: el barrido no produjo final.npz tras 4 intentos")
        return 2
    rc = run("eval", [str(HERE / "eval_ple_variants.py")])
    log("CADENA TERMINADA rc=%d" % rc)
    return rc


if __name__ == "__main__":
    sys.exit(main())
