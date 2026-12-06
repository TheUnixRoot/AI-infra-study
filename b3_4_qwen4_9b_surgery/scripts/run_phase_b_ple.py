#!/usr/bin/env python
"""Phase B driver (PLE v2, network-bound, 0 EUR): conservative concurrency probe (2, 3, 4 workers on one shard each),
then the remaining shards with the best setting. Resumable: re-running continues from the last valid shard.
Log: .tmp/phase_b_ple.log. HF_TOKEN comes from the environment (never printed)."""
from __future__ import annotations

import os
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TMP = ROOT / ".tmp"
LOG = TMP / "phase_b_ple.log"
EXT = HERE / "extract_ple_v2.py"
env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8", TMP=str(TMP), TEMP=str(TMP), TMPDIR=str(TMP),
           HF_HOME=str(TMP / "hf_cache"), HF_HUB_CACHE=str(TMP / "hf_cache"))


def log(msg: str) -> None:
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def run_capture(args: list[str]) -> tuple[str, int]:
    p = subprocess.run([sys.executable, str(EXT), *args], capture_output=True, text=True, encoding="utf-8",
                       errors="replace", env=env, cwd=str(ROOT))
    return p.stdout + p.stderr, p.returncode


def done_count() -> int:
    d = TMP / "ple_stream_ckpt_v2"
    return len(list(d.glob("shard_*.npz"))) if d.is_dir() else 0


def main() -> int:
    log(f"inicio fase B | shards listos: {done_count()}/128")
    best_w, best_speed = 3, 0.0
    if done_count() < 125:
        for w in (2, 3, 4):
            out, rc = run_capture(["--resume", "--max-shards", "1", "--workers", str(w)])
            m = re.findall(r"\(\s*([\d.]+) MB/s\).*?retries=(\d+)", out)
            if rc != 0 or not m:
                log(f"sonda workers={w}: fallo rc={rc} :: {out.strip().splitlines()[-1][:160] if out.strip() else ''}")
                continue
            speed, retries = float(m[-1][0]), int(m[-1][1])
            log(f"sonda workers={w}: {speed:.1f} MB/s, reintentos={retries}")
            # preferimos la mas rapida sin ahogarse en 429 (reintentos <= 3)
            if retries <= 3 and speed > best_speed:
                best_w, best_speed = w, speed
        log(f"elegido workers={best_w} ({best_speed:.1f} MB/s)")
    cmd = [sys.executable, str(EXT), "--resume", "--until-done", "--workers", str(best_w)]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                          env=env, cwd=str(ROOT)) as p:
        for line in p.stdout:
            if "shard" in line or "retry" in line or "finalize" in line or "ERROR" in line or "Error" in line or "progress" in line:
                log(line.rstrip())
        rc = p.wait()
    log(f"extraccion terminada rc={rc} | shards: {done_count()}/128")
    return rc


if __name__ == "__main__":
    sys.exit(main())
