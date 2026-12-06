#!/usr/bin/env python
"""BF16 checkpoint -> q8_0 GGUF -> norm-integrity gate (own S1b, writes NOTHING in v1's diagnostics) -> Q4_K_M -> delete q8_0.

  python quantize_v2.py                                  # out/Qwen4-9B-v2-BF16 -> out/gguf/Qwen4-9B-v2-Q4_K_M.gguf
  python quantize_v2.py --src out/Qwen4-9B-BF16 --tag v1base   # pipeline check / v1 baseline (keeps v1 untouched)
Writes artifacts/quantize_<tag>.json. Exit codes: 0 ok, 3 disk margin, 4 norm gate FAIL, 5 convert/quantize error.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "bin-qwen4" / "gguf-py"))
TMP, ART = ROOT / ".tmp", ROOT / "artifacts"
BIN = ROOT / "bin-qwen4"
MIN_FREE_GIB = 20.0


def log(m: str) -> None:
    print(time.strftime("%H:%M:%S"), m, flush=True)


def env() -> dict:
    e = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8", TMP=str(TMP), TEMP=str(TMP), TMPDIR=str(TMP),
             PYTHONPATH=str(BIN / "gguf-py"))
    e.pop("HF_TOKEN", None)
    e.pop("ANTHROPIC_API_KEY", None)
    return e


def norm_gate(src: Path, gguf_path: Path) -> dict:
    """+1 norm convention check: GGUF norm mean must equal BF16 mean + expected shift (0 or 1) for every norm tensor."""
    import numpy as np
    import gguf
    import eval_9b_local as E
    import surgery_sensors as SN
    ck = E.Ckpt(src)
    pairs = {k: SN._hf_to_gguf_norm_name(k) for k in ck.wm if SN._hf_to_gguf_norm_name(k)}
    by_gguf = {g: k for k, g in pairs.items()}
    reader = gguf.GGUFReader(str(gguf_path), "r")
    fails, seen, d1, d0 = [], 0, [], []
    for t in reader.tensors:
        hf = by_gguf.get(t.name)
        if hf is None:
            continue
        seen += 1
        bf = ck.get(hf).float().numpy().ravel()
        gg = gguf.quants.dequantize(t.data, t.tensor_type).astype(np.float32).ravel()
        if not np.isfinite(gg).all() or not np.isfinite(bf).all():
            fails.append(f"NaN/Inf {t.name}")
            continue
        delta = float(gg.mean() - bf.mean())
        shift = SN._expected_shift_for_hf_name(hf)
        (d1 if shift == 1.0 else d0).append(delta)
        if abs(delta - shift) > 0.02:
            fails.append(f"{t.name}: delta={delta:.4f}, esperado {shift}")
    if seen != len(pairs):
        fails.append(f"faltan {len(pairs) - seen} normas en el GGUF")
    return {"status": "FAIL" if fails else "PASS", "norms_checked": seen, "norms_expected": len(pairs), "hard_fails": fails[:10],
            "delta_plus1_range": [min(d1), max(d1)] if d1 else [], "delta_zero_range": [min(d0), max(d0)] if d0 else []}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=ROOT / "out" / "Qwen4-9B-v2-BF16")
    ap.add_argument("--tag", default="v2")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--keep-q8", action="store_true")
    a = ap.parse_args()
    src = a.src.resolve()
    gdir = ROOT / "out" / "gguf"
    gdir.mkdir(parents=True, exist_ok=True)
    q8, q4 = gdir / f"Qwen4-9B-{a.tag}-q8_0.gguf", gdir / f"Qwen4-9B-{a.tag}-Q4_K_M.gguf"
    rep: dict = {"tag": a.tag, "src": src.name, "ok": False}
    free = shutil.disk_usage(str(ROOT)).free / 2**30
    if free < MIN_FREE_GIB:
        log(f"DISK_MARGIN_PAUSE: D: libre {free:.1f} GiB < {MIN_FREE_GIB} (q8_0 ~9 GiB + Q4_K_M ~5.2 GiB + margen)")
        rep["error"] = f"DISK_MARGIN_PAUSE free={free:.1f}"
        (ART / f"quantize_{a.tag}.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
        return 3
    t0 = time.time()
    if not q8.is_file():
        log("convert_hf_to_gguf --outtype q8_0 ...")
        p = subprocess.run([sys.executable, str(BIN / "convert_hf_to_gguf.py"), str(src), "--outfile", str(q8), "--outtype", "q8_0", "--no-mtp"],
                           capture_output=True, text=True, encoding="utf-8", errors="replace", env=env(), cwd=str(BIN))
        (TMP / f"convert_{a.tag}.log").write_text(p.stdout + "\n" + p.stderr, encoding="utf-8")
        if p.returncode != 0 or not q8.is_file():
            rep["error"] = "convert failed: " + (p.stderr.strip().splitlines() or ["?"])[-1][:300]
            (ART / f"quantize_{a.tag}.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
            log(rep["error"])
            return 5
    rep["q8_gib"] = round(q8.stat().st_size / 2**30, 3)
    log(f"q8_0 listo: {rep['q8_gib']} GiB ({time.time() - t0:.0f}s)")
    rep["norm_gate"] = norm_gate(src, q8)
    log("norm gate (S1b propio): " + json.dumps({k: rep["norm_gate"][k] for k in ("status", "norms_checked", "norms_expected")}))
    if rep["norm_gate"]["status"] != "PASS":
        (ART / f"quantize_{a.tag}.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
        log("NORM GATE FAIL: no se cuantiza. " + "; ".join(rep["norm_gate"]["hard_fails"][:3]))
        return 4
    log("llama-quantize Q4_K_M ...")
    p = subprocess.run([str(BIN / "llama-quantize.exe"), "--allow-requantize", str(q8), str(q4), "Q4_K_M", str(a.threads)],
                       capture_output=True, text=True, encoding="utf-8", errors="replace", env=env(), cwd=str(BIN))
    (TMP / f"quantize_{a.tag}.log").write_text(p.stdout + "\n" + p.stderr, encoding="utf-8")
    if p.returncode != 0 or not q4.is_file():
        rep["error"] = "quantize failed: " + (p.stderr.strip().splitlines() or ["?"])[-1][:300]
        (ART / f"quantize_{a.tag}.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
        return 5
    rep["q4_gib"] = round(q4.stat().st_size / 2**30, 3)
    if not a.keep_q8:
        q8.unlink()  # v2 temporary (own intermediate)
    rep.update(ok=True, q4_file=q4.name, seconds=round(time.time() - t0))
    (ART / f"quantize_{a.tag}.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    log(f"OK: {q4.name} {rep['q4_gib']} GiB en {rep['seconds']}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
