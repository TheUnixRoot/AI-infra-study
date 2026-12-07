#!/usr/bin/env python3
"""Emit / verify manifest.json: SHA-256 of every package file (excludes __pycache__ and manifest.json itself).

  python make_manifest.py            # write manifest.json
  python make_manifest.py --check    # rc 0 if every file matches, rc 1 otherwise (lists differences)
Paths are relative and POSIX-style; no absolute paths are stored. Deterministic (sorted, no timestamps).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MANIFEST = "manifest.json"
EXCLUDED_DIRS = {"__pycache__", ".pytest_cache"}
EXCLUDED_SUFFIX = {".pyc", ".pyo"}

PARAMETERS = {
    "contract": {"hadamard": "prism.hadamard v2", "block_size": 512, "group_size": 128, "scales": "fp16",
                 "tied_output": True, "f32_tensors": ["ssm_alpha", "ssm_beta"],
                 "special_tokens": [248045, 248046, 248068, 248069]},
    "loss": {"kl_weight": 0.85, "ce_weight": 0.15, "temperature": 2.0, "direction": "KL(student||teacher)"},
    "optimizer": "torch AdamW (fused on CUDA), fp32 masters, per-group LR and clipping",
    "sizes": {"2b": {"target_file_mib": "TARGET (to be verified) ~493.3", "target_ppl": "TARGET (to be verified) ~53.12"},
              "4b": {"target_file": "qwen3.5-4b-N3A1-gptq-PQ2_0.gguf", "vram_gtx1050_gib": "UNPROVEN (target <= 1.90, to be measured)"}},
    "leak_target_ppl": "TARGET (to be verified) < 0.15",
}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def package_files() -> list[Path]:
    out = []
    for p in sorted(HERE.rglob("*")):
        rel = p.relative_to(HERE)
        if not p.is_file() or rel.as_posix() == MANIFEST:
            continue
        if any(part in EXCLUDED_DIRS for part in rel.parts) or p.suffix in EXCLUDED_SUFFIX:
            continue
        out.append(p)
    return out


def build() -> dict:
    files = [{"path": p.relative_to(HERE).as_posix(), "bytes": p.stat().st_size, "sha256": sha256(p)} for p in package_files()]
    return {"package": "qat_handoff_2b_4b", "schema": 1, "parameters": PARAMETERS, "files": files}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    mp = HERE / MANIFEST
    if not a.check:
        mp.write_text(json.dumps(build(), indent=1) + "\n", encoding="utf-8", newline="\n")
        print(f"wrote {MANIFEST}: {len(json.loads(mp.read_text(encoding='utf-8'))['files'])} files")
        return 0
    if not mp.exists():
        print("FAIL: manifest.json missing")
        return 1
    want = {f["path"]: f["sha256"] for f in json.loads(mp.read_text(encoding="utf-8"))["files"]}
    have = {p.relative_to(HERE).as_posix(): sha256(p) for p in package_files()}
    bad = [f"mismatch {k}" for k in want if k in have and want[k] != have[k]]
    bad += [f"missing {k}" for k in want if k not in have]
    bad += [f"unlisted {k}" for k in have if k not in want]
    if bad:
        print("FAIL:", *bad, sep="\n  ")
        return 1
    print(f"OK: {len(want)} files match manifest.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
