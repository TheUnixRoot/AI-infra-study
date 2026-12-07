"""Equivalence of the working-tree 2B path vs git HEAD (pre-parametrisation) gptq_ternary.py.

Reads HEAD with read-only `git show`, imports it as a separate module and compares the synthetic
fingerprint outputs (sha256 of tensor bytes). Independent of n3a1_golden_2b.json.
Usage: python n3a1_head_equiv.py   (exit 0 iff all outputs identical)
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import n3a1_regression as reg  # noqa: E402


def load_head_module():
    rel = "b3_1_hadamard_bonsai/gptq_ternary.py"
    src = subprocess.run(["git", "show", f"HEAD:{rel}"], cwd=HERE.parent, check=True, capture_output=True).stdout
    tmp = Path(tempfile.mkdtemp(prefix="head_gt_")) / "gptq_ternary_head.py"
    tmp.write_bytes(src)
    spec = importlib.util.spec_from_file_location("gptq_ternary_head", tmp)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["gptq_ternary_head"] = mod
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    now = reg.compute_fingerprint()
    reg.gt = load_head_module()
    head = reg.compute_fingerprint()
    same = now["outputs"] == head["outputs"]
    print(json.dumps({"outputs_identical_vs_HEAD": same, "n_outputs": len(now["outputs"]),
                      "differing": [k for k in now["outputs"] if now["outputs"][k] != head["outputs"].get(k)]}, indent=2))
    return 0 if same else 1


if __name__ == "__main__":
    raise SystemExit(main())
