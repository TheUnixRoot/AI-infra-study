"""sys.path bootstrap shared by every klqat_* script.

The handoff folder lives in b3_1_hadamard_bonsai/artifacts/qat_handoff_2b_4b/ and re-uses three N3A-1 modules of
b3_1_hadamard_bonsai/ (n3a1_config, gptq_ternary, make_bonsai_ablation). When the folder is staged on a remote machine
those three files are copied NEXT TO the klqat_* scripts (flat layout, see RUN_ON_SCALEWAY.md); both layouts work.
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REQUIRED_EXTERNAL = ("n3a1_config.py", "gptq_ternary.py", "make_bonsai_ablation.py")


def ensure_paths() -> Path:
    cands = [HERE]
    if len(HERE.parents) >= 3:
        cands.append(HERE.parents[1])      # b3_1_hadamard_bonsai/ when run from artifacts/qat_handoff_2b_4b/
    for p in cands:
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    missing = [n for n in REQUIRED_EXTERNAL if not any((p / n).exists() for p in cands)]
    if missing:
        raise ImportError(f"missing N3A-1 modules next to the klqat scripts or in b3_1_hadamard_bonsai/: {missing}")
    return HERE
