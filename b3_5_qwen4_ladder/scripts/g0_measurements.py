#!/usr/bin/env python3
"""G0: PPL base8 del 35B a partir de las NLL por token que escribe stream_stats_v2.py --art-out artifacts/g0 (nunca a mano).

base8 = exp(media de la NLL de los 8 primeros chunks del held-out de b3_4) — la misma definición que dio 6,92 en b3_4.
Fusiona `ppl_base8.0` en artifacts/measurements.json.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ART = Path(__file__).resolve().parents[1] / "artifacts"


def main() -> int:
    nll = np.load(ART / "g0" / "eval_nll_teacher_v2.npy")
    teacher = json.loads((ART / "g0" / "teacher_eval_v2.json").read_text(encoding="utf-8"))
    base8 = round(math.exp(float(nll[:8].mean())), 3)
    all16 = round(math.exp(float(nll.mean())), 3)
    assert abs(all16 - teacher["global_ppl"]) < 1e-3, (all16, teacher["global_ppl"])
    out = ART / "measurements.json"
    meas = json.loads(out.read_text(encoding="utf-8")) if out.is_file() else {}
    meas["ppl_base8.0"] = base8
    out.write_text(json.dumps(dict(sorted(meas.items())), indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"ppl_base8.0": base8, "ppl_all16.0": all16, "chunks": int(nll.shape[0]), "b3_4_reference": {"base8": 6.922, "all16": 7.447}}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
