#!/usr/bin/env python3
"""Round-trip en PESOS REALES (0 EUR, antes de gastar en la H100): S_rot.gguf -> estudiante KL-QAT (sin entrenar) -> pack -> exportador de cero fuga -> F16 -> llama-quantize PQ2_0
y comparacion con el PQ2_0 de la paridad (qwen3.5-2b-N3A1-gptq-PQ2_0.gguf). Si el pipeline de entrenamiento/exportacion es fiel, el resultado debe ser IDENTICO
(mismos niveles {-d,0,+d}, mismas escalas fp16): detecta aqui un fallo de carga/STE/exportador que de otro modo se descubriria DESPUES de pagar Tanda 1.

  # EN EL HOST (venv, ~8-9 GiB de RAM libres; apaga Docker Desktop antes):
  .venv/Scripts/python.exe b3_1_hadamard_bonsai/roundtrip_real.py host
  # DENTRO de Docker (CPU; Docker Desktop de nuevo arriba):
  docker run --rm -v "$PWD":/work ai-infra-study:llama-cuda12.6 python3 /work/b3_1_hadamard_bonsai/roundtrip_real.py quantize
  # EN EL HOST: veredicto
  .venv/Scripts/python.exe b3_1_hadamard_bonsai/roundtrip_real.py compare
Todo bajo b3_1_hadamard_bonsai/.tmp/roundtrip/. Grid fp16: la linea base N3A-1 tiene escalas fp16 (con la rejilla bf16 de la compute bf16 del entrenador las escalas se redondearian a bf16).
"""
from __future__ import annotations

import os

os.environ["USE_HUB_KERNELS"] = "NO"
os.environ.setdefault("PYTHONUTF8", "1")

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
PKG = HERE / "artifacts" / "qat_handoff_2b_4b"
OUT = HERE / ".tmp" / "roundtrip"
S_ROT = HERE / "models" / "qwen3.5-2b-F16-N3A1-gptq.gguf"
BASE_PQ2 = HERE / ".tmp" / "parity" / "qwen3.5-2b-N3A1-gptq-PQ2_0.gguf"
RT_F16 = OUT / "qat_F16_roundtrip.gguf"
RT_PQ2 = OUT / "qwen3.5-2b-N3A1-roundtrip-PQ2_0.gguf"


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(16 << 20), b""):
            h.update(b)
    return h.hexdigest()


def cmd_host(a) -> int:
    sys.path.insert(0, str(PKG))
    import torch
    from safetensors.torch import save_file
    import klqat_model as M
    OUT.mkdir(parents=True, exist_ok=True)
    print("cargando S_rot como estudiante (grid fp16, bf16, CPU)...", flush=True)
    student, st = M.load_student(S_ROT, grid="fp16", dtype=torch.bfloat16, device="cpu")
    print("init_stats:", json.dumps(st), flush=True)
    pack = M.model_to_pack(student)           # asserta que las escalas son EXACTAMENTE fp16
    del student
    save_file(pack, str(OUT / "pack_warm.safetensors"), metadata={"step": "0", "grid": "fp16", "note": "warm start sin entrenar"})
    n_q = sum(1 for k in pack if k.endswith(".q"))
    print(f"pack: {len(pack)} tensores ({n_q} ternarios)", flush=True)
    del pack
    r = subprocess.run([sys.executable, str(PKG / "klqat_export.py"), "--pack", str(OUT / "pack_warm.safetensors"), "--template-gguf", str(S_ROT),
                        "--out", str(RT_F16), "--report", str(OUT / "export_report.json")], capture_output=True, text=True, env={**os.environ, "PYTHONUTF8": "1"})
    print((r.stdout + r.stderr)[-1500:], flush=True)
    (OUT / "host_status.json").write_text(json.dumps({"init_stats": st, "export_rc": r.returncode}, indent=1) + "\n", encoding="utf-8")
    return r.returncode


def cmd_quantize(a) -> int:
    bin_dir = HERE / ".build" / "bin-prism"
    env = {**os.environ, "LD_LIBRARY_PATH": f"{bin_dir}:{os.environ.get('LD_LIBRARY_PATH', '')}"}
    if RT_PQ2.exists():
        RT_PQ2.unlink()
    cmd = [str(bin_dir / "llama-quantize"), "--output-tensor-type", "pq2_0", "--token-embedding-type", "pq2_0", "--tensor-type", "ssm_alpha=f32",
           "--tensor-type", "ssm_beta=f32", str(RT_F16), str(RT_PQ2), "PQ2_0"]
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    (OUT / "quantize.log").write_text(r.stdout + "\n" + r.stderr, encoding="utf-8", errors="replace")
    print("rc", r.returncode, (r.stderr or r.stdout)[-300:])
    return r.returncode


def cmd_compare(a) -> int:
    sys.path.insert(0, str(PKG))
    import numpy as np
    from gguf import GGUFReader
    res = {"baseline_pq2": BASE_PQ2.name, "roundtrip_pq2": RT_PQ2.name}
    res["size_baseline"], res["size_roundtrip"] = BASE_PQ2.stat().st_size, RT_PQ2.stat().st_size
    res["sha256_baseline"], res["sha256_roundtrip"] = sha(BASE_PQ2), sha(RT_PQ2)
    res["file_identical"] = res["sha256_baseline"] == res["sha256_roundtrip"]
    if not res["file_identical"]:
        a_, b_ = GGUFReader(str(BASE_PQ2)), GGUFReader(str(RT_PQ2))
        ta, tb = {t.name: t for t in a_.tensors}, {t.name: t for t in b_.tensors}
        diff = []
        for n in sorted(set(ta) | set(tb)):
            if n not in ta or n not in tb:
                diff.append({"tensor": n, "issue": "missing"})
                continue
            x, y = np.asarray(ta[n].data).view(np.uint8).reshape(-1), np.asarray(tb[n].data).view(np.uint8).reshape(-1)
            if x.shape != y.shape or not np.array_equal(x, y):
                bad = int((x != y).sum()) if x.shape == y.shape else -1
                diff.append({"tensor": n, "type_a": str(ta[n].tensor_type), "type_b": str(tb[n].tensor_type), "bytes_differ": bad, "bytes": int(x.size)})
        res["tensors_with_differences"] = len(diff)
        res["diff_first20"] = diff[:20]
        res["tensors_total"] = len(ta)
    res["pass_identical_file"] = res["file_identical"]
    (OUT / "roundtrip_report.json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: res[k] for k in res if k != "diff_first20"}, indent=1))
    if not res["file_identical"]:
        print("primeras diferencias:", json.dumps(res["diff_first20"][:5]))
    return 0 if res["file_identical"] else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["host", "quantize", "compare"])
    a = ap.parse_args()
    return {"host": cmd_host, "quantize": cmd_quantize, "compare": cmd_compare}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
