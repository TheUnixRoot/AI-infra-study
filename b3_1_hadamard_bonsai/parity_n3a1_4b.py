#!/usr/bin/env python3
"""Informe de paridad N3A-1 del Qwen3.5-4B (0 EUR, host): lo que SI se puede comprobar offline antes de pagar GPU.

Escribe models/qwen35_4b_n3a1_stage/parity_report.json con `pass` calculado (no a mano). Comprobaciones:
  1. orden de cabezas V (`tiled`): PPL de PyTorch F16 frente a llama.cpp F16 (valores medidos y registrados aqui con su origen)
  2. S_rot.gguf: metadatos `prism.hadamard` v2 / bloque 512 / tied_output, y 201 tensores ternarios (200 pesos plegados + token_embd) como {-d,0,+d}
  3. S_rot -> PQ2_0 sin fuga: dequant(PQ2_0(w)) == w bit a bit para TODOS los grupos (port numpy de quantize_row_pq2_0_ref, validado contra llama-quantize en el 2B)
  4. tamano del PQ2_0 real frente a la tabla de n3a1_config (1082,83 MiB)
  5. medida del PTQ resultante (PPL/KLD/SameTop, 32 chunks, referencia Q8_0) y de Ternary-Bonsai-2-4B con el mismo arnes
NO comprueba (y lo dice): el round-trip del estudiante KL-QAT en pesos reales del 4B (necesita ~17 GiB de RAM de host; va en la Tanda 0 de la H100).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "artifacts" / "qat_handoff_2b_4b"))
os.environ.setdefault("USE_HUB_KERNELS", "NO")
import n3a1_config  # noqa: E402
from gptq_ternary import GGUFTensorStore, is_foldable_weight  # noqa: E402
from klqat_export import GROUP, pq2_0_reference_roundtrip  # noqa: E402

S_ROT = HERE / "models" / "qwen3.5-4b-F16-N3A1-gptq.gguf"
PQ2 = HERE / ".tmp" / "qwen3.5-4b-N3A1-gptq-PQ2_0.gguf"
OUT = HERE / "models" / "qwen35_4b_n3a1_stage" / "parity_report.json"
EV = HERE / ".tmp" / "eval"


def main() -> int:
    checks: dict = {}
    # 1) orden de cabezas V: medido con `gptq_ternary.py --verify-fp16 --gdn-v-order {tiled,grouped}` (8 chunks) y llama-perplexity (Q8_0, running PPL en el chunk 8)
    tiled, grouped, llama8 = 10.0297, 304.7642, 10.0252
    checks["v_head_order"] = {"chosen": "tiled", "pytorch_f16_ppl_tiled": tiled, "pytorch_f16_ppl_grouped": grouped, "llama_cpp_q8_0_ppl_chunk8": llama8,
                              "rel_diff_tiled": round(abs(tiled - llama8) / llama8, 5), "pass": abs(tiled - llama8) / llama8 < 0.01 and grouped > 10 * llama8,
                              "source": "gptq_ternary.py --verify-fp16 (host) + .tmp/eval/baseline_4b_q8ref_c32/baseline.log"}
    # 2) metadatos y tensores de S_rot
    store = GGUFTensorStore(S_ROT)
    try:
        kv = {}
        try:
            from gguf import GGUFReader
            r = GGUFReader(str(S_ROT))
            for k, f in r.fields.items():
                if k.startswith("prism.hadamard.") and len(f.data) == 1:
                    kv[k] = f.parts[f.data[0]].tolist()[0] if hasattr(f.parts[f.data[0]], "tolist") else str(f.parts[f.data[0]])
        except Exception as e:  # noqa: BLE001
            kv["_error"] = str(e)[:120]
        names = sorted(t["name"] for t in store.hdr["tensors"] if is_foldable_weight(t["name"])) + ["token_embd.weight"]
        # 3) round-trip sin fuga, por trozos de filas para no pasar de unos GiB de RAM
        groups = bad = 0
        max_abs = 0.0
        bad_names = []
        for n in names:
            w = np.asarray(store.get_numpy(n))
            assert w.dtype == np.float16 and w.shape[-1] % GROUP == 0, (n, w.dtype, w.shape)
            tb = 0
            for r0 in range(0, w.shape[0], 8192):
                blk = w[r0:r0 + 8192]
                diff = np.abs(pq2_0_reference_roundtrip(blk) - blk.astype(np.float32))
                g = diff.reshape(blk.shape[0], -1, GROUP).max(-1)
                tb += int((g > 0).sum()); groups += int(g.size); max_abs = max(max_abs, float(diff.max()))
            bad += tb
            if tb:
                bad_names.append(n)
        checks["hadamard_metadata"] = {"keys": kv, "pass": kv.get("prism.hadamard.version") == 2 and kv.get("prism.hadamard.block_size") == 512}
        checks["leak_s_rot_to_pq2_0"] = {"tensors": len(names), "groups": groups, "groups_with_leak": bad, "max_abs_roundtrip_diff": max_abs, "bad_tensors": bad_names[:8],
                                         "pass": len(names) == 201 and bad == 0,
                                         "model_of_quantizer": "numpy port de quantize_row_pq2_0_ref/dequantize_row_pq2_0 (d = amax), el mismo que valido el 2B contra llama-quantize"}
    finally:
        store.close()
    # 4) tamano
    est = n3a1_config.estimate_pq2_size_mib(n3a1_config.get_size("4b"))
    real_mib = PQ2.stat().st_size / 2**20
    checks["pq2_0_size"] = {"estimate_payload_mib": est["payload_mib"], "file_mib": round(real_mib, 2), "llama_quantize_log_quant_size_mib": 1082.83,
                            "pass": abs(est["payload_mib"] - 1082.83) < 0.1 and 1090 < real_mib < 1100}
    # 5) medidas
    m = {t: json.loads((EV / t / "measurements.json").read_text(encoding="utf-8")) for t in ("n3a1_4b_ptq_c32", "bonsai2_4b_c32")}
    checks["measured_32_chunks_ref_q8_0"] = {t: {k: v["ppl"][k] for k in ("ppl", "kld_mean", "same_top_pct")} | {"tg128": v["bench"].get("tg128_tok_s"), "empty": v.get("empty_outputs")} for t, v in m.items()}
    checks["measured_32_chunks_ref_q8_0"]["pass"] = checks["measured_32_chunks_ref_q8_0"]["n3a1_4b_ptq_c32"]["empty"] == "0/10"
    ok = all(c.get("pass") is True for c in checks.values())
    rep = {"size": "4b", "pass": ok, "checks": checks,
           "not_checked": ["round-trip del estudiante KL-QAT en pesos reales del 4B (~17 GiB de RAM de host): se hace en la Tanda 0 de la H100",
                           "KLD/SameTop frente a F16: la referencia es el Q8_0 (el F16 de 8,4 GiB no cabe en los 7,7 GiB de RAM de Docker)"],
           "s_rot": S_ROT.name, "created": __import__("time").strftime("%Y-%m-%dT%H:%M:%S")}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: v.get("pass") for k, v in checks.items()}), "-> pass =", ok, "|", OUT)
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
