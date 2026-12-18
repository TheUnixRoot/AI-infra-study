#!/usr/bin/env python3
"""Inline fail-fast diagnostic sensors (S1-S5) for Qwen4-9B BF16 zero-training surgery.

All telemetry is persisted incrementally to:
  - b3_4_qwen4_9b_surgery/surgery_diagnostics.json
  - b3_4_qwen4_9b_surgery/SURGERY_AUDIT.md
Keeping total diagnostic footprint < 5 MB and never mutating or deleting completed checkpoints.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
TMP = ROOT / ".tmp"
DATA = ROOT / "data"
DIAG_JSON = ROOT / "surgery_diagnostics.json"
AUDIT_MD = ROOT / "SURGERY_AUDIT.md"
META_DIR = ROOT / "models" / "qwen4_35b_meta"

for _k in ("HF_HOME", "HUGGINGFACE_HUB_CACHE", "TMP", "TEMP", "TMPDIR"):
    os.environ[_k] = str(TMP / "hf_cache") if _k.startswith(("HF", "HUGGING")) else str(TMP)

EOS_PLE = 248044

# Strictly held-out mini-texts (~500 tokens target or rich sample) never present in ple_freq_corpus.txt
HELDOUT_DOMAIN_TEXTS: dict[str, str] = {
    "en": (
        "Distributed parameter servers emerged when single-node accelerators exhausted high-bandwidth memory during "
        "large-scale matrix factorization. Rather than replicating full embedding dictionaries on every worker, modern "
        "hybrid architectures decouple lexical n-gram lookup tables from dense feed-forward computation, placing "
        "sparse multi-head hash embeddings in host DRAM paired with asynchronous hardware prefetching. Whenever causal "
        "attention gates select compressed key summaries via low-rank query projections, bandwidth demand shifts from "
        "quadratic KV-cache transfers toward deterministic gather kernels bounded by PCIe latency and cacheline locality. "
        "Empirically, maintaining hyper-connected parallel residual streams across forty heterogeneous blocks preserves "
        "gradient flow between delta-rule linear recurrences and sparse softmax attention without layer normalization drift. "
        "Careful profiling of routing logits separates domain-specialized experts from noisy tail mixtures so offline pruning "
        "retains high-probability pathways while discarding dead capacity cleanly prior to downstream single-pass quantization."
    ) * 3,
    "es": (
        "La arquitectura híbrida de cuatro ramas residuales conecta bloques recurrentes lineales con capas periódicas de "
        "atención dispersa indexada mediante proyecciones de rango bajo. Al podar un modelo MoE de doscientos cincuenta y "
        "seis expertos hasta cuarenta y ocho sin reentrenamiento, conviene conservar intactas todas las capas completas y "
        "medir en tiempo real tanto la deriva coseno de los estados ocultos como la estabilidad por mitades de los puestos "
        "de cola del enrutador. Por otro lado, la tabla de incrustación léxica por n-gramas opera sobre dieciséis cabezas "
        "independientes con tamaños primos consecutivos y reinicio explícito de ventana al cruzar el token de fin de texto. "
        "Cualquier desajuste de signo entre enteros de sesenta y cuatro bits o un doble desplazamiento unitario en las gammas "
        "cero-centradas de normalización destruiría la calibración numérica antes incluso de ejecutar la primera cuantización."
    ) * 3,
    "code": (
        "```cpp\n"
        "#include <cstdint>\n#include <vector>\n\n"
        "struct CompactPleMapper {\n"
        "    std::vector<uint64_t> mult;\n"
        "    std::vector<uint64_t> primes;\n"
        "    std::vector<uint64_t> offsets;\n"
        "    int32_t eos_id = 248044;\n\n"
        "    void map_sequence(const int32_t* tok, size_t n, std::vector<int32_t>& out) const {\n"
        "        out.resize(n * primes.size());\n"
        "        for (size_t i = 0; i < n; ++i) {\n"
        "            uint64_t t0 = static_cast<uint64_t>(tok[i]);\n"
        "            bool cut1 = (i == 0) || (tok[i - 1] == eos_id);\n"
        "            uint64_t t1 = static_cast<uint64_t>(cut1 ? eos_id : tok[i - 1]);\n"
        "            bool cut2 = cut1 || (i < 2) || (tok[i - 2] == eos_id);\n"
        "            uint64_t t2 = static_cast<uint64_t>(cut2 ? eos_id : tok[i - 2]);\n"
        "            uint64_t m2 = (t0 * mult[0]) ^ (t1 * mult[1]);\n"
        "            uint64_t m3 = m2 ^ (t2 * mult[2]);\n"
        "            for (size_t h = 0; h < primes.size(); ++h) {\n"
        "                uint64_t m = (h < 8) ? m2 : m3;\n"
        "                out[i * primes.size() + h] = static_cast<int32_t>((m % primes[h]) + offsets[h]);\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "};\n```\n"
        "```python\n"
        "def verify_bf16_slice(w_orig, w_pruned, keep_ids):\n"
        "    assert w_orig.dtype == w_pruned.dtype\n"
        "    assert w_pruned.shape[0] == len(keep_ids)\n"
        "    return all((w_orig[k].view(np.uint16) == w_pruned[i].view(np.uint16)).all() for i, k in enumerate(keep_ids))\n"
        "```\n"
    ) * 2,
    "think": (
        "<|im_start|>system\nYou verify invariants strictly before quantizing weights.<|im_end|>\n"
        "<|im_start|>user\nSi una norma cero-centrada entra con media +1.0 en safetensors y convert_hf_to_gguf.py suma +1 "
        "otra vez, ¿qué ocurre con la escala en llama.cpp?<|im_end|>\n"
        "<|im_start|>assistant\n<think>\nAnalizo la ecuación de RMSNorm: y = (x / rms(x)) * gamma. En la convención de "
        "Gemma/Qwen4, los tensores en Hugging Face guardan delta = gamma - 1 centrado en 0.0, y el conversor suma 1.0 al "
        "exportar a GGUF. Si los pesos safetensors ya traen +1 incorporado (media cercana a 1.0), el GGUF resultante tendrá "
        "media cercana a 2.0, amplificando las activaciones al doble en cada módulo PLE, indexer o hyper-connection. Ese fallo "
        "debe bloquear la cuantización de inmediato.\n</think>\n"
        "Se produciría un doble desplazamiento (+2 en lugar de +1) que duplica la escala de salida de la normalización y "
        "corrompe los logits desde las primeras capas.<|im_end|>\n"
    ) * 3,
}


def _load_diag() -> dict[str, Any]:
    if DIAG_JSON.is_file():
        return json.loads(DIAG_JSON.read_text(encoding="utf-8"))
    return {"sensors": {}, "updated_at": None}


def _save_diag(diag: dict[str, Any]) -> None:
    diag["updated_at"] = dt.datetime.now(dt.timezone.utc).isoformat()
    tmp = DIAG_JSON.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(diag, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(DIAG_JSON)
    _write_audit_md(diag)


def _write_audit_md(diag: dict[str, Any]) -> None:
    sensors = diag.get("sensors", {})
    rows = [
        ("sensor1", "S1 — Integridad de normas (`+1` PLE/Indexer/HC)"),
        ("sensor2", "S2 — Paridad bit-a-bit hash PLE (`splitmix64` + C++)"),
        ("sensor3", "S3 — Estabilidad Split-Half Router (Top-48 A vs B)"),
        ("sensor4", "S4 — Deriva sonda Teacher (256) vs Pruned (48)"),
        ("sensor5", "S5 — Tokens especiales, dominio y hit-rate PLE"),
    ]
    lines = [
        "# SURGERY_AUDIT.md — Diagnóstico Inline Qwen4-35B-A3B → Qwen4-9B-BF16",
        "",
        f"Última actualización UTC: `{diag.get('updated_at', 'n/a')}`",
        "",
        "| Sensor | Estado | Hallazgo clave |",
        "| :--- | :---: | :--- |",
    ]
    for key, label in rows:
        entry = sensors.get(key)
        if not entry:
            lines.append(f"| {label} | `PENDING` | Aún no ejecutado |")
        else:
            lines.append(f"| {label} | `{entry.get('status', 'PENDING')}` | {entry.get('headline', '')} |")

    s3 = sensors.get("sensor3")
    if s3 and s3.get("top5_noisiest_layers"):
        lines.extend(["", "## Top-5 capas con cola más ruidosa (Sensor 3)", ""])
        lines.append("| Capa | Retención Top-48 | Overlap A/B (%) | Jaccard A/B | Overlap cola 33..48 (%) | Entropía norm. |")
        lines.append("| :---: | :---: | :---: | :---: | :---: | :---: |")
        for r in s3["top5_noisiest_layers"]:
            lines.append(
                f"| {r['layer']} | {r['retained_mass_top48']*100:.2f}% | {r['overlap_pct_ab']:.2f}% | "
                f"{r['jaccard_top48_ab']:.4f} | {r['overlap_tail_33_48_pct']:.2f}% | {r['router_entropy_norm']:.4f} |"
            )

    s4 = sensors.get("sensor4")
    if s4 and s4.get("inflection_summary"):
        lines.extend(["", "## Deriva Teacher vs Pruned (Sensor 4)", "", f"- {s4['inflection_summary']}"])

    s5 = sensors.get("sensor5")
    if s5 and s5.get("ple_hit_rate_by_domain"):
        lines.extend(["", "## Cobertura held-out PLE por dominio (Sensor 5)", ""])
        lines.append("| Dominio | Tokens | Hit-rate PLE compacto | Media hits/n-grama |")
        lines.append("| :--- | :---: | :---: | :---: |")
        for dom, info in s5["ple_hit_rate_by_domain"].items():
            lines.append(
                f"| {dom} | {info['tokens']} | {info['populated_hit_rate']*100:.2f}% | {info.get('mean_populated_ratio', info['populated_hit_rate'])*100:.2f}% |"
            )

    AUDIT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Helpers shared with extract_ple_bf16
# ---------------------------------------------------------------------------
def _bf16_u16_to_f32(arr_u16: np.ndarray) -> np.ndarray:
    u32 = arr_u16.astype(np.uint32) << 16
    return u32.view(np.float32)


def _tensor_stats_f32(t: torch.Tensor) -> dict[str, Any]:
    arr = t.detach().to(torch.float32).cpu().numpy().ravel()
    nan_inf = int((~np.isfinite(arr)).sum())
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return {"numel": int(arr.size), "nan_inf": nan_inf, "mean": None}
    return {
        "numel": int(arr.size),
        "nan_inf": nan_inf,
        "mean": round(float(np.mean(finite)), 6),
        "std": round(float(np.std(finite)), 6),
        "min": round(float(np.min(finite)), 6),
        "p5": round(float(np.percentile(finite, 5)), 6),
        "p95": round(float(np.percentile(finite, 95)), 6),
        "max": round(float(np.max(finite)), 6),
    }


# ---------------------------------------------------------------------------
# SENSOR 1 — HARD GATE: +1 NORM INTEGRITY (BF16 safetensors vs GGUF)
# ---------------------------------------------------------------------------
def _expected_shift_for_hf_name(name: str) -> float:
    if name.endswith((
        ".ple.norm_key.weight",
        ".ple.norm_query.weight",
        ".ple.norm_conv.weight",
        ".indexer.q_layernorm.weight",
        ".indexer.k_layernorm.weight",
    )):
        return 1.0
    if name.endswith("norm.weight") and not name.endswith("linear_attn.norm.weight"):
        return 1.0
    return 0.0


def _hf_to_gguf_norm_name(hf_name: str) -> str | None:
    if hf_name == "model.hyper_connection_mixer.hc_norm.weight":
        return "output_hc_norm.weight"
    parts = hf_name.split(".")
    if len(parts) < 4 or parts[0] != "model" or parts[1] != "layers":
        return None
    bid = parts[2]
    rest = ".".join(parts[3:])
    mapping = {
        "attn_hyper_connection.hc_norm.weight": f"blk.{bid}.hc_attn_norm.weight",
        "mlp_hyper_connection.hc_norm.weight": f"blk.{bid}.hc_ffn_norm.weight",
        "ple.norm_key.weight": f"blk.{bid}.ple_norm_key.weight",
        "ple.norm_query.weight": f"blk.{bid}.ple_norm_query.weight",
        "ple.norm_conv.weight": f"blk.{bid}.ple_norm_conv.weight",
        "self_attn.indexer.q_layernorm.weight": f"blk.{bid}.indexer.q_norm.weight",
        "self_attn.indexer.k_layernorm.weight": f"blk.{bid}.indexer.k_norm.weight",
        "self_attn.q_norm.weight": f"blk.{bid}.attn_q_norm.weight",
        "self_attn.k_norm.weight": f"blk.{bid}.attn_k_norm.weight",
        "linear_attn.norm.weight": f"blk.{bid}.ssm_norm.weight",
    }
    return mapping.get(rest)


def run_sensor1_bf16(out_dir: Path) -> dict[str, Any]:
    from safetensors import safe_open

    index_p = out_dir / "model.safetensors.index.json"
    if not index_p.is_file():
        raise FileNotFoundError(f"Missing {index_p}")
    wm = json.loads(index_p.read_text(encoding="utf-8"))["weight_map"]
    shards: dict[str, list[str]] = {}
    for k, sf in wm.items():
        if _hf_to_gguf_norm_name(k) is not None:
            shards.setdefault(sf, []).append(k)

    norm_stats: dict[str, Any] = {}
    hard_fails: list[str] = []
    for sf, keys in sorted(shards.items()):
        with safe_open(str(out_dir / sf), framework="pt", device="cpu") as f:
            for k in sorted(keys):
                st = _tensor_stats_f32(f.get_tensor(k))
                shift = _expected_shift_for_hf_name(k)
                st["expected_gguf_shift"] = shift
                st["gguf_name"] = _hf_to_gguf_norm_name(k)
                norm_stats[k] = st
                if st["nan_inf"] > 0:
                    hard_fails.append(f"NaN/Inf in BF16 {k}: {st['nan_inf']}")
                if (shift == 1.0 and st["mean"] is not None and st["mean"] > 0.7
                        and k.endswith("hc_norm.weight")):
                    # hc_norm: upstream raw means legitimately reach ~2.4; verified byte-identical to
                    # Qwen/Qwen4-35B-A3B source (b3_4 _verify_hc_raw.py) -> warn only, not a +1 leak.
                    st["hc_norm_high_mean_raw"] = True
                elif shift == 1.0 and st["mean"] is not None and st["mean"] > 0.7:
                    hard_fails.append(f"Pre-shifted BF16 (+1 leak!) in {k}: mean={st['mean']}")

    status = "FAIL" if hard_fails else "PASS"
    ple_means = [v["mean"] for k, v in norm_stats.items() if ".ple.norm_" in k and v["mean"] is not None]
    idx_means = [v["mean"] for k, v in norm_stats.items() if ".indexer." in k and v["mean"] is not None]
    res = {
        "status": status,
        "stage": "bf16_checked",
        "norm_count": len(norm_stats),
        "ple_norm_mean_range": [min(ple_means), max(ple_means)] if ple_means else [],
        "indexer_norm_mean_range": [min(idx_means), max(idx_means)] if idx_means else [],
        "hard_fails": hard_fails,
        "norms": norm_stats,
        "headline": (
            f"BF16 {len(norm_stats)} normas OK (PLE mean {min(ple_means):.4f}..{max(ple_means):.4f}, "
            f"Indexer {min(idx_means):.4f}..{max(idx_means):.4f}, 0 NaN/Inf)"
            if not hard_fails and ple_means and idx_means
            else f"HARD FAIL BF16 norms: {hard_fails[:2]}"
        ),
    }
    diag = _load_diag()
    diag.setdefault("sensors", {})["sensor1"] = res
    _save_diag(diag)
    if hard_fails:
        raise RuntimeError(f"SENSOR 1a HARD FAIL: {hard_fails}")
    return res


def run_sensor1_gguf(gguf_path: Path, bf16_dir: Path | None = None) -> dict[str, Any]:
    import gguf

    diag = _load_diag()
    s1 = diag.get("sensors", {}).get("sensor1")
    if not s1 or "norms" not in s1:
        if bf16_dir is None:
            bf16_dir = ROOT / "out" / "Qwen4-9B-BF16"
        s1 = run_sensor1_bf16(bf16_dir)

    bf16_by_gguf = {v["gguf_name"]: (k, v) for k, v in s1["norms"].items() if v.get("gguf_name")}
    reader = gguf.GGUFReader(str(gguf_path), mode="r")
    gguf_stats: dict[str, Any] = {}
    # Only keep BF16-stage failures; discard stale GGUF-stage failures from earlier runs.
    hard_fails = [h for h in s1.get("hard_fails", []) if h.startswith(("NaN/Inf in BF16", "Pre-shifted BF16"))]
    checked_delta_plus1 = []
    checked_delta_zero = []

    for tensor in reader.tensors:
        if tensor.name not in bf16_by_gguf:
            continue
        hf_name, bf_st = bf16_by_gguf[tensor.name]
        # Dequantize if needed (norms in Q8_0/F32/F16/BF16 GGUF are usually F32)
        raw = gguf.quants.dequantize(tensor.data, tensor.tensor_type).astype(np.float32).ravel()
        nan_inf = int((~np.isfinite(raw)).sum())
        finite = raw[np.isfinite(raw)]
        g_mean = round(float(np.mean(finite)), 6) if finite.size else None
        shift = float(bf_st["expected_gguf_shift"])
        delta = round(g_mean - float(bf_st["mean"]), 6) if (g_mean is not None and bf_st["mean"] is not None) else None
        gguf_stats[tensor.name] = {
            "hf_name": hf_name,
            "gguf_type": tensor.tensor_type.name,
            "bf16_mean": bf_st["mean"],
            "gguf_mean": g_mean,
            "delta_mean": delta,
            "expected_shift": shift,
            "nan_inf": nan_inf,
            "std": round(float(np.std(finite)), 6) if finite.size else None,
            "min": round(float(np.min(finite)), 6) if finite.size else None,
            "p5": round(float(np.percentile(finite, 5)), 6) if finite.size else None,
            "p95": round(float(np.percentile(finite, 95)), 6) if finite.size else None,
            "max": round(float(np.max(finite)), 6) if finite.size else None,
        }
        if nan_inf > 0:
            hard_fails.append(f"NaN/Inf in GGUF {tensor.name}")
        if delta is not None:
            if shift == 1.0:
                checked_delta_plus1.append(delta)
                if abs(delta - 1.0) > 0.02:
                    hard_fails.append(f"Expected +1 delta in {tensor.name}, got delta={delta} (gguf_mean={g_mean})")
                # Double +1 => delta ~2.0 (already caught above). Absolute-mean test is only valid for
                # non-hc_norm tensors: raw hc_norm means legitimately reach ~2.4 (verified elementwise delta==1.0).
                if g_mean is not None and g_mean > 1.75 and not tensor.name.endswith(("hc_attn_norm.weight", "hc_ffn_norm.weight", "output_hc_norm.weight")):
                    hard_fails.append(f"Double +1 suspected in {tensor.name}: gguf_mean={g_mean}")
            else:
                checked_delta_zero.append(delta)
                if abs(delta) > 0.02:
                    hard_fails.append(f"Unexpected shift on standard norm {tensor.name}: delta={delta}")

    missing = sorted(set(bf16_by_gguf) - set(gguf_stats))
    if missing:
        hard_fails.append(f"Missing {len(missing)} norms in GGUF: {missing[:4]}")

    status = "FAIL" if hard_fails else "PASS"
    res = {
        "status": status,
        "stage": "bf16_and_gguf_checked",
        "gguf_file": str(gguf_path.name),
        "norm_count": s1["norm_count"],
        "gguf_matched": len(gguf_stats),
        "delta_plus1_range": [min(checked_delta_plus1), max(checked_delta_plus1)] if checked_delta_plus1 else [],
        "delta_zero_range": [min(checked_delta_zero), max(checked_delta_zero)] if checked_delta_zero else [],
        "hard_fails": hard_fails,
        "norms": s1["norms"],
        "gguf_norms": gguf_stats,
        "headline": (
            f"PASS: +1 delta=[{min(checked_delta_plus1):.4f}, {max(checked_delta_plus1):.4f}], "
            f"std delta=[{min(checked_delta_zero):.4f}, {max(checked_delta_zero):.4f}], 0 NaN/Inf"
            if not hard_fails and checked_delta_plus1 and checked_delta_zero
            else f"HARD FAIL GGUF norms: {hard_fails[:2]}"
        ),
    }
    diag["sensors"]["sensor1"] = res
    _save_diag(diag)
    if hard_fails:
        raise RuntimeError(f"SENSOR 1b HARD FAIL (before quantize): {hard_fails}")
    return res


# ---------------------------------------------------------------------------
# SENSOR 2 — HARD GATE: BIT-EXACT PLE HASH PARITY (Python + C++ + Bytes)
# ---------------------------------------------------------------------------
def _find_vcvars64() -> Path | None:
    candidates = [
        Path(r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"),
        Path(r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"),
        Path(r"C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat"),
    ]
    for p in candidates:
        if p.is_file():
            return p
    return None


def _run_cpp_ple_hash_oracle(tokens: list[int], mult: list[int], primes: list[int], offsets: list[int]) -> np.ndarray:
    """Compile and execute a tiny C++ oracle using exact qwen4exp.cpp uint64_t arithmetic + EOS reset."""
    vcvars = _find_vcvars64()
    if vcvars is None:
        raise RuntimeError("Visual Studio vcvars64.bat not found for C++ PLE hash verification")

    cpp_dir = TMP / "sensor2_cpp"
    cpp_dir.mkdir(parents=True, exist_ok=True)
    cpp_src = cpp_dir / "ple_hash_oracle.cpp"
    exe_path = cpp_dir / "ple_hash_oracle.exe"
    inp_bin = cpp_dir / "tokens.bin"
    out_bin = cpp_dir / "indices.bin"

    # Exact logic mirroring src/models/qwen4exp.cpp lines 1344-1369
    code = r"""#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 6) return 2;
    const int64_t eos = 248044;
    const uint64_t mult[3] = {
        std::strtoull(argv[3], nullptr, 10),
        std::strtoull(argv[4], nullptr, 10),
        std::strtoull(argv[5], nullptr, 10)
    };
    const uint64_t primes[16] = {
        74017, 74021, 74027, 74047, 74051, 74071, 74077, 74093,
        74099, 74101, 74131, 74143, 74149, 74159, 74161, 74167
    };
    uint64_t offsets[16];
    uint64_t acc = 0;
    for (int h = 0; h < 16; ++h) { offsets[h] = acc; acc += primes[h]; }

    FILE* fi = std::fopen(argv[1], "rb");
    if (!fi) return 3;
    std::fseek(fi, 0, SEEK_END);
    long fsz = std::ftell(fi);
    std::fseek(fi, 0, SEEK_SET);
    size_t n = static_cast<size_t>(fsz) / sizeof(int64_t);
    std::vector<int64_t> tok(n);
    if (std::fread(tok.data(), sizeof(int64_t), n, fi) != n) return 4;
    std::fclose(fi);

    std::vector<int64_t> out(n * 16);
    for (size_t i = 0; i < n; ++i) {
        int64_t ctx[3];
        ctx[0] = tok[i];
        bool cut = false;
        for (int s = 1; s < 3; ++s) {
            int64_t prev_t = (!cut && i >= static_cast<size_t>(s)) ? tok[i - s] : -1;
            cut = cut || (prev_t < 0) || (prev_t == eos);
            ctx[s] = cut ? eos : prev_t;
        }
        for (int ng = 2; ng <= 3; ++ng) {
            uint64_t mixed = static_cast<uint64_t>(ctx[0]) * mult[0];
            for (int j = 1; j < ng; ++j) {
                mixed ^= static_cast<uint64_t>(ctx[j]) * mult[j];
            }
            int base = (ng - 2) * 8;
            for (int g = 0; g < 8; ++g) {
                int h = base + g;
                out[i * 16 + h] = static_cast<int64_t>(mixed % primes[h] + offsets[h]);
            }
        }
    }
    FILE* fo = std::fopen(argv[2], "wb");
    if (!fo) return 5;
    std::fwrite(out.data(), sizeof(int64_t), out.size(), fo);
    std::fclose(fo);
    return 0;
}
"""
    cpp_src.write_text(code, encoding="utf-8")
    if not exe_path.is_file():
        bat = cpp_dir / "build.bat"
        bat.write_text(f'@echo off\r\ncall "{vcvars}" >nul\r\ncl /nologo /O2 /EHsc "{cpp_src}" /Fe:"{exe_path}" /Fo:"{cpp_dir / "oracle.obj"}"\r\n', encoding="ascii")
        proc = subprocess.run(["cmd", "/c", str(bat)], capture_output=True, text=True, timeout=180)
        if proc.returncode != 0:
            raise RuntimeError(f"Failed compiling C++ PLE oracle: {proc.stdout}\n{proc.stderr}")

    np.asarray(tokens, dtype=np.int64).tofile(inp_bin)
    run_proc = subprocess.run(
        [str(exe_path), str(inp_bin), str(out_bin), str(mult[0]), str(mult[1]), str(mult[2])],
        capture_output=True,
        text=True,
        timeout=60,
    )
    if run_proc.returncode != 0:
        raise RuntimeError(f"C++ PLE oracle exited with {run_proc.returncode}: {run_proc.stderr}")
    arr = np.fromfile(out_bin, dtype=np.int64).reshape(len(tokens), 16)
    return arr


def run_sensor2_ple_parity() -> dict[str, Any]:
    from extract_ple_bf16 import CKPT, DIVISOR, HEAD_DIM, N_HEADS, NEW_BASE, SHARD_ROWS, head_layout, head_ids, layer_multipliers, mixed_ids
    from build_calib_corpus import load_tokenizer

    plan_f = CKPT / "plan.npz"
    bin_f = TMP / "ple_compact_bf16.bin"
    mini_f = TMP / "ple_calib_minimap.pt"
    if not (plan_f.is_file() and bin_f.is_file() and mini_f.is_file()):
        raise FileNotFoundError("Phase 1 outputs (plan.npz, ple_compact_bf16.bin, ple_calib_minimap.pt) are required for Sensor 2.")

    plan = np.load(plan_f, allow_pickle=False)
    sel = plan["sel"]
    mult = [int(x) for x in plan["mult"]]
    n_primes = [int(x) for x in plan["n_primes"]]
    n_offs = [int(x) for x in plan["n_offs"]]
    o_primes = [int(x) for x in plan["o_primes"]]
    o_offs = [int(x) for x in plan["o_offs"]]

    exp_primes, exp_offs, raw_rows = head_layout(NEW_BASE, N_HEADS)
    padded_rows = -(-raw_rows // DIVISOR) * DIVISOR
    assert n_primes == exp_primes and n_offs == exp_offs
    assert mult == layer_multipliers()
    assert sel.shape == (padded_rows,)

    mm = np.memmap(bin_f, dtype=np.uint16, mode="r", shape=(padded_rows, HEAD_DIM))
    pad_zeros_ok = bool((mm[raw_rows:] == 0).all())
    if not pad_zeros_ok:
        raise RuntimeError("SENSOR 2 HARD FAIL: non-zero padding rows found in ple_compact_bf16.bin")

    # Build 1000-position test sequence with EN + ES + code + explicit eos_token_id=248044 crossings
    tok = load_tokenizer()
    parts = [
        tok(HELDOUT_DOMAIN_TEXTS["en"], add_special_tokens=False)["input_ids"],
        [EOS_PLE],
        tok(HELDOUT_DOMAIN_TEXTS["es"], add_special_tokens=False)["input_ids"],
        [EOS_PLE, EOS_PLE],
        tok(HELDOUT_DOMAIN_TEXTS["code"], add_special_tokens=False)["input_ids"],
        [EOS_PLE],
        tok(HELDOUT_DOMAIN_TEXTS["think"], add_special_tokens=False)["input_ids"],
    ]
    seq: list[int] = []
    for p in parts:
        seq.extend(p)
    while len(seq) < 1000:
        seq.append(EOS_PLE)
        seq.extend(parts[0])
    seq = seq[:1000]
    eos_crossings = sum(1 for x in seq if x == EOS_PLE)

    # 1. Compare C++ uint64_t oracle vs Python numpy mixed_ids/head_ids
    cpp_comp_idx = _run_cpp_ple_hash_oracle(seq, mult, n_primes, n_offs)
    py_mix2, py_mix3 = mixed_ids(np.asarray(seq, dtype=np.int64), mult)
    py_comp_idx = head_ids(py_mix2, py_mix3, n_primes, n_offs)
    cpp_match = bool(np.array_equal(cpp_comp_idx, py_comp_idx))
    if not cpp_match:
        raise RuntimeError("SENSOR 2 HARD FAIL: C++ uint64 PLE hash index != Python/NumPy index!")

    # Compare against PyTorch Qwen4MoeTextNGramEmbedding forward on the same sequence
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextNGramEmbedding

    audit_cfg = json.loads((ROOT / "models" / "qwen4_35b_meta" / "config.json").read_text(encoding="utf-8"))["text_config"]
    tcfg_dict = dict(audit_cfg)
    tcfg_dict.pop("mtp", None)
    tcfg_dict.pop("mtp_num_hidden_layers", None)
    tcfg_dict.pop("mtp_use_dedicated_embeddings", None)
    tcfg_dict["ngram_vocab_size_base"] = NEW_BASE
    tcfg_dict["split_ngram_parts"] = 1
    tcfg_dict["num_experts"] = 48
    tcfg = Qwen4MoeTextConfig(**tcfg_dict)
    with torch.device("meta"):
        ple_mod = Qwen4MoeTextNGramEmbedding(tcfg, tcfg.ple_embed_dim, layer_idx=1, ple_layer_index=0)
    assert ple_mod.layer_multipliers.shape == (3,)
    # Check buffer values on real CPU tiny check (only primes/mults)
    assert ple_mod.head_vocab_sizes == n_primes and ple_mod.head_offsets == n_offs

    # 2. Check bit-exact byte equality between compact_PLE[idx_compact] and teacher shards/minimap
    py_orig_idx = head_ids(py_mix2, py_mix3, o_primes, o_offs)
    won_mask = sel[py_comp_idx] == py_orig_idx  # n-grams whose teacher row won slot collision race
    won_positions = np.argwhere(won_mask)
    if won_positions.shape[0] == 0:
        raise RuntimeError("SENSOR 2 HARD FAIL: 0 matching winning positions on 1000-token parity sample!")

    # Map needed orig rows -> shard npz
    won_orig_rows = np.unique(py_orig_idx[won_mask])
    by_shard: dict[int, np.ndarray] = {}
    for r in won_orig_rows:
        sk = int(r // SHARD_ROWS)
        by_shard.setdefault(sk, []).append(int(r - sk * SHARD_ROWS))

    teacher_lookup: dict[int, np.ndarray] = {}
    for sk, loc_list in by_shard.items():
        loc_arr = np.sort(np.asarray(loc_list, dtype=np.int64))
        zf = CKPT / f"shard_{sk:03d}.npz"
        z = np.load(zf)
        lr, vv = z["rows"], z["vecs"]
        pos = np.searchsorted(lr, loc_arr)
        assert (lr[pos] == loc_arr).all(), f"Missing teacher rows in {zf}"
        for lr_val, vec in zip(loc_arr, vv[pos]):
            teacher_lookup[sk * SHARD_ROWS + int(lr_val)] = vec

    bit_mismatches = 0
    checked_won = 0
    for ti, hi in won_positions:
        c_idx = int(py_comp_idx[ti, hi])
        o_idx = int(py_orig_idx[ti, hi])
        checked_won += 1
        if not np.array_equal(mm[c_idx], teacher_lookup[o_idx]):
            bit_mismatches += 1

    # Also cross-check minimap against shard checkpoints
    mini = torch.load(mini_f, map_location="cpu", weights_only=True)
    m_rows = mini["orig_rows"].numpy()
    m_vecs = mini["vectors"].view(torch.uint16).numpy()
    minimap_mismatches = 0
    sample_step = max(1, m_rows.size // 512)
    sample_idx = np.arange(0, m_rows.size, sample_step)
    s_by_shard: dict[int, list[tuple[int, int]]] = {}
    for idx_i in sample_idx:
        r = int(m_rows[idx_i])
        sk = int(r // SHARD_ROWS)
        s_by_shard.setdefault(sk, []).append((int(idx_i), int(r - sk * SHARD_ROWS)))
    for sk, pairs in s_by_shard.items():
        z = np.load(CKPT / f"shard_{sk:03d}.npz")
        lr, vv = z["rows"], z["vecs"]
        locs = np.asarray([p[1] for p in pairs], dtype=np.int64)
        pos = np.searchsorted(lr, locs)
        for (idx_i, _), p_i in zip(pairs, pos):
            if not np.array_equal(m_vecs[idx_i], vv[p_i]):
                minimap_mismatches += 1

    hard_fails = []
    if not cpp_match:
        hard_fails.append("C++ uint64 index mismatch vs Python")
    if bit_mismatches > 0:
        hard_fails.append(f"{bit_mismatches} bit-level mismatches compact vs teacher")
    if minimap_mismatches > 0:
        hard_fails.append(f"{minimap_mismatches} bit-level mismatches minimap vs shard ckpt")

    status = "FAIL" if hard_fails else "PASS"
    res = {
        "status": status,
        "sample_positions": len(seq),
        "sample_total_head_lookups": int(len(seq) * N_HEADS),
        "explicit_eos_crossings": eos_crossings,
        "cpp_uint64_match_100pct": cpp_match,
        "primes_match_74017_74167": True,
        "padding_rows_all_zero": pad_zeros_ok,
        "won_head_lookups_checked_bit_exact": checked_won,
        "compact_bit_mismatches": bit_mismatches,
        "minimap_sample_checked": int(sample_idx.size),
        "minimap_bit_mismatches": minimap_mismatches,
        "headline": (
            f"PASS: C++ uint64 16,000/16,000 OK ({eos_crossings} cruces EOS=248044), "
            f"{checked_won} copias bit-a-bit idénticas (0 fallos), minimap {sample_idx.size} filas OK"
            if not hard_fails
            else f"HARD FAIL PLE parity: {hard_fails}"
        ),
    }
    diag = _load_diag()
    diag.setdefault("sensors", {})["sensor2"] = res
    _save_diag(diag)
    if hard_fails:
        raise RuntimeError(f"SENSOR 2 HARD FAIL: {hard_fails}")
    return res


# ---------------------------------------------------------------------------
# SENSOR 3 — SPLIT-HALF ROUTER STABILITY (INLINE IN PHASE 2)
# ---------------------------------------------------------------------------
class Sensor3SplitHalfTracker:
    """Zero-cost split-half (even chunks A vs odd chunks B) router diagnostic accumulator."""

    def __init__(self, num_layers: int = 40, num_experts: int = 256, top_k: int = 8) -> None:
        self.num_layers = num_layers
        self.num_experts = num_experts
        self.top_k = top_k
        self.mass_a = np.zeros((num_layers, num_experts), dtype=np.float64)
        self.mass_b = np.zeros((num_layers, num_experts), dtype=np.float64)
        self.hits_a = np.zeros((num_layers, num_experts), dtype=np.int64)
        self.hits_b = np.zeros((num_layers, num_experts), dtype=np.int64)
        self.tokens_a = np.zeros(num_layers, dtype=np.int64)
        self.tokens_b = np.zeros(num_layers, dtype=np.int64)

    def update(self, layer_idx: int, chunk_idx: int, probs_float: torch.Tensor, topk_idx: torch.Tensor) -> None:
        # probs_float: [T, 256], topk_idx: [T, 8]
        p_sum = probs_float.sum(dim=0, dtype=torch.float64).cpu().numpy()
        hits = torch.bincount(topk_idx.reshape(-1), minlength=self.num_experts).cpu().numpy()
        ntok = int(probs_float.shape[0])
        if chunk_idx % 2 == 0:
            self.mass_a[layer_idx] += p_sum
            self.hits_a[layer_idx] += hits
            self.tokens_a[layer_idx] += ntok
        else:
            self.mass_b[layer_idx] += p_sum
            self.hits_b[layer_idx] += hits
            self.tokens_b[layer_idx] += ntok

    def finalize_layer(self, layer_idx: int, chosen_top48: list[int]) -> dict[str, Any]:
        tot_mass = self.mass_a[layer_idx] + self.mass_b[layer_idx]
        total_sum = float(tot_mass.sum()) + 1e-12
        retained_mass = float(tot_mass[chosen_top48].sum() / total_sum)

        k = len(chosen_top48)            # b3_4: 48; B3.5 pasa K variable (las claves conservan el nombre top48)
        t0 = (2 * k) // 3                # cola = ultimo tercio (b3_4: 32..48)
        rank_all = np.argsort(-tot_mass, kind="stable")[:k]
        rank_a = np.argsort(-self.mass_a[layer_idx], kind="stable")[:k]
        rank_b = np.argsort(-self.mass_b[layer_idx], kind="stable")[:k]
        set_a, set_b = set(rank_a.tolist()), set(rank_b.tolist())
        inter = len(set_a & set_b)
        union = len(set_a | set_b)
        jaccard = inter / union if union else 0.0
        overlap_pct = (inter / float(k)) * 100.0

        tail_a = set(rank_a[t0:k].tolist())
        tail_b = set(rank_b[t0:k].tolist())
        tail_pct = (len(tail_a & tail_b) / float(k - t0)) * 100.0

        p_norm = tot_mass / total_sum
        nz = p_norm[p_norm > 0]
        entropy_norm = float(-(nz * np.log(nz)).sum() / math.log(self.num_experts))

        return {
            "layer": int(layer_idx),
            "retained_mass_top48": round(retained_mass, 6),
            "jaccard_top48_ab": round(jaccard, 4),
            "overlap_pct_ab": round(overlap_pct, 2),
            "overlap_tail_33_48_pct": round(tail_pct, 2),
            "router_entropy_norm": round(entropy_norm, 4),
            "tokens_a": int(self.tokens_a[layer_idx]),
            "tokens_b": int(self.tokens_b[layer_idx]),
            "top48_global_match": bool(set(chosen_top48) == set(rank_all.tolist())),
        }

    def save_report(self, per_layer: list[dict[str, Any]]) -> dict[str, Any]:
        mean_overlap = float(np.mean([r["overlap_pct_ab"] for r in per_layer]))
        low_mass_layers = [r["layer"] for r in per_layer if r["retained_mass_top48"] < 0.45]
        warn_noisy = (mean_overlap < 75.0) or (len(low_mass_layers) > 8)
        ranked_noisy = sorted(per_layer, key=lambda r: (r["overlap_tail_33_48_pct"], r["retained_mass_top48"]))[:5]
        status = "WARN" if warn_noisy else "PASS"
        res = {
            "status": status,
            "warn_noisy_router": bool(warn_noisy),
            "mean_overlap_top48_ab_pct": round(mean_overlap, 2),
            "mean_retained_mass_top48": round(float(np.mean([r["retained_mass_top48"] for r in per_layer])), 4),
            "layers_below_45pct_mass": low_mass_layers,
            "top5_noisiest_layers": ranked_noisy,
            "per_layer": per_layer,
            "headline": (
                f"{status}: overlap A/B medio {mean_overlap:.1f}%, retención media "
                f"{np.mean([r['retained_mass_top48'] for r in per_layer])*100:.1f}%, "
                f"capas <45%: {len(low_mass_layers)}/40"
            ),
        }
        diag = _load_diag()
        diag.setdefault("sensors", {})["sensor3"] = res
        _save_diag(diag)
        return res


# ---------------------------------------------------------------------------
# SENSOR 4 — 4-CHUNK PROBE: TEACHER (256) VS PRUNED (48) DRIFT
# ---------------------------------------------------------------------------
def select_stratified_probe_indices(calib_txt_path: Path | None = None) -> list[int]:
    """Select 4 representative chunk indices [en, es, code, think] from data/router_calib.txt."""
    if calib_txt_path is None:
        calib_txt_path = DATA / "router_calib.txt"
    chunks = calib_txt_path.read_text(encoding="utf-8").split("\x1e")
    es_words = {"el", "la", "los", "las", "de", "del", "que", "en", "para", "con", "capa", "modelo"}
    picked: dict[str, int] = {}
    for idx, ch in enumerate(chunks):
        low = ch.lower()
        if "think" not in picked and ("<|im_start|>" in ch or "<think>" in ch):
            picked["think"] = idx
        elif "code" not in picked and ("def " in ch or "#include" in ch or "torch." in ch or "__global__" in ch):
            picked["code"] = idx
        else:
            words = low.split()
            es_hits = sum(w in es_words for w in words[:120])
            if "es" not in picked and es_hits >= 10:
                picked["es"] = idx
            elif "en" not in picked and es_hits <= 2 and "<|im_start|>" not in ch:
                picked["en"] = idx
        if len(picked) == 4:
            break
    # Fallback deterministically if any bucket missed
    used = set(picked.values())
    for dom in ("en", "es", "code", "think"):
        if dom not in picked:
            for j in range(len(chunks)):
                if j not in used:
                    picked[dom] = j
                    used.add(j)
                    break
    return [picked["en"], picked["es"], picked["code"], picked["think"]]


def evaluate_sensor4_layer_step(
    *,
    layer_idx: int,
    layer_module: torch.nn.Module,
    x_teacher_in: torch.Tensor,
    x_teacher_next: torch.Tensor,
    x_pruned_in: torch.Tensor,
    keep_experts: list[int],
    pos_emb: tuple[torch.Tensor, torch.Tensor],
    idx_mask: torch.Tensor | None,
    lin_mask: torch.Tensor | None,
    ple_ids: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Propagate X_pruned using ONLY keep_experts + renormalized 48-row router, compare against X_teacher."""
    with torch.no_grad():
        gate = layer_module.mlp.gate
        experts = layer_module.mlp.experts
        orig_w = gate.weight.data
        orig_gup = experts.gate_up_proj.data
        orig_dn = experts.down_proj.data
        orig_n_exp = experts.num_experts
        orig_g_exp = gate.num_experts
        captured_top8: list[torch.Tensor] = []

        def _capture_top8_hook(_mod: torch.nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
            logits = torch.nn.functional.linear(inputs[0].reshape(-1, gate.hidden_dim).float(), gate.weight.data.float())
            captured_top8.append(torch.topk(logits, 8, dim=-1).indices.cpu())

        try:
            keep_t = torch.tensor(keep_experts, dtype=torch.long)
            gate.weight.data = orig_w[keep_t]
            gate.num_experts = len(keep_experts)
            experts.gate_up_proj.data = orig_gup[keep_t]
            experts.down_proj.data = orig_dn[keep_t]
            experts.num_experts = len(keep_experts)

            hook = gate.register_forward_pre_hook(_capture_top8_hook)
            try:
                _ = layer_module(
                    x_teacher_in,
                    position_embeddings=pos_emb,
                    attention_mask=idx_mask,
                    conv_mask=lin_mask,
                    ple_input_ids=ple_ids,
                )
                x_pruned_next = layer_module(
                    x_pruned_in,
                    position_embeddings=pos_emb,
                    attention_mask=idx_mask,
                    conv_mask=lin_mask,
                    ple_input_ids=ple_ids,
                )
            finally:
                hook.remove()

            top_t = captured_top8[0].numpy()
            top_p = captured_top8[1].numpy()
            same = sum(len(set(a) & set(b)) for a, b in zip(top_t, top_p))
            top8_overlap = float(same / (top_t.shape[0] * 8.0))
        finally:
            gate.weight.data = orig_w
            gate.num_experts = orig_g_exp
            experts.gate_up_proj.data = orig_gup
            experts.down_proj.data = orig_dn
            experts.num_experts = orig_n_exp

        t_f = x_teacher_next.float()
        p_f = x_pruned_next.float()
        nan_inf = int((~torch.isfinite(p_f)).sum().item() + (~torch.isfinite(t_f)).sum().item())
        cos = float(torch.nn.functional.cosine_similarity(t_f.reshape(-1, t_f.shape[-1]), p_f.reshape(-1, p_f.shape[-1]), dim=-1).mean().item())
        t_norm = float(torch.linalg.norm(t_f).item())
        p_norm = float(torch.linalg.norm(p_f).item())
        diff_norm = float(torch.linalg.norm(t_f - p_f).item())
        rel_l2 = diff_norm / (t_norm + 1e-8)
        norm_ratio = p_norm / (t_norm + 1e-8)

    abort_reasons = []
    if nan_inf > 0:
        abort_reasons.append(f"NaN/Inf={nan_inf}")
    if not (0.35 <= norm_ratio <= 3.0):
        abort_reasons.append(f"norm_ratio={norm_ratio:.4f} out of [0.35, 3.0]")
    if layer_idx < 20 and cos < 0.40:
        abort_reasons.append(f"cos_sim={cos:.4f} < 0.40 before layer 20")

    metrics = {
        "layer": int(layer_idx),
        "cos_sim": round(cos, 5),
        "rel_l2_drift": round(rel_l2, 5),
        "norm_ratio": round(norm_ratio, 5),
        "router_top8_overlap_pruned_input": round(top8_overlap, 4),
        "nan_inf": nan_inf,
        "abort_reasons": abort_reasons,
    }
    return x_pruned_next, metrics


def save_sensor4_report(per_layer: list[dict[str, Any]], probe_chunks: list[int]) -> dict[str, Any]:
    aborted = [r for r in per_layer if r.get("abort_reasons")]
    cos_vals = [r["cos_sim"] for r in per_layer]
    drops = [(per_layer[i - 1]["cos_sim"] - per_layer[i]["cos_sim"], per_layer[i]["layer"]) for i in range(1, len(per_layer))]
    max_drop, infl_layer = max(drops) if drops else (0.0, 0)
    deep_overlap = float(np.mean([r["router_top8_overlap_pruned_input"] for r in per_layer if r["layer"] >= 25] or [0.0]))
    status = "FAIL" if aborted else "PASS"
    infl_summary = (
        f"Cosine final (L39): {cos_vals[-1]:.4f}, max caída Δcos={max_drop:.4f} en capa L{infl_layer}, "
        f"solapamiento top-8 en L25..39={deep_overlap*100:.2f}%"
    )
    res = {
        "status": status,
        "probe_chunk_indices": probe_chunks,
        "final_cos_sim": cos_vals[-1] if cos_vals else None,
        "final_rel_l2_drift": per_layer[-1]["rel_l2_drift"] if per_layer else None,
        "final_norm_ratio": per_layer[-1]["norm_ratio"] if per_layer else None,
        "deep_l25_39_top8_overlap": round(deep_overlap, 4),
        "inflection_layer": int(infl_layer),
        "max_cos_drop": round(max_drop, 5),
        "inflection_summary": infl_summary,
        "aborted_layers": aborted,
        "per_layer": per_layer,
        "headline": f"{status}: {infl_summary}",
    }
    diag = _load_diag()
    diag.setdefault("sensors", {})["sensor4"] = res
    _save_diag(diag)
    if aborted:
        raise RuntimeError(f"SENSOR 4 HARD FAIL (ABORT_DIVERGENCE): {aborted}")
    return res


# ---------------------------------------------------------------------------
# SENSOR 5 — DOMAIN COVERAGE, SPECIAL TOKENS & HELD-OUT PLE HIT-RATE
# ---------------------------------------------------------------------------
def _classify_chunk(text: str) -> str:
    low = text.lower()
    if "<|im_start|>" in text or "<think>" in text:
        return "think_chat"
    if any(k in text for k in ("def ", "import ", "#include", "__global__", "class ", "fn ", "#!/usr/bin/env")):
        return "code"
    es_w = sum(w in {"el", "la", "los", "las", "de", "del", "que", "en", "para", "con", "capa", "modelo"} for w in low.split()[:120])
    return "es" if es_w >= 8 else "en"


def run_sensor5(check_ple_table: bool = False) -> dict[str, Any]:
    from build_calib_corpus import encode, load_tokenizer, SEP

    tok = load_tokenizer()
    txt = (DATA / "router_calib.txt").read_text(encoding="utf-8")
    ids = np.load(DATA / "router_calib_ids.npy")
    chunks = txt.split(SEP)

    specials = ["<|im_start|>", "<|im_end|>", "<think>", "</think>", "<|endoftext|>"]
    spec_report: dict[str, Any] = {}
    hard_fails: list[str] = []
    for s in specials:
        tid = tok.convert_tokens_to_ids(s)
        enc = encode(tok, s)
        txt_occ = txt.count(s)
        arr_occ = int((ids == tid).sum()) if tid is not None else 0
        single_token_ok = (len(enc) == 1 and enc[0] == tid)
        unbroken_in_calib = (txt_occ == arr_occ)
        if not single_token_ok or not unbroken_in_calib:
            hard_fails.append(f"Special token broken {s!r}: enc={enc}, tid={tid}, txt={txt_occ}, arr={arr_occ}")
        if s in ("<|im_start|>", "<|im_end|>", "<think>", "</think>") and arr_occ == 0:
            hard_fails.append(f"Missing required special token {s!r} in router_calib.txt")
        spec_report[s] = {
            "id": int(tid),
            "encode_single_id_ok": single_token_ok,
            "txt_occurrences": int(txt_occ),
            "array_id_occurrences": int(arr_occ),
            "exact_match": unbroken_in_calib,
        }

    # Exact token % per category in router_calib.txt
    cat_tokens: dict[str, int] = {"en": 0, "es": 0, "code": 0, "think_chat": 0}
    for i, ch in enumerate(chunks):
        cat_tokens[_classify_chunk(ch)] += int(ids[i].size)
    tot = sum(cat_tokens.values()) or 1
    cat_pct = {k: round(100.0 * v / tot, 2) for k, v in cat_tokens.items()}

    corpus_stats = json.loads((DATA / "corpus_stats.json").read_text(encoding="utf-8"))
    ple_hit_report: dict[str, Any] = {}
    warn_bias = False
    if check_ple_table:
        from extract_ple_bf16 import CKPT, HEAD_DIM, N_HEADS, NEW_BASE, head_ids, head_layout, layer_multipliers, mixed_ids

        plan = np.load(CKPT / "plan.npz", allow_pickle=False)
        n_primes = [int(x) for x in plan["n_primes"]]
        n_offs = [int(x) for x in plan["n_offs"]]
        mult = [int(x) for x in plan["mult"]]
        _, _, raw_rows = head_layout(NEW_BASE, N_HEADS)
        padded_rows = int(plan["sel"].shape[0])
        mm = np.memmap(TMP / "ple_compact_bf16.bin", dtype=np.uint16, mode="r", shape=(padded_rows, HEAD_DIM))
        nonzero_rows = (np.asarray(mm) != 0).any(axis=1)

        for dom, dtext in HELDOUT_DOMAIN_TEXTS.items():
            d_ids = np.asarray(encode(tok, dtext), dtype=np.int64)
            m2, m3 = mixed_ids(d_ids, mult)
            h_idx = head_ids(m2, m3, n_primes, n_offs)  # [T, 16]
            hit_mat = nonzero_rows[h_idx]
            per_tok_hit = hit_mat.mean(axis=1)
            pop_rate = float(hit_mat.mean())
            ple_hit_report[dom] = {
                "tokens": int(d_ids.size),
                "populated_hit_rate": round(pop_rate, 4),
                "tokens_with_ge1_hit_pct": round(float((hit_mat.any(axis=1)).mean() * 100.0), 2),
                "mean_populated_ratio": round(float(per_tok_hit.mean()), 4),
            }
        en_rate = ple_hit_report["en"]["populated_hit_rate"]
        for dom in ("es", "code"):
            dr = ple_hit_report[dom]["populated_hit_rate"]
            if dr < 0.35 or (en_rate - dr) > 0.25:
                warn_bias = True

    status = "FAIL" if hard_fails else ("WARN" if warn_bias else "PASS")
    headline = (
        f"{status}: tokens especiales intactos (im_start={spec_report['<|im_start|>']['array_id_occurrences']}, "
        f"think={spec_report['<think>']['array_id_occurrences']}); calib EN={cat_pct['en']}% ES={cat_pct['es']}% "
        f"code={cat_pct['code']}% chat={cat_pct['think_chat']}%"
    )
    if ple_hit_report:
        headline += (
            f" | PLE hit EN={ple_hit_report['en']['populated_hit_rate']*100:.1f}% "
            f"ES={ple_hit_report['es']['populated_hit_rate']*100:.1f}% "
            f"code={ple_hit_report['code']['populated_hit_rate']*100:.1f}%"
        )

    res = {
        "status": status,
        "special_tokens": spec_report,
        "router_calib_domain_pct": cat_pct,
        "corpus_stats": corpus_stats,
        "ple_table_evaluated": check_ple_table,
        "ple_hit_rate_by_domain": ple_hit_report,
        "warn_domain_bias": warn_bias,
        "hard_fails": hard_fails,
        "headline": headline,
    }
    diag = _load_diag()
    diag.setdefault("sensors", {})["sensor5"] = res
    _save_diag(diag)
    if hard_fails:
        raise RuntimeError(f"SENSOR 5 HARD FAIL: {hard_fails}")
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description="Run offline/inline Qwen4 surgery diagnostic sensors.")
    ap.add_argument("--sensor", required=True, choices=["s1-bf16", "s1-gguf", "s2", "s5-calib", "s5-ple"])
    ap.add_argument("--bf16-dir", type=Path, default=ROOT / "out" / "Qwen4-9B-BF16")
    ap.add_argument("--gguf", type=Path, default=None)
    args = ap.parse_args()

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    if args.sensor == "s5-calib":
        out = run_sensor5(check_ple_table=False)
    elif args.sensor == "s5-ple":
        out = run_sensor5(check_ple_table=True)
    elif args.sensor == "s2":
        out = run_sensor2_ple_parity()
    elif args.sensor == "s1-bf16":
        out = run_sensor1_bf16(args.bf16_dir)
    elif args.sensor == "s1-gguf":
        if args.gguf is None:
            raise ValueError("--gguf is required for --sensor s1-gguf")
        out = run_sensor1_gguf(args.gguf, bf16_dir=args.bf16_dir)
    else:
        raise ValueError(args.sensor)

    print(json.dumps({"sensor": args.sensor, "status": out["status"], "headline": out["headline"]}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
