#!/usr/bin/env python3
"""Consolida los resultados reales de B3.2 (Gemma 4 E2B, N3A-1.5) y genera las graficas en artifacts/.

Entradas (todas medidas, nada simulado):
  b3_2_gemma4_edge/artifacts/*.json     gates (identidad, paridad), KLD/PPL, manifiestos
  b3_2_gemma4_edge/.build/logs/*.txt    traza por capa de la corrida GPTQ (si existen; se vuelca a JSON versionado)
  b3_2_gemma4_edge/gemma4_anatomy.json  presupuesto VRAM/RAM
  Qwen3.5-2B (B3.1b) para contexto: cifras copiadas de INFORME_RESULTADOS.md seccion 8 (medidas en B3.1b).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
RAW = HERE / "artifacts"
OUT = REPO / "artifacts"
LOGS = HERE / ".build" / "logs"
TRACE = OUT / "b3_2_layer_trace.json"

BLUE, ORANGE, GREEN, RED, GREY = "#0072B2", "#E69F00", "#009E73", "#D55E00", "#8a8a8a"
plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

LAYER_RE = re.compile(r"layer\s+(\d+)/34 done in\s+([\d.]+)s\s+rel_err\(X_q vs X_fp\)=([\d.eE+-]+)")
DONOR_RE = re.compile(r"KV donor layer (\d+): rel_diff\(K_q vs K_fp\)=([\d.eE+-]+)")


def load(name: str) -> dict:
    return json.loads((RAW / name).read_text(encoding="utf-8"))


def build_trace() -> dict:
    """Parse the two log parts of the full run (before/after the --resume at layer 8) into a versioned JSON."""
    if not LOGS.exists():
        return json.loads(TRACE.read_text(encoding="utf-8"))
    layers: dict[int, dict] = {}
    donors: dict[int, float] = {}
    parts = sorted(LOGS.glob("n3a15_full.part_*.out.txt")) + [LOGS / "n3a15_full.out.txt"]
    for p in parts:
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            m = LAYER_RE.search(line)
            if m:
                layers[int(m[1])] = {"layer": int(m[1]), "seconds": float(m[2]), "rel_err": float(m[3])}
            d = DONOR_RE.search(line)
            if d:
                donors[int(d[1])] = float(d[2])
    trace = {
        "layers": [layers[k] for k in sorted(layers)],
        "kv_donor_rel_diff_K": donors,
        "note": "rel_err = ||X_q - X_fp||^2 / ||X_fp||^2 sobre la trayectoria de calibracion (256x512 tokens); "
        "capas 0-14: FFN 6144; capas 15-34: FFN 12288 y KV compartido (donantes 13 y 14).",
    }
    TRACE.write_text(json.dumps(trace, indent=2) + "\n", encoding="utf-8")
    return trace


def fig_quality(k32: dict) -> None:
    c = k32["candidates"]
    names = ["Gemma 4 E2B\nN3A-1.5 PQ2_0\n(2,62 GiB)", "Gemma 4 E2B\nQ4_0 Google\n(3,12 GiB)",
             "Qwen3.5-2B\nN3A-1 PQ2_0", "Qwen3.5-2B\nN3A-2 PQ2_0", "Qwen3.5-2B\nBonsai 2 (QAT)"]
    kld = [c["n3a15_pq2"]["kld_mean"], c["google_q4_0"]["kld_mean"], 1.3776, 1.4286, 0.5238]
    top = [c["n3a15_pq2"]["same_top_pct"], c["google_q4_0"]["same_top_pct"], 47.06, 47.50, 64.46]
    cols = [BLUE, GREEN, GREY, GREY, GREY]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for a, vals, title, fmt in ((ax[0], kld, "KLD medio vs F16 (menor = mejor)", "{:.3f}"),
                                (ax[1], top, "Same top-p vs F16, % (mayor = mejor)", "{:.1f}")):
        b = a.bar(range(len(vals)), vals, color=cols)
        a.set_xticks(range(len(vals)), names, fontsize=7.5)
        a.set_title(title)
        for r, v in zip(b, vals):
            a.text(r.get_x() + r.get_width() / 2, v, fmt.format(v), ha="center", va="bottom", fontsize=8)
    ax[0].set_yscale("log")
    fig.suptitle("B3.2: calidad del PQ2_0 ternario PTQ (N3A-1.5) en Gemma 4 E2B frente a Q4_0 y a Qwen3.5-2B (B3.1b)", fontsize=10)
    fig.text(0.5, 0.005, f"Gemma: {k32['chunks']} chunks wikitext-2, ctx {k32['ctx']}. PPL: F16 {k32['ppl_base_f16']:.2f}, "
             f"N3A-1.5 {c['n3a15_pq2']['ppl']:.2f}, Q4_0 {c['google_q4_0']['ppl']:.2f}. Qwen: 8 chunks (B3.1b, otro modelo y corpus de chunks).",
             ha="center", fontsize=7.5, color="#444")
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(OUT / "b3_2_quality.png")
    plt.close(fig)


def fig_layers(trace: dict) -> None:
    L = trace["layers"]
    x = [d["layer"] for d in L]
    fig, ax = plt.subplots(2, 1, figsize=(9, 5.8), sharex=True)
    ax[0].plot(x, [d["rel_err"] for d in L], "-o", color=BLUE, ms=3.5)
    ax[0].set_yscale("log")
    ax[0].set_ylabel("rel_err  ||X_q-X_fp||² / ||X_fp||²")
    ax[0].set_title("Deriva de la trayectoria cuantizada por capa (256x512 tokens)")
    ax[1].bar(x, [d["seconds"] for d in L], color=[ORANGE if d["layer"] >= 15 else GREEN for d in L])
    ax[1].set_ylabel("segundos por capa")
    ax[1].set_xlabel("capa (verde: FFN 6144 · naranja: FFN 12288 + KV compartido)")
    for a in ax:
        for dl in (13, 14):
            a.axvline(dl, color=RED, ls=":", lw=1)
    ax[0].text(13.2, ax[0].get_ylim()[1] * 0.6, "donantes KV", color=RED, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "b3_2_layer_trace.png")
    plt.close(fig)


def fig_footprint(k32: dict) -> None:
    an = json.loads((HERE / "gemma4_anatomy.json").read_text(encoding="utf-8"))["models"]["gemma4_e2b_qat_f16"]["mib_budgets"]
    b = an["pq2_embd_q6k_ple_q6k"]["GPU_BREAKDOWN"]
    host = an["pq2_embd_q6k_ple_q6k"]["HOST_LAZY_PLE_MIB"]
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 5.2))
    parts = [("decoder PQ2_0", b["decoder_linear_mib"], BLUE), ("token_embd Q6_K", b["token_embd_tied_mib"], GREEN),
             ("PLE inp_gate/proj Q6_K", b["ple_proj_and_gates_mib"], ORANGE), ("normas F32", b["continuous_f32_mib"], GREY),
             ("per_layer_token_embd Q6_K (RAM host, lazy)", host, RED)]
    bottom = 0.0
    for lab, v, col in parts:
        ax[0].bar(0, v, bottom=bottom, color=col, label=f"{lab}: {v:,.0f} MiB")
        bottom += v
    ax[0].set_xticks([0], ["PQ2_0 N3A-1.5"])
    ax[0].set_ylabel("MiB")
    ax[0].set_title(f"Composicion del fichero (total {bottom:,.0f} MiB)")
    ax[0].legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.08))
    c = k32["candidates"]
    labels = ["F16 original", "Q4_0 Google", "PQ2_0 N3A-1.5"]
    sizes = [8.64, c["google_q4_0"]["file_mib"] / 1024, c["n3a15_pq2"]["file_mib"] / 1024]
    ax[1].bar([0, 1, 2], sizes, color=[GREY, GREEN, BLUE], width=0.35, label="fichero (GiB)")
    ax[1].bar([1.4, 2.4], [c["google_q4_0"]["delta_vram_mib_sampled"] / 1024, c["n3a15_pq2"]["delta_vram_mib_sampled"] / 1024],
              color=ORANGE, width=0.35, label="VRAM extra medida, ctx 512 (GiB)")
    ax[1].axhline(2.0, color=RED, ls="--", lw=1)
    ax[1].text(2.0, 2.1, "2 GiB GTX 1050", color=RED, fontsize=8)
    ax[1].set_xticks([0, 1.2, 2.2], labels)
    ax[1].set_title("Disco y VRAM medida (nvidia-smi, -ngl 99)")
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "b3_2_footprint.png")
    plt.close(fig)


def fig_packing(k16: dict) -> None:
    c = k16["candidates"]
    labs = ["F16 N3A-1.5\n(antes de empaquetar)", "PQ2_0 empaquetado"]
    kld = [c["f16_n3a15_prepack"]["kld_mean"], c["n3a15_pq2"]["kld_mean"]]
    top = [c["f16_n3a15_prepack"]["same_top_pct"], c["n3a15_pq2"]["same_top_pct"]]
    fig, ax = plt.subplots(1, 2, figsize=(7.5, 3.6))
    ax[0].bar(labs, kld, color=[GREY, BLUE])
    ax[0].set_title("KLD medio (16 chunks)")
    ax[1].bar(labs, top, color=[GREY, BLUE])
    ax[1].set_title("Same top-p % (16 chunks)")
    for a, v, f in ((ax[0], kld, "{:.4f}"), (ax[1], top, "{:.2f}")):
        for i, x in enumerate(v):
            a.text(i, x, f.format(x), ha="center", va="bottom", fontsize=8)
    fig.suptitle("El empaquetado a PQ2_0 solo anade ~1 %: la perdida esta en la cuantizacion", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(OUT / "b3_2_packing_check.png")
    plt.close(fig)


def main() -> int:
    OUT.mkdir(exist_ok=True)
    k32, k16 = load("kld_eval_gemma4_e2b_n3a15.json"), load("kld_eval_gemma4_e2b_n3a15_prepack.json")
    trace = build_trace()
    fig_quality(k32)
    fig_layers(trace)
    fig_footprint(k32)
    fig_packing(k16)
    layers = trace["layers"]
    results = {
        "study": "B3.2 Gemma 4 E2B QAT F16 -> PQ2_0 con Hadamard + GPTQ ternario (N3A-1.5), PTQ puro",
        "outcome": "negativo: calidad insuficiente (KLD 1,106; SameTop 56,7 %) frente a Q4_0 de Google (KLD 0,059; SameTop 88,0 %)",
        "hardware": "GTX 1050 2 GiB sm_61 (forward), CPU 8 hilos / 16 GiB RAM (Hessianos y GPTQ)",
        "calibration": load("calib_gemma4_e2b_qat_manifest.json"),
        "hadamard": load("hadamard_gemma4_e2b_qat_manifest.json"),
        "identity_gate_f16": load("identity_gate_gemma4_e2b_qat.json"),
        "parity_gate_96_tokens": load("parity_gate_gemma4_e2b.json"),
        "parity_gate_640_tokens_swa": load("parity_gate_gemma4_e2b_640.json"),
        "quality_32_chunks": k32,
        "packing_check_16_chunks": k16,
        "gptq_run": {
            "algo": "N3A-1.5 (orden lineal, alpha* ponderado por diag(H), ridge 0,08, Gauss-Seidel x3, g128, B=512)",
            "total_seconds": round(sum(d["seconds"] for d in layers), 1),
            "seconds_layers_0_14_mean": round(sum(d["seconds"] for d in layers if d["layer"] < 15) / 15, 1),
            "seconds_layers_15_34_mean": round(sum(d["seconds"] for d in layers if d["layer"] >= 15) / 20, 1),
            "final_layer_rel_err": layers[-1]["rel_err"],
            "max_rel_err": max(d["rel_err"] for d in layers),
            "kv_donor_rel_diff_K": trace["kv_donor_rel_diff_K"],
            "verify_output": {"signs_identical": True, "n_decoder_ternary": 205, "n_untouched": 336, "mean_zero_fraction": 0.4538},
        },
        "packaging": {
            "quant_size_mib": 2666.35,
            "file_mib": 2681.54,
            "guard": {"DECODER_LINEAR": {"PQ2_0": 205}, "TOKEN_EMBD": {"Q6_K": 1}, "PER_LAYER_TOKEN_EMBD": {"Q6_K": 1},
                      "PLE_PROJECTIONS": {"Q6_K": 70}, "CONTINUOUS_OR_OTHER": {"F32": 263, "F16": 1}, "leaked_pq2": 0},
        },
        "qwen_context_b3_1b": {"N3A-1": {"kld": 1.3776, "same_top": 47.06, "ppl": 53.12, "f16_ppl": 13.4057},
                               "N3A-2": {"kld": 1.4286, "same_top": 47.50, "ppl": 54.42},
                               "Bonsai2_QAT": {"kld": 0.5238, "same_top": 64.46, "ppl": 25.48}},
    }
    (OUT / "b3_2_results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("[ok] artifacts/b3_2_results.json + 4 PNG + b3_2_layer_trace.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
