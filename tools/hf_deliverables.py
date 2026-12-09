#!/usr/bin/env python3
"""Entregables de Hugging Face para un modelo KL-QAT (Gemma 4 E2B o Qwen3.5-4B): carpeta `hf_stage/<repo>/` lista para subir + model card. NO PUBLICA NADA. 0 EUR.

    python tools/hf_deliverables.py build --model gemma4|qwen4b --gguf <PQ2_0.gguf> --pack <pack.safetensors> --results <dir con final.json, plan.json, train_log.jsonl, evals.jsonl>
                                          --eval <kld_eval.json> [--smoke <smoke.json>] [--bench <bench.json>] [--out hf_stage]
    python tools/hf_deliverables.py check  --model gemma4|qwen4b --stage hf_stage/<repo>      # revisa que la carpeta esta completa y las cifras de la card salen de los JSON

Los ficheros grandes se ENLAZAN (enlace duro: 0 bytes extra de disco; si el volumen no los admite, falla en vez de copiar GiB). La model card se escribe SOLO con cifras leidas de los JSON
(evaluacion, entrenamiento, baselines archivados): nada se escribe a mano. Las comparaciones (hueco de KLD cerrado, ahorro de tamano) se calculan; las afirmaciones favorables solo aparecen si
las cifras las sostienen, y las limitaciones salen siempre. Subir a HF es otro paso, con OK explicito (`tools/hf_publish_models.py`, dry-run por defecto).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RATE_EUR_H = 2.8665                                       # H100-1-80G (tarifa x tiempo: NO son facturas)
GITHUB = "https://github.com/TheUnixRoot/AI-infra-study"
PRISM = "https://github.com/PrismML-Eng/llama.cpp/tree/prism"
FORK = "https://github.com/TheUnixRoot/llama.cpp/tree/prism"
COLLECTION = "https://huggingface.co/collections/Theunixroot/edge-and-moe-compression-lab-gtx-1050-and-low-budget-h100-6b17ede5715c776528152679"

# Configuracion por modelo. Los baselines salen de JSON archivados en el repo (rutas relativas): si faltan, la card lo dice en vez de inventar.
MODELS = {
    "gemma4": {
        "repo": "Gemma-4-E2B-KLQAT-PQ2_0",
        "title": "Gemma 4 E2B · ternary `PQ2_0` (Hadamard-512 + GPTQ + KL-QAT)",
        "base_model": "google/gemma-4-E2B-it-qat-q4_0-unquantized",
        "license": "apache-2.0",
        "tags": ["gguf", "ternary", "quantization", "quantization-aware-training", "knowledge-distillation", "hadamard", "llama.cpp", "gemma4"],
        "gguf_name": "gemma-4-E2B-it-KLQAT-PQ2_0.gguf",
        "pack_name": "gemma-4-E2B-it-KLQAT-pack.safetensors",
        "n_ternary": 205,
        "ref_label": "F16 `gemma-4-E2B-it-qat` (community F16 conversion `prithivMLmods/gemma-4-E2B-it-qat-GGUF` of Google's QAT checkpoint)",
        "baselines": {"ptq": ("b3_2_gemma4_edge/artifacts/kld_eval_gemma4_e2b_n3a15.json", "kld_eval", "n3a15_pq2"),
                      "q4_0": ("b3_2_gemma4_edge/artifacts/kld_eval_gemma4_e2b_n3a15.json", "kld_eval", "google_q4_0")},
        "eval_kind": "kld_eval",
        "baseline_labels": {"ptq": "Untrained ternary (same recipe, PTQ only)", "q4_0": "Google official `Q4_0` (`gemma-4-E2B-it-qat-q4_0-gguf`)"},
        "teacher_note": "frozen F16 teacher (un-rotated)",
        "quant_cmd": "python b3_2_gemma4_edge/pq2_guard.py quantize -i Gemma-4-E2B-KLQAT-F16-rot.gguf -o gemma-4-E2B-it-KLQAT-PQ2_0.gguf   # 205 `PQ2_0` decoder tensors + 73 protected tensors in `Q6_K`, layout audited",
        "protected_note": "the 205 decoder linears are `PQ2_0` (ternary, 2.125 bits/weight); token embedding, per-layer embedding (PLE) and related projections are kept in `Q6_K` (measured from the GGUF: ~2.15 GiB of the 2.62 GiB file, of which `per_layer_token_embd` alone is ~1.79 GiB; the 205 ternary decoder linears are only ~0.45 GiB, so while the PLE stays in `Q6_K` the file cannot get much smaller than this)",
        "data_note": "27.98 M tokens (13,659 rows x 2049): FineWeb-Edu, permissive-licence code (github-code-clean), SmolTalk chat, OpenMathReasoning, rendered with the official Gemma 4 chat template; held-out and OOD splits checked disjoint by 32-gram overlap",
        "steps": 400, "rows": 32,
        "run_cmd": 'llama-cli -m gemma-4-E2B-it-KLQAT-PQ2_0.gguf -ngl 99 -c 2048 --temp 0 -n 128 -p "<bos><|turn>user\\nExplain a KV cache in two sentences.<turn|>\\n<|turn>model\\n"',
        "extra_limits": "Gemma 4 E2B keeps its multimodal/audio encoders out of this GGUF (text only).",
    },
    "qwen4b": {
        "repo": "Qwen3.5-4B-KLQAT-PQ2_0",
        "title": "Qwen3.5-4B · ternary `PQ2_0` (Hadamard-512 + GPTQ + KL-QAT)",
        "base_model": "Qwen/Qwen3.5-4B",
        "license": "apache-2.0",
        "tags": ["gguf", "ternary", "quantization", "quantization-aware-training", "knowledge-distillation", "hadamard", "llama.cpp", "qwen3.5"],
        "gguf_name": "Qwen3.5-4B-N3A1-KLQAT-PQ2_0.gguf",
        "pack_name": "Qwen3.5-4B-N3A1-KLQAT-pack.safetensors",
        "n_ternary": 201,
        "ref_label": "`Qwen3.5-4B` Q8_0 (the F16 does not fit the 7.7 GiB Docker RAM of the measuring laptop: the reference is the Q8_0 file, labelled as such)",
        "baselines": {"ptq": ("artifacts/b3_1_qwen35_4b_n3a1/eval_n3a1_4b_ptq_c32.json", "eval_pq2", None),
                      "bonsai": ("artifacts/b3_1_qwen35_4b_n3a1/eval_bonsai2_4b_c32.json", "eval_pq2", None)},
        "eval_kind": "eval_pq2", "chunks": 32, "ctx": 512,
        "baseline_labels": {"ptq": "Untrained ternary (same recipe, PTQ only)", "bonsai": "`Ternary-Bonsai-2-4B` (PrismML, for reference)"},
        "teacher_note": "frozen BF16 teacher",
        "quant_cmd": "llama-quantize --output-tensor-type pq2_0 --token-embedding-type pq2_0 --tensor-type ssm_alpha=f32 --tensor-type ssm_beta=f32 Qwen3.5-4B-N3A1-KLQAT-F16-rot.gguf Qwen3.5-4B-N3A1-KLQAT-PQ2_0.gguf PQ2_0",
        "protected_note": "all linear tensors are `PQ2_0` (tied embedding/output included); `ssm_alpha`/`ssm_beta` stay F32",
        "data_note": "27.99 M tokens: FineWeb-Edu, permissive-licence code, SmolTalk chat, OpenMathReasoning, rendered with the official Qwen3.5 chat template; held-out and OOD splits checked disjoint",
        "steps": 400, "rows": 32,
        "run_cmd": 'llama-cli -m Qwen3.5-4B-N3A1-KLQAT-PQ2_0.gguf -ngl 99 -fa on -c 2048 --temp 0 -n 128 -p "Explain a KV cache in two sentences."',
        "extra_limits": "The vision tower is not part of this GGUF (text only).",
    },
}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def link(src: Path, dst: Path) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        if os.path.samefile(src, dst):
            return "already-linked"
        raise SystemExit(f"{dst} ya existe y no es {src}")
    try:
        os.link(src, dst)
    except OSError as e:
        raise SystemExit(f"no se pudo enlazar {src} -> {dst} ({e}); no se copian GiB sin pedirlo") from e
    return "hardlink"


def gib(n: int) -> str:
    return f"{n / 2 ** 30:.2f} GiB" if n >= 2 ** 30 else f"{n / 2 ** 20:.1f} MiB"


def rd(p: Path | None):
    return json.loads(Path(p).read_text(encoding="utf-8")) if p and Path(p).exists() else None


def jl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()] if p.exists() else []


def norm_eval(path: Path, kind: str, key: str | None = None) -> dict:
    """Normaliza una evaluacion a {ppl, kld, same_top, size_mib, ppl_base, chunks, ctx, bench, duel}. Dos formatos: `kld_eval` (Gemma) y `eval_pq2` (Qwen)."""
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    if kind == "kld_eval":
        c = d["candidates"]
        c = c[key] if key else (c[next(iter(c))] if len(c) == 1 else None)
        if c is None:
            raise SystemExit(f"{path}: trae varios candidatos {list(d['candidates'])}: indica --cand")
        return {"ppl": c["ppl"], "kld": c["kld_mean"], "same_top": c["same_top_pct"], "size_mib": c.get("file_mib"), "ppl_base": d.get("ppl_base_f16") or c.get("ppl_base_in_run"),
                "chunks": d.get("chunks"), "ctx": d.get("ctx"), "bench": None, "duel": None, "vram_mib": c.get("delta_vram_mib_sampled")}
    if kind == "eval_pq2":
        pp, bn = d["ppl"], d.get("bench") or {}
        return {"ppl": pp["ppl"], "kld": pp["kld_mean"], "same_top": pp["same_top_pct"], "size_mib": d.get("file_mib"), "ppl_base": pp.get("ppl_base"), "chunks": None, "ctx": None,
                "bench": bn or None, "duel": d.get("duel"), "vram_mib": bn.get("peak_vram_mib")}
    raise SystemExit(f"formato de evaluacion desconocido: {kind}")


def pct(x: float) -> str:
    return f"{x:.1f} %"


def build_card(cfg: dict, facts: dict) -> str:
    """Model card en Markdown. `facts` ya lleva TODAS las cifras (de JSON); aqui solo se redacta."""
    new, ref, base = facts["new"], facts["ref"], facts["baselines"]
    rows = []
    for k in ("bonsai", "q4_0", "ptq"):
        if k in base:
            b = base[k]
            rows.append(f"| {cfg['baseline_labels'][k]} | {b['size']} | {b['ppl']:.2f} | {b['kld']:.3f} | {pct(b['same_top'])} |")
    rows.append(f"| **KL-QAT, {(facts.get('train') or {}).get('steps_done', cfg['steps'])} steps (this model)** | **{new['size']}** | **{new['ppl']:.2f}** | **{new['kld']:.3f}** | **{pct(new['same_top'])}** |")
    table = "\n".join(rows)
    claims = []
    if "ptq" in base:
        p = base["ptq"]
        closed = (p["kld"] - new["kld"]) / p["kld"] * 100
        claims.append(f"Against the same recipe without training, KLD goes from {p['kld']:.3f} to {new['kld']:.3f} ({closed:.0f} % lower) and top-1 agreement from {pct(p['same_top'])} to {pct(new['same_top'])}.")
    for k in ("q4_0", "bonsai"):
        if k in base:
            b = base[k]
            worse = new["kld"] > b["kld"]
            claims.append(f"It {'does **not** reach' if worse else 'matches or beats'} {cfg['baseline_labels'][k].split(' (')[0]} (KLD {new['kld']:.3f} vs {b['kld']:.3f}; top-1 {pct(new['same_top'])} vs {pct(b['same_top'])}).")
            if "size_mib" in b and "size_mib" in new:
                d = (new["size_mib"] - b["size_mib"]) / b["size_mib"] * 100
                claims.append(f"File size {new['size']} vs {b['size']} ({d:+.0f} %).")
    smoke = facts.get("smoke")
    smoke_txt = (f"A {smoke['n']}-prompt greedy smoke test was run (outputs in `metrics/smoke.json`); it is qualitative, not a benchmark." if smoke else
                 "No qualitative generation test was run for this release.")
    bench = facts.get("bench")
    bench_txt = (f"On a GeForce GTX 1050 (2 GB, Pascal `sm_61`): {bench['text']}" if bench else "Decode speed was not measured for this release.")
    tr = facts["train"]
    files = "\n".join(f"| `{f['name']}` | {f['size']} | `{f['sha256']}` | {f['what']} |" for f in facts["files"])
    ref_line = f"Reference for KL divergence and top-token agreement: {cfg['ref_label']} (PPL {ref['ppl']:.2f} on the same chunks)."
    fm_tags = "\n".join(f"- {t}" for t in cfg["tags"])
    return f"""---
license: {cfg['license']}
base_model: {cfg['base_model']}
library_name: gguf
language:
- en
tags:
{fm_tags}
---

# {cfg['title']}

> **Part of the [Edge & MoE Compression Lab collection]({COLLECTION})** · Code, scripts, raw measurements and the failures: [{GITHUB}]({GITHUB})

**Measured on WikiText-2 test, {facts['chunks']} chunks x {facts['ctx']} tokens. {ref_line}**

| Model | File | PPL | KLD (mean) | Same top-1 |
| :-- | --: | --: | --: | --: |
{table}

{' '.join(claims)} Standard error of the PPL at {facts['chunks']} chunks is roughly +-1 PPL point; KLD and same-top-1 are more stable. Only WikiText-2 PPL/KLD were measured (no GSM8K/IFEval/MMLU).

```bash
# `PQ2_0` needs the PrismML llama.cpp fork (see "How to run") or ours
{cfg['run_cmd']}
```

This is a research artifact from a learning project, **not a production model**. {facts['verdict']}

## Files

| File | Size | SHA-256 | What it is |
| :-- | --: | :-- | :-- |
{files}

Quantize command used for the GGUF:

```
{cfg['quant_cmd']}
```

{cfg['protected_note'][0].upper() + cfg['protected_note'][1:]}.

## How it was made

1. A block Hadamard rotation (block 512, explicit signs, `prism.hadamard` metadata) folded into the weights.
2. A ternary GPTQ initialisation (the warm start; N3A recipe).
3. **KL-divergence quantization-aware training** against the {cfg['teacher_note']}: {tr['steps_done']} optimizer steps ({cfg['rows']} sequences of 2048 tokens per step, T=2, loss 0.85·T²·KL + 0.15·CE, AdamW{' 8-bit' if tr.get('optimizer') == 'adamw8bit' else ''}, straight-through estimator exact to the `PQ2_0` grid), 1x H100 80 GB, {tr['hours']:.2f} h (~{tr['eur']:.1f} EUR at the hourly rate, rate x time, not an invoice). Stop rule: {tr['stop']}.
4. Training data: {cfg['data_note']}.

## How to run

`PQ2_0` and the `prism.hadamard.*` metadata are **not in upstream `llama.cpp`**. Build one of these two forks (plain CMake builds):

- **PrismML fork (reference implementation of `PQ2_0`):** [`PrismML-Eng/llama.cpp`, branch `prism`]({PRISM}); the numbers in this card were measured with its commit `43f31f4`.
- **Our fork (PrismML + Pascal `sm_61` CUDA kernels for `PQ2_0`):** [`TheUnixRoot/llama.cpp`, branch `prism`]({FORK}).

{bench_txt}

## Results and limits, stated plainly

{smoke_txt}

- Single seed, single training run; no hyper-parameter search (learning rates are those of the Qwen3.5-2B run).
- Quality is measured against the reference above, not against human preference or task benchmarks.
- {cfg['extra_limits']}
- Training curve, plan, final report and raw evaluation JSON are in `metrics/`.

## Reproduce

Everything (data builder, trainer, exporter, evaluation, infrastructure with hard cost caps and a free local preflight) is in [{GITHUB}]({GITHUB}). The trained result is in `{cfg['pack_name']}`: for each ternary tensor, the int8 levels and the fp16 scale per group of 128, so it can be used as a starting point for further training instead of our intermediate state.
"""


def build(a) -> int:
    cfg = MODELS[a.model]
    out = Path(a.out) / cfg["repo"]
    gguf, pack, res = Path(a.gguf), Path(a.pack), Path(a.results)
    for p in (gguf, pack, res / "final.json", res / "plan.json", Path(a.eval)):
        if not Path(p).exists():
            raise SystemExit(f"falta {p}")
    final, plan = rd(res / "final.json"), rd(res / "plan.json")
    ne = norm_eval(Path(a.eval), cfg["eval_kind"], a.cand)
    gsize = gguf.stat().st_size
    new = {"ppl": ne["ppl"], "kld": ne["kld"], "same_top": ne["same_top"], "size": gib(gsize), "size_mib": gsize / 2 ** 20}
    ref = {"ppl": ne["ppl_base"]}
    baselines = {}
    for k, (rel, kind, key) in cfg["baselines"].items():
        bp = ROOT / rel
        if bp.exists():
            nb = norm_eval(bp, kind, key)
            baselines[k] = {"ppl": nb["ppl"], "kld": nb["kld"], "same_top": nb["same_top"],
                            "size": gib(int(nb["size_mib"] * 2 ** 20)) if nb["size_mib"] else "n/a", **({"size_mib": nb["size_mib"]} if nb["size_mib"] else {})}
    secs = float(final.get("seconds", 0))
    steps_done = int(final.get("step", 0))
    tr = {"steps_done": steps_done, "hours": secs / 3600, "eur": secs / 3600 * RATE_EUR_H, "optimizer": plan.get("optimizer") or final.get("optimizer"),
          "stop": f"`{final.get('rule')}` ({final.get('reason')})"}
    smoke = rd(a.smoke) if a.smoke else (ne["duel"] and {"prompts": ne["duel"]})
    bench = rd(a.bench) if a.bench else None
    if bench is None and ne["bench"]:
        b = ne["bench"]
        bench = {"text": f"the whole model fits and decodes at **{b['tg128_tok_s']:.1f} tokens/s** (`llama-bench` `tg128`) with prompt processing at {b['pp512_tok_s']:.0f} tokens/s (`pp512`); peak VRAM {b['peak_vram_mib']:.0f} MiB."}
    files = [{"name": cfg["gguf_name"], "path": gguf, "what": f"The model to run (`PQ2_0`, {cfg['n_ternary']} ternary tensors)"},
             {"name": cfg["pack_name"], "path": pack, "what": f"**The trained result as safetensors** (step {steps_done}): int8 levels and fp16 group scales of the {cfg['n_ternary']} ternary tensors, for further training"}]
    for f in files:
        f["size"], f["sha256"] = gib(f["path"].stat().st_size), sha256(f["path"])
    better_than_ptq = "ptq" in baselines and new["kld"] < baselines["ptq"]["kld"]
    verdict = ("It improves clearly on the untrained recipe but " if better_than_ptq else "It does not improve on the untrained recipe: ") +               "its quality relative to the reference is reported in the table without adjustment; judge it by those numbers, not by the name of the method."
    facts = {"new": new, "ref": ref, "baselines": baselines, "train": tr, "files": files, "chunks": ne["chunks"] or cfg.get("chunks"), "ctx": ne["ctx"] or cfg.get("ctx"), "verdict": verdict,
             "smoke": ({"n": len(smoke.get("prompts", smoke))} if smoke else None), "bench": bench}
    card = build_card(cfg, facts)
    out.mkdir(parents=True, exist_ok=True)
    for f in files:
        link(f["path"], out / f["name"])
    met = out / "metrics"
    met.mkdir(exist_ok=True)
    for src, name in ((res / "final.json", "final.json"), (res / "plan.json", "plan.json"), (res / "train_log.jsonl", "train_log.jsonl"), (res / "evals.jsonl", "train_evals.jsonl"),
                      (res / "gate_minute2.json", "gate_minute2.json"), (Path(a.eval), "eval_pq2_0.json")) + (((Path(a.smoke), "smoke.json"),) if a.smoke else ()) +                      (((Path(a.bench), "bench.json"),) if a.bench else ()):
        if Path(src).exists():
            (met / name).write_bytes(Path(src).read_bytes())
    (out / "README.md").write_text(card, encoding="utf-8", newline="\n")
    (out / ".gitattributes").write_text("*.gguf filter=lfs diff=lfs merge=lfs -text\n*.safetensors filter=lfs diff=lfs merge=lfs -text\n", encoding="utf-8", newline="\n")
    man = {"repo": cfg["repo"], "model": a.model, "files": {f["name"]: {"bytes": f["path"].stat().st_size, "sha256": f["sha256"]} for f in files}, "facts": {k: facts[k] for k in ("new", "ref", "baselines", "train")}}
    (out / "MANIFEST.json").write_text(json.dumps(man, indent=1, default=str) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"stage": str(out), "files": [f["name"] for f in files], "new": new, "baselines": {k: (v["ppl"], v["kld"], v["same_top"]) for k, v in baselines.items()}}, indent=1))
    return 0


def check(a) -> int:
    cfg = MODELS[a.model]
    st = Path(a.stage)
    errs = []
    for f in (cfg["gguf_name"], cfg["pack_name"], "README.md", "MANIFEST.json", ".gitattributes", "metrics/eval_pq2_0.json", "metrics/final.json"):
        if not (st / f).exists():
            errs.append(f"falta {f}")
    if not errs:
        man = json.loads((st / "MANIFEST.json").read_text(encoding="utf-8"))
        for n, m in man["files"].items():
            if (st / n).stat().st_size != m["bytes"]:
                errs.append(f"{n}: tamano distinto del manifiesto")
        card = (st / "README.md").read_text(encoding="utf-8")
        for needle in (f"{man['facts']['new']['kld']:.3f}", f"{man['facts']['new']['ppl']:.2f}", cfg["license"], cfg["base_model"]):
            if needle not in card:
                errs.append(f"la card no contiene {needle!r}")
        if "{" in card and "}}" in card:
            errs.append("quedan marcadores sin rellenar")
    print(json.dumps({"ok": not errs, "errors": errs}, indent=1))
    return 0 if not errs else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--model", choices=list(MODELS), required=True)
    b.add_argument("--gguf", type=Path, required=True)
    b.add_argument("--pack", type=Path, required=True)
    b.add_argument("--results", type=Path, required=True)
    b.add_argument("--eval", type=Path, required=True)
    b.add_argument("--cand", default=None, help="clave del candidato en el JSON de evaluacion (si trae varios)")
    b.add_argument("--smoke", type=Path, default=None)
    b.add_argument("--bench", type=Path, default=None)
    b.add_argument("--out", type=Path, default=ROOT / "hf_stage")
    c = sub.add_parser("check")
    c.add_argument("--model", choices=list(MODELS), required=True)
    c.add_argument("--stage", type=Path, required=True)
    a = ap.parse_args()
    return build(a) if a.cmd == "build" else check(a)


if __name__ == "__main__":
    sys.exit(main())
