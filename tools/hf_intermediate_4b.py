#!/usr/bin/env python3
"""Publica la version INTERMEDIA (sin entrenar) del Qwen3.5-4B como revision `ptq-n3a1` del repo, igual que se hizo con el 2B (rama `pre-training` desde el commit inicial + etiqueta),
y deja en `main` una nota que la enlaza. 0 EUR. Lee HF_TOKEN del entorno (nunca se imprime).

    python tools/hf_intermediate_4b.py [--dry-run]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = "Theunixroot/Qwen3.5-4B-KLQAT-PQ2_0"
B1 = ROOT / "b3_1_hadamard_bonsai"
S_ROT = B1 / "models" / "qwen35_4b_n3a1_stage" / "S_rot.gguf"
PTQ = B1 / ".tmp" / "ptq4b" / "qwen3.5-4b-N3A1-gptq-PQ2_0.gguf"
EVAL = ROOT / "artifacts" / "b3_1_qwen35_4b_n3a1" / "eval_n3a1_4b_ptq_c32.json"
REGEN_PPL = (32.7303, 1.24259)                    # medida del fichero regenerado el 2026-12-09 (llama-perplexity, 32 chunks, ctx 512)


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(16 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def gib(n: int) -> str:
    return f"{n / 2 ** 30:.2f} GiB"


def card(ev: dict, sh_ptq: str, sh_srot: str) -> str:
    p, b = ev["ppl"], ev.get("bench", {})
    return f"""---
license: apache-2.0
base_model: Qwen/Qwen3.5-4B
base_model_relation: quantized
library_name: gguf
pipeline_tag: text-generation
language:
- en
tags:
- gguf
- ternary
- quantization
- hadamard
- gptq
- llama.cpp
- qwen3.5
---

# Qwen3.5-4B · ternary `PQ2_0`, post-training only (revision `ptq-n3a1`)

> **INTERMEDIATE VERSION - NOT TRAINED.** This revision holds the model **before** any quantization-aware training. It is published for comparison and reproducibility only. The trained model is on `main` of this repository.

`Qwen/Qwen3.5-4B` with a block Hadamard rotation (block 512, explicit signs, `prism.hadamard` v2) folded into the weights and a ternary GPTQ ("N3A-1", Hessian-based, no gradient training) to `PQ2_0` (ternary {{-1,0,+1}}, one fp16 scale per 128 weights, 2.125 bpw, {ev['file_mib']:.1f} MiB). It is the starting point and baseline of the KL-QAT run on `main` (PPL 32.73 -> 16.53 on the same chunks).

## Files

| File | Size | SHA-256 | What it is |
| :-- | --: | :-- | :-- |
| `qwen3.5-4b-N3A1-gptq-PQ2_0.gguf` | {ev['file_mib']:.1f} MiB | `{sh_ptq}` | The untrained PTQ model to run |
| `S_rot.gguf` | {gib(S_ROT.stat().st_size)} | `{sh_srot}` | Rotated F16 GGUF whose ternary tensors hold `{{-d, 0, +d}}`; the source of the `PQ2_0` file and the student initialisation of the KL-QAT run |
| `metrics/eval_ptq_n3a1_c32.json` | - | - | Raw measurement (32 chunks) |

## Results (WikiText-2 test, 32 chunks x 512 tokens; reference `Qwen3.5-4B` Q8_0, PPL {p['ppl_base']:.2f})

| | PPL | KLD (mean) | Same top-1 token |
| :-- | --: | --: | --: |
| **This model (untrained)** | **{p['ppl']:.2f}** (+-{p['ppl_unc']:.2f}) | **{p['kld_mean']:.3f}** | **{p['same_top_pct']:.1f} %** |

Speed on a GeForce GTX 1050 (2 GB): {b.get('tg128_tok_s', float('nan')):.1f} tok/s (`llama-bench` `tg128`). Untrained ternary quantization of a 4B model loses most of the quality (KLD about 1.4); the trained model on `main` recovers a good part of it but still trails `Ternary-Bonsai-2-4B`.

**Provenance note (2026-12-09):** the `PQ2_0` file in this revision was **regenerated** from `S_rot.gguf` with the same `llama-quantize` command, because the originally measured file was deleted in a disk cleanup. Its PPL on the same 32 chunks is {REGEN_PPL[0]:.4f} +- {REGEN_PPL[1]:.5f}, equal to the original measurement ({p['ppl']:.6f} +- {p['ppl_unc']:.6f}); the KLD and top-1 figures above are those of the original measurement (the Q8_0 reference logits were deleted, so they were not re-measured).

## How to run

`PQ2_0` and `prism.hadamard.*` are not in upstream `llama.cpp`. Use [`PrismML-Eng/llama.cpp`, branch `prism`](https://github.com/PrismML-Eng/llama.cpp/tree/prism) (measured with commit `{ev.get('prism_rev', '43f31f4')}`) or [our fork `TheUnixRoot/llama.cpp`, branch `prism`](https://github.com/TheUnixRoot/llama.cpp/tree/prism).

```
llama-cli -m qwen3.5-4b-N3A1-gptq-PQ2_0.gguf -ngl 99 -fa on -c 2048
```

Code and write-up: [`TheUnixRoot/AI-infra-study`](https://github.com/TheUnixRoot/AI-infra-study) (`b3_1_hadamard_bonsai/`). License: Apache-2.0, inherited from [`Qwen/Qwen3.5-4B`](https://huggingface.co/Qwen/Qwen3.5-4B).
"""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download
    ev = json.loads(EVAL.read_text(encoding="utf-8"))
    if abs(PTQ.stat().st_size / 2 ** 20 - ev["file_mib"]) > 0.1:
        raise SystemExit("el PTQ regenerado no tiene el tamano del medido")
    sh_ptq, sh_srot = sha256(PTQ), sha256(S_ROT)
    text = card(ev, sh_ptq, sh_srot)
    if a.dry_run:
        print(text[:1500])
        return 0
    api = HfApi()
    if api.whoami()["name"] != "Theunixroot":
        raise SystemExit("el token no es de Theunixroot")
    first = api.list_repo_commits(REPO)[-1].commit_id
    if "pre-training" not in [b.name for b in api.list_repo_refs(REPO).branches]:
        api.create_branch(REPO, branch="pre-training", revision=first)
    ops = [CommitOperationAdd("README.md", text.encode("utf-8")), CommitOperationAdd("qwen3.5-4b-N3A1-gptq-PQ2_0.gguf", str(PTQ)), CommitOperationAdd("S_rot.gguf", str(S_ROT)),
           CommitOperationAdd("metrics/eval_ptq_n3a1_c32.json", str(EVAL))]
    c1 = api.create_commit(REPO, ops, commit_message="PTQ-only model (N3A-1, no training): PQ2_0, S_rot, metrics, card", revision="pre-training")
    api.create_tag(REPO, tag="ptq-n3a1", revision=c1.oid, tag_message=f"Qwen3.5-4B N3A-1 PTQ (pre-training, NOT trained): PPL {ev['ppl']['ppl']:.2f} / KLD {ev['ppl']['kld_mean']:.3f} (32 chunks)", exist_ok=True)
    print("tag ptq-n3a1 ->", c1.oid[:10], flush=True)
    main_readme = Path(hf_hub_download(REPO, "README.md", revision="main")).read_text(encoding="utf-8")
    if "ptq-n3a1" not in main_readme:
        old = "| Untrained ternary (same recipe, PTQ only) |"
        if old not in main_readme:
            raise SystemExit("no encuentro la fila del PTQ en el README de main")
        main_readme = main_readme.replace(old, "| Untrained ternary (same recipe, PTQ only; intermediate revision `ptq-n3a1`) |")
        note = ("\n> **Intermediate, untrained version:** the model before any training (the \"Untrained ternary\" row) is available as revision `ptq-n3a1` of this repository "
                "(`S_rot.gguf` + the PTQ `PQ2_0` file). It is **not trained**; it is published only for comparison and reproducibility.\n")
        main_readme = main_readme.replace("\n```bash\n", note + "\n```bash\n", 1)
        api.create_commit(REPO, [CommitOperationAdd("README.md", main_readme.encode("utf-8"))], commit_message="Card: link the untrained intermediate revision ptq-n3a1", revision="main")
        print("main README actualizado", flush=True)
    print("INTERMEDIATE_DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
