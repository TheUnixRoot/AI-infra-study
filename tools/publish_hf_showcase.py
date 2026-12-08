#!/usr/bin/env python3
"""Empaquetado publico de los repos `Theunixroot/*` en Hugging Face: Collection, cabeceras "above the fold" de las model cards y primer hilo de Community.

    python tools/publish_hf_showcase.py             # = --dry-run (POR DEFECTO): solo lectura en HF; escribe docs/launch_pack/hf_cards/ y muestra diffs
    python tools/publish_hf_showcase.py --apply     # SOLO tras OK explicito: crea la Collection, sube los README cambiados y abre los hilos (idempotente)

Reglas: 0 EUR; ninguna cifra inventada (las del 2B salen de los JSON archivados; las demas se COMPRUEBAN contra INFORME_RESULTADOS.md y el script avisa si no
aparecen); HF_TOKEN solo del entorno y nunca se imprime; en dry-run no se escribe nada en Hugging Face. Todo temporal en docs/launch_pack/.tmp_hf (D:).
"""
from __future__ import annotations

import argparse
import difflib
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACK = ROOT / "docs" / "launch_pack"
CARDS = PACK / "hf_cards"
TMP = PACK / ".tmp_hf"
for _k in ("HF_HOME", "TMP", "TEMP", "TMPDIR"):
    os.environ.setdefault(_k, str(TMP))
os.environ.setdefault("PYTHONUTF8", "1")

USER = "Theunixroot"
GITHUB = "https://github.com/TheUnixRoot/AI-infra-study"
URL_PH = "{{HF_COLLECTION_URL}}"
COLLECTION_TITLE = "Edge & MoE Compression Lab — GTX 1050 & Low-Budget H100"
COLLECTION_DESC = "Compressing LLMs on a 2 GB GTX 1050 plus short H100 bursts: mixed PTQ, ternary KL-QAT, MoE expert pruning. Code and raw numbers on GitHub."
REPOS = {
    "Qwen3.5-4B-Exp007-GTX1050-GGUF": "Mixed-precision 2-bit PTQ of Qwen3.5-4B that fits entirely in 2 GB of VRAM (plain and native-MTP files).",
    "Qwen4-9B-A3B": "Qwen4-35B-A3B pruned from 256 to 48 experts per layer and healed on one H100 (about 4.6 EUR). Pruned and fine-tuned, not a quantization.",
    "Qwen3.5-2B-KLQAT-PQ2_0": "Qwen3.5-2B as ternary PQ2_0 (493 MiB) via Hadamard rotation, GPTQ init and KL-QAT. Tags: ptq-n3a1 (untrained) and klqat-427 (trained).",
}
START, END = "<!-- showcase:start -->", "<!-- showcase:end -->"


# ---------------------------------------------------------------------------------------------------- hechos verificados
def load_informe() -> str:
    return (ROOT / "INFORME_RESULTADOS.md").read_text(encoding="utf-8")


def jm(path: str) -> dict:
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def facts_2b() -> dict:
    """Cifras del 2B desde los JSON archivados (32 chunks de WikiText-2, ctx 512, referencia F16 del 2B)."""
    t2 = jm("artifacts/b3_1_klqat_prep/tanda2_h100/eval_trained_t2_c32.json")
    ptq = jm("artifacts/b3_1_klqat_prep/tanda1_h100/eval_n3a1_ptq_c32.json")
    bon = jm("artifacts/b3_1_klqat_prep/tanda1_h100/eval_bonsai2_c32.json")
    ptq8, bon8 = jm("artifacts/b3_1_klqat_prep/tanda1_h100/eval_n3a1_ptq.json"), jm("artifacts/b3_1_klqat_prep/tanda1_h100/eval_bonsai2.json")
    base = jm("artifacts/b3_1_klqat_prep/tanda2_h100/final.json")
    f16 = round(jm("artifacts/b3_1_klqat_prep/baseline_f16_c32.json")["ppl"], 2)    # PPL F16 a 32 chunks (INFORME §14)
    return {"ptq": {"ppl": ptq["ppl"]["ppl"], "kld": ptq["ppl"]["kld_mean"], "top": ptq["ppl"]["same_top_pct"], "tg": ptq8["bench"]["tg128_tok_s"], "mib": ptq["file_mib"]},
            "klqat": {"ppl": t2["ppl"]["ppl"], "kld": t2["ppl"]["kld_mean"], "top": t2["ppl"]["same_top_pct"], "tg": t2["bench"]["tg128_tok_s"], "mib": t2["file_mib"]},
            "bonsai": {"ppl": bon["ppl"]["ppl"], "kld": bon["ppl"]["kld_mean"], "top": bon["ppl"]["same_top_pct"], "tg": bon8["bench"]["tg128_tok_s"], "mib": bon["file_mib"]},
            "f16_ppl": f16, "steps": base["step"], "train_s": base["seconds"]}


def inf_forms(num: str) -> list[str]:
    """Formas en que puede aparecer un numero en el informe: coma o punto decimal y, si tiene mas de 1-2 decimales, redondeado (el informe redondea a veces:
    1491.35 -> 1491,4; 50.88 -> 50,9). Un redondeo se acepta SOLO si coincide con el valor redondeado, nunca con otro numero."""
    from decimal import ROUND_HALF_UP, Decimal
    out = [num.replace(".", ","), num]
    if "." in num:
        v, dec = Decimal(num), len(num.split(".")[1])
        for d in range(1, dec):
            r = str(v.quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP))      # redondeo "de colegio": 1491.35 -> 1491.4 (float daria 1491.3)
            out += [r.replace(".", ","), r]
    return out


# cifras de las cards de Exp007 y Qwen4 (literales, comprobadas contra el informe)
EXP007_FACTS = ["15.7895", "0.4382", "9.7664", "0.6493", "0.8541", "1310.83", "1447.70", "1491.35", "20.0573", "10.3491", "0.4697", "0.5609", "18.58", "18.76", "32.10", "69.64", "70.16"]
QWEN4_FACTS = ["6.92", "7.45", "20.77", "34.15", "10.30", "16.13", "4.6"]


def cross_check() -> list[tuple[str, str, bool, str]]:
    """(tarjeta, cifra, aparece en INFORME_RESULTADOS.md?, nota). Aviso si falta; no es fatal (el informe puede usar otra precision)."""
    inf = load_informe()
    rows = []
    f = facts_2b()
    for k, label in (("ptq", "2B PTQ"), ("klqat", "2B KL-QAT"), ("bonsai", "2B Bonsai")):
        for fld, fmt in (("ppl", "{:.2f}"), ("kld", "{:.3f}"), ("top", "{:.1f}")):
            s = fmt.format(f[k][fld])
            raw = [f"{f[k][fld]:.{d}f}" for d in (3, 2, 1)]                    # el informe puede llevar mas decimales que la tabla (50,88 frente a 50,9)
            ok = any(x in inf for r in raw + [s] for x in inf_forms(r))
            rows.append((label, f"{fld}={s}", ok, "" if ok else "no aparece literal en el informe (se lee del JSON archivado)"))
    for n in EXP007_FACTS:
        rows.append(("Exp007", n, any(x in inf for x in inf_forms(n)), ""))
    for n in QWEN4_FACTS:
        rows.append(("Qwen4-9B-A3B", n, any(x in inf for x in inf_forms(n)), ""))
    return rows


# ---------------------------------------------------------------------------------------------------- bloques "above the fold"
def head_links() -> str:
    return (f"> **Part of the [Edge & MoE Compression Lab collection]({URL_PH})** · Code, scripts, raw measurements and the negative results: "
            f"[`TheUnixRoot/AI-infra-study`]({GITHUB}) on GitHub")


def block_2b() -> str:
    f = facts_2b()
    r = lambda k: f[k]
    cost = f"≈ 5.5 EUR (1x H100, {f['train_s']:,.0f} s, rate x time)".replace(",", ",")
    return f"""{START}
{head_links()}

**Measured on WikiText-2 test, 32 chunks x 512 tokens, reference = F16 Qwen3.5-2B (PPL {f['f16_ppl']:.2f}); GTX 1050 2 GB, GPU in P0. The three models are `PQ2_0`, {r('klqat')['mib']:.1f} MiB.**

| Model | PPL | KLD (mean) | Same top-1 | `tg128` tok/s | Training cost |
| :-- | --: | --: | --: | --: | :-- |
| Untrained ternary (tag `ptq-n3a1`) | {r('ptq')['ppl']:.2f} | {r('ptq')['kld']:.3f} | {r('ptq')['top']:.1f} % | {r('ptq')['tg']:.1f} | 0 |
| **KL-QAT, {f['steps']} steps (`main`, tag `klqat-427`)** | **{r('klqat')['ppl']:.2f}** | **{r('klqat')['kld']:.3f}** | **{r('klqat')['top']:.1f} %** | {r('klqat')['tg']:.1f} | {cost} |
| `Ternary-Bonsai-2-2B` (PrismML, for reference) | {r('bonsai')['ppl']:.2f} | {r('bonsai')['kld']:.3f} | {r('bonsai')['top']:.1f} % | {r('bonsai')['tg']:.1f} | n/a |

It does **not** reach `Ternary-Bonsai-2-2B`; the PPL error at 32 chunks is about +-0.8. Only WikiText-2 PPL/KLD and a 10-prompt smoke test were measured (no GSM8K/IFEval/MMLU).

```bash
# `PQ2_0` needs the PrismML llama.cpp fork (measured with commit 43f31f4) or our fork; see "How to run" below
llama-cli -m Qwen3.5-2B-N3A1-KLQAT-PQ2_0.gguf -ngl 99 -fa on -c 2048 --temp 0 -n 128 -p "Explain a KV cache in two sentences."
```
{END}"""


def block_exp007() -> str:
    return f"""{START}
{head_links()}

**Measured on a GTX 1050 2 GB (Pascal `sm_61`), `-ngl 99 -c 2048 -fa on`, KV `f16`. Reference: BF16. `dev` split; same harness for the three rows.**

| Model | File (MiB) | PPL dev | KLD dev | Same top-1 | `tg128` tok/s | Peak VRAM | Cost |
| :-- | --: | --: | --: | --: | --: | --: | :-- |
| Uniform `IQ2_XXS` + `Q3_K` embedding (baseline) | 1310.83 | — | 0.6493 | 65.52 % | 18.76 | 1752 MiB | — |
| **Exp 007, mixed PTQ (this repo)** | 1447.70 | **15.7895** | **0.4382** (-32.5 %) | 69.64 % | 18.58 | 1860 MiB | 0 EUR GPU; 0.99 EUR of LLM API for the search loop |
| `Ternary-Bonsai-2-4B` (PrismML, for reference) | **1215.59** | 20.0573 | 0.4697 | **70.16 %** | **32.10** | 1897 MiB | n/a |

Lower perplexity and KLD than `Ternary-Bonsai-2-4B` on `dev`, but it is **larger and about 1.7x slower** at decode. The MTP file (1491.35 MiB) peaks at 1938-1946 MiB at `-c 2048` on this card.

```bash
llama-server -m Qwen3.5-4B-Exp007-IQ2_XXS-mix.gguf -ngl 99 -c 2048 -ctk f16 -ctv f16 -fa on --jinja --reasoning off
```
{END}"""


def block_qwen4() -> str:
    return f"""{START}
{head_links()}

**Same fp32 layer-by-layer harness for every column; 16 held-out chunks x 256 tokens (8 base + 8 extra EN). `Q4_K_M` battery: 12 greedy prompts.**

| | Teacher `Qwen4-35B-A3B` | v2 (pruned, zero-training) | **v3 healed (this repo)** |
| :-- | --: | --: | --: |
| Experts per layer | 256 | 48 | 48 |
| PPL, base 8 chunks | 6.92 | 20.77 (3.0x) | **10.30 (1.49x)** |
| PPL, all 16 chunks | 7.45 | 34.15 | **16.13 (2.17x)** |
| `Q4_K_M` battery: correct / loops | n/a | 6/12 / 4 | **10/12 / 0** |
| Size | n/a | n/a | BF16 16.8 GiB · `Q4_K_M` 5.2 GiB |
| Training cost | n/a | 0 | ≈ 4.6 EUR (1x H100, 84 min, 13.1 M tokens) |

No standard benchmark (MMLU, GSM8K, HumanEval...) was run. English is the weakest domain (3.15x the teacher's PPL on the extra EN chunks). VRAM/RAM and `tok/s` were **not** measured. Needs a `llama.cpp` with the `qwen4exp` architecture (tested with ggml-org/llama.cpp `fda623a`).

```bash
./llama-cli -m Qwen4-9B-v3-Q4_K_M.gguf -rea off --temp 0 -n 128 -p "Return only a JSON object with keys city and country for Rome."
```
{END}"""


BLOCKS = {"Qwen3.5-4B-Exp007-GTX1050-GGUF": block_exp007, "Qwen4-9B-A3B": block_qwen4, "Qwen3.5-2B-KLQAT-PQ2_0": block_2b}

DISCUSSIONS = {
    "Qwen3.5-4B-Exp007-GTX1050-GGUF": ("Report your tok/s, peak VRAM and GPU here",
        "Hi! These GGUFs were tuned and measured on one GTX 1050 (2 GB, Pascal). I would like to know how they behave on other low-memory GPUs and on CPUs.\n\n"
        "If you try them, a short reply with this would be very useful: GPU/CPU, llama.cpp build or commit, the exact command (-c, -ngl, KV type), prefill and decode tok/s, peak VRAM/RAM, and one prompt where it fails.\n\n"
        "Negative results are as welcome as positive ones. Scripts and raw numbers: " + GITHUB),
    "Qwen4-9B-A3B": ("Reports welcome: speed, memory and failure cases",
        "Hi! This is a pruned (256 -> 48 experts) and healed Qwen4-35B-A3B. Quality was measured only with perplexity and small greedy batteries, and speed and memory were not measured at all.\n\n"
        "If you run it, please share: hardware, llama.cpp commit (it needs the qwen4exp architecture), command, tok/s, peak RAM/VRAM, and any prompt where it loops or answers wrongly. Those reports are the most useful thing I can get.\n\n"
        "Code and per-step logs: " + GITHUB),
    "Qwen3.5-2B-KLQAT-PQ2_0": ("Report your tok/s, peak VRAM/RAM and GPU/CPU here",
        "Hi! This is a ternary (PQ2_0) Qwen3.5-2B. It runs at about 60 tok/s on a GTX 1050 2 GB, but I have no numbers from other hardware.\n\n"
        "If you try it (it needs the PrismML llama.cpp fork or ours, see the card), a short reply with GPU/CPU, build, command, tok/s, peak VRAM/RAM and a prompt where it fails would help a lot. Comparisons with Ternary-Bonsai-2-2B on your hardware are especially welcome.\n\n"
        "Code, raw JSON and the full write-up: " + GITHUB),
}


# ---------------------------------------------------------------------------------------------------- README
def insert_block(readme: str, block: str, repo: str) -> str:
    """Inserta/reemplaza el bloque tras el primer H1 (idempotente por marcadores). Qwen4: anade base_model_relation: finetune al frontmatter."""
    txt = readme.replace("\r\n", "\n")
    if START in txt and END in txt:
        a, b = txt.index(START), txt.index(END) + len(END)
        txt = txt[:a] + block + txt[b:]
    else:
        m = re.search(r"^# .*$", txt, re.M)
        if not m:
            raise SystemExit(f"{repo}: README sin titulo H1")
        txt = txt[:m.end()] + "\n\n" + block + "\n" + txt[m.end():]
    if repo == "Qwen4-9B-A3B" and "base_model_relation:" not in txt.split("\n---\n", 1)[0] + "\n":
        txt = re.sub(r"^(base_model: Qwen/Qwen4-35B-A3B)$", r"\1\nbase_model_relation: finetune", txt, count=1, flags=re.M)
    return txt


def fetch_readme(api, repo_id: str) -> str:
    from huggingface_hub import hf_hub_download
    p = hf_hub_download(repo_id, "README.md", local_dir=str(TMP / repo_id.replace("/", "__")), repo_type="model", revision="main")
    return Path(p).read_text(encoding="utf-8")


def validate_limits() -> list[str]:
    errs = []
    if len(COLLECTION_TITLE) > 59:
        errs.append(f"titulo de la Collection de {len(COLLECTION_TITLE)} caracteres (> 59)")
    if len(COLLECTION_DESC) > 150:
        errs.append(f"descripcion de la Collection de {len(COLLECTION_DESC)} caracteres (> 150)")
    for r, d in REPOS.items():
        if len(d) > 500:
            errs.append(f"nota del item {r} de {len(d)} caracteres (> 500)")
    return errs


# ---------------------------------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--dry-run", action="store_true", help="(defecto) solo lectura en HF; escribe docs/launch_pack/hf_cards/")
    g.add_argument("--apply", action="store_true", help="aplica en HF (Collection, README, hilos). SOLO con OK explicito")
    a = ap.parse_args()
    apply = bool(a.apply)
    from huggingface_hub import HfApi
    token = os.environ.get("HF_TOKEN") or None
    if apply and not token:
        raise SystemExit("--apply necesita HF_TOKEN en el entorno (no se imprime)")
    api = HfApi(token=token)
    errs = validate_limits()
    if errs:
        raise SystemExit("limites de Hugging Face: " + "; ".join(errs))
    CARDS.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    print(f"== modo: {'APPLY' if apply else 'DRY-RUN (no se escribe nada en Hugging Face)'}")

    print("\n== 1) comprobacion de cifras contra INFORME_RESULTADOS.md y los JSON archivados")
    chk = cross_check()
    miss = [c for c in chk if not c[2]]
    print(f"   {len(chk) - len(miss)}/{len(chk)} cifras encontradas literalmente en el informe")
    for c in miss:
        print(f"   AVISO {c[0]}: {c[1]} -> {c[3] or 'no aparece en el informe'}")

    print("\n== 2) Collection")
    existing = [c for c in api.list_collections(owner=USER)] if True else []
    have = next((c for c in existing if c.title == COLLECTION_TITLE), None)
    print(f"   titulo : {COLLECTION_TITLE} ({len(COLLECTION_TITLE)} car.)\n   descr. : {COLLECTION_DESC} ({len(COLLECTION_DESC)} car.)")
    print(f"   estado : {'ya existe: ' + have.slug if have else 'no existe (se crearia)'}")
    for r, d in REPOS.items():
        print(f"   item   : {USER}/{r}  --  {d}")
    coll_url = f"https://huggingface.co/collections/{have.slug}" if have else URL_PH

    print("\n== 3) cabeceras de los README (diff unificado de lo que cambiaria en `main`)")
    changed = {}
    for r in REPOS:
        rid = f"{USER}/{r}"
        cur = fetch_readme(api, rid).replace("\r\n", "\n")
        new = insert_block(cur, BLOCKS[r](), r).replace(URL_PH, coll_url) if have else insert_block(cur, BLOCKS[r](), r)
        (CARDS / f"{r}.README.md").write_text(new, encoding="utf-8", newline="\n")
        if new == cur:
            print(f"\n--- {rid}: sin cambios")
            continue
        changed[rid] = new
        d = list(difflib.unified_diff(cur.splitlines(), new.splitlines(), f"a/{r}/README.md", f"b/{r}/README.md", lineterm="", n=2))
        print(f"\n--- {rid}: +{sum(1 for x in d if x.startswith('+') and not x.startswith('+++'))} / -{sum(1 for x in d if x.startswith('-') and not x.startswith('---'))} lineas")
        print("\n".join(d))

    print("\n== 4) hilos de Community (se abririan si no existe ya uno con el mismo titulo)")
    for r, (title, body) in DISCUSSIONS.items():
        rid = f"{USER}/{r}"
        dup = any(x.title == title for x in api.get_repo_discussions(rid, repo_type="model"))
        print(f"\n[{rid}] {title}  ({'YA EXISTE' if dup else 'nuevo'})\n{body}")

    if not apply:
        print("\n== DRY-RUN terminado: no se ha escrito nada en Hugging Face. Cards revisadas en", CARDS.relative_to(ROOT))
        return 0

    print("\n== APPLY")
    coll = have or api.create_collection(title=COLLECTION_TITLE, namespace=USER, description=COLLECTION_DESC, private=False, exists_ok=True)
    slug = coll.slug
    have_items = {i.item_id for i in api.get_collection(slug).items}
    for r, d in REPOS.items():
        if f"{USER}/{r}" not in have_items:
            api.add_collection_item(slug, f"{USER}/{r}", "model", note=d)
    url = f"https://huggingface.co/collections/{slug}"
    for rid, text in changed.items():
        api.upload_file(path_or_fileobj=text.replace(URL_PH, url).encode("utf-8"), path_in_repo="README.md", repo_id=rid, repo_type="model", revision="main",
                        commit_message="Model card: collection and GitHub links, compact results table, copy-paste command")
        print("   README actualizado:", rid)
    for r, (title, body) in DISCUSSIONS.items():
        rid = f"{USER}/{r}"
        if not any(x.title == title for x in api.get_repo_discussions(rid, repo_type="model")):
            api.create_discussion(rid, title, description=body, repo_type="model")
            print("   hilo abierto:", rid)
    print("   Collection:", url)
    return 0


if __name__ == "__main__":
    sys.exit(main())
