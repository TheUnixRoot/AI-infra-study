#!/usr/bin/env python3
"""Prepara, audita, publica y VERIFICA contra el Hub las carpetas de `hf_stage/` (Qwen3.5-4B y Gemma 4 E2B KL-QAT). 0 EUR de GPU.

    python tools/hf_publish.py prep    --model qwen4b|gemma4     # training_state/ + README de estado + ajustes de la model card + MANIFEST completo
    python tools/hf_publish.py audit   --model ...               # higiene: sin rutas locales ni credenciales (texto + cabeceras de los binarios)
    python tools/hf_publish.py publish --model ...               # crea el repo PUBLICO y sube la carpeta (HF_TOKEN del entorno, nunca se imprime)
    python tools/hf_publish.py verify  --model ...               # tamano + SHA-256 (LFS) / git-blob (texto) de CADA fichero local contra el remoto

La carpeta del Hub es la carpeta local tal cual: la raiz lleva el GGUF listo para llama.cpp, la model card y `metrics/`; `training_state/` lleva el pack
entrenado (niveles ternarios + escalas) y los logs. El estado completo de entrenamiento (latentes fp32 + Adam) NO existe: ver training_state/README.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
USER = "Theunixroot"

MODELS = {
    "qwen4b": {
        "stage": ROOT / "hf_stage" / "Qwen3.5-4B-KLQAT-PQ2_0", "repo": f"{USER}/Qwen3.5-4B-KLQAT-PQ2_0",
        "res": ROOT / "infra/scaleway-train/results/klqat4b", "klqat": "klqat",
        "pack": "Qwen3.5-4B-N3A1-KLQAT-pack.safetensors", "gguf": "Qwen3.5-4B-N3A1-KLQAT-PQ2_0.gguf",
        "export_report": ROOT / "artifacts/b3_1_qwen35_4b_n3a1/export_report_klqat4b.json",
        "logs": ["audit.json", "gate0.json", "estimate_4b.json", "env_freeze.txt", "sweep_summary.json"],
        "n_q": 201, "n_other": 225, "step": 400, "sample": "blk.0.attn_gate.weight",
        "lost_gib": "22.6", "lost_state": "state_full_step400.ptstate",
    },
    "gemma4": {
        "stage": ROOT / "hf_stage" / "Gemma-4-E2B-KLQAT-PQ2_0", "repo": f"{USER}/Gemma-4-E2B-KLQAT-PQ2_0",
        "res": ROOT / "infra/scaleway-train/results/klqatgemma4", "klqat": "klqat",
        "pack": "gemma-4-E2B-it-KLQAT-pack.safetensors", "gguf": "gemma-4-E2B-it-KLQAT-PQ2_0.gguf",
        "export_report": ROOT / "b3_2_gemma4_edge/artifacts/export_report_gemma4_e2b_klqat.json",
        "logs": ["gate0.json", "estimate_e2b.json", "env_freeze.txt"],
        "n_q": 205, "n_other": 0, "step": 300, "sample": "blk.0.attn_k.weight",
        "lost_gib": "21", "lost_state": "state_full_step300.ptstate",
    },
}
MARK0, MARK1 = "<!-- training-state:start -->", "<!-- training-state:end -->"
BANNER = ("> **Experimental Research Artifact:** Public ternary (`PQ2_0`, 2.125 bits/weight) KL-QAT quantization of Gemma 4 E2B for reproducible edge-quantization research. "
          "Not recommended for production chat (some prompts drift off-topic); for general use, prefer Google's official `Q4_0` checkpoint.")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(8 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def git_blob_sha1(p: Path) -> str:
    data = p.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def files_in(stage: Path) -> list[Path]:
    return sorted(p for p in stage.rglob("*") if p.is_file() and ".cache" not in p.relative_to(stage).parts)


# ------------------------------------------------------------------------------------------------------------------------------ prep
def state_readme(cfg: dict, model: str) -> str:
    pack, sample = cfg["pack"], cfg["sample"]
    other = (f"\n  plus {cfg['n_other']} tensors in fp32 (norms, `ssm_*`, ...): the continuous parameters the trainer also updated.\n" if cfg["n_other"] else
             "\n  Nothing else is in the pack: the other 336 tensors of the model are **identical to the original checkpoint** and are not trained.\n")
    if model == "qwen4b":
        reexport = (f"python tools/qwen_export_lowmem.py --pack {pack} --template-gguf S_rot.gguf --out Qwen3.5-4B-KLQAT-F16-rot.gguf --report export_report.json\n"
                    "llama-quantize --output-tensor-type pq2_0 --token-embedding-type pq2_0 --tensor-type ssm_alpha=f32 --tensor-type ssm_beta=f32 Qwen3.5-4B-KLQAT-F16-rot.gguf out.gguf PQ2_0")
        template = ("`S_rot.gguf` is the rotated N3A-1 warm start (Hadamard-512 + ternary GPTQ) that the trainer starts from; it is rebuilt by the scripts of the repository below "
                    "(`b3_1_hadamard_bonsai/`).")
        cont = ("`python b3_1_hadamard_bonsai/artifacts/qat_handoff_2b_4b/klqat_train.py train --teacher-gguf T.gguf --student-gguf Qwen3.5-4B-KLQAT-F16-rot.gguf --data DATA --out OUT`\n"
                "   (`T.gguf` is the F16 conversion of `Qwen/Qwen3.5-4B`.)")
    else:
        reexport = (f"python b3_2_gemma4_edge/gemma4_export.py --pack {pack} --original gemma-4-E2B-it-qat.F16.gguf --out Gemma-4-E2B-KLQAT-F16-rot.gguf --seed 42 --report export_report.json\n"
                    "python b3_2_gemma4_edge/pq2_guard.py quantize -i Gemma-4-E2B-KLQAT-F16-rot.gguf -o out.gguf")
        template = ("`gemma-4-E2B-it-qat.F16.gguf` is the F16 conversion of Google's QAT checkpoint "
                    "(community conversion `prithivMLmods/gemma-4-E2B-it-qat-GGUF`); `--seed 42` is the seed of the Hadamard sign pattern used for the warm start.")
        cont = ("`python b3_2_gemma4_edge/gemma4_klqat_train.py train --teacher-gguf gemma-4-E2B-it-qat.F16.gguf --student-gguf Gemma-4-E2B-KLQAT-F16-rot.gguf --data DATA --out OUT`")
    return f"""# training_state

What is here, what is not, and how to use it. Everything below was produced by the code in
[https://github.com/TheUnixRoot/AI-infra-study](https://github.com/TheUnixRoot/AI-infra-study); the model card is `../README.md`.

## What is here

| Path | What it is |
| :-- | :-- |
| `{pack}` | **The trained result at step {cfg['step']}** (the exact weights that were exported to the GGUF). safetensors, metadata `step`, `grid`. |
| `logs/run.log` | Training log of the H100 run (steps, evaluations, checkpoints, final report). |
| `logs/export_report.json` | Export report with the zero-leak self-check of the `PQ2_0` export. |
| `logs/*` | Gate-0 report, environment freeze and the cost/throughput estimate of the run (and, for the 4B, the startup audit and the micro-batch sweep). |
| `../metrics/` | `plan.json` (hyper-parameters and schedule), `final.json`, `train_log.jsonl`, `train_evals.jsonl`, `eval_pq2_0.json`. |

### Format of the pack

- For each of the {cfg['n_q']} ternary linear tensors (names are the GGUF tensor names): `<name>.q` is **int8** with levels in {{-1, 0, +1}}, shape `[out, in]`, and
  `<name>.d` is **fp16**, one scale per group of 128 inputs, shape `[out, in/128]`.{other}
- The dequantized weight (in the Hadamard-512 rotated basis, exactly what `PQ2_0` stores) is `W = q * d` per group; every product is exactly representable in fp16.

```python
from safetensors import safe_open
import numpy as np

f = safe_open("{pack}", framework="np")
name = "{sample}"
q = f.get_tensor(name + ".q")            # int8   [out, in]
d = f.get_tensor(name + ".d")            # float16 [out, in // 128]
w = (q.astype(np.float32).reshape(q.shape[0], -1, 128) * d.astype(np.float32)[..., None]).reshape(q.shape)
print(w.shape, np.unique(q))             # modify q / d here and write a new pack with safetensors.numpy.save_file
```

## What is NOT here (read this before planning a continuation)

The full training state of the last step (fp32 latent weights, learned scales and the AdamW moments; `{cfg['lost_state']}`, ~{cfg['lost_gib']} GiB) was written on the H100
instance, but its upload to the object-storage bucket stopped at the S3 limit of 1000 parts (8 MiB chunks, only ~7.8 GiB arrived) and the instance destroyed itself afterwards. It
was **not recovered**. Consequences, stated plainly:

- A bit-continuous `--resume-from` (same latents, same Adam moments) is **not possible**.
- The pack keeps the final levels and scales, but not the sub-level information of the latents (how close each weight was to flipping level) nor the optimizer moments.

## Continuing from the result (warm restart, not bit-continuous)

1. Re-export the rotated F16 GGUF from the pack (byte-identical to the original exporter, tested; zero-leak self-check included). {template}
   ```
   {reexport}
   ```
2. Start KL-QAT again with that F16 as the student. The trainer takes the stored weights as latents and the group maximum as scale, so by construction the network at step 0
   is the trained network; Adam restarts from zero moments and the latents start exactly on the levels.
   {cont}
   This restart path was **not run end to end** by us; the export and the quantization steps are the tested ones.

## Licence

Apache-2.0, as the base model (see the model card front matter).
"""


def patch_card(cfg: dict, model: str, card: str) -> str:
    # front matter: relacion con el modelo base y tipo de pipeline
    if "base_model_relation:" not in card:
        card = re.sub(r"(base_model: [^\n]+\n)", r"\1base_model_relation: quantized\n", card, count=1)
    if "pipeline_tag:" not in card:
        card = card.replace("library_name: gguf\n", "library_name: gguf\npipeline_tag: text-generation\n", 1)
    pack = cfg["pack"]
    card = card.replace(f"`{pack}`", f"`training_state/{pack}`")
    # smoke
    if model == "qwen4b":
        card = card.replace("A 10-prompt greedy smoke test was run (outputs in `metrics/smoke.json`); it is qualitative, not a benchmark.",
                            "A 10-prompt greedy smoke test was run (10/10 outputs non-empty; the generations are inside `metrics/eval_pq2_0.json`); it is qualitative, not a benchmark.")
        extra_limits = ("- `Ternary-Bonsai-2-4B` still leads in quality (KLD 0.506 vs 0.807) while being ~11 % larger (1.19 vs 1.07 GiB): this model is a cheaper, openly reproducible recipe "
                        "(~8.5 EUR of H100 time, no paid data APIs), not a better model.\n")
    else:
        card = card.replace("A 10-prompt greedy smoke test was run (outputs in `metrics/smoke.json`); it is qualitative, not a benchmark.",
                            "A 10-prompt greedy smoke test was run (10/10 outputs non-empty; outputs in `metrics/smoke.json`); it is qualitative, not a benchmark. Some answers drift off-topic "
                            "(for example, a request for a quicksort was answered with a binary search), which is consistent with the top-1 agreement of 61 % in the table.")
        extra_limits = ("- Training stopped on the `plateau` rule at step 300 of 400. Google's official `Q4_0` is far better (KLD 0.059 vs 0.807): use it for anything real.\n"
                        "- The per-layer embeddings (PLE) and the token embedding stay in `Q6_K` and weigh ~2.1 GiB of the 2.62 GiB file, so the ternary part (205 decoder linears, ~0.45 GiB) "
                        "is a small share of the bytes and this file sits poorly on the size/quality frontier compared with models that have no PLE.\n")
    marker = "- Gemma 4 E2B keeps its multimodal/audio encoders out of this GGUF (text only)." if model == "gemma4" else "- The vision tower is not part of this GGUF (text only)."
    if marker in card:
        card = card.replace(marker, marker + "\n" + extra_limits.rstrip("\n"), 1)
    anat = ""
    if model == "gemma4":
        anat = ("### Anatomy\n\nHadamard rotation (block 512) + ternary GPTQ initialisation + KL-QAT with a straight-through estimator exact to the `PQ2_0` grid on the 205 decoder linears "
                "(`DECODER_LINEAR`). Protected in `Q6_K` (73 tensors, audited by `pq2_guard.py`): `token_embd` (1), `per_layer_token_embd` (1) and the per-layer projections (70); "
                "the 263 small tensors (norms and scalars) are F32 and one projection is F16. The audit found 0 leaked non-decoder `PQ2_0` tensors.\n\n")
    section = (f"{MARK0}\n## Continue training / inspect or modify the tensors\n\n{anat}"
               f"`training_state/` holds the trained result as a safetensors pack (`training_state/{pack}`: int8 ternary levels + fp16 group scales, step {cfg['step']}), the run log, "
               f"the export report and its README with the exact format, a loading snippet and a warm-restart recipe. "
               f"**The full optimizer/latent state of the last step does not exist** (its upload to the bucket was truncated by the S3 1000-part limit and the instance was destroyed), "
               f"so a bit-continuous `--resume-from` is not possible; `training_state/README.md` explains what is possible instead.\n{MARK1}\n\n")
    if MARK0 in card:
        card = re.sub(re.escape(MARK0) + ".*?" + re.escape(MARK1) + r"\n\n", lambda m: section, card, flags=re.S)
    else:
        card = card.replace("## Reproduce", section + "## Reproduce", 1)
    if model == "gemma4" and BANNER not in card:
        card = card.replace("\n# Gemma 4 E2B", "\n# Gemma 4 E2B", 1)
        card = re.sub(r"(\n# Gemma 4 E2B[^\n]*\n)", lambda m: m.group(1) + "\n" + BANNER + "\n", card, count=1)
    return card


def cmd_prep(a) -> int:
    cfg = MODELS[a.model]
    st = cfg["stage"]
    if not (st / "MANIFEST.json").exists():
        raise SystemExit(f"falta {st}/MANIFEST.json: ejecuta antes el `stage` del finalize correspondiente")
    ts = st / "training_state"
    logs = ts / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    root_pack = st / cfg["pack"]
    if root_pack.exists():
        dst = ts / cfg["pack"]
        if dst.exists():
            dst.unlink()
        os.replace(root_pack, dst)
    if not (ts / cfg["pack"]).exists():
        raise SystemExit("no encuentro el pack ni en la raiz ni en training_state/")
    res = cfg["res"] / cfg["klqat"]
    for n in cfg["logs"]:
        if (res / n).exists():
            shutil.copy2(res / n, logs / n)
    if (cfg["res"] / "run.log").exists():                  # el nombre del bucket de Scaleway no se publica
        txt = (cfg["res"] / "run.log").read_text(encoding="utf-8", errors="replace")
        (logs / "run.log").write_text(re.sub(r"aiinfra-[a-z0-9]+-[0-9a-f]{6,}", "<bucket>", txt), encoding="utf-8", newline="\n")
    shutil.copy2(cfg["export_report"], logs / "export_report.json")
    (ts / "README.md").write_text(state_readme(cfg, a.model), encoding="utf-8", newline="\n")
    card_p = st / "README.md"
    card_p.write_text(patch_card(cfg, a.model, card_p.read_text(encoding="utf-8")), encoding="utf-8", newline="\n")
    man = json.loads((st / "MANIFEST.json").read_text(encoding="utf-8"))
    man["files"] = {}
    for p in files_in(st):
        rel = p.relative_to(st).as_posix()
        if rel != "MANIFEST.json":
            man["files"][rel] = {"bytes": p.stat().st_size, "sha256": sha256(p)}
    man["training_state"] = {"full_resumable_state": False, "reason": f"{cfg['lost_state']} upload truncated by the S3 1000-part limit; not recovered"}
    (st / "MANIFEST.json").write_text(json.dumps(man, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"stage": str(st), "files": sorted(man["files"])}, indent=1))
    return 0


# ------------------------------------------------------------------------------------------------------------------------------ audit
PATTERNS = [(r"[A-Za-z]:\\\\?(Users|APPS|Windows|Program)", "ruta Windows"), (r"/(d|c)/(APPS|Users)", "ruta git-bash"), (r"juanp", "usuario local"),
            (r"hf_[A-Za-z0-9]{30,}", "token HF"), (r"SCW_(SECRET|ACCESS)", "variable Scaleway"), (r"AKIA[0-9A-Z]{12,}", "clave AWS"),
            (r"(?i)secret[_-]?key\s*[=:]\s*\S{8,}", "secret key"), (r"juan\.dominguez|applecoach", "email"), (r"aiinfra-[a-z0-9]+-[0-9a-f]{6,}", "nombre de bucket"),
            (r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", "uuid (id de proyecto/instancia)")]
BINARY = {".gguf", ".safetensors"}


def scan(data: bytes, where: str, out: list) -> None:
    txt = data.decode("utf-8", errors="ignore")
    for rx, what in PATTERNS:
        for m in re.finditer(rx, txt):
            out.append(f"{where}: {what}: {m.group(0)[:60]}")
            break


def cmd_audit(a) -> int:
    cfg = MODELS[a.model]
    st = cfg["stage"]
    bad: list[str] = []
    for p in files_in(st):
        rel = p.relative_to(st).as_posix()
        if p.suffix in BINARY:
            with p.open("rb") as f:
                head = f.read(16 << 20)                          # cabecera GGUF (metadatos y tokenizador) / cabecera JSON de safetensors
            scan(head, rel + " (cabecera 16 MiB)", bad)
        else:
            scan(p.read_bytes(), rel, bad)
    card = (st / "README.md").read_text(encoding="utf-8")
    fm = card.split("---")[1] if card.startswith("---") else ""
    need = {"license": r"license: apache-2\.0", "base_model": r"base_model: \S+", "base_model_relation": r"base_model_relation: quantized", "tags": r"tags:\n- "}
    for k, rx in need.items():
        if not re.search(rx, fm):
            bad.append(f"README front matter: falta/incorrecto `{k}`")
    if a.model == "gemma4" and "Experimental Research Artifact" not in "\n".join(card.splitlines()[:30]):
        bad.append("README: falta el aviso experimental al principio")
    if not (st / "training_state" / "README.md").exists():
        bad.append("falta training_state/README.md")
    rep = {"model": a.model, "files_scanned": len(files_in(st)), "findings": bad, "ok": not bad}
    print(json.dumps(rep, indent=1))
    return 0 if not bad else 1


# ------------------------------------------------------------------------------------------------------------------------------ publish / verify
def api():
    from huggingface_hub import HfApi
    return HfApi()                                                # el token lo lee del entorno (HF_TOKEN); no se imprime ni se guarda


def cmd_publish(a) -> int:
    cfg = MODELS[a.model]
    if cmd_audit(a) != 0:
        raise SystemExit("la auditoria de higiene NO esta limpia: no se publica")
    hf = api()
    me = hf.whoami()["name"]
    if me != USER:
        raise SystemExit(f"el token pertenece a otro usuario ({me}), no a {USER}")
    hf.create_repo(cfg["repo"], repo_type="model", private=False, exist_ok=True)
    print("repo publico:", f"https://huggingface.co/{cfg['repo']}", flush=True)
    hf.upload_folder(repo_id=cfg["repo"], repo_type="model", folder_path=str(cfg["stage"]), ignore_patterns=[".cache/**", "**/.cache/**"],
                     commit_message="Add KL-QAT PQ2_0 GGUF, trained pack (training_state/), metrics and model card")
    print("[ok] subida terminada; ejecuta `verify`")
    return 0


def cmd_verify(a) -> int:
    cfg = MODELS[a.model]
    st = cfg["stage"]
    hf = api()
    info = hf.model_info(cfg["repo"], files_metadata=True)
    remote = {s.rfilename: s for s in info.siblings}
    rows, bad = [], []
    for p in files_in(st):
        rel = p.relative_to(st).as_posix()
        size = p.stat().st_size
        s = remote.get(rel)
        if s is None:
            bad.append(f"{rel}: NO esta en remoto")
            continue
        if s.lfs is not None:
            loc = sha256(p)
            rem = s.lfs.sha256 if hasattr(s.lfs, "sha256") else s.lfs["sha256"]
            kind = "lfs-sha256"
        else:
            loc, rem, kind = git_blob_sha1(p), s.blob_id, "git-blob-sha1"
        ok = (s.size == size) and (loc == rem)
        rows.append({"file": rel, "bytes_local": size, "bytes_remote": s.size, "hash_kind": kind, "hash": loc, "match": ok})
        if not ok:
            bad.append(f"{rel}: local {size}/{loc[:12]} != remoto {s.size}/{str(rem)[:12]}")
    extra = sorted(set(remote) - {r["file"] for r in rows} - {".gitattributes"})
    rep = {"repo": cfg["repo"], "url": f"https://huggingface.co/{cfg['repo']}", "private": info.private, "sha": info.sha, "files": rows, "remote_only": extra, "ok": not bad and not info.private}
    out = ROOT / "artifacts" / f"hf_verify_{cfg['repo'].split('/')[1]}.json"
    out.write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"repo": rep["repo"], "private": info.private, "files": len(rows), "mismatches": bad, "remote_only": extra, "ok": rep["ok"], "report": out.relative_to(ROOT).as_posix()}, indent=1))
    return 0 if rep["ok"] else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["prep", "audit", "publish", "verify"])
    ap.add_argument("--model", choices=sorted(MODELS), required=True)
    a = ap.parse_args()
    return {"prep": cmd_prep, "audit": cmd_audit, "publish": cmd_publish, "verify": cmd_verify}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
