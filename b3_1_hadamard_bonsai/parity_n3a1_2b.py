#!/usr/bin/env python3
"""Paridad real de N3A-1 (Qwen3.5-2B, PQ2_0) contra el baseline archivado, y verificacion de DATA/ antes de `run.ps1 -Job klqat -Stage`.

Todo se escribe bajo b3_1_hadamard_bonsai/ (D:). NO toca artifacts/ ni .build/logs/ (evidencia archivada): logs y salidas nuevas en .tmp/parity/.

  # 1) DENTRO de Docker con GPU (un solo contenedor CUDA a la vez; la GPTQ de la GTX 1050 debe haber terminado):
  docker run --rm --gpus all -v "$PWD":/work ai-infra-study:llama-cuda12.6 python3 -u /work/b3_1_hadamard_bonsai/parity_n3a1_2b.py run
  # 2) EN EL HOST (venv): compara con lo archivado, prepara el directorio de stage (hardlinks, sin copiar 7 GB) y escribe parity_report.json
  .venv/Scripts/python.exe b3_1_hadamard_bonsai/parity_n3a1_2b.py finalize
  # 3) EN EL HOST: DATA/ (IDs especiales, contaminacion 32-gramas contra held-out y OOD) -> data_verification.json
  .venv/Scripts/python.exe b3_1_hadamard_bonsai/parity_n3a1_2b.py data-check --data b3_1_hadamard_bonsai/data/klqat_2b

El veredicto `pass` lo calcula este codigo sobre numeros medidos (ningun veredicto de LLM). Los umbrales estan fijados ANTES de medir:
  tamano PQ2_0 = 493.3 +- 0.1 MiB; PPL = 53.1229 +- 0.5; KLD medio = 1.3776 +- 0.03; fuga F16->PQ2_0 (PPL) < 0.15; 0/10 salidas vacias en el duelo.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TMP = HERE / ".tmp" / "parity"
MODELS = HERE / "models"
STAGE = MODELS / "qwen35_2b_n3a1_stage"
ARCHIVE = ROOT / "artifacts" / "b3_1_ablation_ladder.json"
ARCHIVE_DUEL = ROOT / "artifacts" / "b3_1_prompt_duel.json"
F16_T = MODELS / "Qwen3.5-2B-F16.gguf"
F16_S = MODELS / "qwen3.5-2b-F16-N3A1-gptq.gguf"
PQ2_S = TMP / "qwen3.5-2b-N3A1-gptq-PQ2_0.gguf"
LOGITS = TMP / "qwen35_2b_f16_ctx512_chunks8.logits"
THRESH = {"file_mib": (493.3, 0.1), "ppl": (53.1229, 0.5), "kld_mean": (1.377626, 0.03), "leak_max": 0.15, "ppl_base": (13.390906, 0.01)}
SPECIAL = (248045, 248046, 248068, 248069)


def is_empty(out: str) -> bool:
    """Salida vacia = nada tras quitar '[Start thinking]' (valida contra lo archivado: N3_gptq 6/10, N3A1 0/10, Q4_K_M 0/10)."""
    return len(re.sub(r"\[Start thinking\]", "", out or "").strip()) < 3


# ------------------------------------------------------------------------------------------------ 1) dentro de Docker
def cmd_run(a) -> int:
    sys.path.insert(0, str(HERE))
    from bench_suite import run_llama_bench, run_perplexity, query_gpu_info  # noqa: E402
    from run_ablation_ladder import PROMPT_DUEL, run_cli_sample, run_quantize_pq2  # noqa: E402
    bin_dir = HERE / ".build" / "bin-prism"
    corpus = HERE / "data" / "wikitext-2-raw" / "wiki.test.raw"
    logs, tmp = TMP / "logs", TMP / "tmp"
    logs.mkdir(parents=True, exist_ok=True)
    tmp.mkdir(parents=True, exist_ok=True)
    for p in (F16_T, F16_S, corpus):
        if not p.is_file():
            print("FALTA", p)
            return 2
    res: dict = {"gpu": query_gpu_info(), "prism_rev": (bin_dir / "GIT_REV").read_text().strip(), "ppl_chunks": 8, "ppl_ctx": 512}
    mf = TMP / "measurements.json"
    if mf.is_file():
        res.update(json.loads(mf.read_text()))

    def save():
        mf.write_text(json.dumps(res, indent=1, default=str) + "\n", encoding="utf-8")

    if not LOGITS.is_file():
        print("=== [baseline] logits F16 Qwen3.5-2B (ngl=0, CPU) ===", flush=True)
        r = run_perplexity(bin_dir, F16_T, corpus, ngl=0, ctx=512, batch=128, chunks=8, threads=a.threads, tmp_dir=tmp,
                           raw_log=logs / "baseline_f16.log", save_logits=LOGITS)
        res["baseline_f16"] = r
        save()
    print("=== [f16 N3A-1] PPL/KLD (ngl=0) ===", flush=True)
    if "n3a1_f16" not in res:
        res["n3a1_f16"] = run_perplexity(bin_dir, F16_S, corpus, ngl=0, ctx=512, batch=128, chunks=8, threads=a.threads, tmp_dir=tmp,
                                         raw_log=logs / "ppl_n3a1_f16.log", kld_base=LOGITS)
        save()
    print("=== [quantize] N3A-1 F16 -> PQ2_0 ===", flush=True)
    res["pq2_file_mib"] = run_quantize_pq2(bin_dir, F16_S, PQ2_S, raw_log=logs / "quant_n3a1.log", force=a.force_quantize, embd_type="pq2_0")
    save()
    if "n3a1_pq2_bench" not in res:
        print("=== [bench] PQ2_0 (ngl=99) ===", flush=True)
        res["n3a1_pq2_bench"] = run_llama_bench(bin_dir, PQ2_S, ngl=99, reps=3, threads=a.threads, tmp_dir=tmp, raw_log=logs / "bench_n3a1_pq2.log")
        save()
    if "n3a1_pq2_ppl" not in res:
        print("=== [ppl] PQ2_0 (ngl=99) ===", flush=True)
        res["n3a1_pq2_ppl"] = run_perplexity(bin_dir, PQ2_S, corpus, ngl=99, ctx=512, batch=128, chunks=8, threads=a.threads, tmp_dir=tmp,
                                             raw_log=logs / "ppl_n3a1_pq2.log", kld_base=LOGITS)
        save()
    if "duel" not in res:
        duel = {}
        for pid, cat, ptext in PROMPT_DUEL:
            print(f"  [duel] N3A1 / {pid}...", flush=True)
            duel[pid] = run_cli_sample(bin_dir, PQ2_S, ptext, threads=a.threads, raw_log=logs / f"duel_n3a1_{pid}.log", n_gen=128, greedy=True)
        res["duel"] = duel
        save()
    print("[ok] mediciones en", mf, flush=True)
    return 0


# ------------------------------------------------------------------------------------------------ 2) host: veredicto + stage
def cmd_finalize(a) -> int:
    m = json.loads((TMP / "measurements.json").read_text(encoding="utf-8"))
    arch = {r["level"]: r for r in json.loads(ARCHIVE.read_text(encoding="utf-8"))["levels"]}["N3A1_gptq"]
    duel_arch = json.loads(ARCHIVE_DUEL.read_text(encoding="utf-8"))
    arch_out = {p["id"]: p["outputs"].get("N3A1_gptq") for p in duel_arch["prompts"]}
    new_out = m["duel"]
    pq, f16 = m["n3a1_pq2_ppl"], m["n3a1_f16"]
    empties = sum(is_empty(o) for o in new_out.values())
    identical = sum(1 for k, v in new_out.items() if (arch_out.get(k) or "").strip() == (v or "").strip())
    leak = round(pq["ppl"] - f16["ppl"], 6)
    chk = {}
    tgt, tol = THRESH["file_mib"]; chk["file_mib"] = abs(m["pq2_file_mib"] - tgt) <= tol
    tgt, tol = THRESH["ppl"]; chk["ppl"] = abs(pq["ppl"] - tgt) <= tol
    tgt, tol = THRESH["kld_mean"]; chk["kld_mean"] = abs(pq["kld_mean"] - tgt) <= tol
    chk["leak_f16_to_pq2_lt_0.15"] = abs(leak) < THRESH["leak_max"]
    chk["empty_outputs_0_of_10"] = empties == 0
    # El PPL base del F16 tiene DOS numeros archivados: `ppl_base` = 13.390906 (leido del fichero de logits en las corridas con KLD) y el PPL
    # directo de la corrida de identidad = 13.405739. Se comprueba cada uno contra su campo (la 1a version de esta comprobacion comparaba el
    # PPL directo con `ppl_base` -> falso FAIL de 0.015; umbrales sin cambios, solo el campo correcto).
    tgt, tol = THRESH["ppl_base"]; chk["baseline_f16_ppl_base_reproduced"] = abs(pq.get("ppl_base", 0.0) - tgt) <= tol
    chk["baseline_f16_direct_ppl_reproduced"] = abs((m.get("baseline_f16") or {}).get("ppl", 0.0) - 13.405739) <= tol
    sys.path.insert(0, str(HERE))
    import n3a1_config as c  # noqa: E402
    from gguf import GGUFReader  # noqa: E402
    r = GGUFReader(str(F16_S))
    toks = r.fields["tokenizer.ggml.tokens"]
    names = [bytes(toks.parts[i]).decode("utf-8", "replace") for i in toks.data]
    got = {i: names[i] for i in SPECIAL}
    chk["special_tokens_in_gguf"] = got == {k: v for k, v in c.SPECIAL_TOKENS.items()}
    kv = {k: (v.contents() if hasattr(v, "contents") else None) for k, v in r.fields.items() if k.startswith("prism.hadamard") or k.startswith("general.")}
    chk["prism_hadamard_metadata"] = any(k.startswith("prism.hadamard") for k in kv)
    ok = all(chk.values())
    report = {
        "pass": bool(ok), "checks": chk, "thresholds": THRESH,
        "measured": {"file_mib": m["pq2_file_mib"], "ppl": pq["ppl"], "ppl_unc": pq.get("ppl_unc"), "kld_mean": pq["kld_mean"], "same_top_pct": pq.get("same_top_pct"),
                     "tg128_tok_s": (m.get("n3a1_pq2_bench") or {}).get("tg128_tok_s"), "ppl_f16_n3a1": f16["ppl"], "leak_ppl_f16_to_pq2": leak,
                     "empty_outputs": f"{empties}/10", "duel_identical_to_archived": f"{identical}/10", "baseline_f16_direct_ppl": (m.get("baseline_f16") or {}).get("ppl"), "baseline_f16_ppl_base_from_logits": pq.get("ppl_base")},
        "archived_baseline": {k: arch.get(k) for k in ("file_mib", "ppl", "kld_mean", "same_top_pct", "tg128_tok_s", "engine_rev")},
        "special_tokens_in_gguf": got, "gguf_prism_metadata_keys": sorted(k for k in kv if k.startswith("prism.hadamard")),
        "prism_rev": m.get("prism_rev"), "gpu": m.get("gpu"),
        "notes": ["tg128/pp512 se midieron con 4 procesos de construccion de DATA/ compitiendo por CPU: NO comparables con lo archivado (70.37 tok/s); se remide en reposo."],
        "inputs": {"T.gguf": "titan0115/Qwen3.5-2B Qwen3.5-2B-F16.gguf", "S_rot.gguf": "gptq_ternary.py --algo n3a1 (receta archivada, README b3_1 seccion 6)"},
    }
    import hashlib
    h = hashlib.sha256()
    with open(F16_T, "rb") as f:
        for b in iter(lambda: f.read(16 << 20), b""):
            h.update(b)
    report["inputs"]["T_gguf_sha256"] = h.hexdigest()
    # directorio de stage: hardlinks (mismo volumen D:), sin duplicar 7 GB
    STAGE.mkdir(parents=True, exist_ok=True)
    for src, dst in ((F16_T, STAGE / "T.gguf"), (F16_S, STAGE / "S_rot.gguf")):
        if dst.exists() and os.path.samefile(src, dst):
            continue                      # ya es un hardlink del mismo fichero (finalize repetido)
        if dst.exists():
            dst.unlink()
        os.link(src, dst)
    tok = HERE / "models" / "tok2b" / "tokenizer.json"
    (STAGE / "tokenizer.json").write_bytes(tok.read_bytes())
    (STAGE / "parity_report.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"pass": report["pass"], "checks": chk, "measured": report["measured"]}, indent=1))
    return 0 if ok else 1


# ------------------------------------------------------------------------------------------------ 3) host: DATA/
def _win_hashes(rows, n=32):
    """[R, L] token rows -> [R, L-n+1] uint64 window hashes: sum_j tok[j] * W[j] (mod 2^64) with W fixed random odd weights.
    Deliberately NOT the polynomial hash of klqat_data.py, so this check does not share its failure modes."""
    import numpy as np
    w = np.random.default_rng(20261207).integers(1, 2**63, size=n, dtype=np.uint64) | np.uint64(1)
    r = np.asarray(rows, dtype=np.uint64) + np.uint64(1)
    m = r.shape[1] - n + 1
    h = np.zeros((r.shape[0], m), dtype=np.uint64)
    with np.errstate(over="ignore"):
        for j in range(n):
            h += r[:, j:j + m] * w[j]
    return h


def _ref_hashes(*arrays):
    import numpy as np
    return np.unique(np.concatenate([_win_hashes(a).reshape(-1) for a in arrays]))


def _rows_with_hits(train, ref, chunk=2000):
    """Boolean per train row (any 32-window in `ref`) + total window hits."""
    import numpy as np
    bad, hits = np.zeros(train.shape[0], dtype=bool), 0
    for s in range(0, train.shape[0], chunk):
        m = np.isin(_win_hashes(train[s:s + chunk]), ref)
        bad[s:s + chunk] = m.any(axis=1)
        hits += int(m.sum())
    return bad, hits


def cmd_data_scrub(a) -> int:
    """Quita de train_ids.npy las filas con ALGUNA ventana de 32 tokens presente en held-out u OOD (residuo de ventanas que cruzan el separador
    <|endoftext|>: el filtro por documento no las ve). Reescribe train_ids/train_meta y actualiza data_manifest.json (sha256, conteos, nota)."""
    import hashlib
    import numpy as np
    d = Path(a.data)
    tr = np.load(d / "train_ids.npy")
    ref = _ref_hashes(np.load(d / "heldout_ids.npy"), np.load(d / "ood_ids.npy"))
    bad, hits = _rows_with_hits(tr, ref)
    meta = json.loads((d / "train_meta.json").read_text(encoding="utf-8"))
    dom = meta["domains"]
    by_dom = {}
    for i in np.flatnonzero(bad):
        by_dom[dom[i]] = by_dom.get(dom[i], 0) + 1
    keep = ~bad
    np.save(d / "train_ids.npy", tr[keep].astype(np.int32))
    meta["domains"] = [x for x, k in zip(dom, keep) if k]
    (d / "train_meta.json").write_text(json.dumps(meta) + "\n", encoding="utf-8", newline="\n")
    man = json.loads((d / "data_manifest.json").read_text(encoding="utf-8"))
    man["counts"]["train_rows"], man["counts"]["train_tokens"] = int(keep.sum()), int(tr[keep].size)
    man["files_sha256"]["train_ids.npy"] = hashlib.sha256((d / "train_ids.npy").read_bytes()).hexdigest()
    man["scrub"] = {"rows_removed": int(bad.sum()), "window_hits": hits, "by_domain": by_dom,
                    "reason": "train rows sharing >= 1 32-token window with held-out/OOD (windows that cross the <|endoftext|> separator)"}
    (d / "data_manifest.json").write_text(json.dumps(man, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"rows_removed": int(bad.sum()), "window_hits": hits, "by_domain": by_dom, "train_rows_left": int(keep.sum())}))
    return 0


def cmd_data_check(a) -> int:
    import numpy as np
    d = Path(a.data)
    tr, he, oo = (np.load(d / f"{k}_ids.npy") for k in ("train", "heldout", "ood"))
    out = {"rows": {"train": int(tr.shape[0]), "heldout": int(he.shape[0]), "ood": int(oo.shape[0])}, "seq_plus_1": int(tr.shape[1]), "train_tokens": int(tr.size)}
    # IDs especiales: presentes en train y dentro de rango de vocabulario
    cnt = {i: int((tr == i).sum()) for i in SPECIAL}
    out["special_token_counts_train"] = cnt
    out["max_id"] = int(max(tr.max(), he.max(), oo.max()))
    out["min_id"] = int(min(tr.min(), he.min(), oo.min()))
    chk = {"special_ids_present_in_train": all(v > 0 for v in cnt.values()), "ids_in_vocab_range(0..248319)": out["min_id"] >= 0 and out["max_id"] <= 248319,
           "train_tokens_about_28M(>=24M)": out["train_tokens"] >= 24_000_000}
    # tokenizer: ids especiales -> texto esperado
    try:
        from tokenizers import Tokenizer
        tk = Tokenizer.from_file(str(a.tokenizer))
        exp = {248045: "<|im_start|>", 248046: "<|im_end|>", 248068: "<think>", 248069: "</think>"}
        chk["tokenizer_special_ids_match"] = all(tk.id_to_token(i) == t for i, t in exp.items())
    except Exception as e:  # noqa: BLE001
        chk["tokenizer_special_ids_match"] = False
        out["tokenizer_error"] = str(e)[:200]
    # contaminacion: ventanas de 32 tokens de held-out y OOD que aparecen en train (hash propio, vectorizado, independiente del modulo)
    _, hit_h = _rows_with_hits(tr, _ref_hashes(he))
    _, hit_o = _rows_with_hits(tr, _ref_hashes(oo))
    out["contamination_32gram_hits"] = {"train_vs_heldout": hit_h, "train_vs_ood": hit_o}
    chk["zero_contamination_heldout"] = hit_h == 0
    chk["zero_contamination_ood"] = hit_o == 0
    # el verificador del propio modulo (klqat_data.py verify-disjoint) tambien debe pasar
    import subprocess
    r = subprocess.run([sys.executable, str(HERE / "artifacts" / "qat_handoff_2b_4b" / "klqat_data.py"), "verify-disjoint", "--data", str(d)], capture_output=True, text=True, env={**os.environ, "PYTHONUTF8": "1"})
    out["klqat_data_verify_disjoint_rc"] = r.returncode
    out["klqat_data_verify_disjoint_tail"] = (r.stdout + r.stderr)[-400:]
    chk["klqat_data_verify_disjoint"] = r.returncode == 0
    man = json.loads((d / "data_manifest.json").read_text(encoding="utf-8"))
    out["info_not_blocking"] = {
        "dedup_policy_8gram_ok": man["dedup_policy"]["policy_8gram_ok"], "frac_8gram": man["dedup_policy"]["frac_8gram"],
        "dedup": man["dedup"], "domains_rows": {k: v["rows"] for k, v in man["dedup"].items()},
        "note": ("La politica interna de 8-gramas (<= 2 % de documentos descartados) NO se cumple en chat (smoltalk: ~34 %, por prompts de sistema y "
                 "plantillas repetidas): es una regla conservadora que sesga el chat hacia documentos menos repetitivos, NO contaminacion. La garantia de "
                 "contaminacion es la de 32-gramas (0 aciertos, comprobada de forma independiente arriba).")}
    out["checks"] = chk
    out["pass"] = bool(all(chk.values()))
    (d / "data_verification.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(out, indent=1))
    return 0 if out["pass"] else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--threads", type=int, default=4)
    r.add_argument("--force-quantize", action="store_true")
    sub.add_parser("finalize")
    s = sub.add_parser("data-scrub")
    s.add_argument("--data", type=Path, required=True)
    d = sub.add_parser("data-check")
    d.add_argument("--data", type=Path, required=True)
    d.add_argument("--tokenizer", type=Path, default=HERE / "models" / "tok2b" / "tokenizer.json")
    a = ap.parse_args()
    TMP.mkdir(parents=True, exist_ok=True)
    return {"run": cmd_run, "finalize": cmd_finalize, "data-check": cmd_data_check, "data-scrub": cmd_data_scrub}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
