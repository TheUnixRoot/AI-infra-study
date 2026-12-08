#!/usr/bin/env python3
"""Validacion del estudiante KL-QAT sobre el Gemma 4 E2B REAL (Fase B, 0 EUR, solo CPU, RAM acotada). No entrena nada.

  python validate_student_real.py --teacher models/gemma-4-E2B-it-qat.F16.gguf --student models/gemma-4-E2B-it-qat.F16-N3A15.gguf \\
      --tokenizer .tmp/gemma_tok/tokenizer.json --text ../b3_1_hadamard_bonsai/data/wikitext-2-raw/wiki.test.raw --chunks 4 --out artifacts/b3_2_student_real_validation.json

Comprueba, con los pesos reales (no el GGUF sintetico de los tests):
  1. el estudiante se construye desde el warm start N3A-1.5 con los 205 lineales, los signos (anchos reales 1536/2048/4096/6144/12288) y el bloque leidos de la cabecera;
  2. idempotencia: STE(latente) == latente en todos los tensores (el warm start ya esta sobre {-d,0,+d}); error relativo maximo;
  3. forward completo del estudiante (base rotada, des-rotado por tensor) frente al profesor F16 en PyTorch sobre los mismos tokens: PPL de ambos y KL(t||s) / KL(s||t),
     para compararlas con la medicion de llama.cpp del mismo PTQ (PPL 71,09 con F16 38,28; KLD 1,106: `artifacts/b3_2_results.json`). NO se espera coincidencia exacta
     (otros trozos y otra longitud de contexto): se espera el mismo orden de magnitud y PPL(estudiante) >> PPL(profesor).
Los latentes van en fp16 (`latent_dtype=float16`, exacto para un warm start ya ternario, mitad de RAM): solo validacion; el entrenador usa fp32.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")           # la GTX 1050 (2 GB) no cabe: solo CPU
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import gemma4_klqat_train as T  # noqa: E402
from gemma4_ref import Gemma4Ref  # noqa: E402
from gemma4_student import Gemma4Student, hidden_states_fn, read_block, read_signs  # noqa: E402


def rss_gib() -> float | None:
    try:
        import psutil
        return psutil.Process().memory_info().rss / 2 ** 30
    except Exception:  # noqa: BLE001
        return None


def tokens_from_text(tok_json: Path, text_path: Path, n_chunks: int, ctx: int) -> torch.Tensor:
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(tok_json))
    text = text_path.read_text(encoding="utf-8", errors="replace")
    ids = tok.encode(text[:2_000_000], add_special_tokens=False).ids
    bos = 2
    rows = []
    for i in range(n_chunks):
        seg = ids[i * (ctx - 1):(i + 1) * (ctx - 1)]
        if len(seg) < ctx - 1:
            break
        rows.append([bos] + seg)
    return torch.tensor(rows, dtype=torch.long)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--teacher", type=Path, required=True)
    ap.add_argument("--student", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--text", type=Path, required=True)
    ap.add_argument("--chunks", type=int, default=4)
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=6)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    t0 = time.time()
    rec: dict = {"teacher": a.teacher.name, "student": a.student.name, "device": "cpu", "latent_dtype": "float16 (validacion; el entrenador usa fp32)"}
    ids = tokens_from_text(a.tokenizer, a.text, a.chunks, a.ctx)
    rec["chunks"], rec["ctx"] = int(ids.shape[0]), int(ids.shape[1])
    teacher = Gemma4Ref(a.teacher, "cpu")
    signs, block = read_signs(a.student), read_block(a.student)
    rec["sign_widths"], rec["block"] = sorted(signs), block
    st = Gemma4Student(a.teacher, T.LazyRot(a.student), signs, "cpu", grid="fp16", block=block, quant=True, latent_dtype=torch.float16)
    rec["linears"] = len(st.latents)
    rec["rss_gib_after_build"] = rss_gib()
    rec["warm_start"] = T.warm_start_stats(st)
    print("construido:", {k: rec[k] for k in ("linears", "sign_widths", "block", "rss_gib_after_build")}, "idempotencia:", rec["warm_start"], flush=True)
    Wt = T.head_w(teacher)
    Ws = st.head_weight()
    cap = st.softcap
    rec["same_head_weight"] = bool(torch.equal(Wt, Ws))
    tot = {"t": {"nll": 0.0, "n": 0}, "s": {"nll": 0.0, "n": 0}, "kl_t_s": 0.0, "kl_s_t": 0.0}
    per = []
    with torch.no_grad():
        for r in range(ids.shape[0]):
            x, y = ids[r:r + 1, :-1], ids[r:r + 1, 1:]
            ht = hidden_states_fn(teacher, x)[0]
            hs = st.hidden_states(x)[0]
            e = T.eval_terms(hs, Ws, ht, Wt, y[0], 128, cap)                  # nll del estudiante, KL en las dos direcciones
            e_t = T.eval_terms(ht, Wt, ht, Wt, y[0], 128, cap)                # nll del profesor (KL consigo mismo = 0)
            tot["s"]["nll"] += e["nll"]
            tot["t"]["nll"] += e_t["nll"]
            tot["s"]["n"] += e["n"]
            tot["t"]["n"] += e_t["n"]
            tot["kl_t_s"] += e["kl_t_s"]
            tot["kl_s_t"] += e["kl_s_t"]
            per.append({"chunk": r, "student_ppl": float(np.exp(e["nll"] / e["n"])), "teacher_ppl": float(np.exp(e_t["nll"] / e_t["n"])), "kl_t_s": e["kl_t_s"] / e["n"],
                        "cos_last_hidden": float(torch.nn.functional.cosine_similarity(hs, ht, dim=-1).mean())})
            print("chunk", per[-1], f"{time.time() - t0:.0f}s", flush=True)
    n = tot["s"]["n"]
    rec["per_chunk"] = per
    rec["teacher_ppl"] = float(np.exp(tot["t"]["nll"] / tot["t"]["n"]))
    rec["student_ppl"] = float(np.exp(tot["s"]["nll"] / n))
    rec["kl_t_s"], rec["kl_s_t"] = tot["kl_t_s"] / n, tot["kl_s_t"] / n
    rec["tokens_scored"] = n
    rec["reference_llama_cpp"] = {"source": "artifacts/b3_2_results.json (N3A-1.5 PTQ, WikiText-2)", "f16_ppl": 38.28, "ptq_ppl": 71.09, "kld": 1.106}
    rec["seconds"] = round(time.time() - t0, 1)
    rec["rss_gib_end"] = rss_gib()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: rec[k] for k in ("teacher_ppl", "student_ppl", "kl_t_s", "kl_s_t", "tokens_scored", "seconds")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
