#!/usr/bin/env python3
"""Prepara y VERIFICA el directorio de entrada del KL-QAT de Gemma 4 E2B para `run.ps1 -Job klqat -Stage` (0 EUR, sin red, solo lectura de los GGUF).

    python b3_2_gemma4_edge/stage_gemma4.py [--teacher models/gemma-4-E2B-it-qat.F16.gguf] [--student models/gemma-4-E2B-it-qat.F16-N3A15.gguf]
                                            [--out models/gemma4_e2b_klqat_stage] [--no-sha]

Crea `<out>/T.gguf` (profesor F16 sin rotar) y `<out>/S_rot.gguf` (warm start N3A-1.5 rotado) como ENLACES DUROS (mismo volumen: 0 bytes extra en disco; si el volumen
no los admite, falla en vez de copiar 17 GiB) y escribe `<out>/stage_report.json` con `pass: true` SOLO si se cumple todo lo que el entrenador da por supuesto:

  1. ambos son `gemma4`, con las mismas hiperparametros de arquitectura (capas, n_embd, cabezas, ventana, KV compartido, PLE, softcap) y el mismo vocabulario;
  2. mismos nombres, formas y tipos de tensor; los 205 lineales del decoder estan en F16 en ambos;
  3. el warm start lleva base Hadamard explicita (`prism.hadamard.*`): bloque 512, anchos de signos {1536, 2048, 4096, 6144, 12288}, y la huella (sha256) de esa base;
  4. los demas tensores (protegidos y normas: 336) son IDENTICOS byte a byte entre profesor y warm start (el estudiante usa los del profesor: si no coincidieran, el
     estudiante entrenaria con otros embeddings/PLE que los del GGUF rotado que se exporta);
  5. la validacion sobre el E2B real (`artifacts/b3_2_student_real_validation.json`) existe y su idempotencia del warm start es exacta (STE(latente) == latente).
Los sha256 de ficheros enteros (17 GiB, unos minutos) se calculan salvo `--no-sha`; `run.ps1 -Stage` tambien comprueba tamanos en el bucket.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from gemma4_student import read_block, read_signs, signs_sha256  # noqa: E402
from gguf_io import is_gemma4_decoder_linear, kv_as_dict, read_gguf_header  # noqa: E402

ITEMSIZE = {0: 4, 1: 2, 30: 2}                          # F32, F16, BF16
ARCH_KEYS = ("gemma4.block_count", "gemma4.embedding_length", "gemma4.attention.head_count", "gemma4.attention.head_count_kv", "gemma4.feed_forward_length",
             "gemma4.attention.sliding_window_pattern", "gemma4.attention.sliding_window", "gemma4.attention.shared_kv_layers", "gemma4.attention.key_length",
             "gemma4.attention.key_length_swa", "gemma4.embedding_length_per_layer_input", "gemma4.final_logit_softcapping", "gemma4.rope.freq_base",
             "gemma4.rope.freq_base_swa", "gemma4.attention.layer_norm_rms_epsilon")
EXPECTED_WIDTHS = [1536, 2048, 4096, 6144, 12288]


def _plain(v):
    if isinstance(v, (bytes, bytearray)):
        return bytes(v).hex()
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    if isinstance(v, np.ndarray):
        return v.tolist()
    return v


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def tensor_bytes(path: Path, hdr: dict, t: dict, mm: np.memmap) -> bytes | memoryview:
    n = int(np.prod(t["dims"]))
    size = n * ITEMSIZE[int(t["type"])]
    off = hdr["data_start"] + int(t["offset"])
    return memoryview(mm[off:off + size])


def link_or_fail(src: Path, dst: Path) -> str:
    if dst.exists():
        if os.path.samefile(src, dst):
            return "already-linked"
        raise SystemExit(f"{dst} ya existe y no es el mismo fichero que {src}: bórralo a mano si quieres rehacerlo")
    try:
        os.link(src, dst)
    except OSError as e:
        raise SystemExit(f"no se pudo crear el enlace duro {dst} -> {src} ({e}); no se copian 17 GiB sin pedirlo") from e
    return "hardlink"


def check(teacher: Path, student: Path, real_val: Path) -> tuple[dict, list[str]]:
    errs: list[str] = []
    th, sh = read_gguf_header(teacher), read_gguf_header(student)
    tk, sk = kv_as_dict(th), kv_as_dict(sh)
    rep: dict = {}
    # 1) arquitectura
    diff = {}
    for k in ARCH_KEYS:
        a, b = tk.get(k), sk.get(k)
        a, b = (_plain(a[1]) if isinstance(a, tuple) else _plain(a)), (_plain(b[1]) if isinstance(b, tuple) else _plain(b))
        if a != b:
            diff[k] = [a, b]
    if diff:
        errs.append(f"hiperparametros de arquitectura distintos: {diff}")
    rep["arch_keys_checked"] = len(ARCH_KEYS)
    # 2) tensores
    tt = {t["name"]: t for t in th["tensors"]}
    st = {t["name"]: t for t in sh["tensors"]}
    if set(tt) != set(st):
        errs.append(f"nombres de tensor distintos: solo en T {sorted(set(tt) - set(st))[:3]}, solo en S {sorted(set(st) - set(tt))[:3]}")
    dec = sorted(n for n in tt if is_gemma4_decoder_linear(n))
    rep["decoder_linears"] = len(dec)
    if len(dec) != 205:
        errs.append(f"se esperaban 205 lineales del decoder y hay {len(dec)}")
    for n in sorted(set(tt) & set(st)):
        if tt[n]["dims"] != st[n]["dims"] or int(tt[n]["type"]) != int(st[n]["type"]):
            errs.append(f"{n}: forma/tipo distintos (T {tt[n]['dims']}/{tt[n]['type']} vs S {st[n]['dims']}/{st[n]['type']})")
            break
    if any(int(tt[n]["type"]) != 1 or int(st[n]["type"]) != 1 for n in dec if n in st):
        errs.append("algun lineal del decoder no esta en F16 en T o en S")
    # 3) base Hadamard del warm start
    try:
        signs, block = read_signs(student), read_block(student)
        rep["hadamard"] = {"block": block, "sign_widths": sorted(signs), "signs_sha256": signs_sha256(signs, block)}
        if block != 512 or sorted(signs) != EXPECTED_WIDTHS:
            errs.append(f"base Hadamard inesperada: bloque {block}, anchos {sorted(signs)} (esperado 512 y {EXPECTED_WIDTHS})")
    except Exception as e:  # noqa: BLE001
        errs.append(f"el warm start no lleva base Hadamard explicita legible: {type(e).__name__}: {e}")
    # 4) tensores no entrenables identicos byte a byte
    other = sorted(n for n in tt if not is_gemma4_decoder_linear(n) and n in st)
    mt, ms = np.memmap(teacher, mode="r", dtype=np.uint8), np.memmap(student, mode="r", dtype=np.uint8)
    bad, nbytes = [], 0
    for n in other:
        a, b = tensor_bytes(teacher, th, tt[n], mt), tensor_bytes(student, sh, st[n], ms)
        nbytes += len(a)
        if hashlib.sha256(a).digest() != hashlib.sha256(b).digest():
            bad.append(n)
    del mt, ms
    rep["untouched_tensors"] = {"n": len(other), "gib": round(nbytes / 2 ** 30, 3), "differing": bad[:5]}
    if bad:
        errs.append(f"{len(bad)} tensores no entrenables difieren entre profesor y warm start, p. ej. {bad[:3]}")
    # 5) validacion sobre el modelo real
    if not real_val.exists():
        errs.append(f"falta {real_val.name}: el estudiante no esta validado sobre el E2B real")
    else:
        v = json.loads(real_val.read_text(encoding="utf-8"))
        ws = v.get("warm_start", {})
        rep["real_validation"] = {"file": real_val.name, "linears": v.get("linears"), "warm_start_max_rel_err": ws.get("max_rel_err"), "kl_t_s": v.get("kl_t_s"),
                                  "kl_s_t": v.get("kl_s_t"), "tokens_scored": v.get("tokens_scored")}
        if v.get("linears") != 205 or ws.get("max_rel_err") != 0.0:
            errs.append(f"la validacion real no muestra 205 lineales con idempotencia exacta: {rep['real_validation']}")
    return rep, errs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--teacher", type=Path, default=HERE / "models" / "gemma-4-E2B-it-qat.F16.gguf")
    ap.add_argument("--student", type=Path, default=HERE / "models" / "gemma-4-E2B-it-qat.F16-N3A15.gguf")
    ap.add_argument("--out", type=Path, default=HERE / "models" / "gemma4_e2b_klqat_stage")
    ap.add_argument("--real-validation", type=Path, default=HERE / "artifacts" / "b3_2_student_real_validation.json")
    ap.add_argument("--no-sha", action="store_true", help="no calcula el sha256 de los ficheros enteros")
    a = ap.parse_args()
    for p in (a.teacher, a.student):
        if not p.exists():
            print(f"falta {p}")
            return 2
    rep, errs = check(a.teacher, a.student, a.real_validation)
    a.out.mkdir(parents=True, exist_ok=True)
    rep["links"] = {"T.gguf": link_or_fail(a.teacher, a.out / "T.gguf"), "S_rot.gguf": link_or_fail(a.student, a.out / "S_rot.gguf")}
    rep["files"] = {"T.gguf": {"bytes": a.teacher.stat().st_size, "source": a.teacher.name}, "S_rot.gguf": {"bytes": a.student.stat().st_size, "source": a.student.name}}
    if not a.no_sha:
        for name, p in (("T.gguf", a.teacher), ("S_rot.gguf", a.student)):
            rep["files"][name]["sha256"] = sha256_file(p)
    rep["errors"] = errs
    rep["pass"] = not errs
    (a.out / "stage_report.json").write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: rep[k] for k in ("pass", "errors", "decoder_linears", "hadamard", "untouched_tensors", "links")}, indent=1))
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
