#!/usr/bin/env python3
"""exp-prelude (Prelude 9B base): pasos de Modal con la imagen oficial de llama.cpp.

    python3 infra/modal-train/b5_prelude.py --selftest   # offline (lo corre el preflight)
    python3 infra/modal-train/b5_prelude.py --probe      # S0 de pago, SIN pesos: binarios, conversor, librerias y paridad del tokenizador

La prueba previa existe por la leccion del rc=127 (LECCIONES_GPU_DE_PAGO.md): nada se descarga ni se mide hasta saber que cada
herramienta arranca en la imagen y que el tokenizador convertido da los mismos ids que HF.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import b4_ctl_4b as C  # noqa: E402  (lib_env, sh, sha256_file, WIKI_ZIP, WIKI_SHA256)

HF = "https://huggingface.co"
TOOLS = ["llama-perplexity", "llama-quantize", "llama-imatrix", "llama-tokenize"]
PY_MODULES = ["numpy", "torch", "transformers", "tokenizers", "gguf", "sentencepiece", "safetensors", "huggingface_hub"]


def parse_ids(text: str) -> list[int]:
    """Los enteros de la salida de `llama-tokenize --ids` (`[1, 2, 3]`), ignorando cualquier otro texto."""
    m = re.search(r"\[([0-9,\s-]*)\]", text)
    if not m:
        return []
    return [int(x) for x in re.findall(r"-?\d+", m.group(1))]


def compare_ids(got: list[int], ref: list[int]) -> dict:
    n = min(len(got), len(ref))
    first = next((i for i in range(n) if got[i] != ref[i]), None)
    if first is None and len(got) != len(ref):
        first = n
    return {"n_got": len(got), "n_ref": len(ref), "first_mismatch": first,
            "match": first is None, "mismatches": sum(1 for i in range(n) if got[i] != ref[i]) + abs(len(got) - len(ref))}


CONVERT_WRAPPER = """\
import sys
sys.path.insert(0, {conv_dir!r})
import convert_hf_to_gguf as c
try:
    from conversion import get_model_class                      # conversor dividido en paquete (llama.cpp reciente)
    cls = get_model_class("Qwen3ForCausalLM")                   # resuelto por arquitectura: no depende del nombre de la clase
except ImportError:
    cls = c.ModelBase.from_model_architecture("Qwen3ForCausalLM")   # conversor monolitico (anterior)
_orig = cls.set_vocab


def set_vocab(self):
    _orig(self)
    for kv in getattr(self.gguf_writer, "kv_data", [])[:1]:       # si el conversor ya fijo la clave, se sustituye, no se duplica
        kv.pop("tokenizer.ggml.add_space_prefix", None)
    self.gguf_writer.add_add_space_prefix(False)               # prepend_scheme=never del modelo: sin prefijo ficticio


cls.set_vocab = set_vocab
sys.argv = ["convert_hf_to_gguf.py"] + sys.argv[1:]
c.main()
"""


def write_wrapper(conv: str, dest: Path) -> Path:
    dest.write_text(CONVERT_WRAPPER.format(conv_dir=str(Path(conv).parent)), encoding="utf-8")
    return dest


def tool_ok(name: str, rc: int, out: str) -> bool:
    """llama-quantize no tiene --version: imprime su ayuda y sale con 1; eso tambien es 'arranca'."""
    # observado (probe 2026-12-21): imprime su tabla de tipos ("COPY : only copy tensors", "F32 : ...") y sale con 1
    return rc == 0 or (name == "llama-quantize" and any(s in out for s in ("COPY", "Allowed quantization", "usage:")))


def tool_path(name: str) -> str | None:
    for c in (shutil.which(name), f"/app/{name}", f"/{name}"):
        if c and Path(c).exists():
            return c
    return None


def run_out(cmd: list[str], env: dict, timeout: int = 300) -> tuple[int, str]:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=timeout, errors="replace")
        return r.returncode, (r.stdout + r.stderr)
    except Exception as e:                       # el probe informa de todo, no se detiene en el primer fallo
        return 99, f"{type(e).__name__}: {e}"


def probe(spec: dict, jobdir: Path, work: Path) -> dict:
    jobdir.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    res: dict = {"tools": {}, "python": {}, "env": {}}
    base_env = dict(os.environ)
    first = tool_path("llama-perplexity")
    env = C.lib_env(first) if first else base_env
    # 1) cada herramienta arranca
    for t in TOOLS:
        p = tool_path(t)
        if not p:
            res["tools"][t] = {"found": False}
            continue
        rc, out = run_out([p, "--version"], env)
        res["tools"][t] = {"found": True, "path": p, "rc": rc, "starts": tool_ok(t, rc, out),
                           "version": out.strip().splitlines()[-2:] if out.strip() else []}
        if t == "llama-tokenize":
            (jobdir / "llama_tokenize_help.txt").write_text(run_out([p, "--help"], env)[1], encoding="utf-8")
    conv = next((str(p) for p in (Path("/app/convert_hf_to_gguf.py"), Path("/convert_hf_to_gguf.py")) if p.exists()), None)
    res["convert_script"] = conv
    if conv:
        rc, out = run_out(["python3", conv, "--help"], env)
        res["convert_help_rc"] = rc
        res["convert_help_tail"] = out.strip().splitlines()[-3:]
    # 2) que trae la imagen (responde a los NO VERIFICADO del plan)
    for m in PY_MODULES:
        rc, out = run_out(["python3", "-c", f"import {m}; print(getattr({m}, '__version__', 'ok'))"], env, 120)
        res["python"][m] = out.strip().splitlines()[-1] if rc == 0 and out.strip() else None
    for name, cmd in (("nvidia_smi", ["nvidia-smi", "--query-gpu=name,compute_cap,memory.total,driver_version", "--format=csv,noheader"]),
                      ("df_tmp", ["df", "-h", "/tmp", "/vol"]), ("free", ["free", "-g"]), ("nproc", ["nproc"])):
        res["env"][name] = run_out(cmd, env, 30)[1].strip()
    (jobdir / "probe.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    # 3) tokenizador: ficheros fijados por SHA256 -> conversion --vocab-only con el conversor de la imagen
    hfdir = work / "hf"
    hfdir.mkdir(exist_ok=True)
    for f, sha in spec["files_sha256"].items():
        if C.sh(["curl", "-fL", "--retry", "3", "-s", "-o", str(hfdir / f), f"{HF}/{spec['repo']}/resolve/{spec['revision']}/{f}"]) != 0:
            raise SystemExit(f"NO SE MIDE: fallo la descarga de {f}")
        if C.sha256_file(hfdir / f) != sha:
            raise SystemExit(f"NO SE MIDE: SHA256 de {f} no coincide con el fijado (la revision cambio?)")
    if not conv:
        raise SystemExit("NO SE MIDE: la imagen no trae convert_hf_to_gguf.py")
    z = work / "wiki.zip"
    if C.sh(["curl", "-fL", "--retry", "3", "-s", "-o", str(z), C.WIKI_ZIP]) != 0:
        raise SystemExit("NO SE MIDE: fallo la descarga de wikitext-2")
    with zipfile.ZipFile(z) as zf:
        wiki = work / "wiki.test.raw"
        wiki.write_bytes(zf.read(next(n for n in zf.namelist() if n.endswith("wiki.test.raw"))))
    if C.sha256_file(wiki) != C.WIKI_SHA256:
        raise SystemExit("NO SE MIDE: wiki.test.raw no coincide con el corpus fijado")
    tk = tool_path("llama-tokenize")
    if not tk:
        raise SystemExit("NO SE MIDE: la imagen no trae llama-tokenize")
    ref_spec = spec["ref_ids"]
    ref_bytes = Path(ref_spec["file"]).read_bytes()
    if hashlib.sha256(ref_bytes).hexdigest() != ref_spec["sha256"]:
        raise SystemExit("NO SE MIDE: la referencia de ids no coincide con su SHA256")
    ref = [int.from_bytes(ref_bytes[i:i + 4], "little", signed=True) for i in range(0, len(ref_bytes), 4)]

    def parity_of(tag: str, cmd: list[str]) -> dict:
        vocab = work / f"prelude_vocab_{tag}.gguf"
        rc, out = run_out(cmd + [str(hfdir), "--vocab-only", "--outfile", str(vocab)], env, 600)
        (jobdir / f"convert_vocab_{tag}.log").write_text(out, encoding="utf-8")
        r = {"convert_rc": rc, "warnings": [l for l in out.splitlines() if "WARNING" in l or "rror" in l][:8]}
        if rc != 0 or not vocab.exists():
            return r | {"match": False, "error": "conversion fallida"}
        for opts in (["--ids", "--no-bos", "--log-disable"], ["--ids", "--no-bos"], ["--ids"]):   # tolera cambios de flags
            rc, out = run_out([tk, "-m", str(vocab), "-f", str(wiki)] + opts, env, 900)
            got = parse_ids(out)
            if rc == 0 and got:
                break
        (jobdir / f"llama_tokenize_out_{tag}.txt").write_text(out[:1500] + "\n...\n" + out[-1500:], encoding="utf-8")
        return r | {"tokenize_rc": rc, "opts": opts} | compare_ids(got, ref)

    wrapper = write_wrapper(conv, work / "convert_wrapper.py")
    res["parity_plain"] = parity_of("plain", ["python3", conv])            # informativa: lo que da el conversor tal cual
    res["parity"] = parity_of("fixed", ["python3", str(wrapper)])          # puerta: con add_space_prefix=false
    (jobdir / "probe.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    tools_ok = all(v.get("found") and v.get("starts") for v in res["tools"].values())
    ok = tools_ok and res["parity"]["match"]
    print(json.dumps({"tools_ok": tools_ok, "parity_plain": {k: res["parity_plain"].get(k) for k in ("n_got", "first_mismatch", "mismatches")},
                      "parity_fixed": {k: res["parity"].get(k) for k in ("n_got", "first_mismatch", "mismatches")}, "ok": ok}))
    if not ok:
        raise SystemExit("PRUEBA PREVIA NO SUPERADA: ver probe.json. No se lanza S1.")
    return res


# ---------------------------------------------------------------------------------------------------------------------------------
# S1a / S1b
# ---------------------------------------------------------------------------------------------------------------------------------
CHUNKS, CTX = C.CHUNKS, C.CTX
GATE_XCHECK = 0.01          # |PPL(HF) - PPL(llama.cpp)| / PPL(llama.cpp) en 8 chunks
GATE_CONTROL_B = 0.01       # A1: PPL final de la REF frente a la puntuada, <= 1 %
GATE_CONTROL_C = C.CONTROL_C_MAX_KLD
EXPECTED_META = {"general.architecture": "qwen3", "tokenizer.ggml.model": "llama", "tokenizer.ggml.add_space_prefix": False,
                 "qwen3.context_length": 262144, "qwen3.embedding_length": 4096, "qwen3.block_count": 36, "qwen3.rope.freq_base": 20000000.0}
EXPECTED_TENSORS = 36 * 11 + 3         # 11 por capa (q,k,v,o, q_norm, k_norm, attn_norm, ffn_norm, gate, up, down) + token_embd + output_norm + output
EXPECTED_VOCAB = 262145


def ncpu() -> int:
    """CPUs realmente asignadas al contenedor (os.cpu_count() devuelve las del host)."""
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


def fingerprint(path: Path, span: int = 256 << 20) -> str:
    """Huella rapida de un fichero enorme: tamano + SHA256 de sus primeros y ultimos 256 MiB."""
    size = path.stat().st_size
    h = hashlib.sha256(str(size).encode())
    with open(path, "rb") as f:
        h.update(f.read(span))
        if size > span:
            f.seek(max(span, size - span))
            h.update(f.read(span))
    return h.hexdigest()


def check_meta(meta: dict, n_tensors: int, n_vocab: int) -> list[str]:
    errs = [f"{k}: esperado {v!r}, hay {meta.get(k)!r}" for k, v in EXPECTED_META.items()
            if (abs(float(meta.get(k, -1)) - float(v)) > 1e-6 if isinstance(v, float) else meta.get(k) != v)]
    if n_tensors != EXPECTED_TENSORS:
        errs.append(f"tensores: esperado {EXPECTED_TENSORS}, hay {n_tensors}")
    if n_vocab != EXPECTED_VOCAB:
        errs.append(f"vocabulario: esperado {EXPECTED_VOCAB}, hay {n_vocab}")
    return errs


def read_gguf_meta(path: Path) -> tuple[dict, int, int]:
    from gguf import GGUFReader                                    # esta en la imagen (probe 2026-12-21)
    r = GGUFReader(str(path))
    meta = {}
    for k in EXPECTED_META:
        f = r.fields.get(k)
        if f is None:
            continue
        v = f.contents() if hasattr(f, "contents") else f.parts[f.data[0]][0]
        meta[k] = v.item() if hasattr(v, "item") else (bytes(v).decode() if isinstance(v, (bytes, bytearray)) else v)
    toks = r.fields.get("tokenizer.ggml.tokens")
    return meta, len(r.tensors), len(toks.data) if toks is not None else -1


def vocab_inconsistent(log_text: str) -> bool:
    """llama-perplexity solo AVISA cuando el vocabulario del modelo no coincide con el del base.kld y sigue con logits desalineados
    (incidente S1b, 2026-12-21: 13 mediciones invalidas). Cualquier medicion con este aviso es invalida."""
    return "inconsistent vocabulary" in log_text


def xcheck_verdict(hf_ppl: float, llama_ppl: float) -> dict:
    rel = abs(hf_ppl - llama_ppl) / llama_ppl
    return {"hf_ppl": hf_ppl, "llama_ppl": llama_ppl, "rel_diff": rel, "gate": GATE_XCHECK, "pass": rel <= GATE_XCHECK}


def controls_verdict(ppl_final: float, ppl_scored: float, kld_q8: float) -> dict:
    rb = abs(ppl_final - ppl_scored) / ppl_final
    return {"b": {"rel_diff": rb, "gate": GATE_CONTROL_B, "pass": rb <= GATE_CONTROL_B},
            "c": {"kld_q8_0": kld_q8, "gate": GATE_CONTROL_C, "pass": kld_q8 < GATE_CONTROL_C}}


def _timed_copy(src: Path, dst: Path, what: str) -> None:
    """Copia con traza de velocidad (va a worker.log): mide el rendimiento real del Volume en vez de suponerlo."""
    import time
    t0 = time.time()
    shutil.copyfile(src, dst)
    dt = max(time.time() - t0, 1e-6)
    gib = dst.stat().st_size / 2**30
    print(f"[copy {what}] {dst.name}: {gib:.2f} GiB en {dt:.0f} s = {gib * 1024 / dt:.0f} MiB/s", flush=True)


def ensure_local(vol_path: Path, local: Path) -> Path:
    """Trabajar siempre sobre disco local del contenedor (el Volume es de red); copiar desde el Volume solo si hace falta."""
    if not local.exists():
        _timed_copy(vol_path, local, "volume->local")
    return local


def persist(local: Path, vol_path: Path) -> None:
    """Copia al Volume con escritura atomica (nunca un fichero a medias en /vol)."""
    tmp = vol_path.with_name(vol_path.name + ".tmp")
    tmp.unlink(missing_ok=True)
    _timed_copy(local, tmp, "local->volume")
    os.replace(tmp, vol_path)


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=1), encoding="utf-8")


def fetch_wiki(work: Path) -> Path:
    z, wiki = work / "wiki.zip", work / "wiki.test.raw"
    if C.sh(["curl", "-fL", "--retry", "3", "-s", "-o", str(z), C.WIKI_ZIP]) != 0:
        raise SystemExit("NO SE MIDE: fallo la descarga de wikitext-2")
    with zipfile.ZipFile(z) as zf:
        wiki.write_bytes(zf.read(next(n for n in zf.namelist() if n.endswith("wiki.test.raw"))))
    if C.sha256_file(wiki) != C.WIKI_SHA256:
        raise SystemExit("NO SE MIDE: wiki.test.raw no coincide con el corpus fijado")
    return wiki


def ensure_pip(env: dict, jobdir: Path) -> None:
    if run_out(["python3", "-m", "pip", "--version"], env)[0] == 0:
        return
    for cmd in (["python3", "-m", "ensurepip", "--upgrade"], ["apt-get", "install", "-y", "python3-pip"]):
        run_out(cmd, env, 600)
        if run_out(["python3", "-m", "pip", "--version"], env)[0] == 0:
            return
    raise SystemExit("NO SE MIDE: no hay pip en la imagen y no se pudo instalar (control cruzado imposible)")


def hf_crosscheck(hfdir: Path, ids_file: str, gguf: Path, wiki: Path, binary: str, env: dict, jobdir: Path, n_chunks: int = 8) -> dict:
    ensure_pip(env, jobdir)
    rc = C.sh(["python3", "-m", "pip", "install", "--no-cache-dir", "-q", "--target", "/tmp/torchcu", "torch",
               "--index-url", "https://download.pytorch.org/whl/cu126", "--extra-index-url", "https://pypi.org/simple"],
              jobdir / "pip_torch.log", 1800, env)
    if rc != 0:
        raise SystemExit("NO SE MIDE: no se pudo instalar torch CUDA para el control cruzado (ver pip_torch.log)")
    henv = dict(env, PYTHONPATH="/tmp/torchcu:" + env.get("PYTHONPATH", ""))
    out = jobdir / "hf_ppl.json"
    rc = C.sh(["python3", "infra/modal-train/b5_hf_ppl.py", "--model", str(hfdir), "--ids", ids_file, "--chunks", str(n_chunks), "--out", str(out)],
              jobdir / "hf_ppl.log", 1800, henv)
    if rc != 0:
        raise SystemExit("CONTROL CRUZADO: HF transformers no pudo evaluar el modelo (ver hf_ppl.log)")
    hf = json.loads(out.read_text(encoding="utf-8"))["ppl"]
    log = jobdir / "log_xcheck_llama.txt"
    rc = C.sh([binary, "-m", str(gguf), "-f", str(wiki), "-c", str(CTX), "-b", str(C.BATCH), "-ub", str(C.BATCH), "--chunks", str(n_chunks),
               "-ngl", "99", "-fa", "on"], log, 1800, env)
    ll = C.parse_log(log.read_text(encoding="utf-8", errors="replace")).get("ppl_final")
    if rc != 0 or ll is None:
        raise SystemExit("CONTROL CRUZADO: llama-perplexity no dio PPL (ver log_xcheck_llama.txt)")
    return xcheck_verdict(hf, ll)


def s1a(spec: dict, jobdir: Path, work: Path) -> dict:
    import time
    vol = Path(os.environ.get("VOL", "/vol")) / "prelude"
    vol.mkdir(parents=True, exist_ok=True)
    jobdir.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    binary = tool_path("llama-perplexity")
    qbin = tool_path("llama-quantize")
    conv = next((str(q) for q in (Path("/app/convert_hf_to_gguf.py"), Path("/convert_hf_to_gguf.py")) if q.exists()), None)
    if not (binary and qbin and conv):
        raise SystemExit("NO SE MIDE: faltan llama-perplexity, llama-quantize o convert_hf_to_gguf.py en la imagen")
    env = C.lib_env(binary)
    ver = run_out([binary, "--version"], env)
    if ver[0] != 0:
        raise SystemExit(f"NO SE MIDE: llama-perplexity --version rc={ver[0]}: {ver[1][-300:]}")
    t0 = time.time()
    state_f = vol / "state.json"
    state = json.loads(state_f.read_text(encoding="utf-8")) if state_f.exists() else {}
    res: dict = {"llama": ver[1].strip().splitlines()[-2:], "nproc": ncpu(), "steps": {}}

    def done(step: str, info: dict) -> None:
        res["steps"][step] = dict(info, elapsed_s=round(time.time() - t0))
        write_json(jobdir / "results_s1a.json", res)

    gguf = vol / "prelude-base-BF16.gguf"
    gguf_local, base_local = work / "prelude-base-BF16.gguf", work / "base.kld"
    hfdir = work / "hf"
    hfdir.mkdir(exist_ok=True)
    wiki = fetch_wiki(work)
    # 1) pesos y conversion (con el envoltorio: add_space_prefix=false). Se salta si ya esta hecha y verificada.
    need_weights = "convert" not in state or "xcheck" not in state
    if need_weights:
        for f, sha in spec["files_sha256"].items():
            C.download(f"{HF}/{spec['repo']}/resolve/{spec['revision']}/{f}", hfdir / f, sha)
        sf = spec["safetensors"]
        C.download(f"{HF}/{spec['repo']}/resolve/{spec['revision']}/model.safetensors", hfdir / "model.safetensors", sf["sha256"])
        if (hfdir / "model.safetensors").stat().st_size != sf["size"]:
            raise SystemExit("NO SE MIDE: tamano de model.safetensors distinto del fijado")
        done("download", {"safetensors_gib": round(sf["size"] / 2**30, 2)})
    if "convert" not in state:
        wrapper = write_wrapper(conv, work / "convert_wrapper.py")
        rc, out = run_out(["python3", str(wrapper), str(hfdir), "--outtype", "bf16", "--outfile", str(gguf_local)], env, 3600)
        (jobdir / "convert.log").write_text(out[-20000:], encoding="utf-8")
        if rc != 0 or not gguf_local.exists():
            raise SystemExit(f"NO SE MIDE: la conversion a BF16 fallo (rc={rc}); ver convert.log")
        meta, nt, nv = read_gguf_meta(gguf_local)
        errs = check_meta(meta, nt, nv)
        res["gguf_meta"] = {"meta": meta, "n_tensors": nt, "n_vocab": nv}
        if errs:
            raise SystemExit("NO SE MIDE: el GGUF BF16 no es el esperado: " + "; ".join(errs))
        persist(gguf_local, gguf)                                      # al Volume, para S1b/S2/S5
        state["convert"] = {"size": gguf.stat().st_size, "sha256": C.sha256_file(gguf_local), "fingerprint": fingerprint(gguf)}
        write_json(state_f, state)
        done("convert", state["convert"])
    # 2) control cruzado HF frente a llama.cpp (8 chunks): puerta antes de gastar en la REF
    if "xcheck" not in state:
        xc = hf_crosscheck(hfdir, spec["ref_ids"]["file"], ensure_local(gguf, gguf_local), wiki, binary, env, jobdir)
        res["xcheck"] = xc
        done("xcheck", xc)
        if not xc["pass"]:
            raise SystemExit(f"CONTROL CRUZADO FALLIDO: PPL HF {xc['hf_ppl']:.4f} frente a llama.cpp {xc['llama_ppl']:.4f} ({xc['rel_diff']:.2%} > 1 %). "
                             "El GGUF no es fiable; no se mide la REF. La conversion queda en el Volume.")
        state["xcheck"] = xc
        write_json(state_f, state)
    shutil.rmtree(hfdir, ignore_errors=True)                      # 17 GB que ya no hacen falta
    # 3) REF: base.kld (escritura atomica: nunca un base.kld a medias; incidente del base.kld truncado)
    base = vol / "base.kld"
    if "ref" not in state:
        base_local.unlink(missing_ok=True)
        base.unlink(missing_ok=True)
        log = jobdir / "log_ref_bf16.txt"
        rc = C.sh(C.perplexity_cmd(binary, ensure_local(gguf, gguf_local), wiki, base_local, save_base=True), log, 3 * 3600, env)
        ref = C.parse_log(log.read_text(encoding="utf-8", errors="replace"))
        if rc != 0 or "ppl_final" not in ref or not base_local.exists():
            raise SystemExit(f"NO SE MIDE: la REF fallo (rc={rc}); ver log_ref_bf16.txt")
        persist(base_local, base)
        state["ref"] = dict(ref, size=base.stat().st_size, sha256=C.sha256_file(base_local), fingerprint=fingerprint(base))
        write_json(state_f, state)
        done("ref", state["ref"])
    # 4) control (c): Q8_0 propio frente a la REF; (b): PPL final de la REF frente a la puntuada
    if "controls" not in state:
        q8 = work / "prelude-base-Q8_0.gguf"
        rc = C.sh([qbin, str(ensure_local(gguf, gguf_local)), str(q8), "Q8_0", str(ncpu())], jobdir / "quantize_q8_0.log", 3600, env)
        if rc != 0:
            raise SystemExit(f"NO SE MIDE: llama-quantize Q8_0 fallo (rc={rc})")
        log = jobdir / "log_ctl_q8_0.txt"
        rc = C.sh(C.perplexity_cmd(binary, q8, wiki, ensure_local(base, base_local), save_base=False), log, 3 * 3600, env)
        r8 = C.parse_log(log.read_text(encoding="utf-8", errors="replace"))
        q8.unlink(missing_ok=True)
        if rc != 0 or "kld" not in r8:
            raise SystemExit(f"NO SE MIDE: la medicion del Q8_0 fallo (rc={rc})")
        v = controls_verdict(state["ref"]["ppl_final"], r8.get("ppl_base_scored", state["ref"]["ppl_final"]), r8["kld"])
        v["q8_0"] = r8
        state["controls"] = v
        write_json(state_f, state)
        done("controls", v)
        if not (v["b"]["pass"] and v["c"]["pass"]):
            raise SystemExit(f"CONTROL FALLIDO: {json.dumps({k: v[k] for k in ('b', 'c')})}. La familia es no evaluable (G); no se sigue.")
    manifest = {"bf16": {"file": gguf.name, **state["convert"]}, "base_kld": {"file": base.name, **state["ref"]},
                "chunks": CHUNKS, "ctx": CTX, "controls": state["controls"], "xcheck": state["xcheck"],
                "tokenizer": "add_space_prefix=false (envoltorio del conversor); paridad 100 % de ids con HF en el probe"}
    write_json(vol / "manifest.json", manifest)
    write_json(jobdir / "manifest.json", manifest)
    print(json.dumps({"s1a": "OK", "controls": {k: state["controls"][k] for k in ("b", "c")}, "xcheck": state["xcheck"]["pass"]}))
    return manifest


def s1b_plan(models: list[dict]) -> list[dict]:
    """Orden de medicion: el spec ya viene ordenado por prioridad; solo se valida que no haya claves repetidas."""
    keys = [m["key"] for m in models]
    if len(set(keys)) != len(keys):
        raise ValueError("claves repetidas en el plan de S1b")
    return models


def run_s1b(models: list[dict], results: dict, deadline_s: float, now, measure_one, est_per_model_s: float = 360.0) -> dict:
    """Mide los modelos pendientes en orden, reanudable (salta los ya medidos con kld) y con guarda de tiempo."""
    pending = [m for m in s1b_plan(models) if "kld" not in results["models"].get(m["key"], {})]
    for i, m in enumerate(pending):
        if now() + est_per_model_s > deadline_s:
            results["stopped_by_time"] = [x["key"] for x in pending[i:]]
            break
        results["models"][m["key"]] = measure_one(m)
    else:
        results.pop("stopped_by_time", None)
    return results


def s1b(spec: dict, jobdir: Path, work: Path) -> dict:
    import time
    vol = Path(os.environ.get("VOL", "/vol")) / "prelude"
    jobdir.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    mf = vol / "manifest.json"
    if not mf.exists():
        raise SystemExit("NO SE MIDE: no hay manifest.json de S1a en el Volume; ejecuta S1a primero")
    man = json.loads(mf.read_text(encoding="utf-8"))
    gguf, base = vol / man["bf16"]["file"], vol / man["base_kld"]["file"]
    for p, m in ((gguf, man["bf16"]), (base, man["base_kld"])):
        if not p.exists() or p.stat().st_size != m["size"] or fingerprint(p) != m["fingerprint"]:
            raise SystemExit(f"NO SE MIDE: {p.name} no coincide con el manifest de S1a (tamano o huella); no se mide contra una REF dudosa")
    binary, qbin = tool_path("llama-perplexity"), tool_path("llama-quantize")
    if not (binary and qbin):
        raise SystemExit("NO SE MIDE: faltan llama-perplexity o llama-quantize")
    env = C.lib_env(binary)
    wiki = fetch_wiki(work)
    gguf, base = ensure_local(gguf, work / gguf.name), ensure_local(base, work / base.name)   # disco local: 17 lecturas de base.kld
    rf = jobdir / "results_s1b.json"
    results = json.loads(rf.read_text(encoding="utf-8")) if rf.exists() else {"models": {}}
    t0 = time.time()
    deadline = t0 + spec["budget_min"] * 60 - 60

    def measure_one(m: dict) -> dict:
        t = time.time()
        path = work / f"{m['key']}.gguf"
        res: dict = {"kind": m["kind"], "mib_expected": m.get("mib")}
        try:
            if m["kind"] == "own":
                rc = C.sh([qbin, str(gguf), str(path), m["type"], str(ncpu())], jobdir / f"quantize_{m['key']}.log", 3600, env)
                if rc != 0:
                    return res | {"error": f"llama-quantize {m['type']} rc={rc}"}
            else:
                C.download(f"{HF}/{m['repo']}/resolve/{m['revision']}/{m['file']}", path, m["sha256"])
            res["mib"] = round(path.stat().st_size / 2**20, 1)
            if m["kind"] == "rc" and read_gguf_meta(path)[2] != EXPECTED_VOCAB:   # antes de gastar: no es el mismo vocabulario que la REF
                return res | {"error": "vocabulario distinto del de la REF: no comparable (no se mide)"}
            log = jobdir / f"log_{m['key']}.txt"
            rc = C.sh(C.perplexity_cmd(binary, path, wiki, base, save_base=False), log, 3 * 3600, env)
            text = log.read_text(encoding="utf-8", errors="replace")
            res.update(C.parse_log(text))
            res["rc"] = rc
            if vocab_inconsistent(text):
                for k in ("kld", "ppl_q", "same_top_pct"):
                    res.pop(k, None)
                res["error"] = "INVALIDA: vocabulario inconsistente con el base.kld"
        except SystemExit as e:                        # un fallo de un modelo (descarga, SHA) no tira los demas
            res["error"] = str(e)
        finally:
            path.unlink(missing_ok=True)
        res["elapsed_s"] = round(time.time() - t)
        write_json(rf, dict(results, models=dict(results["models"], **{m["key"]: res})))
        return res

    run_s1b(spec["models"], results, deadline, time.time, measure_one)
    write_json(rf, results)
    n_ok = sum(1 for v in results["models"].values() if "kld" in v)
    print(json.dumps({"s1b": "OK" if "stopped_by_time" not in results else "PARCIAL", "medidos": n_ok, "pendientes": results.get("stopped_by_time", [])}))
    if "stopped_by_time" in results:
        raise SystemExit("S1b PARCIAL: agotado el presupuesto de tiempo; relanzar con OK para continuar (reanuda sin repetir lo medido)")
    return results



def selftest() -> int:
    assert parse_ids("main: tokens\n[1, 2, 3]\n") == [1, 2, 3] and parse_ids("sin ids") == []
    assert compare_ids([1, 2, 3], [1, 2, 3])["match"]
    c = compare_ids([1, 9, 3], [1, 2, 3])
    assert not c["match"] and c["first_mismatch"] == 1 and c["mismatches"] == 1
    assert compare_ids([1, 2], [1, 2, 3])["first_mismatch"] == 2        # longitud distinta cuenta como fallo
    assert tool_ok("llama-quantize", 1, "  0  or  F32 : 26.00G\n  COPY : only copy tensors") and not tool_ok("llama-perplexity", 1, "COPY")
    w = CONVERT_WRAPPER.format(conv_dir="/app")
    compile(w, "wrapper", "exec")                                       # el envoltorio es Python valido
    assert "add_add_space_prefix(False)" in w and "/app" in w
    # --- S1a/S1b
    assert check_meta(dict(EXPECTED_META), EXPECTED_TENSORS, EXPECTED_VOCAB) == []
    bad = dict(EXPECTED_META, **{"tokenizer.ggml.add_space_prefix": True})
    assert any("add_space_prefix" in e for e in check_meta(bad, EXPECTED_TENSORS, EXPECTED_VOCAB))
    assert any("tensores" in e for e in check_meta(dict(EXPECTED_META), 10, EXPECTED_VOCAB))
    assert vocab_inconsistent("4:0.01 E kl_divergence: inconsistent vocabulary (262145 vs 262272)") and not vocab_inconsistent("kl_divergence: computing over 64 chunks")
    assert xcheck_verdict(10.0, 10.05)["pass"] and not xcheck_verdict(10.0, 10.2)["pass"]
    cv = controls_verdict(9.3834, 9.3770, 0.00206)
    assert cv["b"]["pass"] and cv["c"]["pass"] and not controls_verdict(9.0, 9.5, 0.002)["b"]["pass"] and not controls_verdict(9.0, 9.0, 0.02)["c"]["pass"]
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "x.bin"
        f.write_bytes(b"a" * 1000)
        h1 = fingerprint(f, span=100)
        f.write_bytes(b"a" * 999 + b"b")
        assert fingerprint(f, span=100) != h1                         # detecta un fichero truncado/alterado en la cola
    # orden, reanudacion y guarda de tiempo de S1b con un medidor falso
    models = [{"key": k, "kind": "own"} for k in "abcd"]
    calls, clock = [], {"t": 0.0}

    def fake(m):
        calls.append(m["key"])
        clock["t"] += 300
        return {"kld": 0.1}

    r = run_s1b(models, {"models": {"a": {"kld": 0.2}}}, 900.0, lambda: clock["t"], fake, est_per_model_s=360.0)
    assert calls == ["b", "c"] and r["stopped_by_time"] == ["d"] and r["models"]["a"]["kld"] == 0.2   # a ya medido; d no cabe
    r2 = run_s1b(models, r, 10000.0, lambda: clock["t"], fake)
    assert calls == ["b", "c", "d"] and "stopped_by_time" not in r2
    try:
        s1b_plan([{"key": "a"}, {"key": "a"}])
        raise AssertionError("debia rechazar claves repetidas")
    except ValueError:
        pass
    # --- own
    assert own_verdict(0.0420120, 0.042012, 5149.6, 5149.6)["identical"] and not own_verdict(0.0421, 0.042012, 5149.6, 5149.6)["identical"]
    assert not own_verdict(0.042012, 0.042012, 5100.0, 5149.6)["identical"]
    # --- S5
    bl = "llama_kv_cache: CUDA0 KV buffer size = 1152.00 MiB\nllama_model_load: CUDA0 model buffer size = 2800.50 MiB\nCUDA_Host model buffer size = 150.00 MiB\nCUDA0 compute buffer size = 300.25 MiB"
    pb = parse_buffers(bl)
    assert pb == {"KV": 1152.0, "model": 2800.5, "compute": 300.25} and parse_buffers("nada") == {}
    # --- S2
    rules = [{"pattern": r"blk\.(0|1|2|3|4|5|6|7|28|29|30|31|32|33|34|35)\.ffn_down", "type": "iq3_xxs"}, {"pattern": r"attn_v\.weight", "type": "q4_k"}]
    cmd = quant_cmd("q", Path("in"), Path("out"), "IQ2_XXS", 8, Path("im.dat"), "q3_k", "q3_k", rules)
    assert cmd[-4:] == ["in", "out", "IQ2_XXS", "8"] and "--token-embedding-type" in cmd and cmd.count("--tensor-type") == 2
    assert quant_cmd("q", Path("a"), Path("b"), "Q4_0", 4)[1:] == ["a", "b", "Q4_0", "4"] and quant_cmd("q", Path("a"), Path("b"), "Q4_0", 4, dry_run=True)[1] == "--dry-run"
    rx = re.compile(rules[0]["pattern"])
    assert all(rx.search(f"blk.{i}.ffn_down.weight") for i in (0, 7, 28, 35)) and not any(rx.search(f"blk.{i}.ffn_down.weight") for i in (8, 20, 27))
    assert not rx.search("blk.0.ffn_up.weight") and not rx.search("blk.10.ffn_down.weight") and not rx.search("blk.18.ffn_down.weight")
    g = {"ppl_ratio_max": 2.0}
    assert smoke_verdict(1.5, 0.3, 0.5, g)["pass"] and not smoke_verdict(2.5, 0.3, 0.5, g)["pass"] and not smoke_verdict(1.5, 0.6, 0.5, g)["pass"]
    assert ppl_cmd("b", Path("m"), Path("t"), Path("k"), True, 8)[ppl_cmd("b", Path("m"), Path("t"), Path("k"), True, 8).index("--chunks") + 1] == "8"
    here = Path(__file__).resolve().parent
    job = json.loads((here / "jobs" / "b5_prelude_probe.json").read_text(encoding="utf-8"))["sources"]
    assert re.fullmatch(r"[0-9a-f]{40}", job["revision"]) and all(re.fullmatch(r"[0-9a-f]{64}", s) for s in job["files_sha256"].values())
    ref = here / "data" / "prelude_hf_ids_wiki_test.int32"
    assert hashlib.sha256(ref.read_bytes()).hexdigest() == job["ref_ids"]["sha256"] and ref.stat().st_size == 4 * job["ref_ids"]["n_tokens"]
    print("selftest OK")
    return 0


# ---------------------------------------------------------------------------------------------------------------------------------
# S2 + S3: imatrix, candidato, cuantizaciones bajas con la misma imatrix y smoke en wiki.valid
# ---------------------------------------------------------------------------------------------------------------------------------
def ppl_cmd(binary: str, model: Path, text: Path, base_kld: Path, save_base: bool, chunks: int) -> list[str]:
    cmd = [binary, "-m", str(model), "-f", str(text), "-c", str(CTX), "-b", str(C.BATCH), "-ub", str(C.BATCH), "--chunks", str(chunks),
           "-ngl", "99", "-fa", "on", "--kl-divergence-base", str(base_kld)]
    return cmd if save_base else cmd + ["--kl-divergence"]


def quant_cmd(qbin: str, src: Path, dst: Path, qtype: str, threads: int, imatrix: Path | None = None, token_type: str | None = None,
              output_type: str | None = None, rules: list[dict] | None = None, dry_run: bool = False) -> list[str]:
    """llama-quantize [opciones] ENTRADA SALIDA TIPO HILOS (las reglas por tensor son `--tensor-type regex=tipo`)."""
    cmd = [qbin]
    if dry_run:
        cmd.append("--dry-run")
    if imatrix:
        cmd += ["--imatrix", str(imatrix)]
    if token_type:
        cmd += ["--token-embedding-type", token_type]
    if output_type:
        cmd += ["--output-tensor-type", output_type]
    for r in rules or []:
        cmd += ["--tensor-type", f"{r['pattern']}={r['type']}"]
    return cmd + [str(src), str(dst), qtype, str(threads)]


def smoke_verdict(ppl_ratio: float, kld_cand: float, kld_ref_point: float, gates: dict) -> dict:
    ok_ppl = ppl_ratio <= gates["ppl_ratio_max"]
    ok_kld = kld_cand < kld_ref_point
    return {"ppl_ratio": ppl_ratio, "ppl_ratio_max": gates["ppl_ratio_max"], "kld_cand": kld_cand, "kld_ref_point": kld_ref_point,
            "pass": ok_ppl and ok_kld, "pass_ppl": ok_ppl, "pass_kld": ok_kld}


def fetch_corpus(work: Path, shas: dict) -> dict[str, Path]:
    z = work / "wikitext.zip"
    if C.sh(["curl", "-fL", "--retry", "3", "-s", "-o", str(z), C.WIKI_ZIP]) != 0:
        raise SystemExit("NO SE MIDE: fallo la descarga de wikitext-2")
    out = {}
    with zipfile.ZipFile(z) as zf:
        for part in ("train", "valid", "test"):
            dst = work / f"wiki.{part}.raw"
            dst.write_bytes(zf.read(next(n for n in zf.namelist() if n.endswith(f"wiki.{part}.raw"))))
            if C.sha256_file(dst) != shas[part]:
                raise SystemExit(f"NO SE MIDE: wiki.{part}.raw no coincide con el SHA256 fijado")
            out[part] = dst
    return out


def s2(spec: dict, jobdir: Path, work: Path) -> dict:
    import time
    vol = Path(os.environ.get("VOL", "/vol")) / "prelude"
    qdir = vol / "quants"
    qdir.mkdir(parents=True, exist_ok=True)
    jobdir.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    mf = vol / "manifest.json"
    if not mf.exists():
        raise SystemExit("NO SE MIDE: no hay manifest.json de S1a")
    man = json.loads(mf.read_text(encoding="utf-8"))
    src = vol / man["bf16"]["file"]
    if not src.exists() or src.stat().st_size != man["bf16"]["size"] or fingerprint(src) != man["bf16"]["fingerprint"]:
        raise SystemExit("NO SE MIDE: el BF16 del Volume no coincide con el manifest de S1a")
    binary, qbin, ibin = tool_path("llama-perplexity"), tool_path("llama-quantize"), tool_path("llama-imatrix")
    if not (binary and qbin and ibin):
        raise SystemExit("NO SE MIDE: faltan llama-perplexity, llama-quantize o llama-imatrix")
    env = C.lib_env(binary)
    t0 = time.time()
    res: dict = {"nproc": ncpu(), "steps": {}}

    def done(step: str, info: dict) -> None:
        res["steps"][step] = dict(info, elapsed_s=round(time.time() - t0))
        write_json(jobdir / "results_s2.json", res)

    # 0) fallo temprano: las opciones que voy a usar existen en ESTA version (antes de gastar en la imatrix)
    qh = run_out([qbin, "--help"], env)[1]
    ih = run_out([ibin, "--help"], env)[1]
    (jobdir / "help_quantize.txt").write_text(qh, encoding="utf-8")
    (jobdir / "help_imatrix.txt").write_text(ih, encoding="utf-8")
    miss = [f for f in ("--imatrix", "--tensor-type", "--token-embedding-type", "--output-tensor-type") if f not in qh] + \
           [f for f in ("--chunks", "-o") if f not in ih]
    if miss:
        raise SystemExit(f"NO SE MIDE: opciones no encontradas en la ayuda de esta build: {miss} (ver help_*.txt)")
    corp = fetch_corpus(work, spec["corpus_sha256"])
    bf16 = ensure_local(src, work / src.name)
    done("setup", {"copy": "ok"})
    # 1) imatrix (primeros N chunks de wiki.train: disjuntos de valid y test, comprobado en S0)
    imat = work / "imatrix.dat"
    log = jobdir / "imatrix.log"
    rc = C.sh([ibin, "-m", str(bf16), "-f", str(corp["train"]), "-o", str(imat), "-c", str(CTX), "--chunks", str(spec["imatrix_chunks"]), "-ngl", "99"],
              log, 3600, env)
    if rc != 0 or not imat.exists():
        raise SystemExit(f"NO SE MIDE: llama-imatrix fallo (rc={rc}); ver imatrix.log")
    persist(imat, vol / "imatrix_prelude.dat")
    done("imatrix", {"size": imat.stat().st_size, "sha256": C.sha256_file(imat), "chunks": spec["imatrix_chunks"]})
    # 2) candidato y cuantizaciones bajas con la MISMA imatrix
    cand = spec["candidate"]
    plan = [{"key": "cand", "type": cand["base_type"], "rules": cand["tensor_rules"], "token": cand["token_embedding_type"], "output": cand["output_tensor_type"]}]
    plan += [{"key": f"fq_{t.lower()}", "type": t} for t in spec["fq_low_types"]]
    dr = C.sh(quant_cmd(qbin, bf16, work / "dry.gguf", cand["base_type"], ncpu(), imat, cand["token_embedding_type"], cand["output_tensor_type"],
                        cand["tensor_rules"], dry_run=True), jobdir / "dry_run_candidate.log", 600, env)
    res["dry_run_rc"] = dr                                      # informativo: la puerta real es el tamano del fichero
    sizes = {}
    for m in plan:
        dst = work / f"{m['key']}.gguf"
        rc = C.sh(quant_cmd(qbin, bf16, dst, m["type"], ncpu(), imat, m.get("token"), m.get("output"), m.get("rules")),
                  jobdir / f"quantize_{m['key']}.log", 3600, env)
        if rc != 0 or not dst.exists():
            raise SystemExit(f"NO SE MIDE: llama-quantize {m['key']} fallo (rc={rc}); ver quantize_{m['key']}.log")
        sizes[m["key"]] = round(dst.stat().st_size / 2**20, 1)
        if m["key"] == "cand" and not (spec["candidate_mib_range"][0] <= sizes["cand"] <= spec["candidate_mib_range"][1]):
            raise SystemExit(f"DISCARD: el candidato pesa {sizes['cand']} MiB, fuera del rango declarado {spec['candidate_mib_range']}")
    done("quantize", {"mib": sizes})
    # 3) smoke en wiki.valid (8 chunks): REF en valid y medicion de candidato y del punto de referencia
    bv = work / "base_valid.kld"
    log = jobdir / "log_ref_valid.txt"
    rc = C.sh(ppl_cmd(binary, bf16, corp["valid"], bv, True, spec["smoke_chunks"]), log, 3600, env)
    refv = C.parse_log(log.read_text(encoding="utf-8", errors="replace"))
    if rc != 0 or "ppl_final" not in refv:
        raise SystemExit(f"NO SE MIDE: la REF en valid fallo (rc={rc})")
    meas = {}
    for k in ("cand", spec["smoke_gates"]["ref_point"]):
        lg = jobdir / f"log_smoke_{k}.txt"
        rc = C.sh(ppl_cmd(binary, work / f"{k}.gguf", corp["valid"], bv, False, spec["smoke_chunks"]), lg, 3600, env)
        ltxt = lg.read_text(encoding="utf-8", errors="replace")
        meas[k] = C.parse_log(ltxt)
        if rc != 0 or "kld" not in meas[k] or vocab_inconsistent(ltxt):
            raise SystemExit(f"NO SE MIDE: el smoke de {k} fallo (rc={rc})")
    v = smoke_verdict(meas["cand"]["ppl_q"] / meas["cand"]["ppl_base_scored"], meas["cand"]["kld"], meas[spec["smoke_gates"]["ref_point"]]["kld"], spec["smoke_gates"])
    res["smoke"] = dict(v, ref_valid=refv, measured=meas)
    done("smoke", res["smoke"])
    for m in plan:                                              # persistir para S5 (aunque el smoke falle: sirve de diagnostico)
        persist(work / f"{m['key']}.gguf", qdir / f"{m['key']}.gguf")
    manifest = {"quants": {m["key"]: {"file": f"{m['key']}.gguf", "mib": sizes[m["key"]], "type": m["type"]} for m in plan},
                "imatrix": res["steps"]["imatrix"], "candidate_recipe": cand, "smoke": res["smoke"]}
    write_json(vol / "manifest_s2.json", manifest)
    write_json(jobdir / "manifest_s2.json", manifest)
    print(json.dumps({"s2": "OK" if v["pass"] else "DISCARD", "smoke": {k: v[k] for k in ("ppl_ratio", "kld_cand", "kld_ref_point", "pass")}, "mib": sizes}))
    if not v["pass"]:
        raise SystemExit("DISCARD: el candidato no supera el smoke declarado antes de lanzar; no se gasta en S5")
    return manifest



# ---------------------------------------------------------------------------------------------------------------------------------
# S5: frontera medida (KLD vs REF, 64 chunks de wiki.test) + VRAM a 4K y 32K de las cuantizaciones de S2
# ---------------------------------------------------------------------------------------------------------------------------------
BUF_RX = re.compile(r"(\S+)\s+(model|KV|compute|RS|output) buffer size\s*=\s*([0-9.]+) MiB")


def parse_buffers(log_text: str, device: str = "CUDA0") -> dict:
    """Suma, por tipo, los buffers que llama.cpp declara en la GPU (MiB). Un fallo de parseo devuelve {} (no se inventa)."""
    out: dict = {}
    for dev, kind, mib in BUF_RX.findall(log_text):
        if dev == device:
            out[kind] = round(out.get(kind, 0.0) + float(mib), 2)
    return out


def gpu_used_mib() -> int | None:
    rc, out = run_out(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], dict(os.environ), 20)
    try:
        return int(out.strip().splitlines()[0]) if rc == 0 else None
    except (ValueError, IndexError):
        return None


def vram_probe(binary: str, model: Path, wiki: Path, ctx: int, env: dict, log: Path) -> dict:
    """Carga el modelo con contexto `ctx` (KV f16, flash-attn, -b/-ub 512), procesa 1 chunk de ese tamano y devuelve el pico de memoria
    de la GPU muestreado con nvidia-smi (menos la linea base de antes de arrancar) y los buffers que declara llama.cpp."""
    import threading, time
    base_used = gpu_used_mib()
    peak = [base_used or 0]
    stop = threading.Event()

    def sampler():
        while not stop.is_set():
            u = gpu_used_mib()
            if u is not None:
                peak[0] = max(peak[0], u)
            time.sleep(0.5)
    th = threading.Thread(target=sampler, daemon=True)
    th.start()
    try:
        rc = C.sh([binary, "-m", str(model), "-f", str(wiki), "-c", str(ctx), "-b", "512", "-ub", "512", "--chunks", "1", "-ngl", "99", "-fa", "on"],
                  log, 1800, env)
    finally:
        stop.set()
        th.join(timeout=5)
    text = log.read_text(encoding="utf-8", errors="replace")
    res = {"ctx": ctx, "rc": rc, "buffers_mib": parse_buffers(text)}
    if rc == 0 and base_used is not None:
        res["peak_used_mib"] = peak[0]
        res["peak_minus_idle_mib"] = peak[0] - base_used
    else:
        res["error"] = f"rc={rc} base_used={base_used}"
    return res


def s5(spec: dict, jobdir: Path, work: Path) -> dict:
    import time
    vol = Path(os.environ.get("VOL", "/vol")) / "prelude"
    jobdir.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    man = json.loads((vol / "manifest.json").read_text(encoding="utf-8"))
    m2 = json.loads((vol / "manifest_s2.json").read_text(encoding="utf-8"))
    base = vol / man["base_kld"]["file"]
    if not base.exists() or base.stat().st_size != man["base_kld"]["size"] or fingerprint(base) != man["base_kld"]["fingerprint"]:
        raise SystemExit("NO SE MIDE: base.kld no coincide con el manifest de S1a")
    binary = tool_path("llama-perplexity")
    if not binary:
        raise SystemExit("NO SE MIDE: falta llama-perplexity")
    env = C.lib_env(binary)
    wiki = fetch_wiki(work)
    base = ensure_local(base, work / base.name)
    rf = jobdir / "results_s5.json"
    results = json.loads(rf.read_text(encoding="utf-8")) if rf.exists() else {"models": {}, "vram": {}}
    t0 = time.time()
    deadline = t0 + spec["budget_min"] * 60 - 60
    keys = spec["order"]
    miss = [k for k in keys if k not in m2["quants"]]
    if miss:
        raise SystemExit(f"NO SE MIDE: faltan en manifest_s2: {miss}")

    def local(k: str) -> Path:
        p = work / m2["quants"][k]["file"]
        if not p.exists():
            ensure_local(vol / "quants" / m2["quants"][k]["file"], p)
        mib = round(p.stat().st_size / 2**20, 1)
        if abs(mib - m2["quants"][k]["mib"]) > 0.2:
            raise SystemExit(f"{k}: tamano {mib} MiB distinto del manifest de S2 ({m2['quants'][k]['mib']})")
        return p

    def measure_one(m: dict) -> dict:
        t = time.time()
        k = m["key"]
        res: dict = {"kind": "own", "type": m2["quants"][k]["type"]}
        try:
            path = local(k)
            res["mib"] = round(path.stat().st_size / 2**20, 1)
            log = jobdir / f"log_{k}.txt"
            rc = C.sh(C.perplexity_cmd(binary, path, wiki, base, save_base=False), log, 3 * 3600, env)
            text = log.read_text(encoding="utf-8", errors="replace")
            res.update(C.parse_log(text))
            res["rc"] = rc
            if vocab_inconsistent(text):
                for kk in ("kld", "ppl_q", "same_top_pct"):
                    res.pop(kk, None)
                res["error"] = "INVALIDA: vocabulario inconsistente con el base.kld"
        except SystemExit as e:
            res["error"] = str(e)
        res["elapsed_s"] = round(time.time() - t)
        write_json(rf, dict(results, models=dict(results["models"], **{k: res})))
        return res

    run_s1b([{"key": k} for k in keys], results, deadline, time.time, measure_one, est_per_model_s=spec.get("est_per_model_s", 420.0))
    write_json(rf, results)
    # VRAM (obligatoria: sin ella el resultado es clase G); solo de lo ya medido, reanudable
    for k in keys:
        for ctx in spec["vram_ctx"]:
            tag = f"{k}@{ctx}"
            if tag in results["vram"] and "peak_used_mib" in results["vram"][tag]:
                continue
            if time.time() + 120 > deadline + 60:
                results["vram_stopped_by_time"] = True
                break
            try:
                results["vram"][tag] = vram_probe(binary, local(k), wiki, ctx, env, jobdir / f"vram_{k}_{ctx}.log")
            except SystemExit as e:
                results["vram"][tag] = {"error": str(e)}
            write_json(rf, results)
    n_ok = sum(1 for v in results["models"].values() if "kld" in v)
    n_v = sum(1 for v in results["vram"].values() if "peak_used_mib" in v)
    full = n_ok == len(keys) and n_v == len(keys) * len(spec["vram_ctx"])
    print(json.dumps({"s5": "OK" if full else "PARCIAL", "kld_medidos": n_ok, "vram_medidos": n_v}))
    if not full:
        raise SystemExit("S5 PARCIAL: relanzar con OK para continuar (reanuda sin repetir lo medido)")
    return results



# ---------------------------------------------------------------------------------------------------------------------------------
# own: recrea las cuantizaciones propias de S1b (se borraron tras medirlas), las PERSISTE y verifica que reproducen el KLD medido
# ---------------------------------------------------------------------------------------------------------------------------------
def own_verdict(kld: float, expected: float, mib: float, expected_mib: float, tol_kld: float = 2e-6, tol_mib: float = 0.1) -> dict:
    return {"kld_diff": round(kld - expected, 6), "mib_diff": round(mib - expected_mib, 2),
            "identical": abs(kld - expected) <= tol_kld and abs(mib - expected_mib) <= tol_mib}


def own(spec: dict, jobdir: Path, work: Path) -> dict:
    import time
    vol = Path(os.environ.get("VOL", "/vol")) / "prelude"
    qdir = vol / "quants"
    qdir.mkdir(parents=True, exist_ok=True)
    jobdir.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    man = json.loads((vol / "manifest.json").read_text(encoding="utf-8"))
    src, base = vol / man["bf16"]["file"], vol / man["base_kld"]["file"]
    for p, m in ((src, man["bf16"]), (base, man["base_kld"])):
        if not p.exists() or p.stat().st_size != m["size"] or fingerprint(p) != m["fingerprint"]:
            raise SystemExit(f"NO SE MIDE: {p.name} no coincide con el manifest de S1a")
    binary, qbin = tool_path("llama-perplexity"), tool_path("llama-quantize")
    if not (binary and qbin):
        raise SystemExit("NO SE MIDE: faltan llama-perplexity o llama-quantize")
    env = C.lib_env(binary)
    wiki = fetch_wiki(work)
    bf16, base = ensure_local(src, work / src.name), ensure_local(base, work / base.name)
    res: dict = {"models": {}}
    rf = jobdir / "results_own.json"
    for m in spec["models"]:
        t = time.time()
        k = m["key"]
        dst = work / f"{k}.gguf"
        r: dict = {"type": m["type"]}
        rc = C.sh(quant_cmd(qbin, bf16, dst, m["type"], ncpu()), jobdir / f"quantize_{k}.log", 3600, env)
        if rc != 0 or not dst.exists():
            r["error"] = f"llama-quantize rc={rc}"
        else:
            r["mib"] = round(dst.stat().st_size / 2**20, 1)
            r["sha256"] = C.sha256_file(dst)
            persist(dst, qdir / f"{k}.gguf")                     # ENTREGABLE: no se borra del Volume
            log = jobdir / f"log_{k}.txt"
            rc = C.sh(C.perplexity_cmd(binary, dst, wiki, base, save_base=False), log, 3600, env)
            text = log.read_text(encoding="utf-8", errors="replace")
            r.update(C.parse_log(text))
            if vocab_inconsistent(text) or "kld" not in r:
                r["error"] = "medicion invalida o fallida"
            else:
                r["verify"] = own_verdict(r["kld"], m["expected_kld"], r["mib"], m["expected_mib"])
        dst.unlink(missing_ok=True)                              # la copia local de trabajo; la del Volume se queda
        r["elapsed_s"] = round(time.time() - t)
        res["models"][k] = r
        write_json(rf, res)
    write_json(vol / "manifest_own.json", {k: {"file": f"{k}.gguf", "mib": v.get("mib"), "sha256": v.get("sha256"), "type": v["type"]} for k, v in res["models"].items()})
    ok = all(v.get("verify", {}).get("identical") for v in res["models"].values())
    print(json.dumps({"own": "OK" if ok else "REVISAR", "identical": {k: v.get("verify", {}).get("identical") for k, v in res["models"].items()}}))
    if not ok:
        raise SystemExit("REVISAR: alguna cuantizacion no reproduce el KLD/tamano medido en S1b (ficheros conservados en el Volume)")
    return res



def load_spec(job: str) -> dict:
    return json.loads((Path(__file__).resolve().parent / "jobs" / f"{job}.json").read_text(encoding="utf-8"))["sources"]


def main() -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    for f in ("selftest", "probe", "s1a", "s1b", "s2", "s5", "own", "dry_run"):
        g.add_argument("--" + f.replace("_", "-"), action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    jobdir, work = Path(os.environ.get("JOB_DIR", "out")), Path("/tmp/prelude_work")
    if a.probe:
        probe(load_spec("b5_prelude_probe"), jobdir, Path("/tmp/prelude_probe"))
    elif a.s1a:
        s1a(load_spec("b5_prelude_s1a"), jobdir, work)
    elif a.s1b:
        s1b(load_spec("b5_prelude_s1b"), jobdir, work)
    elif a.s2:
        s2(load_spec("b5_prelude_s2"), jobdir, work)
    elif a.s5:
        s5(load_spec("b5_prelude_s5"), jobdir, work)
    elif a.own:
        own(load_spec("b5_prelude_own"), jobdir, work)
    else:
        sp = load_spec("b5_prelude_s1b")
        for i, m in enumerate(sp["models"], 1):
            print(f"{i:2d}. {m['key']:22s} {m['kind']:4s} {m.get('type') or m.get('file'):28s} ~{m.get('mib', '?')} MiB")
        print(f"presupuesto de tiempo de S1b: {sp['budget_min']} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
