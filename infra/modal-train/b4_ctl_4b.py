#!/usr/bin/env python3
"""Control previo (§3) y frontera FQ de la familia Qwen3.5-4B con `llama-perplexity` (rúbrica v1.0, Anexo A1).

Mide, en UN solo arnés (llama.cpp oficial en una L4) y con los mismos 64 chunks de `wiki.test.raw` (`-c 512`):
  REF    Qwen3.5-4B-BF16 (unsloth): genera los logits base y el PPL de control (b).
  (c)    Q8_0 frente a REF: KLD < 0,01 o el job se detiene (un gate puede parar el pipeline, nunca avanzarlo).
  cand.  Exp007 (IQ2_XXS-mix, Theunixroot) y los puntos de la frontera FQ de unsloth: UD-IQ2_XXS, UD-IQ2_M, UD-Q2_K_XL, Q4_0, Q4_K_M.
No mide `Qwen3.5-4B-KLQAT-PQ2_0`: su formato PQ2_0 solo existe en el fork PrismML, no en llama.cpp oficial.

    python3 infra/modal-train/b4_ctl_4b.py --selftest    # offline, sin red, sin binario (lo corre el preflight)
    python3 infra/modal-train/b4_ctl_4b.py --dry-run     # imprime las órdenes sin ejecutar nada
    python3 infra/modal-train/b4_ctl_4b.py --run         # dentro del contenedor de Modal (lo lanza modal_app.py)

Todo se descarga con revisión y SHA256 fijados; cada GGUF se borra tras medirse. Salida en $JOB_DIR: results.json y un log por modelo.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import posixpath
import re
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

HF = "https://huggingface.co"
WIKI_ZIP = f"{HF}/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip"
WIKI_SHA256 = "173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08"   # el mismo corpus que las mediciones del 2B
CONTROL_C_MAX_KLD = 0.01                                                            # Anexo A1, control (c)
CHUNKS, CTX, BATCH = 64, 512, 128

REPOS = {"unsloth": "unsloth/Qwen3.5-4B-GGUF", "exp007": "Theunixroot/Qwen3.5-4B-Exp007-GTX1050-GGUF"}
# (clave, repo, fichero, MiB). Revisiones y SHA256 completos: jobs/b4_ctl_4b.json (API de Hugging Face, 2026-12-21).
MODELS = [
    ("ref_bf16", "unsloth", "Qwen3.5-4B-BF16.gguf", 8034),
    ("ctl_q8_0", "unsloth", "Qwen3.5-4B-Q8_0.gguf", 4275),
    ("exp007", "exp007", "Qwen3.5-4B-Exp007-IQ2_XXS-mix.gguf", 1448),
    ("fq_ud_iq2_xxs", "unsloth", "Qwen3.5-4B-UD-IQ2_XXS.gguf", 1450),
    ("fq_ud_iq2_m", "unsloth", "Qwen3.5-4B-UD-IQ2_M.gguf", 1678),
    ("fq_ud_q2_k_xl", "unsloth", "Qwen3.5-4B-UD-Q2_K_XL.gguf", 1851),
    ("fq_q4_0", "unsloth", "Qwen3.5-4B-Q4_0.gguf", 2464),
    ("fq_q4_k_m", "unsloth", "Qwen3.5-4B-Q4_K_M.gguf", 2614),
]

KLD = re.compile(r"Mean\s+KLD:\s+([0-9.]+)\s+±\s+([0-9.]+)")
PPLQ = re.compile(r"Mean PPL\(Q\)\s*:\s+([0-9.]+)\s+±\s+([0-9.]+)")
PPLB = re.compile(r"Mean PPL\(base\)\s*:\s+([0-9.]+)\s+±\s+([0-9.]+)")
SAME = re.compile(r"Same top p:\s+([0-9.]+)\s+±\s+([0-9.]+)\s*%")
FINAL = re.compile(r"Final estimate: PPL = ([0-9.]+) \+/- ([0-9.]+)")


def parse_log(text: str) -> dict:
    out = {}
    for k, rx in (("kld", KLD), ("ppl_q", PPLQ), ("ppl_base_scored", PPLB), ("same_top_pct", SAME), ("ppl_final", FINAL)):
        m = rx.search(text)
        if m:
            out[k] = float(m.group(1))
            out[k + "_se"] = float(m.group(2))
    return out


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def url_for(kind: str, revision: str, fname: str) -> str:
    return f"{HF}/{REPOS[kind]}/resolve/{revision}/{fname}"


def perplexity_cmd(binary: str, model: Path, wiki: Path, base_kld: Path, save_base: bool) -> list[str]:
    cmd = [binary, "-m", str(model), "-f", str(wiki), "-c", str(CTX), "-b", str(BATCH), "-ub", str(BATCH),
           "--chunks", str(CHUNKS), "-ngl", "99", "-fa", "on", "--kl-divergence-base", str(base_kld)]
    return cmd if save_base else cmd + ["--kl-divergence"]


def find_binary() -> str:
    for c in (shutil.which("llama-perplexity"), "/app/llama-perplexity", "/llama-perplexity"):
        if c and Path(c).exists():
            return c
    raise SystemExit("NO SE MIDE: no encuentro llama-perplexity en la imagen (revisar LLAMACPP_IMAGE en modal_app.py)")


def lib_env(binary: str) -> dict:
    """La imagen oficial no define LD_LIBRARY_PATH y llama-perplexity enlaza libllama-*.so (incidente 2026-12-21, rc=127)."""
    dirs = {posixpath.dirname(binary)}
    for root in ("/app", "/usr/local/lib", "/usr/lib"):
        if Path(root).is_dir():
            dirs |= {str(p.parent) for p in Path(root).rglob("libllama*.so*")}
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = ":".join(sorted(dirs) + [env.get("LD_LIBRARY_PATH", "")])
    return env


def sh(cmd: list[str], log: Path | None = None, timeout: int = 3600, env: dict | None = None) -> int:
    if log is None:
        return subprocess.run(cmd, timeout=timeout, env=env).returncode
    with open(log, "w", encoding="utf-8") as fh:
        return subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, timeout=timeout, env=env).returncode


def download(url: str, dest: Path, want_sha: str) -> None:
    rc = sh(["curl", "-fL", "--retry", "3", "-s", "-o", str(dest), url])
    if rc != 0:
        raise SystemExit(f"NO SE MIDE: falló la descarga {url} (rc={rc})")
    got = sha256_file(dest)
    if got != want_sha:
        raise SystemExit(f"NO SE MIDE: SHA256 de {dest.name} no coincide: {got[:12]} != {want_sha[:12]}")


def run(spec: dict, jobdir: Path, work: Path) -> dict:
    work.mkdir(parents=True, exist_ok=True)
    jobdir.mkdir(parents=True, exist_ok=True)
    binary = find_binary()
    env = lib_env(binary)
    ver = subprocess.run([binary, "--version"], capture_output=True, text=True, env=env)
    (jobdir / "llama_version.txt").write_text((ver.stdout + ver.stderr)[-2000:], encoding="utf-8")
    if ver.returncode != 0:     # falla ANTES de bajar 22 GB: el binario tiene que arrancar y ver la GPU
        raise SystemExit(f"NO SE MIDE: {binary} --version rc={ver.returncode}: {(ver.stdout + ver.stderr)[-400:]}")
    revs, shas = spec["revisions"], spec["sha256"]
    # corpus: mismo texto que las mediciones del 2B (SHA fijado)
    z = work / "wiki.zip"
    if sh(["curl", "-fL", "--retry", "3", "-s", "-o", str(z), WIKI_ZIP]) != 0:
        raise SystemExit("NO SE MIDE: falló la descarga de wikitext-2")
    with zipfile.ZipFile(z) as zf:
        member = next(n for n in zf.namelist() if n.endswith("wiki.test.raw"))
        wiki = work / "wiki.test.raw"
        wiki.write_bytes(zf.read(member))
    if sha256_file(wiki) != WIKI_SHA256:
        raise SystemExit("NO SE MIDE: wiki.test.raw no coincide con el corpus fijado")
    base_kld = work / "base.kld"
    results: dict = {"binary": binary, "chunks": CHUNKS, "ctx": CTX, "models": {}}
    t0 = time.time()
    for key, kind, fname, mib in MODELS:
        gguf = work / fname
        download(url_for(kind, revs[kind], fname), gguf, shas[fname])
        log = jobdir / f"log_{key}.txt"
        rc = sh(perplexity_cmd(binary, gguf, wiki, base_kld, save_base=(key == "ref_bf16")), log, env=env)
        res = parse_log(log.read_text(encoding="utf-8", errors="replace"))
        res.update({"file": fname, "mib": mib, "rc": rc, "elapsed_s": round(time.time() - t0)})
        results["models"][key] = res
        gguf.unlink(missing_ok=True)
        (jobdir / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
        if rc != 0:
            raise SystemExit(f"{key}: llama-perplexity rc={rc} (ver {log.name}); se detiene")
        if key == "ctl_q8_0":
            ok = res.get("kld", 1.0) < CONTROL_C_MAX_KLD
            results["control_c"] = {"kld": res.get("kld"), "max": CONTROL_C_MAX_KLD, "pass": ok}
            if not ok:
                (jobdir / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
                raise SystemExit(f"CONTROL (c) FALLIDO: KLD {res.get('kld')} >= {CONTROL_C_MAX_KLD}. La familia es no evaluable; se detiene")
    ref = results["models"]["ref_bf16"]
    results["control_b"] = {"ppl_final": ref.get("ppl_final"), "ppl_scored": results["models"]["ctl_q8_0"].get("ppl_base_scored")}
    (jobdir / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    return results


SAMPLE = """Mean PPL(Q)                   :  12.072221 ±   0.263544
Mean PPL(base)                :  12.048786 ±   0.262584
Mean    KLD:   0.000963 ±   0.000011
Same top p: 98.266 ± 0.102 %
I Final estimate: PPL = 12.0565 +/- 0.26310"""


def selftest() -> int:
    assert len(MODELS) == 8 and MODELS[0][0] == "ref_bf16" and MODELS[1][0] == "ctl_q8_0", "REF primero y el control (c) segundo"
    assert len({m[0] for m in MODELS}) == len(MODELS)
    p = parse_log(SAMPLE)
    assert abs(p["kld"] - 0.000963) < 1e-12 and abs(p["same_top_pct"] - 98.266) < 1e-9 and abs(p["ppl_final"] - 12.0565) < 1e-9
    cmd = perplexity_cmd("llama-perplexity", Path("m.gguf"), Path("w.raw"), Path("b.kld"), save_base=True)
    assert "--kl-divergence" not in cmd and "--kl-divergence-base" in cmd and "--chunks" in cmd and cmd[cmd.index("--chunks") + 1] == "64"
    assert "--kl-divergence" in perplexity_cmd("x", Path("m"), Path("w"), Path("b"), save_base=False)
    assert url_for("unsloth", "rev", "f.gguf").startswith(f"{HF}/unsloth/Qwen3.5-4B-GGUF/resolve/rev/")
    assert "LD_LIBRARY_PATH" in lib_env("/app/llama-perplexity") and "/app" in lib_env("/app/llama-perplexity")["LD_LIBRARY_PATH"]
    assert CONTROL_C_MAX_KLD == 0.01 and CHUNKS == 64 and CTX == 512
    print("selftest OK")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--selftest", action="store_true")
    g.add_argument("--dry-run", action="store_true")
    g.add_argument("--run", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    here = Path(__file__).resolve().parent
    spec = json.loads((here / "jobs" / "b4_ctl_4b.json").read_text(encoding="utf-8"))["sources"]
    if a.dry_run:
        for key, kind, fname, mib in MODELS:
            print(f"{key:14s} {mib:5d} MiB  {url_for(kind, spec['revisions'][kind], fname)}")
        print(" ".join(perplexity_cmd("llama-perplexity", Path("<gguf>"), Path("wiki.test.raw"), Path("base.kld"), True)))
        return 0
    return 0 if run(spec, Path(os.environ.get("JOB_DIR", "out")), Path("/tmp/ctl4b")) else 1


if __name__ == "__main__":
    sys.exit(main())
