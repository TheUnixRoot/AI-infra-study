"""Publica Qwen4-9B-A3B en Hugging Face en UN repo: v2 como tag + v3 en main.

Uso (token SOLO desde el entorno HF_TOKEN, nunca se imprime):
    python scripts/publish_hf.py --step 1     # v2 + README_v2 -> main, tag v2-zero-train
    python scripts/publish_hf.py --step 2     # v3 + GGUF + README_v3 -> main (borra residuos v2), tag v3-healed
    python scripts/publish_hf.py --verify     # verificacion via API (sin descargar pesos)
Cada paso es independiente y verifica sha256 LFS / blob id contra los ficheros locales.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi
from huggingface_hub.utils import HfHubHTTPError

REPO = "Theunixroot/Qwen4-9B-A3B"
ROOT = Path(__file__).resolve().parents[1]
V2 = ROOT / "out" / "Qwen4-9B-v2-BF16"
V3 = ROOT / "out" / "Qwen4-9B-v3-BF16"
GGUF = ROOT / "out" / "gguf" / "Qwen4-9B-v3-Q4_K_M.gguf"
CARD_V2 = ROOT / "hf_cards" / "README_v2.md"
CARD_V3 = ROOT / "hf_cards" / "README_v3.md"
MSG1 = "Add v2 zero-training structural pruning baseline (Qwen4-9B-A3B BF16)"
MSG2 = "Add v3 Level-1 healed model (BF16 + Q4_K_M) and update model card"
TAG1, TAG2 = "v2-zero-train", "v3-healed"
TIMES = ROOT / ".tmp" / "hf_publish_times.json"


def api() -> HfApi:
    tok = os.environ.get("HF_TOKEN", "").strip()
    if not tok:
        sys.exit("HF_TOKEN no esta en el entorno")
    return HfApi(token=tok)


def files_of(folder: Path) -> dict[str, Path]:
    return {p.relative_to(folder).as_posix(): p for p in sorted(folder.rglob("*")) if p.is_file()}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(16 << 20):
            h.update(b)
    return h.hexdigest()


def git_blob_id(p: Path) -> str:
    data = p.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def note_time(key: str, seconds: float) -> None:
    d = json.loads(TIMES.read_text()) if TIMES.exists() else {}
    d[key] = round(seconds, 1)
    TIMES.write_text(json.dumps(d, indent=1))


def remote_tree(a: HfApi, rev: str) -> dict[str, dict]:
    out = {}
    for e in a.list_repo_tree(REPO, revision=rev, recursive=True, expand=False):
        if getattr(e, "path", None) and e.__class__.__name__ == "RepoFile":
            out[e.path] = {"size": e.size, "blob_id": e.blob_id, "lfs": (e.lfs.sha256 if e.lfs else None)}
    return out


def check(a: HfApi, rev: str, local: dict[str, Path], readme_local: Path, extra: dict[str, Path] | None = None,
          exact: bool = True) -> bool:
    """Compara el arbol remoto de `rev` con los ficheros locales (sha256 LFS / blob id / tamano)."""
    exp = dict(local)
    exp.update(extra or {})
    exp["README.md"] = readme_local
    rt = remote_tree(a, rev)
    ok = True
    for rel, p in sorted(exp.items()):
        r = rt.get(rel)
        if r is None:
            print(f"  [{rev}] FALTA {rel}"); ok = False; continue
        if r["size"] != p.stat().st_size:
            print(f"  [{rev}] TAMANO distinto {rel}: {r['size']} vs {p.stat().st_size}"); ok = False; continue
        if r["lfs"]:
            if r["lfs"] != sha256(p):
                print(f"  [{rev}] SHA256 distinto {rel}"); ok = False
        elif r["blob_id"] != git_blob_id(p):
            print(f"  [{rev}] BLOB distinto {rel}"); ok = False
    if exact:
        for rel in sorted(set(rt) - set(exp) - {".gitattributes"}):
            print(f"  [{rev}] SOBRA {rel}"); ok = False
    n_lfs = sum(1 for r in rt.values() if r["lfs"])
    print(f"  [{rev}] ficheros={len(rt)} (LFS={n_lfs}) -> {'OK' if ok else 'FALLOS'}")
    return ok


def ensure_repo(a: HfApi) -> None:
    a.create_repo(REPO, repo_type="model", private=False, exist_ok=True)


def step1() -> None:
    a = api()
    ensure_repo(a)
    local = files_of(V2)
    ops = [CommitOperationAdd(path_in_repo=rel, path_or_fileobj=str(p)) for rel, p in local.items()]
    ops.append(CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=str(CARD_V2)))
    print(f"STEP 1: {len(ops)} ficheros, {sum(p.stat().st_size for p in local.values()) / 2**30:.2f} GiB", flush=True)
    t0 = time.time()
    info = a.create_commit(REPO, ops, commit_message=MSG1, repo_type="model")
    dt = time.time() - t0
    note_time("step1_upload_s", dt)
    sha = info.oid
    print(f"commit {sha} en {dt / 60:.1f} min", flush=True)
    a.create_tag(REPO, tag=TAG1, revision=sha, tag_message="v2 zero-training structural pruning baseline", repo_type="model")
    print(f"tag {TAG1} -> {sha}", flush=True)
    ok = check(a, TAG1, local, CARD_V2)
    print("VERIFICACION PASO 1:", "OK" if ok else "FALLOS")
    sys.exit(0 if ok else 1)


def step2() -> None:
    a = api()
    local = files_of(V3)
    extra = {GGUF.name: GGUF}
    new_paths = set(local) | set(extra) | {"README.md"}
    old = remote_tree(a, "main")
    stale = sorted(p for p in old if p not in new_paths and p != ".gitattributes")
    ops: list = [CommitOperationDelete(path_in_repo=p) for p in stale]
    ops += [CommitOperationAdd(path_in_repo=rel, path_or_fileobj=str(p)) for rel, p in {**local, **extra}.items()]
    ops.append(CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=str(CARD_V3)))
    total = sum(p.stat().st_size for p in [*local.values(), GGUF]) / 2**30
    print(f"STEP 2: borrar {stale}; subir {len(ops) - len(stale)} ficheros, {total:.2f} GiB", flush=True)
    t0 = time.time()
    info = a.create_commit(REPO, ops, commit_message=MSG2, repo_type="model")
    dt = time.time() - t0
    note_time("step2_upload_s", dt)
    sha = info.oid
    print(f"commit {sha} en {dt / 60:.1f} min", flush=True)
    a.create_tag(REPO, tag=TAG2, revision=sha, tag_message="v3 Level-1 healed model", repo_type="model")
    print(f"tag {TAG2} -> {sha}", flush=True)
    ok = check(a, "main", local, CARD_V3, extra)
    print("VERIFICACION PASO 2:", "OK" if ok else "FALLOS")
    sys.exit(0 if ok else 1)


def verify() -> None:
    a = api()
    ok = True
    refs = a.list_repo_refs(REPO, repo_type="model")
    print("tags:", [(t.name, t.target_commit[:10]) for t in refs.tags], "| branches:", [b.name for b in refs.branches])
    v2, v3 = files_of(V2), files_of(V3)
    ok &= check(a, TAG1, v2, CARD_V2)
    ok &= check(a, "main", v3, CARD_V3, {GGUF.name: GGUF})
    ok &= check(a, TAG2, v3, CARD_V3, {GGUF.name: GGUF})
    # los tags son anotados: list_repo_refs da el SHA del objeto tag; repo_info(revision=tag) da el commit
    main_sha = a.repo_info(REPO, revision="main").sha
    t2 = a.repo_info(REPO, revision=TAG2).sha
    print("main == v3-healed (commit):", main_sha == t2, main_sha[:12])
    ok &= main_sha == t2
    # el tag v2 NO debe contener el GGUF ni shards v3, y los shards v2 deben diferir de los v3
    r2, r3 = remote_tree(a, TAG1), remote_tree(a, "main")
    diff = [p for p in r2 if p.endswith(".safetensors") and r3.get(p, {}).get("lfs") == r2[p]["lfs"]]
    print("shards identicos entre v2 y main (debe ser 0):", len(diff))
    ok &= not diff
    print("GGUF en v2:", GGUF.name in r2, "| GGUF en main:", GGUF.name in r3)
    ok &= GGUF.name not in r2 and GGUF.name in r3
    for rev, card in ((TAG1, CARD_V2), ("main", CARD_V3)):
        p = a.hf_hub_download(REPO, "README.md", revision=rev, repo_type="model", cache_dir=str(ROOT / ".tmp" / "hf_cache"))
        same = Path(p).read_bytes() == card.read_bytes()
        print(f"README en {rev} == tarjeta local:", same)
        ok &= same
    print("VERIFICACION FINAL:", "OK" if ok else "FALLOS")
    print(f"https://huggingface.co/{REPO} | https://huggingface.co/{REPO}/tree/{TAG1} | https://huggingface.co/{REPO}/tree/{TAG2}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--step", type=int, choices=(1, 2))
    g.add_argument("--verify", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="solo lista que se subiria (sin red de escritura)")
    a_ = ap.parse_args()
    if a_.dry_run:
        for name, folder in (("v2", V2), ("v3", V3)):
            fs = files_of(folder)
            print(name, len(fs), "ficheros", f"{sum(p.stat().st_size for p in fs.values()) / 2**30:.2f} GiB")
        print("gguf", GGUF.exists(), "cards", CARD_V2.exists(), CARD_V3.exists())
        sys.exit(0)
    try:
        step1() if a_.step == 1 else step2() if a_.step == 2 else verify()
    except HfHubHTTPError as e:
        print("ERROR HF:", type(e).__name__, str(e)[:300])
        sys.exit(2)
