#!/usr/bin/env python3
"""Download specific Gemma 4 GGUF checkpoints strictly inside D:\\ (never touching C:)."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TMP_ROOT = ROOT / ".tmp"
HF_HOME = TMP_ROOT / "hf_home"
HF_HUB_CACHE = HF_HOME / "hub"
HF_XET_CACHE = TMP_ROOT / "hf_xet"
MODELS_DIR = ROOT / "models"
ANATOMY_JSON = ROOT / "gemma4_anatomy.json"

for env_dir in (TMP_ROOT, HF_HOME, HF_HUB_CACHE, HF_XET_CACHE, MODELS_DIR):
    env_dir.mkdir(parents=True, exist_ok=True)

# Must be set before importing huggingface_hub or tempfile users so C: receives zero bytes.
os.environ["HF_HOME"] = str(HF_HOME)
os.environ["HUGGINGFACE_HUB_CACHE"] = str(HF_HUB_CACHE)
os.environ["HF_HUB_CACHE"] = str(HF_HUB_CACHE)
os.environ["HF_XET_CACHE"] = str(HF_XET_CACHE)
os.environ["TMP"] = str(TMP_ROOT)
os.environ["TEMP"] = str(TMP_ROOT)
os.environ["TMPDIR"] = str(TMP_ROOT)

from huggingface_hub import HfApi, hf_hub_download  # noqa: E402


MODEL_SOURCE_MAP: dict[tuple[str, str], list[str]] = {
    ("gemma4_e2b", "qat"): ["gemma4_e2b_qat_f16"],
    ("gemma4_e2b", "bf16"): ["gemma4_e2b_bf16"],
    ("gemma4_e4b", "qat"): ["gemma4_e4b_qat_f16"],
    ("gemma4_e4b", "bf16"): ["gemma4_e4b_bf16"],
}

Q4_REF_KEY: dict[str, str] = {
    "gemma4_e2b": "gemma4_e2b_qat_q4_0_google",
    "gemma4_e4b": "gemma4_e4b_qat_q4_0_google",
}


def gib(n_bytes: int) -> float:
    return n_bytes / (1024 ** 3)


def check_drive_headroom(path: Path, required_bytes: int, safety_gib: float = 3.0) -> None:
    usage = shutil.disk_usage(path)
    needed = required_bytes + int(safety_gib * (1024 ** 3))
    print(
        f"[disk] Target={path.drive or path} free={gib(usage.free):.2f} GiB | "
        f"download={gib(required_bytes):.2f} GiB | safety={safety_gib:.1f} GiB"
    )
    if usage.free < needed:
        raise RuntimeError(
            f"Insufficient free space on {path}: {gib(usage.free):.2f} GiB free < "
            f"{gib(needed):.2f} GiB required ({gib(required_bytes):.2f} + {safety_gib:.1f} GiB guard)."
        )


def remote_file_size(api: HfApi, repo: str, filename: str) -> int:
    info = api.repo_info(repo_id=repo, files_metadata=True)
    for sib in info.siblings:
        if sib.rfilename == filename and sib.size is not None:
            return int(sib.size)
    raise RuntimeError(f"File {filename!r} not found or missing size metadata in {repo}")


def download_one(api: HfApi, label: str, repo: str, filename: str, expected_size: int) -> Path:
    dest = MODELS_DIR / filename
    if dest.exists() and dest.stat().st_size == expected_size:
        print(f"[skip] {label}: already present at {dest} ({gib(expected_size):.2f} GiB)")
        return dest

    print(f"[download] {label}: {repo}/{filename} ({gib(expected_size):.2f} GiB) -> {MODELS_DIR}")
    downloaded = Path(
        hf_hub_download(
            repo_id=repo,
            filename=filename,
            local_dir=str(MODELS_DIR),
        )
    )
    actual_size = downloaded.stat().st_size
    if actual_size != expected_size:
        raise RuntimeError(
            f"Size mismatch for {downloaded}: expected {expected_size} B, got {actual_size} B"
        )
    print(f"[ok] {label}: {downloaded} ({actual_size} B, {gib(actual_size):.3f} GiB)")
    return downloaded


def prune_xet_cache() -> None:
    if HF_XET_CACHE.exists():
        shutil.rmtree(HF_XET_CACHE, ignore_errors=True)
        HF_XET_CACHE.mkdir(parents=True, exist_ok=True)
    dl_cache = MODELS_DIR / ".cache"
    if dl_cache.exists():
        # Metadata-only files can stay or incomplete temp chunks get pruned cleanly
        incomplete = list(dl_cache.rglob("*.incomplete"))
        for p in incomplete:
            p.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-tag",
        choices=("gemma4_e2b", "gemma4_e4b"),
        default="gemma4_e2b",
    )
    parser.add_argument(
        "--source-type",
        choices=("bf16", "qat"),
        default="qat",
    )
    parser.add_argument(
        "--with-q4-ref",
        action="store_true",
        help="Also download Google's official QAT Q4_0 GGUF reference for the model tag.",
    )
    parser.add_argument(
        "--only-q4-ref",
        action="store_true",
        help="Download only the official QAT Q4_0 reference.",
    )
    parser.add_argument(
        "--safety-gib",
        type=float,
        default=3.0,
        help="Minimum free headroom on destination drive after download.",
    )
    args = parser.parse_args()

    if not ANATOMY_JSON.exists():
        raise FileNotFoundError(f"Missing {ANATOMY_JSON}; run inspect_gemma4.py first.")
    anatomy = json.loads(ANATOMY_JSON.read_text(encoding="utf-8"))["models"]

    keys: list[str] = []
    if not args.only_q4_ref:
        keys.extend(MODEL_SOURCE_MAP[(args.model_tag, args.source_type)])
    if args.with_q4_ref or args.only_q4_ref:
        keys.append(Q4_REF_KEY[args.model_tag])

    api = HfApi()
    plan: list[tuple[str, str, str, int]] = []
    pending_bytes = 0
    for key in keys:
        entry = anatomy[key]
        repo = entry["repo"]
        filename = entry["filename"]
        size = remote_file_size(api, repo, filename)
        dest = MODELS_DIR / filename
        if not (dest.exists() and dest.stat().st_size == size):
            pending_bytes += size
        plan.append((key, repo, filename, size))

    check_drive_headroom(MODELS_DIR, pending_bytes, safety_gib=args.safety_gib)

    for key, repo, filename, size in plan:
        download_one(api, key, repo, filename, size)

    prune_xet_cache()
    usage_d = shutil.disk_usage(MODELS_DIR)
    print(f"[disk-after] {MODELS_DIR.drive or MODELS_DIR} free={gib(usage_d.free):.2f} GiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
