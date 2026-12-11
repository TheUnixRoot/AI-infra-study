"""Pluggable remote synchronization backend for benchmark results and logs.

Supports:
  - none  : no-op (always succeeds)
  - local : persistent mounted directory (shutil copy)
  - s3/r2 : S3-compatible object storage (Scaleway S3, AWS S3, Cloudflare R2) via boto3 or aws CLI
  - gcs   : Google Cloud Storage via gsutil / gcloud storage
  - hf    : Private or public Hugging Face repo/dataset via huggingface_hub
"""
from __future__ import annotations

import logging
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

logger = logging.getLogger("bench.sync")

MULTIPART_THRESHOLD_BYTES = 64 * 1024 * 1024
MULTIPART_CHUNKSIZE_BYTES = 64 * 1024 * 1024


@dataclass
class SyncConfig:
    backend: str = "none"
    dest: str = ""

    @classmethod
    def from_env_and_dict(cls, cfg: dict | None = None) -> "SyncConfig":
        cfg = cfg or {}
        backend = (os.environ.get("SYNC_BACKEND") or cfg.get("backend") or "none").strip().lower()
        dest = (os.environ.get("SYNC_DEST") or cfg.get("dest") or "").strip()
        if backend == "hf" and not dest:
            dest = (os.environ.get("HF_RESULTS_REPO") or "").strip()
        return cls(backend=backend, dest=dest)


def _parse_s3_uri(uri: str) -> tuple[str, str]:
    parsed = urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc:
        raise ValueError(f"Invalid S3 URI (expected s3://bucket/prefix): {uri!r}")
    return parsed.netloc, parsed.path.lstrip("/").rstrip("/")


def _iter_files(local_dir: Path) -> list[tuple[Path, str]]:
    if not local_dir.exists():
        return []
    out: list[tuple[Path, str]] = []
    for p in sorted(local_dir.rglob("*")):
        if p.is_file() and not p.name.endswith((".tmp", ".part")):
            rel = p.relative_to(local_dir).as_posix()
            out.append((p, rel))
    return out


class SyncManager:
    def __init__(self, config: SyncConfig):
        self.config = config

    @property
    def enabled(self) -> bool:
        return self.config.backend not in ("", "none")

    def push_dir(self, local_dir: Path, remote_subdir: str) -> bool:
        """Upload all files in `local_dir` under `<dest>/<remote_subdir>/`. Returns True on success."""
        backend = self.config.backend
        if backend in ("", "none"):
            return True
        if not self.config.dest:
            logger.error("SYNC_BACKEND=%s requires SYNC_DEST to be set.", backend)
            return False
        if not local_dir.exists():
            logger.warning("Local dir %s does not exist; skipping push.", local_dir)
            return True

        try:
            if backend == "local":
                return self._push_local(local_dir, remote_subdir)
            if backend in ("s3", "r2"):
                return self._push_s3(local_dir, remote_subdir)
            if backend == "gcs":
                return self._push_gcs(local_dir, remote_subdir)
            if backend == "hf":
                return self._push_hf(local_dir, remote_subdir)
            logger.error("Unsupported SYNC_BACKEND: %s", backend)
            return False
        except Exception as exc:  # noqa: BLE001
            logger.exception("Remote sync push failed (%s): %s", backend, exc)
            return False

    def pull_results(self, local_results_dir: Path) -> bool:
        """Download previously completed results from remote into `local_results_dir`."""
        backend = self.config.backend
        if backend in ("", "none") or not self.config.dest:
            return True
        local_results_dir.mkdir(parents=True, exist_ok=True)
        try:
            if backend == "local":
                src = Path(self.config.dest) / "results"
                if src.exists():
                    shutil.copytree(src, local_results_dir, dirs_exist_ok=True)
                return True
            if backend in ("s3", "r2"):
                return self._pull_s3(local_results_dir)
            if backend == "gcs":
                return self._pull_gcs(local_results_dir)
            if backend == "hf":
                return self._pull_hf(local_results_dir)
            return False
        except Exception as exc:  # noqa: BLE001
            logger.warning("Remote pull skipped/failed (%s): %s", backend, exc)
            return False

    def _push_local(self, local_dir: Path, remote_subdir: str) -> bool:
        target = Path(self.config.dest) / remote_subdir
        target.mkdir(parents=True, exist_ok=True)
        for src, rel in _iter_files(local_dir):
            dst = target / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        logger.info("Synced %s -> %s", local_dir, target)
        return True

    def _s3_client(self):
        import boto3
        from boto3.s3.transfer import TransferConfig

        endpoint = os.environ.get("AWS_ENDPOINT_URL") or None
        region = os.environ.get("AWS_DEFAULT_REGION") or None
        client = boto3.client("s3", endpoint_url=endpoint, region_name=region)
        tcfg = TransferConfig(
            multipart_threshold=MULTIPART_THRESHOLD_BYTES,
            multipart_chunksize=MULTIPART_CHUNKSIZE_BYTES,
            max_concurrency=8,
        )
        return client, tcfg

    def _push_s3(self, local_dir: Path, remote_subdir: str) -> bool:
        bucket, prefix = _parse_s3_uri(self.config.dest)
        base_key = f"{prefix}/{remote_subdir}".strip("/")
        try:
            client, tcfg = self._s3_client()
            files = _iter_files(local_dir)
            for src, rel in files:
                key = f"{base_key}/{rel}" if base_key else rel
                client.upload_file(str(src), bucket, key, Config=tcfg)
            logger.info("Synced %d file(s) to s3://%s/%s", len(files), bucket, base_key)
            return True
        except ImportError:
            # Fallback to aws CLI if boto3 is unavailable
            aws_bin = shutil.which("aws")
            if not aws_bin:
                raise RuntimeError("Neither boto3 nor aws CLI is installed for S3 sync.")
            target_uri = f"s3://{bucket}/{base_key}/" if base_key else f"s3://{bucket}/"
            cmd = [aws_bin, "s3", "sync", str(local_dir), target_uri, "--only-show-errors"]
            endpoint = os.environ.get("AWS_ENDPOINT_URL")
            if endpoint:
                cmd.extend(["--endpoint-url", endpoint])
            res = subprocess.run(cmd, check=False, capture_output=True, text=True)
            if res.returncode != 0:
                logger.error("aws s3 sync failed: %s", res.stderr.strip())
                return False
            return True

    def _pull_s3(self, local_results_dir: Path) -> bool:
        bucket, prefix = _parse_s3_uri(self.config.dest)
        results_prefix = f"{prefix}/results/".lstrip("/")
        try:
            client, _ = self._s3_client()
            paginator = client.get_paginator("list_objects_v2")
            count = 0
            for page in paginator.paginate(Bucket=bucket, Prefix=results_prefix):
                for obj in page.get("Contents", []):
                    key = obj["Key"]
                    rel = key[len(results_prefix) :].lstrip("/")
                    if not rel:
                        continue
                    dst = local_results_dir / rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    client.download_file(bucket, key, str(dst))
                    count += 1
            logger.info("Pulled %d file(s) from s3://%s/%s", count, bucket, results_prefix)
            return True
        except ImportError:
            aws_bin = shutil.which("aws")
            if not aws_bin:
                return False
            src_uri = f"s3://{bucket}/{results_prefix}"
            cmd = [aws_bin, "s3", "sync", src_uri, str(local_results_dir), "--only-show-errors"]
            endpoint = os.environ.get("AWS_ENDPOINT_URL")
            if endpoint:
                cmd.extend(["--endpoint-url", endpoint])
            res = subprocess.run(cmd, check=False, capture_output=True, text=True)
            return res.returncode == 0

    def _push_gcs(self, local_dir: Path, remote_subdir: str) -> bool:
        dest_uri = f"{self.config.dest.rstrip('/')}/{remote_subdir}"
        gsutil = shutil.which("gsutil")
        gcloud = shutil.which("gcloud")
        if gcloud:
            cmd = [gcloud, "storage", "rsync", "-r", str(local_dir), dest_uri]
        elif gsutil:
            cmd = [gsutil, "-m", "rsync", "-r", str(local_dir), dest_uri]
        else:
            raise RuntimeError("Neither gcloud nor gsutil is installed for GCS sync.")
        res = subprocess.run(cmd, check=False, capture_output=True, text=True)
        if res.returncode != 0:
            logger.error("GCS sync failed: %s", res.stderr.strip())
            return False
        logger.info("Synced %s -> %s", local_dir, dest_uri)
        return True

    def _pull_gcs(self, local_results_dir: Path) -> bool:
        src_uri = f"{self.config.dest.rstrip('/')}/results"
        gcloud = shutil.which("gcloud")
        gsutil = shutil.which("gsutil")
        if gcloud:
            cmd = [gcloud, "storage", "rsync", "-r", src_uri, str(local_results_dir)]
        elif gsutil:
            cmd = [gsutil, "-m", "rsync", "-r", src_uri, str(local_results_dir)]
        else:
            return False
        res = subprocess.run(cmd, check=False)
        return res.returncode == 0

    def _push_hf(self, local_dir: Path, remote_subdir: str) -> bool:
        from huggingface_hub import HfApi

        token = os.environ.get("HF_TOKEN") or None
        repo_type = os.environ.get("HF_RESULTS_REPO_TYPE", "dataset")
        api = HfApi(token=token)
        api.create_repo(repo_id=self.config.dest, repo_type=repo_type, private=True, exist_ok=True)
        api.upload_folder(
            folder_path=str(local_dir),
            path_in_repo=remote_subdir.strip("/"),
            repo_id=self.config.dest,
            repo_type=repo_type,
            commit_message=f"Sync benchmark outputs: {remote_subdir}",
        )
        logger.info("Uploaded %s -> hf://%s/%s", local_dir, self.config.dest, remote_subdir)
        return True

    def _pull_hf(self, local_results_dir: Path) -> bool:
        from huggingface_hub import snapshot_download

        token = os.environ.get("HF_TOKEN") or None
        repo_type = os.environ.get("HF_RESULTS_REPO_TYPE", "dataset")
        snap = Path(
            snapshot_download(
                repo_id=self.config.dest,
                repo_type=repo_type,
                allow_patterns=["results/**"],
                token=token,
            )
        )
        remote_res = snap / "results"
        if remote_res.exists():
            shutil.copytree(remote_res, local_results_dir, dirs_exist_ok=True)
        return True
