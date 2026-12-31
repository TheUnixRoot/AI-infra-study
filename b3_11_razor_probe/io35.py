"""HTTP-Range access to single tensors / single layers of a safetensors repo on Hugging Face.

Nothing is cached besides the headers: a layer is downloaded into memory, used and released, so the
35B trunk (~70 GB) never sits on disk.
"""
from __future__ import annotations

import json
import re
import struct
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urljoin, urlparse

import requests
import torch

_DT = {"BF16": torch.bfloat16, "F32": torch.float32, "I64": torch.int64, "F16": torch.float16}
_SPAN = 32 * 1024 * 1024
_local = threading.local()


def _session() -> requests.Session:
    if not hasattr(_local, "s"):
        _local.s = requests.Session()
    return _local.s


_resolved: dict[str, tuple[str, float]] = {}
_resolve_lock = threading.Lock()


def _retry_after(r) -> float:
    """Seconds to wait on a 429: Retry-After, or the reset time of the Hub's RateLimit header."""
    if r.headers.get("Retry-After"):
        return float(r.headers["Retry-After"])
    m = re.search(r";t=(\d+)", r.headers.get("RateLimit", ""))
    return float(m.group(1)) + 1 if m else 0.0


def resolve(url: str, tries: int = 12) -> str:
    """Follow the Hub redirect once and reuse the signed CDN URL, so ranges do not count as Hub requests."""
    with _resolve_lock:
        hit = _resolved.get(url)
        if hit and time.time() - hit[1] < 1800:
            return hit[0]
        cur = url
        for attempt in range(tries):
            r = _session().head(cur, allow_redirects=False, timeout=60)
            if r.status_code in (301, 302, 303, 307, 308):
                cur = urljoin(cur, r.headers["Location"])
                if urlparse(cur).netloc != "huggingface.co":
                    break
                continue
            if r.status_code == 200:
                break
            wait = _retry_after(r) or min(300, 5 * 2 ** attempt)
            print(f"[io35] HTTP {r.status_code} resolving, waiting {wait:.0f}s", flush=True)
            time.sleep(wait)
        else:
            raise IOError(f"could not resolve {url}")
        _resolved[url] = (cur, time.time())
        return cur


def get_range(url: str, a: int, b: int, tries: int = 10) -> bytes:
    """Bytes [a, b) of url, retried with backoff."""
    last = None
    for attempt in range(tries):
        try:
            r = _session().get(resolve(url), headers={"Range": f"bytes={a}-{b - 1}"}, timeout=(30, 300))
            if r.status_code == 206 and len(r.content) == b - a:
                return r.content
            last = f"HTTP {r.status_code}, {len(r.content)} of {b - a} bytes"
            wait = _retry_after(r) if r.status_code == 429 else 0.0
            if r.status_code in (401, 403, 404):
                _resolved.pop(url, None)
        except requests.RequestException as exc:
            last, wait = repr(exc), 0.0
            _local.__dict__.pop("s", None)
        time.sleep(wait or min(60, 2 ** attempt))
    raise IOError(f"range {a}-{b} of {url} failed: {last}")


def get_file(url: str, tries: int = 10) -> bytes:
    """Whole small file, same retry rules."""
    last = None
    for attempt in range(tries):
        r = _session().get(resolve(url), timeout=(30, 300))
        if r.status_code == 200:
            return r.content
        last = r.status_code
        _resolved.pop(url, None)
        time.sleep(_retry_after(r) or min(60, 2 ** attempt))
    raise IOError(f"{url}: HTTP {last}")


class Repo:
    def __init__(self, repo: str, cache: Path, revision: str = "main", workers: int = 6):
        self.base = f"https://huggingface.co/{repo}/resolve/{revision}/"
        self.workers = workers
        cache.mkdir(parents=True, exist_ok=True)
        hdr_file = cache / f"{repo.replace('/', '--')}@{revision}.headers.json"
        if hdr_file.is_file():
            self.tensors = json.loads(hdr_file.read_text())
            return
        index = json.loads(get_file(self.base + "model.safetensors.index.json"))
        shards = sorted(set(index["weight_map"].values()))

        def header(shard):
            n = struct.unpack("<Q", get_range(self.base + shard, 0, 8))[0]
            h = json.loads(get_range(self.base + shard, 8, 8 + n))
            h.pop("__metadata__", None)
            return {k: [shard, 8 + n + v["data_offsets"][0], 8 + n + v["data_offsets"][1], v["dtype"], v["shape"]]
                    for k, v in h.items()}

        self.tensors = {}
        with ThreadPoolExecutor(workers) as ex:
            for part in ex.map(header, shards):
                self.tensors.update(part)
        hdr_file.write_text(json.dumps(self.tensors))

    def fetch(self, names: list[str]) -> dict[str, torch.Tensor]:
        """Download the named tensors (parallel 32 MiB spans) into fresh torch tensors."""
        out, jobs = {}, []
        for n in names:
            shard, a, b, dt, shape = self.tensors[n]
            buf = bytearray(b - a)
            out[n] = (buf, dt, shape)
            for s in range(a, b, _SPAN):
                jobs.append((shard, s, min(s + _SPAN, b), buf, a))

        def run(job):
            shard, s, e, buf, a = job
            buf[s - a:e - a] = get_range(self.base + shard, s, e)

        with ThreadPoolExecutor(self.workers) as ex:
            list(ex.map(run, jobs))
        return {n: torch.frombuffer(buf, dtype=_DT[dt]).reshape(shape) if buf else torch.empty(shape, dtype=_DT[dt])
                for n, (buf, dt, shape) in out.items()}

    def names(self, prefix: str) -> list[str]:
        return sorted(n for n in self.tensors if n.startswith(prefix))
