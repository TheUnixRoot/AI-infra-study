"""Assemble a pruned, zero-training Qwen4 as a GGUF, tensor by tensor from Hugging Face.

  python build_gguf.py --llama /path/to/llama.cpp --work DIR --out DIR/model-q8_0.gguf [--rule reapsum128]

Everything that is not an expert comes from the published v2 (revision v2-zero-train: same weights as the 35B plus
the compact PLE table and tokenizer); expert and router rows are the 35B rows that --rule keeps in
artifacts/razor_probe.json. llama.cpp's own converter does the rest (its --remote path), so no checkpoint is
stored on disk. Quantize afterwards with llama-quantize --allow-requantize ... Q4_K_M, as b3_4 did.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")        # the xet protocol host may be blocked; plain HTTP works
import huggingface_hub  # noqa: E402

import io35  # noqa: E402

HERE = Path(__file__).resolve().parent
V2_REPO, V2_REV = "Theunixroot/Qwen4-9B-A3B", "v2-zero-train"
BIG_REPO = "Qwen/Qwen4-35B-A3B"
ROUTED = re.compile(r"^model\.layers\.(\d+)\.mlp\.(experts\.down_proj|experts\.gate_up_proj|gate\.weight)$")
SPAN = 32 * 1024 * 1024

stats = {"bytes": 0, "tensors": 0, "t0": time.time()}


def fetch_rows(repo: io35.Repo, name: str, rows: list[int] | None) -> bytes:
    """Bytes of the tensor, or of the given rows of its first axis, in the order given (rows must be sorted)."""
    shard, a, b, _, shape = repo.tensors[name]
    if rows is None:
        runs, row = [(0, 1)], b - a
    else:
        row = (b - a) // shape[0]
        runs = []
        for r in rows:                                   # bridge single-row gaps to make fewer requests
            if runs and r - runs[-1][1] <= 1:
                runs[-1] = (runs[-1][0], r + 1)
            else:
                runs.append((r, r + 1))
    buffers = [bytearray((hi - lo) * row) for lo, hi in runs]
    jobs = [(i, s, min(s + SPAN, len(buf))) for i, buf in enumerate(buffers) for s in range(0, len(buf), SPAN)]

    def run(job):
        i, s, e = job
        start = a + runs[i][0] * row
        buffers[i][s:e] = io35.get_range(repo.base + shard, start + s, start + e)

    with ThreadPoolExecutor(repo.workers) as ex:
        list(ex.map(run, jobs))
    stats["bytes"] += sum(len(x) for x in buffers)
    stats["tensors"] += 1
    if stats["tensors"] % 50 == 0:
        print(f"[build] {stats['tensors']} tensors, {stats['bytes'] / 1e9:.1f} GB, {time.time() - stats['t0']:.0f}s", flush=True)
    if rows is None:
        return buffers[0]
    out = bytearray()
    for r in rows:
        i = next(i for i, (lo, hi) in enumerate(runs) if lo <= r < hi)
        off = (r - runs[i][0]) * row
        out += memoryview(buffers[i])[off:off + row]
    return out


class Piece:
    """Stands in for gguf.utility.RemoteTensor."""

    def __init__(self, dtype: str, shape, fetch):
        self.dtype, self.shape, self._fetch = dtype, tuple(shape), fetch

    def data(self) -> bytearray:
        return bytearray(self._fetch())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llama", type=Path, required=True, help="llama.cpp checkout (b12973, as in b3_4)")
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--rule", default="reapsum128")
    a = ap.parse_args()

    layers = json.loads((HERE / "artifacts" / "razor_probe.json").read_text(encoding="utf-8"))["layers"]
    keep = {rec["layer"]: sorted(rec["keep"][a.rule]) for rec in layers}
    sizes = {len(k) for k in keep.values()}
    assert len(keep) == 40 and len(sizes) == 1, (len(keep), sizes)
    n_experts = sizes.pop()

    cache = a.work / "headers"
    v2 = io35.Repo(V2_REPO, cache, revision=V2_REV)
    big = io35.Repo(BIG_REPO, cache)

    composite = {}
    for name in sorted(v2.tensors):
        _, _, _, dtype, shape = v2.tensors[name]
        m = ROUTED.match(name)
        if m:
            layer = int(m.group(1))
            src = name.replace("model.layers.", "model.language_model.layers.")
            big_shape = big.tensors[src][4]
            assert big.tensors[src][3] == dtype and big_shape[0] == 256 and big_shape[1:] == shape[1:], (src, big_shape, shape)
            composite[name] = Piece(dtype, [n_experts, *shape[1:]], lambda s=src, r=keep[layer]: fetch_rows(big, s, r))
        else:
            composite[name] = Piece(dtype, shape, lambda n=name: fetch_rows(v2, n, None))
    assert sum(bool(ROUTED.match(n)) for n in composite) == 120

    hfdir = a.work / f"hf_{a.rule}"
    huggingface_hub.snapshot_download(repo_id=V2_REPO, revision=V2_REV, local_dir=str(hfdir),
                                      allow_patterns=["LICENSE", "*.json", "*.md", "*.txt", "*.jinja", "*.model"])
    cfg = json.loads((hfdir / "config.json").read_text(encoding="utf-8"))
    text = cfg.get("text_config", cfg)
    assert text["num_experts"] == 48
    text["num_experts"] = n_experts
    (hfdir / "config.json").write_text(json.dumps(cfg, indent=1), encoding="utf-8")

    sys.path[:0] = [str(a.llama / "gguf-py"), str(a.llama)]
    import gguf.utility
    import convert_hf_to_gguf

    gguf.utility.SafetensorRemote.get_list_tensors_hf_model = classmethod(lambda cls, _: composite)
    huggingface_hub.snapshot_download = lambda **_: str(hfdir)
    sys.argv = ["convert_hf_to_gguf.py", "--remote", "composite/qwen4", "--outfile", str(a.out), "--outtype", "q8_0",
                "--no-mtp", "--model-name", f"Qwen4-35B-A3B-{a.rule}"]
    convert_hf_to_gguf.main()
    print(f"[build] done: {stats['tensors']} tensor reads, {stats['bytes'] / 1e9:.1f} GB downloaded, "
          f"{time.time() - stats['t0']:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
