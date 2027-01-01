"""The 35B's full n-gram table as a table-only GGUF, for llama.cpp --ple (read from disk on demand).

  python build_ple.py --llama /path/to/llama.cpp --out DIR/ple-35b-q8_0.gguf

41 GB downloaded, 21.8 GB written (Q8_0). llama.cpp's converter does the work (--remote --ple-only); this only adds
retries and parallel ranges to its downloads. Use it with ple_swap.py: the hash constants must be the 35B's too.
"""
from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")        # the xet protocol host may be blocked; plain HTTP works

import io35  # noqa: E402

SPAN = 32 * 1024 * 1024


def data(self) -> bytearray:
    buf = bytearray(self.size)

    def run(s: int) -> None:
        e = min(s + SPAN, self.size)
        buf[s:e] = io35.get_range(self.url, self.offset_start + s, self.offset_start + e)

    with ThreadPoolExecutor(6) as ex:
        list(ex.map(run, range(0, self.size, SPAN)))
    return buf


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llama", type=Path, required=True, help="llama.cpp checkout (b12973)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    sys.path[:0] = [str(a.llama / "gguf-py"), str(a.llama)]
    import gguf.utility
    import convert_hf_to_gguf

    gguf.utility.RemoteTensor.data = data
    sys.argv = ["convert_hf_to_gguf.py", "--remote", "Qwen/Qwen4-35B-A3B", "--ple-only", "--outtype", "q8_0",
                "--outfile", str(a.out)]
    convert_hf_to_gguf.main()
    return 0


if __name__ == "__main__":
    sys.exit(main())
