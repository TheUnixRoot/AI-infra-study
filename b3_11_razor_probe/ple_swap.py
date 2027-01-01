"""Point a GGUF's n-gram hashing at another table (the one given to llama.cpp with --ple).

  python ple_swap.py --model M.gguf --ple ple-35b-q8_0.gguf --out M-plefull.gguf     # patched copy
  python ple_swap.py --model M.gguf --ple ple-35b-q8_0.gguf --in-place              # no copy (saves M.gguf.plekeys)
  python ple_swap.py --model M.gguf --restore                                       # undo --in-place

llama.cpp takes the hash constants from the main file, so a --ple table with other head sizes needs them rewritten.
They are two arrays of 16 uint64 each; the file keeps its size. Needs llama.cpp's gguf-py on PYTHONPATH.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import gguf

KEYS = ("qwen4exp.ple.head_offsets", "qwen4exp.ple.head_vocab_sizes")


def values(reader: gguf.GGUFReader, key: str) -> list[int]:
    field = reader.fields[key]
    return [int(field.parts[i][0]) for i in field.data]


def write(path: Path, new: dict[str, list[int]]) -> None:
    reader = gguf.GGUFReader(str(path), "r+")
    for key, vals in new.items():
        field = reader.fields[key]
        assert len(field.data) == len(vals), (key, len(field.data), len(vals))
        for i, v in zip(field.data, vals):
            field.parts[i][0] = v
    reader.data.flush()
    assert all(values(gguf.GGUFReader(str(path), "r"), k) == v for k, v in new.items())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--ple", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--in-place", action="store_true")
    ap.add_argument("--restore", action="store_true")
    a = ap.parse_args()
    backup = a.model.with_name(a.model.name + ".plekeys")
    if a.restore:
        write(a.model, json.loads(backup.read_text()))
        backup.unlink()
        print("restored")
        return 0
    assert a.ple and (a.out or a.in_place), "--ple and one of --out / --in-place"
    source = gguf.GGUFReader(str(a.ple), "r")
    new = {k: values(source, k) for k in KEYS}
    target = a.model
    if a.in_place:
        if not backup.exists():
            old = gguf.GGUFReader(str(a.model), "r")
            backup.write_text(json.dumps({k: values(old, k) for k in KEYS}))
    else:
        shutil.copyfile(a.model, a.out)
        target = a.out
    write(target, new)
    print(f"{target.name}: head sizes now {new[KEYS[1]][:3]}...")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
