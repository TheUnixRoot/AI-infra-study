#!/usr/bin/env python3
"""Materializa un peldano podado (p. ej. 20B de 1b) en Modal CPU en formato oficial servido por vLLM (0 EUR local de disco).

Lee los safetensors del 35B desde HF (o directorio local), recorta expertos/routers segun `keep_C5_k*.json`, inyecta la tabla
PLE compacta y los buffers I64 recalculados, quita vision/MTP y escribe el checkpoint oficial (`qwen4_moe`,
`Qwen4MoeForConditionalGeneration`, `language_model_only=true`, `model.language_model.*`) listo para vLLM y `verify_served`.

  python cpu_surgery.py --source Qwen/Qwen4-35B-A3B --revision c93e56b88723 --k 128 --keep-json /vol/data/keep.json \
      --ple-base 500000 --ple-bin /vol/data/ple.bin --out /vol/served/Qwen4-20B-1b
  python cpu_surgery.py --selftest
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import re
import shutil
import sys
import tempfile
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1] if len(HERE.parents) > 1 and (HERE.parents[1] / "b3_5_qwen4_ladder").is_dir() else Path("/bundle")
LADDER_PARENT = REPO / "b3_5_qwen4_ladder"
if str(LADDER_PARENT) not in sys.path:
    sys.path.insert(0, str(LADDER_PARENT))

from ladder.ple_layout import head_layout, table_size  # noqa: E402
from ladder.surgery_plan import apply_plan_single_tensor, load_surgery_plan  # noqa: E402

M64 = (1 << 64) - 1
OFFICIAL_AUX = ("preprocessor_config.json", "processor_config.json", "video_preprocessor_config.json",
                "processing_qwen4.py", "qwen4_detector.py", "configuration.json", "LICENSE",
                "tokenizer_config.json", "tokenizer.json", "tiktoken.model", "tokenization_qwen4.py",
                "encoding_qwen4.py", "generation_config.json")


def splitmix64(v: int) -> int:
    v = (v + 0x9E3779B97F4A7C15) & M64
    v = ((v ^ (v >> 30)) * 0xBF58476D1CE4E5B9) & M64
    v = ((v ^ (v >> 27)) * 0x94D049BB133111EB) & M64
    return (v ^ (v >> 31)) & M64


def layer_multipliers(vocab: int = 248320, ngram: int = 3, ple_idx: int = 0, seed: int = 1234) -> list[int]:
    half = max(1, ((1 << 63) - 1) // max(vocab, 1) // 2)
    base = seed + 10007 * ple_idx
    return [2 * (splitmix64((base + 0x9E3779B97F4A7C15 * (i + 1)) & M64) % half) + 1 for i in range(ngram)]


def load_keep(path: Path, k: int, n_layers: int = 40) -> list[list[int]]:
    d = json.loads(path.read_text(encoding="utf-8"))
    layers = d["layers"]
    if len(layers) != n_layers:
        raise ValueError(f"{path}: {len(layers)} capas != {n_layers}")
    out = []
    for x in layers:
        s = sorted(int(e) for e in x)
        if len(set(s)) != k:
            raise ValueError(f"{path}: expertos != {k}")
        out.append(s)
    return out


def build_served_config(src_cfg: dict, k: int, ple_base: int) -> dict:
    cfg = json.loads(json.dumps(src_cfg))
    tc = dict(cfg.get("text_config", cfg))
    tc["num_experts"] = int(k)
    tc["split_ngram_parts"] = 1
    tc["ngram_vocab_size_base"] = int(ple_base)
    for drop in ("mtp", "mtp_num_hidden_layers", "mtp_use_dedicated_embeddings"):
        tc.pop(drop, None)
    if "text_config" in cfg:
        cfg["text_config"] = tc
    else:
        cfg = {"architectures": ["Qwen4MoeForConditionalGeneration"], "model_type": "qwen4_moe", "text_config": tc}
    cfg["language_model_only"] = True
    cfg["tie_word_embeddings"] = tc.get("tie_word_embeddings", cfg.get("tie_word_embeddings", False))
    return cfg


def file_sha256(path: Path, chunk_bytes: int = 8 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk_bytes)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def assemble_ple_parts(ple_bin: Path) -> None:
    """Reensambla `/vol/data/ple_parts/` -> `ple_bin` si fue subido por bloques y verifica sha256 por bloque."""
    if ple_bin.is_file():
        return
    pdir = ple_bin.parent / "ple_parts"
    mp = pdir / "manifest.json"
    if not mp.is_file():
        return
    man = json.loads(mp.read_text(encoding="utf-8"))
    tmp = ple_bin.with_suffix(".part_tmp")
    full_h = hashlib.sha256()
    tot = 0
    print(f"[cpu_surgery] ensamblando {len(man['parts'])} bloques de PLE -> {ple_bin}", flush=True)
    with open(tmp, "wb") as out:
        for item in man["parts"]:
            pp = pdir / item["name"]
            h = hashlib.sha256()
            sz = 0
            with open(pp, "rb") as src:
                while b := src.read(8 << 20):
                    h.update(b)
                    full_h.update(b)
                    out.write(b)
                    sz += len(b)
            if sz != int(item["size"]) or h.hexdigest() != item["sha256"]:
                raise SystemExit(f"Bloque corrupto {pp}: size={sz} sha={h.hexdigest()[:12]}")
            tot += sz
    if tot != int(man["total_bytes"]) or full_h.hexdigest() != man["full_sha256"]:
        raise SystemExit(f"PLE reensamblada corrupta: total={tot} sha={full_h.hexdigest()[:12]}")
    tmp.replace(ple_bin)
    print(f"[cpu_surgery] PLE ensamblada OK ({tot} B, {full_h.hexdigest()[:12]})", flush=True)


def verify_sha256_manifest(manifest_path: Path | None, paths: list[Path]) -> None:
    if not manifest_path or not manifest_path.is_file():
        return
    expected = json.loads(manifest_path.read_text(encoding="utf-8"))
    for p in paths:
        rp = Path(p)
        exp = expected.get(rp.name) or expected.get(str(rp))
        if exp:
            got = file_sha256(rp)
            if got != exp:
                raise SystemExit(f"SHA256 no coincide para {rp}: {got[:12]} != {exp[:12]}")
            print(f"[cpu_surgery] sha256 OK: {rp.name} ({got[:12]})", flush=True)


def materialize_served(
    src_dir: Path,
    keep: list[list[int]],
    ple_bin: Path,
    ple_base: int,
    out_dir: Path,
    max_shard_bytes: int = 4 << 30,
    surgery_plan: dict | None = None,
) -> dict:
    import numpy as np

    done_p = out_dir / "DONE"
    if done_p.is_file():
        rep = json.loads(done_p.read_text(encoding="utf-8"))
        if int(rep.get("k", -1)) == len(keep[0]) and int(rep.get("ple_base", -1)) == int(ple_base) and rep.get("ple_emitted"):
            print(f"[cpu_surgery] reusando materializacion existente en {out_dir}", flush=True)
            return rep

    src_cfg = json.loads((src_dir / "config.json").read_text(encoding="utf-8"))
    k = len(keep[0])
    out_cfg = build_served_config(src_cfg, k, ple_base)
    tc = out_cfg["text_config"]
    vocab = int(tc.get("vocab_size", 248320))
    ngram = int(tc.get("ngram_size", 3))
    seed = int(tc.get("seed", 1234))

    sizes, offs, _ = head_layout(ple_base)
    padded = table_size(ple_base)["rows_padded"]
    expected_bytes = padded * 128 * 2
    if ple_bin.stat().st_size != expected_bytes:
        raise SystemExit(f"{ple_bin}: {ple_bin.stat().st_size} bytes != {expected_bytes} (base={ple_base})")

    out_dir.mkdir(parents=True, exist_ok=True)
    for stale in out_dir.glob("shard_*.safetensors"):
        stale.unlink()
    (out_dir / "config.json").write_text(json.dumps(out_cfg, indent=2), encoding="utf-8")
    for f in src_dir.iterdir():
        if f.is_file() and f.suffix != ".safetensors" and f.name not in ("config.json", "model.safetensors.index.json"):
            if not (out_dir / f.name).is_file():
                shutil.copy2(f, out_dir / f.name)
    for fn in OFFICIAL_AUX:
        if (src_dir / fn).is_file() and not (out_dir / fn).is_file():
            shutil.copy2(src_dir / fn, out_dir / fn)

    shards = sorted(src_dir.glob("*.safetensors"))
    if not shards:
        raise SystemExit(f"sin safetensors en {src_dir}")

    # Escribe shards de salida por flujo sin acumular el modelo de 40 GB en RAM
    shard_tensors: dict[str, torch.Tensor] = {}
    shard_bytes = 0
    written_files: list[tuple[str, dict[str, torch.Tensor]]] = []
    ple_emitted = False

    def flush_shard():
        nonlocal shard_tensors, shard_bytes
        if not shard_tensors:
            return
        idx = len(written_files) + 1
        tmp_name = f"shard_{idx:05d}.safetensors"
        save_file(shard_tensors, str(out_dir / tmp_name), metadata={"format": "pt"})
        written_files.append((tmp_name, {n: (v.numel() * v.element_size()) for n, v in shard_tensors.items()}))
        shard_tensors = {}
        shard_bytes = 0

    def add_tensor(name: str, tensor: torch.Tensor):
        nonlocal shard_bytes
        t = tensor.contiguous()
        nb = t.numel() * t.element_size()
        if shard_tensors and shard_bytes + nb > max_shard_bytes:
            flush_shard()
        shard_tensors[name] = t
        shard_bytes += nb

    for s_idx, sf in enumerate(shards, 1):
        print(f"[cpu_surgery] shard fuente {s_idx}/{len(shards)}: {sf.name}", flush=True)
        with safe_open(str(sf), "pt") as f:
            for key in sorted(f.keys()):
                if key.startswith(("visual.", "model.visual.", "mtp.")) or ".mtp." in key:
                    continue
                if "ngram_embedding.shard_" in key or key.endswith((
                    "ple_embedding.layer_multipliers",
                    "ple_embedding.ngram_heads_offsets",
                    "ple_embedding.ngram_heads_vocab_sizes",
                )):
                    continue
                ten = f.get_tensor(key).clone()
                m = re.search(r"layers\.(\d+)\.mlp\.(experts\.(gate_up_proj|down_proj)|gate\.weight)$", key)
                if m:
                    l = int(m.group(1))
                    if surgery_plan is not None:
                        kind = "gate" if m.group(2) == "gate.weight" else m.group(3)
                        ten = apply_plan_single_tensor(l, kind, ten, surgery_plan)
                    else:
                        kt = torch.tensor(keep[l], dtype=torch.long)
                        ten = ten[kt].contiguous()
                norm_key = key if (key == "lm_head.weight" or key.startswith("model.language_model.")) else (
                    "model.language_model." + key[len("model."):] if key.startswith("model.") else key
                )
                add_tensor(norm_key, ten)
                del ten
        gc.collect()

    # Inyecta la tabla PLE compacta (6,14 GB) en shard propio sin duplicar buffer en RAM (tope 16 GiB)
    flush_shard()
    gc.collect()
    ple_pre = "model.language_model.layers.1.ple.ple_embedding."
    raw_ple = np.fromfile(ple_bin, dtype=np.uint16).reshape(padded, 128)
    ple_t = torch.from_numpy(raw_ple.view(np.int16)).view(torch.bfloat16)
    add_tensor(ple_pre + "ngram_embedding.shard_0.weight", ple_t)
    add_tensor(ple_pre + "layer_multipliers", torch.tensor(layer_multipliers(vocab, ngram, 0, seed), dtype=torch.int64))
    add_tensor(ple_pre + "ngram_heads_offsets", torch.tensor(offs, dtype=torch.int64))
    add_tensor(ple_pre + "ngram_heads_vocab_sizes", torch.tensor(sizes, dtype=torch.int64))
    ple_emitted = True
    flush_shard()
    del raw_ple, ple_t
    gc.collect()

    total_n = len(written_files)
    weight_map: dict[str, str] = {}
    total_size = 0
    for i, (tmp_name, sizes_map) in enumerate(written_files, 1):
        final_name = f"model-{i:05d}-of-{total_n:05d}.safetensors"
        (out_dir / tmp_name).replace(out_dir / final_name)
        for tn, nb in sizes_map.items():
            weight_map[tn] = final_name
            total_size += nb
    (out_dir / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {"total_size": total_size},
        "weight_map": dict(sorted(weight_map.items())),
    }, indent=1), encoding="utf-8")
    report = {"out_dir": str(out_dir), "k": k, "ple_base": ple_base, "padded_rows": padded,
              "shards": total_n, "tensors": len(weight_map), "total_bytes": total_size, "ple_emitted": ple_emitted}
    (out_dir / "DONE").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report


def selftest() -> int:
    import numpy as np
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        src, out = t / "src", t / "out"
        src.mkdir()
        keep = [list(range(0, 8, 2)) for _ in range(2)]  # 8 -> 4 expertos
        base = 101
        padded = table_size(base)["rows_padded"]
        raw_ple_b = bytes(padded * 128 * 2)
        pdir = t / "ple_parts"
        pdir.mkdir()
        mid = len(raw_ple_b) // 2
        p0, p1 = raw_ple_b[:mid], raw_ple_b[mid:]
        (pdir / "part_00.bin").write_bytes(p0)
        (pdir / "part_01.bin").write_bytes(p1)
        (pdir / "manifest.json").write_text(json.dumps({
            "total_bytes": len(raw_ple_b),
            "full_sha256": hashlib.sha256(raw_ple_b).hexdigest(),
            "parts": [
                {"name": "part_00.bin", "size": len(p0), "sha256": hashlib.sha256(p0).hexdigest()},
                {"name": "part_01.bin", "size": len(p1), "sha256": hashlib.sha256(p1).hexdigest()},
            ],
        }), encoding="utf-8")
        assemble_ple_parts(t / "ple.bin")
        assert (t / "ple.bin").read_bytes() == raw_ple_b
        sd = {
            "model.language_model.embed_tokens.weight": torch.randn(16, 8, dtype=torch.bfloat16),
            "lm_head.weight": torch.randn(16, 8, dtype=torch.bfloat16),
            "model.visual.blocks.0.weight": torch.randn(4, 4, dtype=torch.bfloat16),
            "mtp.fc.weight": torch.randn(4, 4, dtype=torch.bfloat16),
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight": torch.zeros(16, 128, dtype=torch.bfloat16),
        }
        for l in range(2):
            sd[f"model.language_model.layers.{l}.mlp.gate.weight"] = torch.arange(8 * 8, dtype=torch.bfloat16).reshape(8, 8)
            sd[f"model.language_model.layers.{l}.mlp.experts.gate_up_proj"] = torch.randn(8, 16, 8, dtype=torch.bfloat16)
            sd[f"model.language_model.layers.{l}.mlp.experts.down_proj"] = torch.randn(8, 8, 8, dtype=torch.bfloat16)
        save_file(sd, str(src / "model-00001-of-00001.safetensors"))
        (src / "config.json").write_text(json.dumps({
            "architectures": ["Qwen4MoeForConditionalGeneration"], "model_type": "qwen4_moe",
            "text_config": {"vocab_size": 16, "ngram_size": 3, "seed": 1234, "num_experts": 8, "num_hidden_layers": 2},
        }), encoding="utf-8")
        rep = materialize_served(src, keep, t / "ple.bin", base, out, max_shard_bytes=1024)
        assert rep["k"] == 4 and rep["ple_emitted"]
        cfg = json.loads((out / "config.json").read_text())
        assert cfg["language_model_only"] is True and cfg["text_config"]["num_experts"] == 4
        wm = json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]
        assert not any("visual" in x or "mtp" in x for x in wm)
        assert "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight" in wm
        sf_gate = out / wm["model.language_model.layers.0.mlp.gate.weight"]
        with safe_open(str(sf_gate), "pt") as f:
            g = f.get_tensor("model.language_model.layers.0.mlp.gate.weight").clone()
            assert list(g.shape) == [4, 8]
            assert torch.equal(g, sd["model.language_model.layers.0.mlp.gate.weight"][[0, 2, 4, 6]])
        del g, sd
    print("SELFTEST-CPU-SURGERY PASS")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--source", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--source-dir", type=Path, default=None)
    ap.add_argument("--k", type=int, default=128)
    ap.add_argument("--keep-json", type=Path, default=None)
    ap.add_argument("--surgery-plan", type=Path, default=None, help="plan .npz de opcion A (keep+escalas+fusiones HC-SMoE)")
    ap.add_argument("--ple-base", type=int, default=500000)
    ap.add_argument("--ple-bin", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--sha256-manifest", type=Path, default=Path("/vol/data/upload_sha256.json"))
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not ((a.keep_json or a.surgery_plan) and a.ple_bin and a.out):
        raise SystemExit("--keep-json (o --surgery-plan), --ple-bin y --out requeridos")
    assemble_ple_parts(a.ple_bin)
    verify_paths = [p for p in (a.keep_json, a.surgery_plan, a.ple_bin) if p is not None]
    verify_sha256_manifest(a.sha256_manifest, verify_paths)
    src_dir = a.source_dir
    if src_dir is None:
        from huggingface_hub import snapshot_download
        src_dir = Path(snapshot_download(
            a.source, revision=a.revision,
            allow_patterns=["*.json", "*.safetensors", "*.py", "*.model", "*.jinja", "*.txt", "LICENSE*"],
        ))
    plan = load_surgery_plan(a.surgery_plan) if a.surgery_plan else None
    keep = [[int(e) for e in row] for row in plan["keep"].tolist()] if plan is not None else load_keep(a.keep_json, a.k)
    rep = materialize_served(src_dir, keep, a.ple_bin, a.ple_base, a.out, surgery_plan=plan)
    print(json.dumps(rep, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
