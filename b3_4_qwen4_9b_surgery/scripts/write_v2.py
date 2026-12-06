#!/usr/bin/env python
"""Write out/Qwen4-9B-v2-BF16 from the local 35B mirror + a chosen expert keep set + the v2 compact PLE table.

Same on-disk contract as v1 (5 shards: layers 0-9, 10-19, 20-29, 30-39, extras; fused experts; key/shape/dtype diffed against
Qwen4MoeForCausalLM on `meta`). embed_tokens / lm_head / HC mixer are copied byte-for-byte from the v1 checkpoint (themselves verbatim
teacher copies). Never writes inside v1; refuses a non-empty destination without --force.

  python write_v2.py --keep stats_v2/keep_C1.json --out out/Qwen4-9B-v2-BF16
  python write_v2.py --keep stats_v2/keep_C1.json --dry-layers 2     # slicing check only, writes to .tmp/write_v2_dry
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import _surgery_io as IO  # noqa: E402
import eval_9b_local as E  # noqa: E402
import stream_stats_v2 as SS  # noqa: E402
import stream_surgery_bf16 as S  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from safetensors import safe_open  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

ROOT, TMP = E.ROOT, E.TMP
V1 = ROOT / "out" / "Qwen4-9B-BF16"
log = E.log


def shard_name(g: int) -> str:
    return f"model-{g + 1:05d}-of-00005.safetensors"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", type=Path, required=True, help="stats_v2/keep_<criterion>.json ({'layers': [[48 ids] x 40]})")
    ap.add_argument("--out", type=Path, default=ROOT / "out" / "Qwen4-9B-v2-BF16")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-layers", type=int, default=0, help="solo las N primeras capas, a .tmp/write_v2_dry (prueba)")
    a = ap.parse_args()
    out = (TMP / "write_v2_dry") if a.dry_layers else a.out.resolve()
    if out == V1.resolve() or V1.resolve() in out.parents:
        raise SystemExit("PROHIBIDO escribir dentro de v1")
    if out.exists() and any(out.iterdir()):
        if not a.force and not a.dry_layers:
            raise SystemExit(f"{out} no esta vacio; usa --force solo si es un v2 propio")
        if a.dry_layers:
            shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    if SS.free_disk_gib() < 20:
        raise SystemExit(f"DISK_MARGIN_PAUSE: D: libre {SS.free_disk_gib():.1f} GiB < 20")
    kd = json.loads(a.keep.read_text())
    keep = np.asarray(kd["layers"])
    assert keep.shape == (40, 48) and all(len(set(r)) == 48 for r in keep.tolist()), "keep inválido"
    mir = SS.Mirror(IO.flat_index(IO.load_headers()))
    n_layers = a.dry_layers or 40
    for l in range(n_layers):
        if not mir.complete(l):
            raise SystemExit(f"espejo incompleto en la capa {l}")
    ple_bin = TMP / "ple_compact_v2_bf16.bin"
    assert ple_bin.is_file() and ple_bin.stat().st_size == 303_562_752, "falta/ tamaño incorrecto de la tabla PLE v2"
    expected = S.meta_expected()
    t_all = time.time()
    wm: dict[str, str] = {}
    for g in range(4):
        ls = [l for l in range(g * 10, (g + 1) * 10) if l < n_layers]
        if not ls:
            break
        merged = {}
        for l in ls:
            man = json.loads((mir.dest(l) / "manifest.json").read_text())
            kt = torch.from_numpy(keep[l].astype(np.int64))
            for rel, info in man["tensors"].items():
                t = IO.read_raw_bf16(mir.dest(l) / info["file"], info["shape"])
                if rel in S.EXPERT_KEYS:
                    assert t.shape[0] == 256
                    t = t[kt].contiguous()
                merged[f"model.layers.{l}.{rel}"] = t
            if l == 1:
                merged.update(S.ple_i64())
                raw = np.fromfile(ple_bin, dtype=np.uint16)
                merged[S.PLE_PRE + "ngram_embedding.shard_0.weight"] = torch.from_numpy(raw.view(np.int16)).view(torch.bfloat16).reshape(1185792, 128)
            for k, t in list(merged.items()):
                if k.startswith(f"model.layers.{l}.") and t.dtype == torch.bfloat16 and not torch.isfinite(t.float()).all():
                    raise SystemExit(f"NaN/Inf en {k}")
        d = S.diff_spec(S.spec_of(merged), expected, only_prefixes=tuple(f"model.layers.{l}." for l in ls))
        if not d["ok"]:
            raise SystemExit(f"DIFF_FAIL grupo {g}: {json.dumps(d)[:600]}")
        tmp = out / (shard_name(g) + ".part")
        save_file(merged, str(tmp), metadata={"format": "pt"})
        os.replace(tmp, out / shard_name(g))
        for k in merged:
            wm[k] = shard_name(g)
        log(f"escrito {shard_name(g)}: {len(merged)} tensores, {(out / shard_name(g)).stat().st_size / 2**30:.2f} GiB | D: {SS.free_disk_gib():.1f} GiB libres")
        del merged; gc.collect()
    if a.dry_layers:
        log(f"DRY-RUN OK: {n_layers} capas cortadas y verificadas contra meta ({time.time() - t_all:.0f}s)")
        return 0

    ck1 = E.Ckpt(V1)
    extras = {"model.embed_tokens.weight": ck1.get("model.embed_tokens.weight"), "lm_head.weight": ck1.get("lm_head.weight")}
    for n in ("hc_norm.weight", "input_mix_weight_down.weight", "input_mix_weight_up.weight"):
        extras["model.hyper_connection_mixer." + n] = ck1.get("model.hyper_connection_mixer." + n)
    d = S.diff_spec(S.spec_of(extras), expected, only_prefixes=("model.embed_tokens", "lm_head", "model.hyper_connection_mixer"))
    if not d["ok"]:
        raise SystemExit(f"DIFF_FAIL extras: {json.dumps(d)[:600]}")
    tmp = out / (shard_name(4) + ".part")
    save_file(extras, str(tmp), metadata={"format": "pt"})
    os.replace(tmp, out / shard_name(4))
    for k in extras:
        wm[k] = shard_name(4)
    del extras; gc.collect()

    planned, total, n_params = {}, 0, 0
    for g in range(5):
        with safe_open(str(out / shard_name(g)), framework="pt") as fh:
            for k in fh.keys():
                sl = fh.get_slice(k)
                shp, dt = list(sl.get_shape()), sl.get_dtype()
                assert dt in ("BF16", "I64"), (k, dt)
                n = int(np.prod(shp)) if shp else 1
                total += n * (2 if dt == "BF16" else 8)
                n_params += n
                planned[k] = (shp, dt)
    d = S.diff_spec(planned, expected)
    if not d["ok"]:
        raise SystemExit(f"DIFF_FAIL final: {json.dumps(d)[:800]}")
    (out / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": total}, "weight_map": dict(sorted(wm.items()))}, indent=1), encoding="utf-8")
    cfgd = S.text_cfg_dict(48)
    cfgd.update(architectures=["Qwen4MoeForCausalLM"], model_type="qwen4_moe_text", tie_word_embeddings=False, dtype="bfloat16",
                transformers_version=json.loads((S.META_SRC / "config.json").read_text()).get("transformers_version", "5.26.0.dev0"))
    (out / "config.json").write_text(json.dumps(cfgd, indent=1), encoding="utf-8")
    for f in ("generation_config.json", "tiktoken.model", "tokenization_qwen4.py", "encoding_qwen4.py", "tokenizer_config.json", "README-tokenizer.md"):
        shutil.copy2(V1 / f, out / f)
    if (V1 / "tokenizer-compat").is_dir():
        shutil.copytree(V1 / "tokenizer-compat", out / "tokenizer-compat", dirs_exist_ok=True)
    assert not (out / "tokenizer.json").exists()
    meta_params = sum(int(np.prod(v[0])) for v in expected.values())
    assert n_params == meta_params, (n_params, meta_params)
    prov = {"criterion": kd.get("criterion"), "k": kd.get("k"), "params_total": n_params, "total_size_bytes": total, "keys": len(wm),
            "calibration": json.loads((ROOT / "data_v2" / "corpus_v2_stats.json").read_text()) if (ROOT / "data_v2" / "corpus_v2_stats.json").is_file() else None,
            "ple": "compact v2 (base 74000, 4M-token multi-domain frequency corpus)", "source": "Qwen/Qwen4-35B-A3B (BF16, copied byte-for-byte)"}
    (out / "v2_provenance.json").write_text(json.dumps(prov, indent=1), encoding="utf-8")
    log(f"v2 completo: {n_params:,} params, {total:,} B, diff contra meta OK ({time.time() - t_all:.0f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
