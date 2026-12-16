"""Phase 2+3: resumable zero-training BF16 surgery Qwen4-35B-A3B -> Qwen4-9B-BF16 with inline sensors.

Usage (batch by batch):
  .venv/Scripts/python.exe b3_4_qwen4_9b_surgery/scripts/stream_surgery_bf16.py --resume --max-layers 8
Exit codes: 0 ok / batch done, 3 ABORT_DIVERGENCE (Sensor 4), 4 DISK_MARGIN_PAUSE, 5 DIFF_FAIL, 6 other gate failure.
Exported weights are always the original raw BF16 bytes (+ regenerated I64 buffers); CPU compute dtype is only
used for the teacher/pruned propagation used by the sensors and the expert selection.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import _surgery_io as IO  # noqa: E402  (sets HF_HOME/TMP env inside .tmp)

import torch  # noqa: E402
from safetensors import safe_open  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

import surgery_sensors as SS  # noqa: E402
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig  # noqa: E402
from transformers.models.qwen4_moe.modeling_qwen4_moe import (  # noqa: E402
    Qwen4MoeForCausalLM,
    Qwen4MoeTextDecoderLayer,
    Qwen4MoeTextRotaryEmbedding,
    _build_layer_multipliers,
    _find_nth_prime_after,
    create_compression_mask,
    create_recurrent_attention_mask,
)

ROOT = IO.ROOT
TMP = IO.TMP
DATA = ROOT / "data"
OUT = ROOT / "out" / "Qwen4-9B-BF16"
ART = ROOT.parent / "artifacts"
STATE_P = TMP / "surgery_state.json"
X_P = TMP / "calib_state.npy"
X_NEXT_P = TMP / "calib_state_next.npy"
EMBED_P = TMP / "calib_embed.bin"
S3_P = TMP / "sensor3_state.npz"
S4_P = TMP / "sensor4_probe.pt"
S4_PREV = TMP / "sensor4_probe.prev.pt"
STAGE = TMP / "pruned_stage"
PLE_BIN = TMP / "ple_compact_bf16.bin"
MINIMAP = TMP / "ple_calib_minimap.pt"
SEL_JSON = ART / "router_selection_48.json"
META_SRC = ROOT / "models" / "qwen4_35b_meta"

N_LAYERS, N_CHUNKS, SEQ, HID, HC = 40, 64, 512, 2048, 4
# B3.5: K, base PLE y seleccion externa configurables. Por defecto (48, 74000, masa del router) = b3_4 bit a bit.
DEFAULT_K, DEFAULT_PLE_BASE = 48, 74000
TARGET_K, PLE_BASE = DEFAULT_K, DEFAULT_PLE_BASE
KEEP_LAYERS: list[list[int]] | None = None   # seleccion externa por capa (p. ej. C5 de b3_5_qwen4_ladder)
LAYERS_PER_SHARD = 10
N_SHARDS = N_LAYERS // LAYERS_PER_SHARD + 1
CB = 4  # calibration chunks per forward batch
MIN_FREE_START, MIN_FREE_LAYER = 22.0, 10.0
EXPERT_KEYS = ("mlp.experts.gate_up_proj", "mlp.experts.down_proj", "mlp.gate.weight")
PLE_PRE = "model.layers.1.ple.ple_embedding."
DT = {"BF16": torch.bfloat16, "I64": torch.int64}


def ple_layout(base: int) -> tuple[list[int], list[int], int, int]:
    """(tamaños por cabeza, offsets, filas, filas con relleno a 512): 16 primos >= base."""
    sizes, offs, tot = [], [], 0
    for h in range(16):
        s = _find_nth_prime_after(base - 1, h + 1)
        sizes.append(s)
        offs.append(tot)
        tot += s
    return sizes, offs, tot, math.ceil(tot / 512) * 512


def ple_rows() -> int:
    return 1185792 if PLE_BASE == DEFAULT_PLE_BASE else ple_layout(PLE_BASE)[3]


def configure(k: int = DEFAULT_K, ple_base: int = DEFAULT_PLE_BASE, keep_json: Path | None = None,
              ple_bin: Path | None = None, minimap: Path | None = None, out_dir: Path | None = None) -> None:
    """Valores por defecto = b3_4. Cualquier otro valor usa rutas propias (estado, stage, OUT, seleccion) para no pisar b3_4."""
    global TARGET_K, PLE_BASE, KEEP_LAYERS, PLE_BIN, MINIMAP, OUT, SEL_JSON, STATE_P, X_P, X_NEXT_P, S3_P, S4_P, S4_PREV, STAGE
    if not (8 <= k <= 256):
        raise ValueError(f"k fuera de rango: {k}")
    globals().update(_DEFAULT_PATHS)
    TARGET_K, PLE_BASE = int(k), int(ple_base)
    KEEP_LAYERS = None
    if keep_json is not None:
        d = json.loads(Path(keep_json).read_text(encoding="utf-8"))
        layers = d["layers"]
        if len(layers) != N_LAYERS or any(len(set(x)) != TARGET_K or not all(0 <= e < 256 for e in x) for x in layers):
            raise ValueError(f"{keep_json}: se esperan {N_LAYERS} capas con {TARGET_K} expertos distintos en [0,256)")
        if "k" in d and int(d["k"]) != TARGET_K:
            raise ValueError(f"{keep_json}: k={d['k']} != --k {TARGET_K}")
        KEEP_LAYERS = [sorted(int(e) for e in x) for x in layers]
    if TARGET_K == DEFAULT_K and PLE_BASE == DEFAULT_PLE_BASE and keep_json is None and out_dir is None:
        return
    tag = f"k{TARGET_K}_b{PLE_BASE}" + ("_" + Path(keep_json).stem if keep_json else "")
    run_tmp = TMP / f"surgery_{tag}"
    run_tmp.mkdir(parents=True, exist_ok=True)
    STATE_P, X_P, X_NEXT_P = run_tmp / "surgery_state.json", run_tmp / "calib_state.npy", run_tmp / "calib_state_next.npy"
    S3_P, S4_P, S4_PREV = run_tmp / "sensor3_state.npz", run_tmp / "sensor4_probe.pt", run_tmp / "sensor4_probe.prev.pt"
    STAGE = run_tmp / "pruned_stage"
    SEL_JSON = ART / f"router_selection_{tag}.json"
    OUT = out_dir or ROOT / "out" / f"Qwen4-{tag}-BF16"
    if PLE_BASE != DEFAULT_PLE_BASE:
        if ple_bin is None or minimap is None:
            raise ValueError("--ple-base distinto de 74000 exige --ple-bin y --ple-minimap (salidas de extract_ple_v2 --base)")
    PLE_BIN = ple_bin or PLE_BIN
    MINIMAP = minimap or MINIMAP


_DEFAULT_PATHS = dict(PLE_BIN=PLE_BIN, MINIMAP=MINIMAP, OUT=OUT, SEL_JSON=SEL_JSON, STATE_P=STATE_P, X_P=X_P,
                      X_NEXT_P=X_NEXT_P, S3_P=S3_P, S4_P=S4_P, S4_PREV=S4_PREV, STAGE=STAGE)


def select_keep(l: int, mass: np.ndarray) -> list[int]:
    if KEEP_LAYERS is not None:
        return KEEP_LAYERS[l]
    return sorted(int(i) for i in np.argsort(-mass, kind="stable")[:TARGET_K])


class Pause(Exception):
    def __init__(self, code: int, msg: str):
        super().__init__(msg)
        self.code, self.msg = code, msg


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def free_gib() -> float:
    return shutil.disk_usage(str(ROOT.anchor or "D:\\")).free / 2**30


def jload(p: Path, default=None):
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else default


def jsave(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".part")
    tmp.write_text(json.dumps(obj, indent=1), encoding="utf-8")
    os.replace(tmp, p)


# ------------------------------------------------------------------ config / meta contract (Blindaje 2)
def text_cfg_dict(num_experts: int) -> dict:
    tc = dict(json.loads((META_SRC / "config.json").read_text())["text_config"])
    for k in ("mtp", "mtp_num_hidden_layers", "mtp_use_dedicated_embeddings", "model_type"):
        tc.pop(k, None)
    tc.update(split_ngram_parts=1, num_experts=num_experts, ngram_vocab_size_base=PLE_BASE)
    return tc


def make_cfg(num_experts: int) -> Qwen4MoeTextConfig:
    cfg = Qwen4MoeTextConfig(**text_cfg_dict(num_experts))
    cfg._attn_implementation = "eager"
    return cfg


def meta_expected() -> dict[str, tuple[list[int], str]]:
    """Exact key/shape/dtype contract from Qwen4MoeForCausalLM on the meta device (TARGET_K experts, bf16)."""
    cfg = make_cfg(TARGET_K)
    torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device("meta"):
            m = Qwen4MoeForCausalLM(cfg)
    finally:
        torch.set_default_dtype(torch.float32)
    exp = {}
    for k, v in m.state_dict().items():
        dt = "I64" if v.dtype == torch.int64 else "BF16" if v.dtype == torch.bfloat16 else str(v.dtype)
        exp[k] = (list(v.shape), dt)
    return exp


def to_disk_key(k: str) -> str:  # runtime Embedding key -> checkpoint key (split_ngram_parts=1)
    return k.replace("ngram_embedding.weight", "ngram_embedding.shard_0.weight")


def to_meta_key(k: str) -> str:
    return k.replace("ngram_embedding.shard_0.weight", "ngram_embedding.weight")


def diff_spec(planned: dict[str, tuple[list[int], str]], expected: dict, only_prefixes: tuple | None = None) -> dict:
    exp = {to_disk_key(k): v for k, v in expected.items()}
    if only_prefixes:
        exp = {k: v for k, v in exp.items() if k.startswith(only_prefixes)}
    missing = sorted(set(exp) - set(planned))
    extra = sorted(set(planned) - set(exp))
    bad = {k: {"planned": [planned[k][0], planned[k][1]], "meta": [exp[k][0], exp[k][1]]}
           for k in set(planned) & set(exp) if list(planned[k][0]) != list(exp[k][0]) or planned[k][1] != exp[k][1]}
    forbidden = [k for k in planned if "visual" in k or k.startswith("mtp.") or ".mtp." in k]
    return {"ok": not (missing or extra or bad or forbidden), "n_planned": len(planned), "n_meta": len(exp),
            "missing": missing[:10], "extra": extra[:10], "mismatch": dict(list(bad.items())[:10]),
            "forbidden": forbidden[:10]}


def planned_full_spec(flat: dict, ple_rows: int) -> dict[str, tuple[list[int], str]]:
    """Planned output spec derived from the source headers + surgery rules (no data read)."""
    spec = {}
    for n, (sf, v) in flat.items():
        if "visual" in n or n.startswith("mtp."):
            continue
        if n.startswith("model.language_model."):
            k = "model." + n[len("model.language_model."):]
        elif n == "lm_head.weight":
            k = n
        else:
            continue
        if "ngram_embedding.shard_" in k:
            continue
        shape = list(v["shape"])
        if any(k.endswith(e) for e in EXPERT_KEYS):
            assert shape[0] == 256, (k, shape)
            shape[0] = TARGET_K
        spec[k] = (shape, v["dtype"])
    spec[PLE_PRE + "ngram_embedding.shard_0.weight"] = ([ple_rows, 128], "BF16")
    return spec


def ple_i64() -> dict[str, torch.Tensor]:
    sizes, offs, tot, padded = ple_layout(PLE_BASE)
    mult = _build_layer_multipliers(248320, 3, 0, 1234)
    audit = json.loads((TMP / "i64_audit.json").read_text())
    assert [int(x) for x in mult.tolist()] == audit["layer_multipliers"], "layer_multipliers != audited source"
    if PLE_BASE == DEFAULT_PLE_BASE:
        contract = json.loads((ROOT / "contract_audit.json").read_text())["config_contract"]["ple_compact_layout"]
        assert sizes == contract["head_vocab_sizes"] and offs == contract["head_offsets"], "I64 layout != contract"
        assert padded == contract["padded_rows"]
    return {
        PLE_PRE + "layer_multipliers": mult.to(torch.int64).contiguous(),
        PLE_PRE + "ngram_heads_offsets": torch.tensor(offs, dtype=torch.int64),
        PLE_PRE + "ngram_heads_vocab_sizes": torch.tensor(sizes, dtype=torch.int64),
    }


def spec_of(tensors: dict[str, torch.Tensor]) -> dict:
    out = {}
    for k, t in tensors.items():
        assert t.dtype in (torch.bfloat16, torch.int64), f"{k}: non-BF16/I64 dtype {t.dtype}"
        out[k] = (list(t.shape), "BF16" if t.dtype == torch.bfloat16 else "I64")
    return out


# ------------------------------------------------------------------ state
def new_state() -> dict:
    return {"next_layer": 0, "init_done": False, "compute_dtype": None, "bench": None, "probe_idx": None,
            "shards_written": []}


def save_s3(tr: "SS.Sensor3SplitHalfTracker", per_layer: list, tag: int) -> None:
    tmp = TMP / "sensor3_state.tmp.npz"
    np.savez(tmp, mass_a=tr.mass_a, mass_b=tr.mass_b, hits_a=tr.hits_a, hits_b=tr.hits_b, tokens_a=tr.tokens_a,
             tokens_b=tr.tokens_b, tag=np.array(tag), per_layer=np.array(json.dumps(per_layer)))
    os.replace(tmp, S3_P)


def load_s3(tr, tag: int) -> list:
    z = np.load(S3_P, allow_pickle=False)
    assert int(z["tag"]) >= tag, f"sensor3 state tag {int(z['tag'])} < next_layer {tag}"
    tr.mass_a, tr.mass_b, tr.hits_a, tr.hits_b = z["mass_a"], z["mass_b"], z["hits_a"], z["hits_b"]
    tr.tokens_a, tr.tokens_b = z["tokens_a"], z["tokens_b"]
    per_layer = json.loads(str(z["per_layer"]))
    return [r for r in per_layer if r["layer"] < tag]


def save_s4(tag: int, x_pruned: torch.Tensor, per_layer: list, probe_idx: list) -> None:
    tmp = TMP / "sensor4_probe.tmp.pt"
    torch.save({"tag": tag, "x_pruned": x_pruned, "per_layer": per_layer, "probe_idx": probe_idx}, tmp)
    if S4_P.is_file():
        os.replace(S4_P, S4_PREV)
    os.replace(tmp, S4_P)


def load_s4(tag: int):
    for p in (S4_P, S4_PREV):
        if p.is_file():
            d = torch.load(p, weights_only=False)
            if d["tag"] == tag:
                return d
    raise RuntimeError(f"no sensor4 probe state with tag {tag} (.tmp/sensor4_probe*.pt)")


# ------------------------------------------------------------------ calibration state (embed_tokens via HTTP Range)
def init_calib(flat: dict, st: dict) -> None:
    log("init: streaming embed_tokens via HTTP Range (16MiB spans) ->", EMBED_P.name)
    mini = torch.load(MINIMAP, weights_only=False)
    ids = mini["calib_input_ids"].long().numpy()
    assert ids.shape == (N_CHUNKS, SEQ)
    ref = np.load(DATA / "router_calib_ids.npy")
    if ref.shape == ids.shape:
        assert (ref.astype(np.int64) == ids).all(), "router_calib_ids.npy != minimap calib ids"
    sf, a, b = IO.tensor_abs(flat, "model.language_model.embed_tokens.weight")
    assert b - a == 248320 * HID * 2
    if not EMBED_P.is_file() or EMBED_P.stat().st_size != b - a:
        with open(EMBED_P, "wb") as fh:
            for s in range(a, b, 128 * 2**20):
                fh.write(IO.fetch_abs(sf, s, min(s + 128 * 2**20, b)))
    mm = IO.memmap_u16(EMBED_P, (248320, HID))
    X = np.lib.format.open_memmap(X_P, mode="w+", dtype=np.float32, shape=(N_CHUNKS, SEQ, HID * HC))
    for c in range(0, N_CHUNKS, 8):
        rows = np.asarray(mm[ids[c:c + 8].reshape(-1)])
        f32 = (rows.astype(np.uint32) << 16).view(np.float32).reshape(-1, SEQ, HID)
        X[c:c + 8] = np.tile(f32, (1, 1, HC))
    X.flush()
    del X
    probe = SS.select_stratified_probe_indices()
    assert len(probe) == 4 and len(set(probe)) == 4
    Xr = np.load(X_P, mmap_mode="r")
    xp = torch.from_numpy(np.ascontiguousarray(Xr[probe]))
    save_s4(0, xp, [], probe)
    tr = SS.Sensor3SplitHalfTracker(N_LAYERS, 256, 8)
    save_s3(tr, [], 0)
    st.update(init_done=True, probe_idx=probe, next_layer=0)
    jsave(STATE_P, st)
    log("init done: X0", X_P.name, "probe chunks [en,es,code,think] =", probe)


# ------------------------------------------------------------------ layer build / forward
class MiniMapEmbedding(torch.nn.Module):
    """Replaces Qwen4MoeTextNGramEmbedding in layer 1: returns exact teacher PLE vectors for the calib batch."""

    def __init__(self, holder: dict):
        super().__init__()
        self.holder = holder

    def forward(self, input_ids, cache=None, **kw):
        return self.holder["emb"]


def build_layer(cfg, l: int, man: dict, dest: Path, dtype: torch.dtype, holder: dict):
    torch.set_default_dtype(torch.bfloat16)
    try:
        layer = Qwen4MoeTextDecoderLayer(cfg, l)
    finally:
        torch.set_default_dtype(torch.float32)
    if layer.ple is not None:
        layer.ple.ple_embedding = MiniMapEmbedding(holder)
    params = dict(layer.named_parameters())
    rels = set(man["tensors"])
    assert set(params) == rels, (sorted(set(params) ^ rels)[:6])
    for rel, info in man["tensors"].items():
        t = IO.read_raw_bf16(dest / info["file"], info["shape"])
        assert tuple(params[rel].shape) == tuple(t.shape), rel
        params[rel].data.copy_(t)
        del t
    layer.eval().requires_grad_(False)
    return layer.float() if dtype == torch.float32 else layer


class Ctx:
    def __init__(self, cfg):
        self.cfg = cfg
        self.rot = Qwen4MoeTextRotaryEmbedding(cfg).eval()
        self.cache = {}
        self.holder = {"emb": None}

    def aux(self, B: int, dtype: torch.dtype):
        key = (B, dtype)
        if key not in self.cache:
            xb = torch.zeros(B, SEQ, HID, dtype=dtype)
            pos = torch.arange(SEQ).view(1, 1, SEQ).expand(3, B, SEQ)
            mk = {"config": self.cfg, "inputs_embeds": xb, "attention_mask": None, "cache": None}
            self.cache[key] = (self.rot(xb, pos), create_compression_mask(**mk), create_recurrent_attention_mask(**mk),
                               torch.zeros(B, SEQ, dtype=torch.long))
        return self.cache[key]

    def fwd(self, layer, x: torch.Tensor) -> torch.Tensor:
        pos, im, lm, ids = self.aux(x.shape[0], x.dtype)
        return layer(x, position_embeddings=pos, attention_mask=im, conv_mask=lm, ple_input_ids=ids)


def benchmark_dtype(ctx: Ctx, layer_bf16, X) -> tuple[str, dict]:
    """1 chunk through layer 0: bf16 vs fp32 CPU compute; pick fastest (exports stay BF16)."""
    x32 = torch.from_numpy(np.ascontiguousarray(X[0:1]))
    res = {}
    with torch.no_grad():
        ctx.fwd(layer_bf16, x32[:, :16].new_zeros(1, SEQ, HID * HC).to(torch.bfloat16))  # warmup
        t = time.perf_counter()
        ctx.fwd(layer_bf16, x32.to(torch.bfloat16))
        res["bf16_s"] = round(time.perf_counter() - t, 3)
        l32 = copy.deepcopy(layer_bf16).float()
        ctx.fwd(l32, torch.zeros(1, SEQ, HID * HC))
        t = time.perf_counter()
        ctx.fwd(l32, x32)
        res["fp32_s"] = round(time.perf_counter() - t, 3)
        del l32
    pick = "bf16" if res["bf16_s"] <= res["fp32_s"] else "fp32"
    res["selected"] = pick
    return pick, res


def teacher_pass(ctx: Ctx, layer, l: int, X, Xn, tracker, dtype, ple_emb) -> None:
    tracker.mass_a[l] = 0
    tracker.mass_b[l] = 0
    tracker.hits_a[l] = 0
    tracker.hits_b[l] = 0
    tracker.tokens_a[l] = 0
    tracker.tokens_b[l] = 0
    cap = {}

    def hook(_m, _i, out):
        cap["probs"] = torch.softmax(out[0].float(), dim=-1)
        cap["idx"] = out[2]

    h = layer.mlp.gate.register_forward_hook(hook)
    try:
        with torch.no_grad():
            for c0 in range(0, N_CHUNKS, CB):
                x = torch.from_numpy(np.ascontiguousarray(X[c0:c0 + CB])).to(dtype)
                if ple_emb is not None:
                    ctx.holder["emb"] = ple_emb[c0:c0 + CB].to(dtype)
                y = ctx.fwd(layer, x)
                for j in range(CB):  # inline Sensor 3 feed: no extra passes
                    sl = slice(j * SEQ, (j + 1) * SEQ)
                    tracker.update(l, c0 + j, cap["probs"][sl], cap["idx"][sl])
                Xn[c0:c0 + CB] = y.float().numpy()
    finally:
        h.remove()


# ------------------------------------------------------------------ output writing
def stage_layer(l: int, man: dict, dest: Path, keep: list[int], expected: dict) -> None:
    out = {}
    for rel, info in man["tensors"].items():
        key = f"model.layers.{l}.{rel}"
        if rel in EXPERT_KEYS:
            mm = IO.memmap_u16(dest / info["file"], info["shape"])
            t = torch.from_numpy(np.ascontiguousarray(mm[keep]).view(np.int16)).view(torch.bfloat16)
            del mm
        else:
            t = IO.read_raw_bf16(dest / info["file"], info["shape"])
        out[key] = t
    if l == 1:
        out.update(ple_i64())
        raw = np.fromfile(PLE_BIN, dtype=np.uint16)
        assert raw.size == ple_rows() * 128
        out[PLE_PRE + "ngram_embedding.shard_0.weight"] = torch.from_numpy(raw.view(np.int16)).view(
            torch.bfloat16).reshape(ple_rows(), 128)
    for k, t in out.items():
        if t.dtype == torch.bfloat16 and not torch.isfinite(t.float()).all():
            raise Pause(6, f"NaN/Inf in exported tensor {k}")
    d = diff_spec(spec_of(out), expected, only_prefixes=(f"model.layers.{l}.",))
    d_missing = [k for k in d["missing"]]
    if not d["ok"]:
        raise Pause(5, f"DIFF_FAIL before staging layer {l}: {json.dumps(d)[:600]}")
    assert not d_missing
    STAGE.mkdir(parents=True, exist_ok=True)
    tmp = STAGE / f"layer_{l:02d}.part"
    save_file(out, str(tmp), metadata={"format": "pt"})
    os.replace(tmp, STAGE / f"layer_{l:02d}.safetensors")


def shard_name(g: int) -> str:
    return f"model-{g + 1:05d}-of-{N_SHARDS:05d}.safetensors"


def merge_group(g: int, expected: dict, st: dict) -> None:
    ls = range(g * LAYERS_PER_SHARD, (g + 1) * LAYERS_PER_SHARD)
    files = [STAGE / f"layer_{l:02d}.safetensors" for l in ls]
    if not all(f.is_file() for f in files):
        return
    if (OUT / shard_name(g)).is_file() and g in st["shards_written"]:
        return
    merged = {}
    for f in files:
        with safe_open(str(f), framework="pt") as fh:
            for k in fh.keys():
                merged[k] = fh.get_tensor(k).clone()  # detach from mmap (Windows keeps file locked)
    import gc
    gc.collect()
    d = diff_spec(spec_of(merged), expected, only_prefixes=tuple(f"model.layers.{l}." for l in ls))
    if not d["ok"]:
        raise Pause(5, f"DIFF_FAIL before writing {shard_name(g)}: {json.dumps(d)[:600]}")
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = OUT / (shard_name(g) + ".part")
    save_file(merged, str(tmp), metadata={"format": "pt"})
    os.replace(tmp, OUT / shard_name(g))
    n_t = len(merged)
    del merged
    gc.collect()
    st["shards_written"] = sorted(set(st["shards_written"]) | {g})
    jsave(STATE_P, st)
    for f in files:
        for attempt in range(5):
            try:
                f.unlink()
                break
            except PermissionError:
                gc.collect()
                time.sleep(1.0)
        else:
            log(f"WARN could not delete {f.name}; will retry on next resume")
            return
    st["shards_written"] = sorted(set(st["shards_written"]) | {g})
    jsave(STATE_P, st)
    log(f"wrote {shard_name(g)} ({n_t} tensors, {(OUT / shard_name(g)).stat().st_size / 2**30:.2f} GiB)")



# ------------------------------------------------------------------ finalize (after layer 39)
def finalize(flat: dict, expected: dict, st: dict, s3_layers: list, s4_layers: list, cleanup_ple: bool) -> None:
    log("finalize: sensors 3/4 reports")
    tr_report = SS.Sensor3SplitHalfTracker(N_LAYERS, 256, 8).save_report(s3_layers)
    s4_report = SS.save_sensor4_report(s4_layers, st["probe_idx"])
    log("S3:", tr_report["headline"], "| S4:", s4_report["headline"])

    extras = {}
    if EMBED_P.is_file() and EMBED_P.stat().st_size == 248320 * HID * 2:
        extras["model.embed_tokens.weight"] = IO.read_raw_bf16(EMBED_P, (248320, HID))
    else:
        raw = IO.fetch_tensor_bytes(flat, "model.language_model.embed_tokens.weight")
        extras["model.embed_tokens.weight"] = torch.frombuffer(bytearray(raw), dtype=torch.int16).view(
            torch.bfloat16).reshape(248320, HID)
    for src, dst in [("lm_head.weight", "lm_head.weight")] + [
            (f"model.language_model.hyper_connection_mixer.{n}", f"model.hyper_connection_mixer.{n}")
            for n in ("hc_norm.weight", "input_mix_weight_down.weight", "input_mix_weight_up.weight")]:
        raw = IO.fetch_tensor_bytes(flat, src)
        shape = flat[src][1]["shape"]
        extras[dst] = torch.frombuffer(bytearray(raw), dtype=torch.int16).view(torch.bfloat16).reshape(shape)
        log("streamed", dst, shape)
    d = diff_spec(spec_of(extras), expected, only_prefixes=("model.embed_tokens", "lm_head", "model.hyper_connection_mixer"))
    if not d["ok"]:
        raise Pause(5, f"DIFF_FAIL extras shard: {json.dumps(d)[:600]}")
    tmp = OUT / (shard_name(N_SHARDS - 1) + ".part")
    save_file(extras, str(tmp), metadata={"format": "pt"})
    os.replace(tmp, OUT / shard_name(N_SHARDS - 1))
    del extras

    # index + exact full diff of the written checkpoint against meta
    wm, total, planned, n_bf16, n_i64 = {}, 0, {}, 0, 0
    for g in range(N_SHARDS):
        with safe_open(str(OUT / shard_name(g)), framework="pt") as fh:
            for k in fh.keys():
                sl = fh.get_slice(k)
                shp, dt = list(sl.get_shape()), sl.get_dtype()
                assert dt in ("BF16", "I64"), (k, dt)
                n = int(np.prod(shp)) if shp else 1
                total += n * (2 if dt == "BF16" else 8)
                n_bf16 += n if dt == "BF16" else 0
                n_i64 += n if dt == "I64" else 0
                wm[k] = shard_name(g)
                planned[k] = (shp, dt)
    d = diff_spec(planned, expected)
    if not d["ok"]:
        raise Pause(5, f"DIFF_FAIL final index: {json.dumps(d)[:800]}")
    jsave(OUT / "model.safetensors.index.json", {"metadata": {"total_size": total}, "weight_map": dict(sorted(wm.items()))})

    # clean config.json (text-only Qwen4MoeForCausalLM)
    cfgd = text_cfg_dict(TARGET_K)
    cfgd.update(architectures=["Qwen4MoeForCausalLM"], model_type="qwen4_moe_text", tie_word_embeddings=False,
                dtype="bfloat16", transformers_version=json.loads((META_SRC / "config.json").read_text()).get(
                    "transformers_version", "5.26.0.dev0"))
    jsave(OUT / "config.json", cfgd)
    chk = Qwen4MoeTextConfig(**{k: v for k, v in cfgd.items() if k not in ("architectures", "transformers_version")})
    assert chk.num_experts == TARGET_K and chk.split_ngram_parts == 1 and chk.ngram_vocab_size_base == PLE_BASE
    for f in ("generation_config.json", "tiktoken.model", "tokenization_qwen4.py", "encoding_qwen4.py",
              "tokenizer_config.json", "README-tokenizer.md"):
        shutil.copy2(META_SRC / f, OUT / f)
    if (META_SRC / "tokenizer-compat").is_dir():
        shutil.copytree(META_SRC / "tokenizer-compat", OUT / "tokenizer-compat", dirs_exist_ok=True)
    assert not (OUT / "tokenizer.json").exists()

    meta_params = sum(int(np.prod(v[0])) for v in expected.values())
    ver = {"params_bf16": n_bf16, "params_i64_buffers": n_i64, "params_total": n_bf16 + n_i64,
           "meta_total_params": meta_params, "dtypes": ["BF16", "I64"], "total_size_bytes": total,
           "keys": len(wm), "diff_ok": True}
    assert n_bf16 + n_i64 == meta_params, ver
    log("verify:", json.dumps(ver))
    jsave(TMP / "surgery_final_verify.json", ver)

    r = subprocess.run([sys.executable, str(HERE / "surgery_sensors.py"), "--sensor", "s1-bf16", "--bf16-dir", str(OUT)],
                       capture_output=True, text=True)
    log("Sensor1a rc =", r.returncode, (r.stdout or r.stderr)[-300:].replace("\n", " "))
    if r.returncode != 0:
        raise Pause(6, "Sensor 1a failed")

    # cleanup: ONLY .tmp/layer_*, .tmp/calib_* (and .tmp/ple_* only with --cleanup-ple); never .sonnet_room
    for p in list(TMP.glob("layer_*")) + list(TMP.glob("calib_*")) + (list(TMP.glob("ple_*")) if cleanup_ple else []):
        if ".sonnet_room" in str(p):
            continue
        shutil.rmtree(p) if p.is_dir() else p.unlink()
    shutil.rmtree(STAGE, ignore_errors=True)
    st["final_done"] = True
    jsave(STATE_P, st)
    log("FINAL_DONE", "cleanup_ple =", cleanup_ple)


# ------------------------------------------------------------------ main
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", action="store_true", required=True)
    ap.add_argument("--max-layers", type=int, required=True)
    ap.add_argument("--target-experts", "--k", dest="target_experts", type=int, default=DEFAULT_K,
                    help="expertos que se conservan por capa (b3_4 = 48; B3.5: 128/144/96/80)")
    ap.add_argument("--keep-json", type=Path, default=None, help="seleccion externa {k, layers:[[...]]} (p. ej. C5)")
    ap.add_argument("--ple-base", type=int, default=DEFAULT_PLE_BASE, help="base PLE por cabeza (74000 = b3_4)")
    ap.add_argument("--ple-bin", type=Path, default=None)
    ap.add_argument("--ple-minimap", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--cleanup-ple", action="store_true", help="also delete .tmp/ple_* (Phase-1 PLE caches)")
    args = ap.parse_args()
    configure(args.target_experts, args.ple_base, args.keep_json, args.ple_bin, args.ple_minimap, args.out_dir)
    torch.set_num_threads(os.cpu_count() or 8)
    try:
        return run(args)
    except Pause as p:
        log(p.msg)
        print(json.dumps({"status": p.msg.split(":")[0][:40], "code": p.code}))
        return p.code


def run(args) -> int:
    f = free_gib()
    if f < MIN_FREE_START:
        raise Pause(4, f"DISK_MARGIN_PAUSE: D: free {f:.1f} GiB < {MIN_FREE_START}")
    diag = jload(ROOT / "surgery_diagnostics.json", {}).get("sensors", {})
    if diag.get("sensor2", {}).get("status") != "PASS" or diag.get("sensor5", {}).get("status") not in ("PASS", "WARN"):
        raise Pause(6, "PREREQ_FAIL: sensor2 must PASS and sensor5 PASS/WARN")
    for p in (ROOT / "contract_audit.json", TMP / "i64_audit.json", PLE_BIN, MINIMAP, TMP / "all_shard_headers.json"):
        if not p.is_file():
            raise Pause(6, f"PHASE1_MISSING: {p}")
    assert PLE_BIN.stat().st_size == ple_rows() * 128 * 2

    flat = IO.flat_index(IO.load_headers())
    expected = meta_expected()
    d = diff_spec(planned_full_spec(flat, ple_rows()), expected)
    jsave(TMP / "meta_diff_report.json", d)
    if not d["ok"]:
        raise Pause(5, f"DIFF_FAIL (meta contract): {json.dumps(d)[:800]}")
    ple_i64()
    log(f"meta diff OK: {d['n_planned']} keys == {d['n_meta']} (key/shape/dtype), D: free {f:.1f} GiB")

    st = jload(STATE_P) or new_state()
    if st.get("final_done"):
        log("already finalized")
        return 0
    if not st["init_done"]:
        init_calib(flat, st)
    cfg = make_cfg(256)
    ctx = Ctx(cfg)
    tracker = SS.Sensor3SplitHalfTracker(N_LAYERS, 256, 8)
    nl = st["next_layer"]
    s3_layers = load_s3(tracker, nl)
    s4 = load_s4(nl)
    s4_layers, xp, probe = s4["per_layer"], s4["x_pruned"], st["probe_idx"]
    sel = jload(SEL_JSON, {"layers": {}})
    sel["layers"] = {k: v for k, v in sel["layers"].items() if int(k) < nl}
    dtype = {"bf16": torch.bfloat16, "fp32": torch.float32}.get(st["compute_dtype"])
    ple_emb = None
    for g in range(N_LAYERS // LAYERS_PER_SHARD):  # recover groups staged but not yet merged
        merge_group(g, expected, st)

    done_in_batch = 0
    while st["next_layer"] < N_LAYERS and done_in_batch < args.max_layers:
        l = st["next_layer"]
        f = free_gib()
        if f < MIN_FREE_LAYER:
            raise Pause(4, f"DISK_MARGIN_PAUSE: D: free {f:.1f} GiB before layer {l}")
        t0 = time.time()
        dest = TMP / f"layer_{l}"
        man = IO.download_layer(flat, l, dest)  # (a)
        t_dl = time.time() - t0
        X = np.load(X_P, mmap_mode="r")
        if dtype is None:  # Blindaje 3: benchmark on layers.0 (1 chunk)
            lay = build_layer(cfg, 0, man, dest, torch.bfloat16, ctx.holder)
            pick, bench = benchmark_dtype(ctx, lay, X)
            dtype = torch.bfloat16 if pick == "bf16" else torch.float32
            st.update(compute_dtype=pick, bench=bench)
            jsave(STATE_P, st)
            log("benchmark layers.0:", json.dumps(bench))
            lay = lay.float() if dtype == torch.float32 else lay
        else:
            lay = build_layer(cfg, l, man, dest, dtype, ctx.holder)
        if l == 1:
            mini = torch.load(MINIMAP, weights_only=False)
            tid = mini["calib_teacher_ids"].numpy()
            rows = mini["orig_rows"].numpy()
            pos = np.searchsorted(rows, tid)
            assert (rows[np.clip(pos, 0, rows.size - 1)] == tid).all(), "teacher ple ids missing in minimap"
            ple_emb = mini["vectors"][torch.from_numpy(pos.reshape(-1))].reshape(N_CHUNKS, SEQ, 16 * 128)
            del mini
        else:
            ple_emb = None
        # (b) official forward + inline Sensor 3 feed
        t1 = time.time()
        Xn = np.lib.format.open_memmap(X_NEXT_P, mode="w+", dtype=np.float32, shape=X.shape)
        teacher_pass(ctx, lay, l, X, Xn, tracker, dtype, ple_emb)
        Xn.flush()
        t_fwd = time.time() - t1
        # (c) top-48 by retained probability mass + split-half metrics
        mass = tracker.mass_a[l] + tracker.mass_b[l]
        keep = select_keep(l, mass)
        s3m = tracker.finalize_layer(l, keep)
        hits = tracker.hits_a[l] + tracker.hits_b[l]
        # (d) Sensor 4 on the 4-chunk probe (teacher just computed vs pruned propagation)
        xt_in = torch.from_numpy(np.ascontiguousarray(X[probe])).to(dtype)
        xt_next = torch.from_numpy(np.ascontiguousarray(Xn[probe])).to(dtype)
        if ple_emb is not None:
            ctx.holder["emb"] = ple_emb[probe].to(dtype)
        pos_emb, im, lm, ids = ctx.aux(4, dtype)
        xp_next, s4m = SS.evaluate_sensor4_layer_step(
            layer_idx=l, layer_module=lay, x_teacher_in=xt_in, x_teacher_next=xt_next,
            x_pruned_in=xp.to(dtype), keep_experts=keep, pos_emb=pos_emb, idx_mask=im, lin_mask=lm, ple_ids=ids)
        s4_layers.append(s4m)
        log(f"layer {l}: S3 mass48={s3m['retained_mass_top48']:.3f} A/B={s3m['overlap_pct_ab']:.0f}% | "
            f"S4 cos={s4m['cos_sim']:.4f} nr={s4m['norm_ratio']:.3f} top8={s4m['router_top8_overlap_pruned_input']:.3f}")
        if s4m["abort_reasons"]:
            try:
                SS.save_sensor4_report(s4_layers, probe)
            except RuntimeError:
                pass
            raise Pause(3, f"ABORT_DIVERGENCE at layer {l}: {s4m['abort_reasons']}")
        s3_layers.append(s3m)
        # (e,f) slice 48 experts + 48 router rows (raw BF16 bytes) and stage/write shards
        stage_layer(l, man, dest, keep, expected)
        sel["layers"][str(l)] = {
            "layer": l, "kept_experts": keep, "retained_mass_top48": s3m["retained_mass_top48"],
            "retained_top8_hit_frac": round(float(hits[keep].sum() / max(1, hits.sum())), 5),
            "mass_per_kept_expert": [round(float(mass[i] / mass.sum()), 6) for i in keep],
            "sensor3": s3m, "sensor4": s4m, "compute_dtype": st["compute_dtype"],
            "seconds": {"download": round(t_dl, 1), "forward": round(t_fwd, 1), "total": round(time.time() - t0, 1)}}
        sel.update(target_experts=args.target_experts, experts_original=256, source="Qwen/Qwen4-35B-A3B",
                   selection=(f"top-{TARGET_K} by summed softmax router probability mass over 64x512 calib tokens"
                              if KEEP_LAYERS is None else f"external keep list ({TARGET_K}/layer)"),
                   calib_tokens=N_CHUNKS * SEQ, probe_chunks=probe)
        jsave(SEL_JSON, sel)
        # commit point
        save_s3(tracker, s3_layers, l + 1)
        save_s4(l + 1, xp_next.float(), s4_layers, probe)
        xp = xp_next.float()
        del X, Xn, lay
        os.replace(X_NEXT_P, X_P)
        st["next_layer"] = l + 1
        jsave(STATE_P, st)
        if (l + 1) % LAYERS_PER_SHARD == 0:
            merge_group(l // LAYERS_PER_SHARD, expected, st)
        shutil.rmtree(dest, ignore_errors=True)  # (g)
        done_in_batch += 1
        log(f"layer {l} done in {time.time() - t0:.0f}s (dl {t_dl:.0f}s, fwd {t_fwd:.0f}s); free D: {free_gib():.1f} GiB")

    if st["next_layer"] >= N_LAYERS:
        finalize(flat, expected, st, s3_layers, s4_layers, args.cleanup_ple)
    print(json.dumps({"status": "BATCH_DONE", "next_layer": st["next_layer"], "of": N_LAYERS,
                      "compute_dtype": st["compute_dtype"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
