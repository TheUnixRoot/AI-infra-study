#!/usr/bin/env python3
"""N3A-1 size table (Qwen3.5-2B / Qwen3.5-4B) for Hadamard(512) + GPTQ ternary -> PQ2_0.

All dimensions come from the REAL Hugging Face `config.json` of `Qwen/Qwen3.5-2B` and
`Qwen/Qwen3.5-4B` (only that file is downloaded, see `fetch_dims`) and are frozen in
`n3a1_dims.json`. Nothing in this module needs a GPU, Docker or model weights.

Contract preserved exactly (2B, validated):
  prism.hadamard v2, block_size=512 (normalised Sylvester-Walsh-Hadamard, explicit signs,
  axis = input/last dimension), PQ2_0 g128 with fp16 scales, tied_output=True,
  ssm_alpha/ssm_beta stay F32, special tokens 248045/248046/248068/248069.

Public API: load_dims, get_size, tensor_inventory, hadamard_report, assert_hadamard_divisible,
group_report, estimate_pq2_size_mib, estimate_vram_mib, vram_check, leak_gate,
assert_special_tokens_in_vocab, assert_special_tokens_in_calib, validate_gguf_meta.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, NamedTuple, Sequence

SCRIPT_DIR = Path(__file__).resolve().parent
DIMS_PATH = SCRIPT_DIR / "n3a1_dims.json"
TMP_CFG_DIR = SCRIPT_DIR / ".tmp" / "n3a1_cfg"
HF_REPOS = {"2b": "Qwen/Qwen3.5-2B", "4b": "Qwen/Qwen3.5-4B"}
SIZES = tuple(HF_REPOS)

# ---- contract constants -------------------------------------------------------------------
HADAMARD_VERSION = 2
HADAMARD_BLOCK = 512
GROUP_SIZE = 128
PQ2_0_BLOCK_BYTES = 34            # 128 ternary values * 2 bit = 32 B + one fp16 scale = 2 B
MIB = 1024 * 1024
GIB = 1024 * MIB
SPECIAL_TOKENS: dict[int, str] = {
    248045: "<|im_start|>",
    248046: "<|im_end|>",
    248068: "<think>",
    248069: "</think>",
}
F32_FAMILIES = ("ssm_alpha.weight", "ssm_beta.weight")   # forced to F32 via llama-quantize --tensor-type
LLAMA_QUANTIZE_FLAGS = (
    "--output-tensor-type pq2_0 --token-embedding-type pq2_0 "
    "--tensor-type ssm_alpha=f32 --tensor-type ssm_beta=f32"
)  # verbatim from .build/logs/quant_N3A1_gptq.log (2B)

# ---- reference numbers found in the repo (2B). TARGET = to be verified by the orchestrator ----
REF_2B_QUANT_SIZE_MIB = 482.86     # .build/logs/quant_N3A1_gptq.log: "quant size = 482.86 MiB (2.15 BPW)"
REF_2B_F16_MODEL_SIZE_MIB = 3590.34  # same log: "model size = 3590.34 MiB (16.00 BPW)"
REF_2B_F16_FILE_MIB = 3600.8       # README.md section 4.3/4.4: "3600,8 -> 493,3 MiB"
REF_2B_FILE_MIB = 493.3            # README.md: N3A-1 PQ2_0 file (also the TARGET for the re-run)
TARGET_2B = {"file_mib": 493.3, "ppl": 53.12, "max_leak_ppl": 0.15}      # TARGET (to be verified)
TARGET_4B = {"file": "qwen3.5-4b-N3A1-gptq-PQ2_0.gguf", "max_vram_gib": 1.90, "ctx": 2048,
             "max_leak_ppl": 0.15}                                       # TARGET (to be verified)

# Metadata (tokenizer, hparams, prism.hadamard arrays) = file size - tensor payload. Calibrated on
# the 2B pair above: 493.3 - 482.86 = 10.44 MiB (cross-check: F16 file 3600.8 - 3590.34 = 10.46 MiB).
REF_2B_META_MIB = REF_2B_FILE_MIB - REF_2B_QUANT_SIZE_MIB


# ---- dims ------------------------------------------------------------------------------------
@dataclass(frozen=True)
class ModelSize:
    key: str
    repo: str
    hidden: int
    ffn: int
    n_layers: int
    n_head: int
    n_head_kv: int
    head_dim: int
    full_attn_interval: int
    lin_k_heads: int
    lin_v_heads: int
    lin_k_dim: int
    lin_v_dim: int
    conv_kernel: int
    vocab: int
    tied: bool
    mtp_layers: int
    layer_types: tuple[str, ...]

    @property
    def n_full(self) -> int:
        return sum(1 for t in self.layer_types if t == "full_attention")

    @property
    def n_gdn(self) -> int:
        return self.n_layers - self.n_full

    @property
    def qkv_dim(self) -> int:
        return 2 * self.lin_k_heads * self.lin_k_dim + self.lin_v_heads * self.lin_v_dim

    @property
    def v_inner(self) -> int:
        return self.lin_v_heads * self.lin_v_dim

    @property
    def v_tiled_in_gguf(self) -> bool:
        """llama.cpp converters reorder V heads grouped->tiled iff num_v_heads != num_k_heads."""
        return self.lin_v_heads != self.lin_k_heads

    @property
    def expected_tensor_count(self) -> int:
        return 2 + self.n_gdn * 14 + self.n_full * 11   # verified: 2B -> 320 (quant log "[ 320/ 320]")

    @property
    def folded_weight_count(self) -> int:
        return self.n_gdn * 3 + self.n_full * 4 + self.n_layers * 3   # 2B -> 150, 4B -> 200


def load_dims(path: Path = DIMS_PATH) -> dict[str, dict]:
    if not path.is_file():
        raise FileNotFoundError(f"{path.name} missing: run `python n3a1_config.py --fetch` (config.json only)")
    return json.loads(path.read_text(encoding="utf-8"))["sizes"]


def get_size(key: str, dims: dict[str, dict] | None = None) -> ModelSize:
    key = key.lower()
    if key not in SIZES:
        raise ValueError(f"unknown model size {key!r}; expected one of {SIZES}")
    d = (dims or load_dims())[key]
    return ModelSize(
        key=key, repo=d["repo"], hidden=d["hidden_size"], ffn=d["intermediate_size"],
        n_layers=d["num_hidden_layers"], n_head=d["num_attention_heads"], n_head_kv=d["num_key_value_heads"],
        head_dim=d["head_dim"], full_attn_interval=d["full_attention_interval"],
        lin_k_heads=d["linear_num_key_heads"], lin_v_heads=d["linear_num_value_heads"],
        lin_k_dim=d["linear_key_head_dim"], lin_v_dim=d["linear_value_head_dim"],
        conv_kernel=d["linear_conv_kernel_dim"], vocab=d["vocab_size"], tied=bool(d["tie_word_embeddings"]),
        mtp_layers=d.get("mtp_num_hidden_layers", 0), layer_types=tuple(d["layer_types"]),
    )


def extract_dims(cfg: dict, repo: str, cfg_sha256: str) -> dict:
    t = cfg["text_config"]
    keys = ("hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads",
            "head_dim", "full_attention_interval", "linear_num_key_heads", "linear_num_value_heads",
            "linear_key_head_dim", "linear_value_head_dim", "linear_conv_kernel_dim", "vocab_size",
            "tie_word_embeddings", "mtp_num_hidden_layers", "rms_norm_eps", "eos_token_id", "layer_types")
    out = {k: t[k] for k in keys}
    out["repo"] = repo
    out["config_json_sha256"] = cfg_sha256
    out["num_full_attention_layers"] = t["layer_types"].count("full_attention")
    out["attn_output_gate"] = t["attn_output_gate"]
    return out


def fetch_dims(out_path: Path = DIMS_PATH, cache_dir: Path = TMP_CFG_DIR) -> dict:
    """Download ONLY config.json of each repo into .tmp (never C:) and freeze the dims."""
    from huggingface_hub import hf_hub_download

    cache_dir = cache_dir.resolve()
    if SCRIPT_DIR.joinpath(".tmp").resolve() not in cache_dir.parents:
        raise RuntimeError("cache_dir must live under b3_1_hadamard_bonsai/.tmp")
    sizes: dict[str, dict] = {}
    for key, repo in HF_REPOS.items():
        p = Path(hf_hub_download(repo, "config.json", local_dir=str(cache_dir / repo.split("/")[1])))
        raw = p.read_bytes()
        sizes[key] = extract_dims(json.loads(raw), repo, hashlib.sha256(raw).hexdigest())
    doc = {"source": "huggingface config.json (text_config) of each repo; downloaded by n3a1_config.py --fetch",
           "sizes": sizes}
    out_path.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return doc


# ---- tensor inventory ------------------------------------------------------------------------
def tensor_inventory(s: ModelSize) -> list[dict]:
    """Every tensor family. GGUF dims are [in(ne0), out(ne1)]; `count` = number of layers/instances."""
    def fam(name, ne0, ne1, count, dtype, folded=False, note=""):
        return {"name": name, "ne0": ne0, "ne1": ne1, "count": count, "dtype": dtype,
                "folded": folded, "in_dim": ne0, "note": note}

    H, F = s.hidden, s.ffn
    inv = [
        fam("token_embd.weight", H, s.vocab, 1, "PQ2_0", False, "tied output head; latent rotated (inverse_weight_names)"),
        fam("output_norm.weight", H, 1, 1, "F32"),
    ]
    g, a, L = s.n_gdn, s.n_full, s.n_layers
    inv += [
        fam("attn_norm.weight", H, 1, L, "F32"),
        fam("post_attention_norm.weight", H, 1, L, "F32"),
        fam("ffn_gate.weight", H, F, L, "PQ2_0", True),
        fam("ffn_up.weight", H, F, L, "PQ2_0", True),
        fam("ffn_down.weight", F, H, L, "PQ2_0", True),
        # GatedDeltaNet layers
        fam("attn_qkv.weight", H, s.qkv_dim, g, "PQ2_0", True, "GDN"),
        fam("attn_gate.weight", H, s.v_inner, g, "PQ2_0", True, "GDN z-gate"),
        fam("ssm_out.weight", s.v_inner, H, g, "PQ2_0", True, "GDN"),
        fam("ssm_alpha.weight", H, s.lin_v_heads, g, "F32", False, "F16 in source, forced F32; NOT folded"),
        fam("ssm_beta.weight", H, s.lin_v_heads, g, "F32", False, "F16 in source, forced F32; NOT folded"),
        fam("ssm_conv1d.weight", s.conv_kernel, s.qkv_dim, g, "F32"),
        fam("ssm_a", s.lin_v_heads, 1, g, "F32"),
        fam("ssm_dt.bias", s.lin_v_heads, 1, g, "F32"),
        fam("ssm_norm.weight", s.lin_v_dim, 1, g, "F32"),
        # full-attention layers
        fam("attn_q.weight", H, s.n_head * s.head_dim * 2, a, "PQ2_0", True, "q + output gate interleaved"),
        fam("attn_k.weight", H, s.n_head_kv * s.head_dim, a, "PQ2_0", True),
        fam("attn_v.weight", H, s.n_head_kv * s.head_dim, a, "PQ2_0", True),
        fam("attn_output.weight", s.n_head * s.head_dim, H, a, "PQ2_0", True),
        fam("attn_q_norm.weight", s.head_dim, 1, a, "F32"),
        fam("attn_k_norm.weight", s.head_dim, 1, a, "F32"),
    ]
    return inv


def inventory_counts(s: ModelSize) -> dict[str, int]:
    inv = tensor_inventory(s)
    return {
        "tensors_total": sum(f["count"] for f in inv),
        "pq2_0_total": sum(f["count"] for f in inv if f["dtype"] == "PQ2_0"),
        "f32_total": sum(f["count"] for f in inv if f["dtype"] == "F32"),
        "hadamard_weight_names": sum(f["count"] for f in inv if f["folded"]),
    }


# ---- Hadamard divisibility (B=512) and g128 grouping ----------------------------------------
def hadamard_widths(s: ModelSize) -> list[int]:
    """Distinct input widths that receive the Hadamard fold (folded weights + token_embd)."""
    w = {f["ne0"] for f in tensor_inventory(s) if f["folded"] or f["name"] == "token_embd.weight"}
    return sorted(w)


def hadamard_report(s: ModelSize, block: int = HADAMARD_BLOCK) -> dict:
    rows = []
    for f in tensor_inventory(s):
        if f["folded"] or f["name"] == "token_embd.weight":
            rows.append({"tensor": f["name"], "in_dim": f["ne0"], "mod_block": f["ne0"] % block,
                         "blocks_per_row": f["ne0"] // block, "ok": f["ne0"] % block == 0})
    bad = sorted({r["in_dim"] for r in rows if not r["ok"]})
    info = sorted({d for f in tensor_inventory(s) for d in (f["ne0"], f["ne1"])
                   if d > 1 and d % block != 0 and not (f["folded"] and d == f["ne0"])})
    return {
        "block": block, "folded_widths": hadamard_widths(s), "non_multiple_in_dims": bad, "rows": rows,
        "other_dims_not_multiple_of_block": info,
        "handling": ("Contract has NO padding: the fold acts on the input (last) axis in whole blocks of "
                     f"{block}. Any folded input width that is not a multiple of {block} is a hard error "
                     "(assert_hadamard_divisible raises ValueError); it is never padded or truncated. "
                     "Dims listed in other_dims_not_multiple_of_block are output rows, head dims, conv kernels "
                     "or F32-only tensors: they are not on a folded input axis, so they need no handling."),
    }


def assert_hadamard_divisible(widths: Iterable[int], block: int = HADAMARD_BLOCK) -> None:
    """Fail loudly. `W.view(-1, block)` alone could silently mix rows when width % block != 0."""
    bad = sorted({int(w) for w in widths if int(w) % block != 0})
    if bad:
        raise ValueError(f"Hadamard block {block} does not divide folded input width(s) {bad}; "
                         "the prism.hadamard contract has no padding rule")


def group_report(s: ModelSize, group: int = GROUP_SIZE) -> dict:
    fams = []
    for f in tensor_inventory(s):
        if f["dtype"] == "PQ2_0":
            fams.append({"tensor": f["name"], "in_dim": f["ne0"], "groups_per_row": f["ne0"] // group,
                         "ok": f["ne0"] % group == 0, "rows": f["ne1"], "count": f["count"],
                         "row_bytes": (f["ne0"] // group) * PQ2_0_BLOCK_BYTES})
    return {"group": group, "block_bytes": PQ2_0_BLOCK_BYTES, "all_ok": all(r["ok"] for r in fams), "families": fams}


# ---- analytic PQ2_0 size ---------------------------------------------------------------------
def tensor_bytes(f: dict) -> int:
    n = f["ne0"] * f["ne1"]
    if f["dtype"] == "PQ2_0":
        if f["ne0"] % GROUP_SIZE:
            raise ValueError(f"{f['name']}: in_dim {f['ne0']} not a multiple of g{GROUP_SIZE}")
        return f["ne1"] * (f["ne0"] // GROUP_SIZE) * PQ2_0_BLOCK_BYTES
    if f["dtype"] == "F32":
        return 4 * n
    raise ValueError(f["dtype"])


def sign_and_names_meta_bytes(s: ModelSize) -> int:
    """GGUF bytes of prism.hadamard.sign_values (int32 per width element) + weight_names strings."""
    signs = 4 * sum(hadamard_widths(s))
    names = 0
    for f in tensor_inventory(s):
        if f["folded"]:
            for il in range(f["count"]):    # lengths only: exact index digits do not change by more than ~1 B
                names += len(f"blk.{il}.{f['name']}") + 8
    return signs + names


def estimate_pq2_size_mib(s: ModelSize) -> dict:
    payload = sum(tensor_bytes(f) * f["count"] for f in tensor_inventory(s))
    # tokenizer + hparams are identical for 2B/4B (same 248320 vocab); only the Hadamard arrays differ.
    ref = get_size("2b")
    fixed_meta = REF_2B_META_MIB * MIB - sign_and_names_meta_bytes(ref)
    meta = fixed_meta + sign_and_names_meta_bytes(s)
    return {"model": s.key, "payload_mib": payload / MIB, "meta_mib": meta / MIB,
            "file_mib": (payload + meta) / MIB, "bpw_payload": 8.0 * payload / sum(
                f["ne0"] * f["ne1"] * f["count"] for f in tensor_inventory(s))}


# ---- VRAM estimator (ESTIMATE, not a measurement) --------------------------------------------
def estimate_vram_mib(s: ModelSize, ctx: int = 2048, n_ubatch: int = 512, kv_bytes: int = 2,
                      cuda_ctx_mib: float = 250.0, act_slack_mib: float = 64.0) -> dict:
    """Weights + KV + recurrent state + compute buffer (+ CUDA context). ASSUMPTIONS (all explicit):

    1. ngl=99: every tensor incl. token_embd (tied output head) is resident: weights = file payload.
    2. KV cache only exists for full-attention layers: n_full * 2 * n_head_kv * head_dim * ctx * kv_bytes
       (kv_bytes=2 -> f16 K and V; one sequence).
    3. GatedDeltaNet layers keep f32 recurrent state per sequence (n_seq=1):
       n_gdn * (v_heads*v_dim*v_dim*4 + (conv_kernel-1)*qkv_dim*4).
    4. Compute buffer = logits f32 (vocab * n_ubatch * 4, lm-head output) + activations
       n_ubatch * (3*ffn + 2*hidden) * 4 + act_slack_mib. This is a modelling guess.
    5. cuda_ctx_mib = CUDA context + cuBLAS/driver overhead on Pascal: an assumption (250 MiB), unmeasured.
    The orchestrator must replace this by the measured peak (n3a1_vram_peak.py); the estimate never
    stands in for a measurement.
    """
    weights = estimate_pq2_size_mib(s)["payload_mib"]
    kv = s.n_full * 2 * s.n_head_kv * s.head_dim * ctx * kv_bytes / MIB
    rec = s.n_gdn * (s.lin_v_heads * s.lin_v_dim * s.lin_v_dim * 4 + (s.conv_kernel - 1) * s.qkv_dim * 4) / MIB
    logits = s.vocab * n_ubatch * 4 / MIB
    act = n_ubatch * (3 * s.ffn + 2 * s.hidden) * 4 / MIB
    compute = logits + act + act_slack_mib
    total = weights + kv + rec + compute + cuda_ctx_mib
    return {"model": s.key, "ctx": ctx, "n_ubatch": n_ubatch, "weights_mib": weights, "kv_mib": kv,
            "recurrent_state_mib": rec, "compute_buffer_mib": compute, "cuda_context_mib": cuda_ctx_mib,
            "total_mib": total, "total_gib": total / 1024.0}


def vram_check(s: ModelSize, limit_gib: float = 1.90, **kw) -> dict:
    e = estimate_vram_mib(s, **kw)
    e["limit_gib"] = limit_gib
    e["fits_estimate"] = e["total_gib"] <= limit_gib
    e["headroom_mib"] = limit_gib * 1024.0 - e["total_mib"]
    e["status"] = "ESTIMATE ONLY (to be verified by measured nvidia-smi peak)"
    return e


def gptq_hessian_vram_mib(k: int, copies: int = 4) -> float:
    """Calibration-time VRAM of one KxK fp32 Hessian with `copies` live copies (H, damped H,
    Cholesky factor, inverse). Planning aid for the largest K (ffn_down input = ffn)."""
    return copies * k * k * 4 / MIB


# ---- gates -------------------------------------------------------------------------------------
class LeakResult(NamedTuple):
    leak: float
    max_leak: float
    passed: bool


def leak_gate(f16_ppl: float, pq2_ppl: float, max_leak: float = 0.15) -> LeakResult:
    """F16(rotated-snapped) -> PQ2_0 leak. Pass iff |pq2 - f16| < max_leak (strict). A large NEGATIVE
    leak also fails: it signals a mismatched evaluation, not a better model."""
    for name, v in (("f16_ppl", f16_ppl), ("pq2_ppl", pq2_ppl), ("max_leak", max_leak)):
        if not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0:
            raise ValueError(f"{name} must be a finite positive number, got {v!r}")
    leak = round(float(pq2_ppl) - float(f16_ppl), 9)  # kill binary-float noise at the boundary
    return LeakResult(leak=leak, max_leak=float(max_leak), passed=abs(leak) < round(float(max_leak), 9))


def _tok_str(t: object) -> str:
    return t.decode("utf-8", "replace") if isinstance(t, bytes) else str(t)


def assert_special_tokens_in_vocab(tokens: Sequence[object]) -> None:
    """`tokens` = tokenizer.ggml.tokens list. Checks id -> string for the 4 ChatML/think tokens."""
    for tid, text in SPECIAL_TOKENS.items():
        if tid >= len(tokens):
            raise AssertionError(f"special token id {tid} out of range (vocab {len(tokens)})")
        got = _tok_str(tokens[tid])
        if got != text:
            raise AssertionError(f"token {tid}: expected {text!r}, got {got!r}")


def assert_special_tokens_in_calib(ids: Iterable[int]) -> dict[int, int]:
    """Calibration stream must contain REAL special-token ids (parse_special=true), not text."""
    import numpy as np

    arr = np.asarray(list(ids) if not hasattr(ids, "dtype") else ids)
    counts = {tid: int((arr == tid).sum()) for tid in SPECIAL_TOKENS}
    missing = [t for t, c in counts.items() if c == 0]
    if missing:
        raise AssertionError(f"calibration tokens lack special ids {missing} (tokenise with parse_special=true)")
    return counts


def validate_gguf_meta(meta: dict, s: ModelSize) -> list[str]:
    """Compare F16 GGUF hparams (qwen35.*) with the size table. Returns list of mismatches."""
    exp = {"qwen35.block_count": s.n_layers, "qwen35.embedding_length": s.hidden,
           "qwen35.feed_forward_length": s.ffn, "qwen35.attention.head_count": s.n_head,
           "qwen35.attention.head_count_kv": s.n_head_kv, "qwen35.attention.key_length": s.head_dim,
           "qwen35.ssm.time_step_rank": s.lin_v_heads, "qwen35.ssm.group_count": s.lin_k_heads,
           "qwen35.ssm.state_size": s.lin_k_dim, "qwen35.ssm.conv_kernel": s.conv_kernel,
           "qwen35.full_attention_interval": s.full_attn_interval}
    bad = []
    for k, v in exp.items():
        if k in meta and int(meta[k]) != int(v):
            bad.append(f"{k}: gguf={meta[k]} table={v}")
        elif k not in meta:
            bad.append(f"{k}: missing in gguf")
    return bad


def full_report(key: str) -> dict:
    s = get_size(key)
    return {"size": key, "dims": {k: getattr(s, k) for k in (
                "hidden", "ffn", "n_layers", "n_gdn", "n_full", "n_head", "n_head_kv", "head_dim", "lin_k_heads",
                "lin_v_heads", "qkv_dim", "v_inner", "vocab", "tied", "v_tiled_in_gguf", "mtp_layers")},
            "counts": inventory_counts(s), "hadamard": hadamard_report(s), "g128": group_report(s),
            "size_estimate": estimate_pq2_size_mib(s), "vram": vram_check(s),
            "gptq_largest_hessian_mib": gptq_hessian_vram_mib(max(s.ffn, s.v_inner, s.hidden))}


def main() -> int:
    ap = argparse.ArgumentParser(description="N3A-1 size table")
    ap.add_argument("--fetch", action="store_true", help="download config.json only and freeze n3a1_dims.json")
    ap.add_argument("--report", choices=SIZES, help="print the full JSON report for one size")
    args = ap.parse_args()
    if args.fetch:
        fetch_dims()
        print(f"[ok] wrote {DIMS_PATH.name}")
    if args.report:
        print(json.dumps(full_report(args.report), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
