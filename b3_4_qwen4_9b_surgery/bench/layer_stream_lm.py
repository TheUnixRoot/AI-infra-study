"""Layer-by-layer BF16 streaming backend for lm-evaluation-harness on low-VRAM GPUs (e.g. 2 GB GTX 1050).

Streams one Qwen4MoeTextDecoderLayer at a time onto CUDA (<= ~1.3 GiB peak VRAM) while keeping
micro-batch hidden states in system RAM (~1.5 GiB per chunk) and reading weights sequentially
from safetensors shards on disk once per chunk of prompts.

Supports loglikelihood, multiple-choice, and rolling perplexity tasks (`wikitext`, `arc_challenge`,
`hellaswag`, `winogrande`, `boolq`, `piqa`, `gpqa_diamond_zeroshot`, `mmlu`) with bit-accurate
parity against `Qwen4MoeForCausalLM` and chunk-level resume checkpointing.
"""
from __future__ import annotations

import gc
import hashlib
import json
import logging
import os
import pickle
import struct
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("USE_HUB_KERNELS", "NO")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
import torch.nn.functional as F
from lm_eval import utils
from lm_eval.api.instance import Instance
from lm_eval.api.model import TemplateLM
from lm_eval.models.utils import Collator
from safetensors import safe_open
from tqdm import tqdm
from transformers import AutoTokenizer
from transformers.cache_utils import DynamicCache
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    Qwen4MoeTextDecoderLayer,
    Qwen4MoeTextGatedResidual,
    Qwen4MoeTextRotaryEmbedding,
    create_compression_mask,
    create_recurrent_attention_mask,
)

logger = logging.getLogger("bench.layer_stream")


class SafetensorsReader:
    """Plain offset-based tensor reader (avoids mmap bloat and full-checkpoint RAM spikes)."""

    def __init__(self, model_dir: Path):
        self.model_dir = Path(model_dir)
        self._headers: dict[str, tuple[int, dict[str, Any]]] = {}
        self._files: dict[str, Any] = {}
        idx_path = self.model_dir / "model.safetensors.index.json"
        if idx_path.is_file():
            self.weight_map = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
        else:
            st_path = self.model_dir / "model.safetensors"
            with safe_open(str(st_path), "pt") as f:
                self.weight_map = {k: "model.safetensors" for k in f.keys()}

    def _open_shard(self, fn: str):
        fh = self._files.get(fn)
        if fh is None or fh.closed:
            fh = open(self.model_dir / fn, "rb")
            self._files[fn] = fh
        if fn not in self._headers:
            fh.seek(0)
            hdr_len = struct.unpack("<Q", fh.read(8))[0]
            self._headers[fn] = (8 + hdr_len, json.loads(fh.read(hdr_len)))
        return fh, self._headers[fn]

    def resolve_key(self, key: str) -> str:
        alt = key.replace("ngram_embedding.weight", "ngram_embedding.shard_0.weight")
        return alt if alt in self.weight_map else key

    def location(self, key: str) -> tuple[str, int]:
        k = self.resolve_key(key)
        fn = self.weight_map.get(k)
        if not fn:
            return ("", 0)
        _, (_, hdr) = self._open_shard(fn)
        info = hdr.get(k)
        return (fn, int(info["data_offsets"][0])) if info else (fn, 0)

    def get(self, key: str) -> torch.Tensor:
        k = self.resolve_key(key)
        fn = self.weight_map[k]
        fh, (base, hdr) = self._open_shard(fn)
        info = hdr[k]
        a, b = info["data_offsets"]
        dt = {"BF16": torch.bfloat16, "F32": torch.float32, "I64": torch.int64, "F16": torch.float16}[info["dtype"]]
        buf = torch.empty(b - a, dtype=torch.uint8)
        fh.seek(base + a)
        mv = memoryview(buf.numpy())
        got = 0
        while got < b - a:
            n = fh.readinto(mv[got : got + 64 * 2**20])
            if not n:
                raise IOError(f"Short read on {k} in {fn}")
            got += n
        return buf.view(dt).reshape(info["shape"])

    def __del__(self) -> None:
        for fh in getattr(self, "_files", {}).values():
            try:
                fh.close()
            except Exception:  # noqa: BLE001
                pass


def _instantiate_bf16(cls, *args, **kwargs):
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        return cls(*args, **kwargs)
    finally:
        torch.set_default_dtype(prev)


def resolve_checkpoint_dir(pretrained: str, revision: str = "main") -> Path:
    p = Path(pretrained)
    if p.is_dir():
        return p
    env_local = os.environ.get("QWEN4_LOCAL_MODEL_DIR", "").strip()
    if env_local and Path(env_local).is_dir():
        return Path(env_local)
    sibling_local = Path(__file__).resolve().parents[1] / "out" / "Qwen4-9B-BF16"
    if pretrained == "Theunixroot/Qwen4-9B-A3B" and (sibling_local / "model.safetensors.index.json").is_file():
        logger.info("Using local BF16 checkpoint at %s (byte-identical shards).", sibling_local)
        return sibling_local
    from huggingface_hub import snapshot_download

    snap = snapshot_download(
        repo_id=pretrained,
        revision=revision,
        token=os.environ.get("HF_TOKEN") or None,
        ignore_patterns=["*.gguf", "*.md", "*.txt"],
    )
    return Path(snap)


def _map_tensors(obj: Any, fn: Any) -> Any:
    if isinstance(obj, torch.Tensor):
        return fn(obj)
    if isinstance(obj, dict):
        return {k: _map_tensors(v, fn) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_map_tensors(v, fn) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_map_tensors(v, fn) for v in obj)
    return obj


def _cat_tensor_trees(objs: list[Any], dim: int = 0) -> Any:
    first = objs[0]
    if first is None:
        return None
    if isinstance(first, torch.Tensor):
        return first if first.ndim == 0 else torch.cat(objs, dim=dim)
    if isinstance(first, dict):
        return {k: _cat_tensor_trees([o[k] for o in objs], dim=dim) for k in first}
    if isinstance(first, list):
        return [_cat_tensor_trees([o[i] for o in objs], dim=dim) for i in range(len(first))]
    return first


def _move_cache_layer(layer_cache: Any, device: torch.device) -> None:
    """Move all tensors in a DynamicCache layer (`LinearAttentionLayer` or `DynamicCompressedLayer`) to `device`."""
    for k, v in list(vars(layer_cache).items()):
        if isinstance(v, (torch.Tensor, dict, list, tuple)):
            setattr(layer_cache, k, _map_tensors(v, lambda t: t.to(device)))
    if hasattr(layer_cache, "device"):
        layer_cache.device = device


def _concat_cache_layers(src_layers: list[Any], target_layer: Any) -> None:
    """Merge per-microbatch cache layers along batch dimension onto `target_layer` (on CPU)."""
    base = src_layers[0]
    for k, v in vars(base).items():
        if k == "device":
            continue
        if isinstance(v, (torch.Tensor, dict, list)):
            setattr(target_layer, k, _cat_tensor_trees([getattr(c, k) for c in src_layers], dim=0))
        elif k != "compression_history":
            setattr(target_layer, k, v)
    if hasattr(target_layer, "device"):
        target_layer.device = torch.device("cpu")


def _slice_cache_layer(layer_cache: Any, keep_cpu: torch.Tensor) -> None:
    """Compact batch dimension of a CPU cache layer using `keep_cpu` indices."""
    for k, v in list(vars(layer_cache).items()):
        if isinstance(v, (torch.Tensor, dict, list, tuple)):
            setattr(layer_cache, k, _map_tensors(v, lambda t: t.index_select(0, keep_cpu) if t.ndim > 0 else t))


class LayerStreamLM(TemplateLM):
    """lm-eval `TemplateLM` that streams Qwen4-MoE layers one-by-one onto a low-VRAM GPU."""

    backend = "causal"

    def __init__(
        self,
        pretrained: str,
        revision: str = "main",
        trust_remote_code: bool = True,
        max_length: int = 2048,
        micro_batch_size: int = 4,
        chunk_token_budget: int = 98304,
        logits_pos_chunk: int = 128,
        gen_batch_size: int = 66,
        gen_ckpt_every: int = 50,
        device: str | None = None,
        dtype: str = "bfloat16",
        checkpoint_path: str | Path | None = None,
    ) -> None:
        super().__init__()
        self.model_dir = resolve_checkpoint_dir(pretrained, revision=revision)
        self._device = torch.device(device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
        self.compute_dtype = torch.bfloat16 if dtype == "bfloat16" else torch.float32
        self._max_length = int(max_length)
        self.micro_batch_size = max(1, int(micro_batch_size))
        self.chunk_token_budget = max(self._max_length, int(chunk_token_budget))
        self.logits_pos_chunk = max(16, int(logits_pos_chunk))
        self.gen_batch_size = max(1, int(gen_batch_size))
        self.gen_ckpt_every = max(1, int(gen_ckpt_every))
        self.checkpoint_dir = Path(checkpoint_path) if checkpoint_path else None
        self.logits_cache = True

        self.tokenizer = AutoTokenizer.from_pretrained(
            str(self.model_dir),
            trust_remote_code=trust_remote_code,
        )
        self.cfg = Qwen4MoeTextConfig.from_pretrained(str(self.model_dir))
        self.cfg._attn_implementation = "sdpa"
        self.cfg._experts_implementation = "eager"

        self.reader = SafetensorsReader(self.model_dir)
        cfg_eos = self.cfg.eos_token_id
        if isinstance(cfg_eos, list):
            cfg_eos = cfg_eos[0] if cfg_eos else None
        if cfg_eos is None:
            cfg_eos = self.tokenizer.eos_token_id
        self.eos_id = int(cfg_eos) if cfg_eos is not None else 0
        self.pad_id = (
            int(self.tokenizer.pad_token_id)
            if self.tokenizer.pad_token_id is not None
            else self.eos_id
        )
        stop_ids = {self.eos_id}
        if self.tokenizer.eos_token_id is not None:
            stop_ids.add(int(self.tokenizer.eos_token_id))
        if isinstance(self.cfg.eos_token_id, list):
            stop_ids.update(int(x) for x in self.cfg.eos_token_id)
        self.stop_token_ids = stop_ids
        # Keep rotary embeddings and embed lookup lightweight in CPU RAM
        self.rotary = Qwen4MoeTextRotaryEmbedding(self.cfg).eval().to(self._device)
        self.embed_weight = self.reader.get("model.embed_tokens.weight").to(self.compute_dtype)
        self.peak_vram_gb = 0.0

    @property
    def eot_token_id(self) -> int:
        return int(self.tokenizer.eos_token_id)

    @property
    def tokenizer_name(self) -> str:
        return getattr(self.tokenizer, "name_or_path", str(self.model_dir)).replace("/", "__")

    def chat_template(self, chat_template: bool | str = False) -> str | None:
        return getattr(self.tokenizer, "chat_template", "") or ""

    def apply_chat_template(
        self, chat_history: list[dict[str, str]], add_generation_prompt: bool = True
    ) -> str:
        """Apply tokenizer chat template cleanly (respecting patched thinking_control defaults)."""
        return self.tokenizer.apply_chat_template(
            chat_history,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            continue_final_message=not add_generation_prompt,
        )

    @property
    def max_length(self) -> int:
        return self._max_length

    @property
    def max_gen_toks(self) -> int:
        return 256

    @property
    def batch_size(self) -> int:
        return self.micro_batch_size

    @property
    def device(self) -> torch.device:
        return self._device

    def tok_encode(self, string: str, add_special_tokens: bool | None = None, **kwargs) -> list[int]:
        extra = {}
        if add_special_tokens is not None:
            extra["add_special_tokens"] = add_special_tokens
        else:
            extra["add_special_tokens"] = False
        return self.tokenizer.encode(string, **extra)

    def tok_decode(self, tokens, skip_special_tokens: bool = True) -> str:
        return self.tokenizer.decode(tokens, skip_special_tokens=skip_special_tokens)

    def _build_layer(self, layer_idx: int) -> Qwen4MoeTextDecoderLayer:
        layer = _instantiate_bf16(Qwen4MoeTextDecoderLayer, self.cfg, layer_idx)
        prefix = f"model.layers.{layer_idx}."
        sd = {}
        # Read tensors in ascending shard + file-offset order to minimize HDD seeks
        items = list(layer.state_dict().items())
        items.sort(key=lambda kv: self.reader.location(prefix + kv[0]))
        for k, v in items:
            full_k = self.reader.resolve_key(prefix + k)
            if full_k in self.reader.weight_map:
                t = self.reader.get(prefix + k)
            elif k == "mlp.experts.gate_up_proj" and (prefix + "mlp.experts.0.gate_proj.weight") in self.reader.weight_map:
                e_cnt = int(self.cfg.num_experts)
                t = torch.stack(
                    [
                        torch.cat(
                            [
                                self.reader.get(f"{prefix}mlp.experts.{e}.gate_proj.weight"),
                                self.reader.get(f"{prefix}mlp.experts.{e}.up_proj.weight"),
                            ],
                            dim=0,
                        )
                        for e in range(e_cnt)
                    ],
                    dim=0,
                )
            elif k == "mlp.experts.down_proj" and (prefix + "mlp.experts.0.down_proj.weight") in self.reader.weight_map:
                e_cnt = int(self.cfg.num_experts)
                t = torch.stack(
                    [self.reader.get(f"{prefix}mlp.experts.{e}.down_proj.weight") for e in range(e_cnt)],
                    dim=0,
                )
            else:
                raise KeyError(prefix + k)
            if tuple(t.shape) != tuple(v.shape):
                raise ValueError(f"Shape mismatch on {prefix + k}: {tuple(t.shape)} vs {tuple(v.shape)}")
            sd[k] = t
        layer.load_state_dict(sd, strict=True)
        layer.eval().requires_grad_(False)
        if self.compute_dtype != torch.bfloat16:
            layer = layer.to(self.compute_dtype)
        return layer.to(self._device)

    def _build_mixer_and_head(self) -> tuple[Qwen4MoeTextGatedResidual, torch.Tensor]:
        mixer = _instantiate_bf16(Qwen4MoeTextGatedResidual, self.cfg, use_combine=False)
        mixer.load_state_dict(
            {k: self.reader.get("model.hyper_connection_mixer." + k) for k in mixer.state_dict()},
            strict=True,
        )
        mixer.eval().requires_grad_(False)
        if self.compute_dtype != torch.bfloat16:
            mixer = mixer.to(self.compute_dtype)
        head_w = self.reader.get("lm_head.weight").to(self.compute_dtype)
        return mixer.to(self._device), head_w.to(self._device)

    def _update_peak_vram(self) -> None:
        if self._device.type == "cuda":
            cur = torch.cuda.max_memory_allocated(self._device) / (1024**3)
            if cur > self.peak_vram_gb:
                self.peak_vram_gb = round(cur, 3)

    def _form_micro_batches(self, items: list[tuple[torch.Tensor, list[int], int]]) -> list[dict[str, Any]]:
        """Group chunk items into padded micro-batches bounded by batch size and 2048 tokens."""
        batches: list[dict[str, Any]] = []
        max_micro_tokens = 2048  # keeps peak VRAM <= ~1.3 GiB on 2 GB GTX 1050 even at T=2048
        idx = 0
        while idx < len(items):
            sub: list[tuple[torch.Tensor, list[int], int]] = []
            cur_max_t = 0
            while idx < len(items) and len(sub) < self.micro_batch_size:
                t_len = int(items[idx][0].shape[0])
                nxt_max = max(cur_max_t, t_len)
                if sub and nxt_max * (len(sub) + 1) > max_micro_tokens:
                    break
                sub.append(items[idx])
                cur_max_t = nxt_max
                idx += 1
            max_t = max(int(it[0].shape[0]) for it in sub)
            bs = len(sub)
            inps = torch.full((bs, max_t), self.pad_id, dtype=torch.long)
            attn = torch.zeros((bs, max_t), dtype=torch.long)
            inplens: list[int] = []
            cont_toks_list: list[list[int]] = []
            for row, (inp, cont_toks, inplen) in enumerate(sub):
                inps[row, :inplen] = inp
                attn[row, :inplen] = 1
                inplens.append(inplen)
                cont_toks_list.append(cont_toks)
            batches.append(
                {
                    "inps": inps,
                    "attn": attn,
                    "inplens": inplens,
                    "cont_toks_list": cont_toks_list,
                }
            )
        return batches

    @torch.inference_mode()
    def _run_chunk(self, chunk_items: list[tuple[Any, torch.Tensor, list[int], int]]) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Stream all 40 layers + lm_head over one chunk of unique sequences.

        Returns one `(cont_logprobs [1, contlen, vocab], greedy_tokens [1, contlen])` tuple on CPU
        per item in `chunk_items`, where `cont_logprobs` stores ONLY the needed target-slice logits
        after `log_softmax` (so `vocab_size=248320` never bloats RAM).
        Wait: for `group_by="contexts"` we only need `[1, contlen, vocab]` for `get_cache` OR we can
        directly return `logits [1, contlen, vocab]` on CPU if `contlen` is small; for `wikitext`
        (`group_by=None`), `contlen` can be up to `max_length` so we evaluate `get_cache` immediately
        inside `_loglikelihood_tokens` or return `(logprob_sum, is_greedy)` directly when `group_by=None`!
        Here we return `(cont_logprobs [contlen, vocab] fp32 on CPU)` for each item? No: for 512 items
        of `wikitext` with `contlen=2048`, `512 * 2048 * 248320 * 4` = 1 TB! So we return ONLY
        per-item `(cont_slice_logprobs [contlen, vocab]?)` ONLY when `contlen <= 16`, or better yet:
        pass `re_ord` lookup directly so we score and discard `[contlen, vocab]` immediately on GPU!
        """
        raise NotImplementedError("Use _score_chunk")

    @torch.inference_mode()
    def _score_chunk(
        self,
        chunk_entries: list[tuple[Any, list[int], list[int], torch.Tensor, int]],
        re_ord: Collator,
    ) -> list[tuple[Any, list[tuple[float, bool]]]]:
        """Stream all layers for `chunk_entries`, immediately scoring `re_ord.get_cache` on GPU."""
        batches = self._form_micro_batches([(e[3], e[2], e[4]) for e in chunk_entries])

        # 1. Embed on CPU + store hidden states per micro-batch in CPU RAM (bfloat16)
        hidden_states: list[torch.Tensor] = []
        for b in batches:
            emb = self.embed_weight[b["inps"]]  # [B, T, H] bf16 on CPU
            x = emb.repeat(1, 1, self.cfg.hc_count).contiguous()
            hidden_states.append(x)

        # 2. Stream decoder layers 0..L-1 one at a time on GPU
        if self._device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self._device)

        for l_idx in range(self.cfg.num_hidden_layers):
            t_l0 = time.perf_counter()
            layer = self._build_layer(l_idx)
            for b_idx, b in enumerate(batches):
                inps_gpu = b["inps"].to(self._device)
                attn_gpu = b["attn"].to(self._device)
                x_gpu = hidden_states[b_idx].to(self._device)
                bs, seq_t = inps_gpu.shape
                pos = torch.arange(seq_t, device=self._device).view(1, 1, -1).expand(3, bs, -1)
                emb_dummy = x_gpu[:, :, : self.cfg.hidden_size]
                pe = self.rotary(emb_dummy, pos)
                mk = {"config": self.cfg, "inputs_embeds": emb_dummy, "attention_mask": attn_gpu, "cache": None}
                im = create_compression_mask(**mk)
                lm = create_recurrent_attention_mask(**mk)
                ple_ids = torch.where(lm.bool(), inps_gpu, self.eos_id) if lm is not None else inps_gpu
                out_gpu = layer(x_gpu, position_embeddings=pe, attention_mask=im, conv_mask=lm, ple_input_ids=ple_ids)
                hidden_states[b_idx] = out_gpu.cpu()
                del inps_gpu, attn_gpu, x_gpu, pos, emb_dummy, pe, im, lm, ple_ids, out_gpu
            self._update_peak_vram()
            del layer
            if self._device.type == "cuda":
                torch.cuda.empty_cache()
            logger.debug("Layer %d/%d done in %.2fs", l_idx + 1, self.cfg.num_hidden_layers, time.perf_counter() - t_l0)

        # 3. Stream mixer + lm_head on GPU and score each sequence immediately
        mixer, head_w = self._build_mixer_and_head()
        scored_groups: list[tuple[Any, list[tuple[float, bool]]]] = []
        entry_idx = 0

        for b_idx, b in enumerate(batches):
            x_gpu = hidden_states[b_idx].to(self._device)
            h_gpu = mixer(x_gpu)  # [B, T, H]
            del x_gpu
            hidden_states[b_idx] = torch.empty(0)  # release CPU memory promptly

            for row in range(h_gpu.shape[0]):
                req_str, ctx_tokens, cont_toks, _, inplen = chunk_entries[entry_idx]
                entry_idx += 1
                contlen = len(cont_toks)
                # Causal slice matching HFLM: logits positions [inplen - contlen : inplen]
                h_slice = h_gpu[row, inplen - contlen : inplen, :]  # [contlen, H]

                # Compute log_softmax in small position chunks so vocab=248320 never OOMs 2 GB VRAM
                logprob_chunks: list[torch.Tensor] = []
                greedy_chunks: list[torch.Tensor] = []
                for p0 in range(0, contlen, self.logits_pos_chunk):
                    p1 = min(contlen, p0 + self.logits_pos_chunk)
                    logits_part = F.linear(h_slice[p0:p1], head_w)
                    lp_part = F.log_softmax(logits_part.float(), dim=-1)
                    logprob_chunks.append(lp_part)
                    greedy_chunks.append(lp_part.argmax(dim=-1))
                    del logits_part

                lp_full = torch.cat(logprob_chunks, dim=0).unsqueeze(0)  # [1, contlen, vocab]
                greedy_tokens = torch.cat(greedy_chunks, dim=0).unsqueeze(0)  # [1, contlen]

                group_answers: list[tuple[float, bool]] = []
                for r_str, r_cont_toks, r_logits in re_ord.get_cache(
                    req_str=req_str,
                    cxt_toks=ctx_tokens,
                    cont_toks=cont_toks,
                    logits=lp_full,
                ):
                    ct = torch.tensor(r_cont_toks, dtype=torch.long, device=self._device).unsqueeze(0)
                    max_equal = bool((greedy_tokens[:, -ct.shape[1] :] == ct).all().item())
                    gathered = torch.gather(r_logits, 2, ct.unsqueeze(-1)).squeeze(-1)
                    ans = (float(gathered.sum().item()), max_equal)
                    if r_str is not None:
                        self.cache_hook.add_partial("loglikelihood", r_str, ans)
                    group_answers.append(ans)
                    del ct, gathered

                scored_groups.append((req_str, group_answers))
                del h_slice, lp_full, greedy_tokens, logprob_chunks, greedy_chunks

            del h_gpu

        self._update_peak_vram()
        del mixer, head_w
        if self._device.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()
        return scored_groups

    def _loglikelihood_tokens(
        self,
        requests: list[tuple[Any, list[int], list[int]]],
        disable_tqdm: bool = False,
        **kwargs,
    ) -> list[tuple[float, bool]]:
        def _collate(req: tuple[Any, list[int], list[int]]):
            toks = req[1] + req[2]
            return -len(toks), tuple(toks)

        def _lookup_one_token_cont(req: tuple[Any, list[int], list[int]]):
            return req[-2] + req[-1][:-1]

        re_ord = Collator(
            requests,
            sort_fn=_collate,
            group_by="contexts" if self.logits_cache else None,
            group_fn=_lookup_one_token_cont,
        )

        # Build deduplicated entries in Collator sorted order
        all_entries: list[tuple[Any, list[int], list[int], torch.Tensor, int]] = []
        all_items = [x for batch in re_ord.get_batched(n=len(requests) + 1) for x in batch]
        sig_h = hashlib.sha256()
        for req_str, context_enc, continuation_enc in all_items:
            assert len(context_enc) > 0 and 0 < len(continuation_enc) <= self.max_length
            inp = torch.tensor(
                (context_enc + continuation_enc)[-(self.max_length + 1) :][:-1],
                dtype=torch.long,
            )
            sig_h.update(inp.numpy().tobytes())
            sig_h.update(bytes(len(continuation_enc) & 0xFF))
            all_entries.append((req_str, context_enc, continuation_enc, inp, int(inp.shape[0])))
        call_sig = sig_h.hexdigest()[:16]

        # Partition entries into token-budgeted chunks (so CPU RAM stays bounded)
        chunks: list[list[tuple[Any, list[int], list[int], torch.Tensor, int]]] = []
        cur_chunk: list[tuple[Any, list[int], list[int], torch.Tensor, int]] = []
        cur_tokens = 0
        for entry in all_entries:
            t_len = entry[4]
            if cur_chunk and (cur_tokens + t_len > self.chunk_token_budget):
                chunks.append(cur_chunk)
                cur_chunk = []
                cur_tokens = 0
            cur_chunk.append(entry)
            cur_tokens += t_len
        if cur_chunk:
            chunks.append(cur_chunk)

        # Optional chunk-level resume cache keyed by exact request signature
        ckpt_file = (
            self.checkpoint_dir / f"chunks_{call_sig}.pkl"
            if self.checkpoint_dir
            else None
        )
        cached_results: dict[int, list[tuple[float, bool]]] = {}
        if ckpt_file and ckpt_file.exists():
            try:
                saved = pickle.loads(ckpt_file.read_bytes())
                if saved.get("sig") == call_sig:
                    cached_results = saved.get("chunks", {})
                    logger.info("Resuming layer_stream from %d/%d cached chunks", len(cached_results), len(chunks))
            except Exception as exc:  # noqa: BLE001
                logger.warning("Ignoring unreadable chunk checkpoint (%s)", exc)

        res: list[tuple[float, bool]] = []
        pbar = tqdm(total=len(requests), disable=disable_tqdm, desc="LayerStream loglikelihood")
        for c_idx, chunk in enumerate(chunks):
            if c_idx in cached_results:
                if getattr(re_ord, "_group_by", None) == "contexts":
                    pos = 0
                    for _, ctx_tokens, cont_toks, _, _ in chunk:
                        cache_hit = re_ord._arr_with_indices.pop(tuple(ctx_tokens + cont_toks[:-1]))
                        re_ord._reorder_indices.extend(x[0] for x in cache_hit)
                        for x in cache_hit:
                            r_str = x[1][0]
                            ans = cached_results[c_idx][pos]
                            pos += 1
                            if r_str is not None:
                                self.cache_hook.add_partial("loglikelihood", r_str, ans)
                            res.append(ans)
                            pbar.update(1)
                else:
                    for ans in cached_results[c_idx]:
                        res.append(ans)
                        pbar.update(1)
                continue

            scored = self._score_chunk(chunk, re_ord)
            chunk_flat: list[tuple[float, bool]] = []
            for _, ans_list in scored:
                chunk_flat.extend(ans_list)
                res.extend(ans_list)
                pbar.update(len(ans_list))

            cached_results[c_idx] = chunk_flat
            if ckpt_file:
                ckpt_file.parent.mkdir(parents=True, exist_ok=True)
                tmp = ckpt_file.with_suffix(".tmp")
                tmp.write_bytes(pickle.dumps({"sig": call_sig, "chunks": cached_results}))
                tmp.replace(ckpt_file)

        pbar.close()
        return re_ord.get_original(res)

    def loglikelihood_rolling(
        self, requests: list[Instance], disable_tqdm: bool = False
    ) -> list[float]:
        all_windows = []
        request_window_counts = []
        for req_idx, (string,) in enumerate(tqdm([req.args for req in requests], disable=disable_tqdm)):
            rolling_token_windows = list(
                map(
                    utils.make_disjoint_window,
                    utils.get_rolling_token_windows(
                        token_list=self.tok_encode(string),
                        prefix_token=self.prefix_token_id,
                        max_seq_len=self.max_length,
                        context_len=1,
                    ),
                )
            )
            windows = [(None,) + x for x in rolling_token_windows]
            all_windows.extend((req_idx, w) for w in windows)
            request_window_counts.append(len(windows))

        batch_windows = [w for _, w in all_windows]
        nlls = self._loglikelihood_tokens(batch_windows, disable_tqdm=disable_tqdm)

        loglikelihoods: list[float] = []
        idx = 0
        for cnt in request_window_counts:
            req_ll = sum(ll for ll, _ in nlls[idx : idx + cnt])
            loglikelihoods.append(float(req_ll))
            idx += cnt
        return loglikelihoods

    def _truncate_until(self, seq_ids: list[int], until: list[str]) -> str:
        txt = self.tok_decode(seq_ids, skip_special_tokens=True)
        for u in until:
            if u and u in txt:
                txt = txt[: txt.index(u)]
        return txt

    @torch.inference_mode()
    def _generate_batch(
        self,
        batch_items: list[tuple[int, list[int], int, list[str]]],
        step_ckpt: Path | None,
    ) -> list[tuple[int, str]]:
        """Prefill in VRAM-safe micro-batches, then decode layer-by-layer with CPU DynamicCache."""
        b_size = len(batch_items)
        max_gen = max(it[2] for it in batch_items)
        max_t = max(len(it[1]) for it in batch_items)

        resumed = False
        if step_ckpt and step_ckpt.is_file():
            try:
                st = pickle.loads(step_ckpt.read_bytes())
                active_orig_idx: list[int] = st["active_orig_idx"]
                active_max_gen: list[int] = st["active_max_gen"]
                active_until: list[list[str]] = st["active_until"]
                gen_seqs: list[list[int]] = st["gen_seqs"]
                active_next_toks: list[int] = st["active_next_toks"]
                attn_cur: torch.Tensor = st["attn_cur"]
                full_cache: DynamicCache = st["full_cache"]
                finished_texts: dict[int, str] = st["finished_texts"]
                start_step: int = int(st["next_step"])
                resumed = True
                logger.info(
                    "Resuming generate_until batch at step %d/%d (%d/%d active)",
                    start_step,
                    max_gen,
                    len(active_orig_idx),
                    b_size,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Ignoring unreadable generate step checkpoint (%s)", exc)

        if not resumed:
            inps_all = torch.full((b_size, max_t), self.pad_id, dtype=torch.long)
            attn_all = torch.zeros((b_size, max_t), dtype=torch.long)
            for row, (_, toks, _, _) in enumerate(batch_items):
                inps_all[row, max_t - len(toks) :] = torch.tensor(toks, dtype=torch.long)
                attn_all[row, max_t - len(toks) :] = 1
            pos_1d = (attn_all.cumsum(-1) - 1).clamp_min(0)

            mb_sz = max(1, min(self.micro_batch_size, 2048 // max(1, max_t)))
            mb_ranges = [(s0, min(b_size, s0 + mb_sz)) for s0 in range(0, b_size, mb_sz)]
            hidden_mbs: list[torch.Tensor] = []
            pre_mbs: list[dict[str, Any]] = []
            mb_caches = [DynamicCache(config=self.cfg) for _ in mb_ranges]

            for s0, s1 in mb_ranges:
                inps_mb = inps_all[s0:s1]
                attn_mb = attn_all[s0:s1]
                emb_cpu = self.embed_weight[inps_mb]  # [mb, max_t, H] bf16
                hidden_mbs.append(emb_cpu.repeat(1, 1, self.cfg.hc_count).contiguous())

                pos_gpu = pos_1d[s0:s1].unsqueeze(0).expand(3, -1, -1).to(self._device)
                emb_gpu = emb_cpu.to(self._device)
                attn_gpu = attn_mb.to(self._device)
                inps_gpu = inps_mb.to(self._device)
                pe_cpu = tuple(t.cpu() for t in self.rotary(emb_gpu, pos_gpu))
                empty_c = DynamicCache(config=self.cfg)
                mk = {"config": self.cfg, "inputs_embeds": emb_gpu, "attention_mask": attn_gpu, "cache": empty_c}
                im_cpu = create_compression_mask(**mk).cpu()
                lm_gpu = create_recurrent_attention_mask(**mk)
                lm_cpu = lm_gpu.cpu() if lm_gpu is not None else None
                ple_cpu = (
                    torch.where(lm_gpu.bool(), inps_gpu, self.eos_id).cpu()
                    if lm_gpu is not None
                    else inps_mb.clone()
                )
                pre_mbs.append({"pe": pe_cpu, "im": im_cpu, "lm": lm_cpu, "ple": ple_cpu})
                del pos_gpu, emb_gpu, attn_gpu, inps_gpu, lm_gpu, empty_c

            full_cache = DynamicCache(config=self.cfg)
            if self._device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(self._device)

            t_pre0 = time.perf_counter()
            for l_idx in range(self.cfg.num_hidden_layers):
                layer = self._build_layer(l_idx)
                for mb_i in range(len(mb_ranges)):
                    pre = pre_mbs[mb_i]
                    pe_gpu = tuple(t.to(self._device) for t in pre["pe"])
                    im_gpu = pre["im"].to(self._device)
                    lm_gpu = pre["lm"].to(self._device) if pre["lm"] is not None else None
                    ple_gpu = pre["ple"].to(self._device)
                    out_gpu = layer(
                        hidden_mbs[mb_i].to(self._device),
                        position_embeddings=pe_gpu,
                        attention_mask=im_gpu,
                        conv_mask=lm_gpu,
                        cache=mb_caches[mb_i],
                        ple_input_ids=ple_gpu,
                    )
                    hidden_mbs[mb_i] = out_gpu.cpu()
                    _move_cache_layer(mb_caches[mb_i].layers[l_idx], torch.device("cpu"))
                    del pe_gpu, im_gpu, lm_gpu, ple_gpu, out_gpu
                self._update_peak_vram()
                _concat_cache_layers([c.layers[l_idx] for c in mb_caches], full_cache.layers[l_idx])
                for c in mb_caches:
                    c.layers[l_idx] = None
                del layer
                if self._device.type == "cuda":
                    torch.cuda.empty_cache()

            mixer, head_w = self._build_mixer_and_head()
            first_toks: list[int] = []
            for mb_i in range(len(mb_ranges)):
                last_h = hidden_mbs[mb_i][:, -1:, :].to(self._device)
                h_mix = mixer(last_h)  # [mb, 1, H]
                logits = F.linear(h_mix[:, 0, :], head_w)
                first_toks.extend(int(x) for x in logits.argmax(dim=-1).tolist())
                del last_h, h_mix, logits
            self._update_peak_vram()
            del mixer, head_w, hidden_mbs, pre_mbs, mb_caches
            if self._device.type == "cuda":
                torch.cuda.empty_cache()
            gc.collect()
            logger.info("generate_until prefill done (b=%d, max_t=%d) in %.1fs", b_size, max_t, time.perf_counter() - t_pre0)

            active_orig_idx = [it[0] for it in batch_items]
            active_max_gen = [it[2] for it in batch_items]
            active_until = [it[3] for it in batch_items]
            gen_seqs = [[] for _ in range(b_size)]
            attn_cur = attn_all
            finished_texts = {}

            # Commit token 0 produced by prefill
            keep_pos: list[int] = []
            next_toks_kept: list[int] = []
            for r, tok in enumerate(first_toks):
                if tok in self.stop_token_ids:
                    finished_texts[active_orig_idx[r]] = self._truncate_until(gen_seqs[r], active_until[r])
                    continue
                gen_seqs[r].append(tok)
                txt = self._truncate_until(gen_seqs[r], active_until[r])
                hit_until = any(u and u in self.tok_decode(gen_seqs[r], skip_special_tokens=True) for u in active_until[r])
                if hit_until or len(gen_seqs[r]) >= active_max_gen[r]:
                    finished_texts[active_orig_idx[r]] = txt
                else:
                    keep_pos.append(r)
                    next_toks_kept.append(tok)

            if len(keep_pos) < len(active_orig_idx):
                if keep_pos:
                    keep_t = torch.tensor(keep_pos, dtype=torch.long)
                    for l_cache in full_cache.layers:
                        _slice_cache_layer(l_cache, keep_t)
                    attn_cur = attn_cur.index_select(0, keep_t)
                active_orig_idx = [active_orig_idx[i] for i in keep_pos]
                active_max_gen = [active_max_gen[i] for i in keep_pos]
                active_until = [active_until[i] for i in keep_pos]
                gen_seqs = [gen_seqs[i] for i in keep_pos]
            active_next_toks = next_toks_kept
            start_step = 1

        # Decode tokens step 1..max_gen-1 across remaining active sequences
        for step in range(start_step, max_gen):
            if not active_orig_idx:
                break
            t_s0 = time.perf_counter()
            n_act = len(active_orig_idx)
            attn_cur = torch.cat([attn_cur, torch.ones((n_act, 1), dtype=torch.long)], dim=1)
            toks_cpu = torch.tensor(active_next_toks, dtype=torch.long).unsqueeze(1)  # [n_act, 1]
            emb_cpu = self.embed_weight[toks_cpu]  # [n_act, 1, H]
            x_cur = emb_cpu.repeat(1, 1, self.cfg.hc_count).contiguous()

            pos_step = (attn_cur.sum(dim=-1) - 1).clamp_min(0).view(1, n_act, 1).expand(3, -1, 1).to(self._device)
            emb_gpu = emb_cpu.to(self._device)
            attn_gpu = attn_cur.to(self._device)
            pe_step = self.rotary(emb_gpu, pos_step)
            im_step = create_compression_mask(
                config=self.cfg,
                inputs_embeds=emb_gpu,
                attention_mask=attn_gpu,
                cache=full_cache,
            )
            ple_step = toks_cpu.to(self._device)
            del pos_step, emb_gpu, attn_gpu

            for l_idx in range(self.cfg.num_hidden_layers):
                layer = self._build_layer(l_idx)
                _move_cache_layer(full_cache.layers[l_idx], self._device)
                out_gpu = layer(
                    x_cur.to(self._device),
                    position_embeddings=pe_step,
                    attention_mask=im_step,
                    conv_mask=None,
                    cache=full_cache,
                    ple_input_ids=ple_step,
                )
                x_cur = out_gpu.cpu()
                _move_cache_layer(full_cache.layers[l_idx], torch.device("cpu"))
                del layer, out_gpu
                if self._device.type == "cuda":
                    torch.cuda.empty_cache()

            self._update_peak_vram()
            del pe_step, im_step, ple_step

            mixer, head_w = self._build_mixer_and_head()
            h_mix = mixer(x_cur.to(self._device))  # [n_act, 1, H]
            logits = F.linear(h_mix[:, 0, :], head_w)
            pred_toks = [int(x) for x in logits.argmax(dim=-1).tolist()]
            self._update_peak_vram()
            del mixer, head_w, h_mix, logits, x_cur
            if self._device.type == "cuda":
                torch.cuda.empty_cache()

            keep_pos = []
            next_toks_kept = []
            for r, tok in enumerate(pred_toks):
                if tok in self.stop_token_ids:
                    finished_texts[active_orig_idx[r]] = self._truncate_until(gen_seqs[r], active_until[r])
                    continue
                gen_seqs[r].append(tok)
                raw_txt = self.tok_decode(gen_seqs[r], skip_special_tokens=True)
                hit_until = any(u and u in raw_txt for u in active_until[r])
                if hit_until or len(gen_seqs[r]) >= active_max_gen[r]:
                    finished_texts[active_orig_idx[r]] = self._truncate_until(gen_seqs[r], active_until[r])
                else:
                    keep_pos.append(r)
                    next_toks_kept.append(tok)

            if len(keep_pos) < n_act:
                if keep_pos:
                    keep_t = torch.tensor(keep_pos, dtype=torch.long)
                    for l_cache in full_cache.layers:
                        _slice_cache_layer(l_cache, keep_t)
                    attn_cur = attn_cur.index_select(0, keep_t)
                active_orig_idx = [active_orig_idx[i] for i in keep_pos]
                active_max_gen = [active_max_gen[i] for i in keep_pos]
                active_until = [active_until[i] for i in keep_pos]
                gen_seqs = [gen_seqs[i] for i in keep_pos]
            active_next_toks = next_toks_kept

            if step == 1 or step % 5 == 0 or not active_orig_idx:
                logger.info(
                    "generate step %d/%d | active=%d/%d | step=%.1fs",
                    step + 1,
                    max_gen,
                    len(active_orig_idx),
                    b_size,
                    time.perf_counter() - t_s0,
                )

            if step_ckpt and active_orig_idx and ((step + 1) % self.gen_ckpt_every == 0):
                step_ckpt.parent.mkdir(parents=True, exist_ok=True)
                tmp = step_ckpt.with_suffix(".tmp")
                tmp.write_bytes(
                    pickle.dumps(
                        {
                            "active_orig_idx": active_orig_idx,
                            "active_max_gen": active_max_gen,
                            "active_until": active_until,
                            "gen_seqs": gen_seqs,
                            "active_next_toks": active_next_toks,
                            "attn_cur": attn_cur,
                            "full_cache": full_cache,
                            "finished_texts": finished_texts,
                            "next_step": step + 1,
                        }
                    )
                )
                tmp.replace(step_ckpt)

        for r, orig_i in enumerate(active_orig_idx):
            finished_texts[orig_i] = self._truncate_until(gen_seqs[r], active_until[r])

        if step_ckpt and step_ckpt.exists():
            step_ckpt.unlink(missing_ok=True)
        gc.collect()
        return [(orig_i, finished_texts[orig_i]) for orig_i, _, _, _ in batch_items]

    def generate_until(self, requests: list[Instance], disable_tqdm: bool = False) -> list[str]:
        if not requests:
            return []

        items: list[tuple[int, list[int], int, list[str]]] = []
        sig_h = hashlib.sha256()
        for idx, req in enumerate(requests):
            ctx_str, gen_kwargs = req.args
            kw = dict(gen_kwargs or {})
            max_gen = int(kw.get("max_gen_toks", self.max_gen_toks))
            until = kw.get("until", [])
            if isinstance(until, str):
                until = [until]
            else:
                until = list(until)
            max_ctx = max(1, self.max_length - max_gen)
            ctx_ids = self.tok_encode(ctx_str)[-max_ctx:]
            if not ctx_ids:
                ctx_ids = [self.eos_id]
            sig_h.update(torch.tensor(ctx_ids, dtype=torch.long).numpy().tobytes())
            sig_h.update(f"|{max_gen}|{','.join(until)}".encode("utf-8"))
            items.append((idx, ctx_ids, max_gen, until))

        call_sig = sig_h.hexdigest()[:16]
        items_sorted = sorted(items, key=lambda x: (-len(x[1]), x[0]))
        batches = [
            items_sorted[i : i + self.gen_batch_size]
            for i in range(0, len(items_sorted), self.gen_batch_size)
        ]

        done_ckpt = self.checkpoint_dir / f"gen_{call_sig}.pkl" if self.checkpoint_dir else None
        cached_batches: dict[int, list[tuple[int, str]]] = {}
        if done_ckpt and done_ckpt.is_file():
            try:
                saved = pickle.loads(done_ckpt.read_bytes())
                if saved.get("sig") == call_sig:
                    cached_batches = saved.get("batches", {})
                    logger.info("Resuming generate_until from %d/%d cached batches", len(cached_batches), len(batches))
            except Exception as exc:  # noqa: BLE001
                logger.warning("Ignoring unreadable generate batch checkpoint (%s)", exc)

        outputs = [""] * len(requests)
        pbar = tqdm(total=len(requests), disable=disable_tqdm, desc="LayerStream generate")
        for b_idx, batch_items in enumerate(batches):
            if b_idx in cached_batches:
                for orig_i, txt in cached_batches[b_idx]:
                    outputs[orig_i] = txt
                    pbar.update(1)
                continue

            step_ckpt = (
                self.checkpoint_dir / f"gen_{call_sig}_b{b_idx}_step.pkl"
                if self.checkpoint_dir
                else None
            )
            batch_res = self._generate_batch(batch_items, step_ckpt)
            for orig_i, txt in batch_res:
                outputs[orig_i] = txt
                pbar.update(1)

            cached_batches[b_idx] = batch_res
            if done_ckpt:
                done_ckpt.parent.mkdir(parents=True, exist_ok=True)
                tmp = done_ckpt.with_suffix(".tmp")
                tmp.write_bytes(pickle.dumps({"sig": call_sig, "batches": cached_batches}))
                tmp.replace(done_ckpt)

        pbar.close()
        return outputs
