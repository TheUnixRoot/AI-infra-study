# Modifications

## 2026-12-16 · Checkpoint format aligned with the official Qwen4 layout (weights unchanged)

**What changed.** Only the *container* of the v3 weights. The previous revision used a text-only layout produced by the pruning
pipeline (`model_type: qwen4_moe_text`, `architectures: ["Qwen4MoeForCausalLM"]`, tensor names `model.*`). Inference engines that
follow the official `Qwen/Qwen4-35B-A3B` layout (vLLM's `qwen4` build) do not recognise that model type, so the model could not be served
with them. This revision uses the official layout:

| | Previous revision (tag `v3-causallm-format`) | This revision |
| :-- | :-- | :-- |
| `config.json` | `qwen4_moe_text` / `Qwen4MoeForCausalLM`, flat | Official `qwen4_moe` / `Qwen4MoeForConditionalGeneration` from `Qwen/Qwen4-35B-A3B@c93e56b` with this model's own `text_config` (48 experts, compact PLE `ngram_vocab_size_base=74000`, `split_ngram_parts=1`) and `language_model_only: true` |
| Tensor names | `model.<...>`, `lm_head.weight` | `model.language_model.<...>`, `lm_head.weight` (same 975 tensors: 972 BF16 + 3 int64) |
| Extra files | — | Processor files from the official repo (`preprocessor_config.json`, `processor_config.json`, `video_preprocessor_config.json`, `processing_qwen4.py`, `qwen4_detector.py`, `configuration.json`), required by the official class even in text-only mode; `LICENSE` |
| GGUF (`Qwen4-9B-v3-Q4_K_M.gguf`) | unchanged | unchanged |

**What did not change.** Every tensor is bit-identical to the previous revision (same dtype, shape and bytes), including the int64 PLE
metadata (`ngram_heads_vocab_sizes`, `ngram_heads_offsets`, `layer_multipliers`) and the compact PLE table (1,185,792 × 128, BF16).
No retraining, no requantisation, no new data.

**How it was checked.**
- Tensor-by-tensor, bit-exact comparison against the previous revision `3cec23b`: exact 1:1 key bijection (975/975), same dtype and
  shape, and identical SHA-256 of every tensor's bytes (18.0 GB compared, 0 mismatches); the int64 PLE metadata matches the expected
  layout (16 primes >= 74000, 1,185,514 rows padded to 1,185,792). Report: `verify_served.json` in AI-infra-study
  (`b3_5_qwen4_ladder/artifacts/`).
- `transformers 5.26.0`: `AutoModelForCausalLM.from_pretrained` on a reduced model with the same schema saved in this layout loads with
  0 missing / 0 unexpected keys and identical logits, so the usage snippet in the model card keeps working.
- vLLM (`vllm/vllm-openai:qwen4`, L40S, `--quantization fp8`): loads and generates; 27.3 GiB of KV cache free at `max_model_len=8192`.
  LoRA adapters apply to attention, routed experts and the shared expert; LoRA on the router (`mlp.gate`) is ignored by vLLM.
  Details: [S0-probe in AI-infra-study](https://github.com/TheUnixRoot/AI-infra-study/tree/feat/qwen-modal-serving/b3_5_qwen4_ladder).

**Compatibility.** Code that pins the previous revision keeps working: use `revision="v3-causallm-format"` (or commit `3cec23b`).
SGLang's `qwen4` image loads this layout but does not run on Ada GPUs (sm_89, e.g. L40S): its Qwen4 sparse-attention backend calls a
FlashAttention CuTe kernel that fails to compile there.

**Known side effect.** Because the official class is multimodal, vLLM instantiates an (unused, weightless) vision tower even with
`language_model_only: true`. Text generation is unaffected.

## 2026-12-16 · Data provenance note added to the model card

The v3 healing mix included `wikimedia/wikipedia` (Spanish, CC BY-SA; ~0.4 % of tokens) and `codeparrot/codeparrot-clean` (GitHub code,
license not declared, mixed licenses; ~10 % of tokens). Both were already part of v3; they are now listed in the metadata and explained
in the card's *Data Provenance & Licensing Note*. No weights changed because of this.
