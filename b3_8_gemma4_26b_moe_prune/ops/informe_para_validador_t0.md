# Manager report: Tanda 0 (expert pruning of Gemma 4 26B-A4B on 1x H100), anomaly in the teacher

## Setup
- Model: Gemma 4 26B-A4B (text part only, loaded as `Gemma4ForCausalLM` from transformers 5.26.0, torch 2.14.1+cu126, bf16, H100 80GB, default `experts_implementation` = grouped_mm).
  30 layers, hidden 2816, 128 experts top-8, moe_intermediate 704, dense MLP in parallel with MoE, attention_k_eq_v on global layers, final_logit_softcapping 30, tie_word_embeddings.
- Loader: `moe_common.load_text_causal_lm` builds the model under `torch.set_default_dtype(bf16)` and copies every checkpoint tensor (strict: raises on missing/unexpected/shape mismatch).
- Tanda 0 stages (all rc=0, 31 min): download -> teacher cache (top-64 softcapped logits for 3948 rows x 2048 tokens) + expert stats -> plans -> mask_eval (router-masked original vs cached teacher, KL) + bpb eval (PPL/bits-per-byte with llama-perplexity scheme) -> prune K=37 and K=24 (criterion `count`) -> probe (3 steps of heal).
- Measured: 1141.7 tok/s with micro_rows=4, peak 25.3 GiB.

## Results (outputs attached: mask_eval.json, bpb_eval.json, plan_t1.json, run.log)
- mask_eval (KL teacher -> router-masked model, nats): count_64 4.12, count_48 4.86, count_40 5.37, count_37 5.58, count_24 6.87; reap_* 5.0-7.0; teacher_self_kl 0.037.
- bpb_eval, UNPRUNED teacher: WikiText-2 PPL 9686 (ctx 512, 32 chunks, 8160 scored tokens), mix PPL 1675.
- Reference (llama.cpp, same texts and scheme): official Gemma 4 E4B Q4_0 -> wiki PPL 27.1, mix 20.5; E2B Q4_0 -> 40.9 / 28.3; Qwen4-9B Q4_K_M -> 17.3 / 16.9.
- A healthy 26B teacher should be ~15-30 on WikiText-2. PPL 9686 means the forward of the TEACHER in this harness is broken. If so, the cache and every KL above are meaningless.

## What I already checked (locally, no GPU)
- Loader is strict; no missing tensors. `Gemma4TextConfig.from_dict` drops `global_head_dim`/`num_global_key_value_heads` as attributes, but `config.per_layer_config` resolves them correctly (global layers: head_dim 512, 2 KV heads; sliding: 256, 8).
- grouped_mm vs eager vs batched_mm on a tiny random dummy (CPU fp32): max diff 2e-6. NOT tested on H100 bf16 or with real weights.
- The PyTorch PPL evaluator was validated against llama-perplexity only on a RANDOM-weights dummy model (0.013 % PPL difference), never on real weights.
- Local GPU is a GTX 1050 (2 GB), 16 GB RAM: cannot run the 26B locally.

## Questions for you (be skeptical, cite lines)
1. In `calibrate_and_prune_gemma4_moe.py::text_nll` and `tokenize_text`, is there anything that could produce PPL ~1e4 on a healthy model (BOS handling, last_hidden_state semantics, softcap, tied lm_head, tokenizer, slicing)?
2. In `moe_common.py::load_text_causal_lm` + `to_text_name`: any way the weights could load "successfully" but be wrong (name mapping swaps, expert tensor layout [E,2I,H] vs [E,H,2I], router scale/per_expert_scale, layer_scalar buffer, default dtype bf16 at construction affecting non-persistent buffers like embed_scale / inv_freq)?
3. In `heal_gemma4_moe.py` (make_cache / topk_kd_loss) any bug that makes the teacher cache inconsistent with the model?
4. Which single cheap experiment (ideally 0 EUR, e.g. llama.cpp perplexity of the converted pruned GGUF, or a short H100 run of <= 10 min) would discriminate "harness bug" from "weights/model really behave like this"?
5. Anything else in the outputs that contradicts the claim that Tanda 0 produced valid pruned models.

No keys or secrets are included. Do not assume the manager is right.
