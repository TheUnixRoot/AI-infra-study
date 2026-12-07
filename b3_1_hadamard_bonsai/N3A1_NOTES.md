# N3A-1 — validated 2B recipe (reference for the 4B port)

All numbers below are copied from existing repo artifacts (not re-measured here). Paths are relative to `b3_1_hadamard_bonsai/`.

## Recipe (2B, Qwen3.5-2B)

| Item | Value | Source |
| :-- | :-- | :-- |
| Rotation | `prism.hadamard` v2, block size 512 (sign vector + Sylvester Hadamard folded into W) | `README.md` §4, `gptq_ternary.py` (`fold_w_gpu`), `../b3_5_bonsai_lora_agents/FASE0_REPORT.md` |
| Quantiser | sequential GPTQ, ternary, g128, fp16 scales, packed as `PQ2_0` | `README.md` L159, L196-208 |
| N3A-1 knobs | `--algo n3a1 --chat-frac 0.40 --calib-chunks 256 --batch-seqs 2 --row-chunk 8192 --embd-damp 0.08 --ridge 0.08` (`token_embd` first, asymmetric ridge target) | `README.md` L203-205 |
| Calibration | chat+think text from `prepare_n3a_calib.py`, tokenised with `parse_special=true` (60/40 text/chat) | `README.md` L150, L201-202 |
| `llama-quantize` flags | `PQ2_0 --output-tensor-type pq2_0 --token-embedding-type pq2_0 --tensor-type ssm_alpha=f32 --tensor-type ssm_beta=f32` | `README.md` L138 |
| Tensor split | 151 `PQ2_0` + 169 `F32` = 320 tensors; 18 GDN + 6 full-attention layers | `README.md` L138, L159; `.build/logs/quant_N3A1_gptq.log` (`[ x/320 ]`) |
| Tied output | `tied_output=True` (shared embedding/LM head, ~969 MiB if dequantised to F16 on GPU) | `README.md` L67 |
| Special tokens | 248045, 248046, 248068, 248069 (asserted by `n3a1_config.assert_special_tokens_*`) | task contract |

## Recorded results (2B, GTX 1050, 8 chunks x 512)

| Quantity | Value | Source |
| :-- | ---: | :-- |
| F16 ceiling PPL (N0) | 13.41 | `README.md` L142 |
| N3 F16-unpacked (rotated + GPTQ) PPL | 58.35 | `README.md` L147 |
| N3 `PQ2_0` PPL | 58.37 (leak F16->PQ2_0 = +0.023) | `README.md` L148 |
| **N3A-1 `PQ2_0` PPL** | **53.12** (Mean PPL(Q) 53.122900 +/- 4.106867) | `README.md` L150; `.build/logs/ppl_N3A1_gptq.log` |
| N3A-1 mean KLD / SameTop | 1.3776 / 47.06 % | `README.md` L150 |
| N3A-1 file size | 493.3 MiB | `README.md` L150 |
| `llama-quantize` payload | 3590.34 MiB (16.00 BPW) -> 482.86 MiB (2.15 BPW) | `.build/logs/quant_N3A1_gptq.log` |
| N3A-1 pp512 / tg128 | 775.63 / 70.37 tok/s | `README.md` L150 |
| N3A-2 (not the target) | PPL 54.42 (worse than N3A-1) | `README.md` L151 |

Note: the log reports the F16 *baseline* PPL as 13.39 (`Mean PPL(base)`) vs README 13.41 (different run); the leak gate for 4B must be computed
between the **rotated+snapped F16 GGUF** and its **PQ2_0** repack (as in N3 58.35 -> 58.37), not against the unquantised model.

## Port to 4B: what changes (derived from real `config.json`, see `n3a1_dims.json`)

* hidden 2048 -> 2560, FFN 6144 -> 9216, layers 24 -> 32 (24 GDN + 8 full-attn), heads 8/2 -> 16/4, GDN V heads 16 -> 32 (K heads stay 16).
* **GDN V heads != K heads** in 4B: the K heads must be repeated onto V heads and the V-head memory order (grouped vs tiled) matters; added
  `--gdn-v-order {auto,grouped,tiled}` (auto = tiled, llama.cpp converter layout). NOT validated numerically on real 4B weights.
* Hadamard B=512: all folded input widths are multiples of 512 (2B {2048, 6144}; 4B {2560, 4096, 9216}); no padding is needed, so the contract
  needs no special case. `assert_hadamard_divisible` fails loudly otherwise. All are also multiples of 128 (g128).
* The 2B path (`--model-size 2b`, default) is unchanged; see `n3a1_head_equiv.py` (compares against git HEAD) and `n3a1_regression.py`.
