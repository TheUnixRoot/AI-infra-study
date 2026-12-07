# AUDIT_HANDOFF — KL-QAT package for N3A-1 (Qwen3.5-2B / 4B, PQ2_0, Hadamard B=512, g128)

Status: offline-verified on CPU with a tiny random-weight model only. Nothing here was run on GPU, Docker or Scaleway.
All numbers labelled TARGET or ESTIMATE are NOT measurements.

## Contract preserved (2B, exact)
`prism.hadamard v2`, block_size=512, g128 fp16 scales, `tied_output=True`, `ssm_alpha`/`ssm_beta` F32, special tokens
248045/248046/248068/248069 asserted (`klqat_data.py`, `verify_offline.py`). TARGET (to be verified by the orchestrator): ~493.3 MiB file,
PPL ~53.12, leak `F16 -> PQ2_0` < 0.15 PPL. 4B (from BF16, never mixed with Exp 007 IQ2/IQ3): target file `qwen3.5-4b-N3A1-gptq-PQ2_0.gguf`,
dims from `n3a1_config.py` (real `config.json`): 32 layers = 24 gated-DeltaNet + 8 full attention, linear K/V heads 16/32 (V-head order tiled vs grouped).

## Package files
`klqat_train.py` (trainer, Gate 0, minute-2 gate, StopController, `estimate`), `klqat_model.py` (student/teacher, STE, GDN forward, V-head layout switch),
`klqat_data.py`, `klqat_eval.py`, `klqat_export.py`, `klqat_tiny.py`, `klqat_paths.py`, `verify_offline.py` (+ `verify_offline_io.py`),
`make_manifest.py` -> `manifest.json` (SHA-256 of every file, `--check` mode), `qwen35_chat_template.jinja`, `qwen35_special_tokens.json`,
`RUN_ON_SCALEWAY.md`, `A1_REPORT.md`, `ORCHESTRATOR_PASS_A1.md`, `A2_REPORT.md`.

## What IS verified (offline, CPU, tiny model) — see `verify_offline_report.json` (regenerated live, final counts in `A2_REPORT.md`)
STE bit-exactness to {-d_g, 0, +d_g}; g128 fp16 scales; special tokens; GGUF metadata round-trip (gguf-py, read-only); chunked KL/CE == full KL/CE on a
small vocab; StopController branches; hook/checkpoint recompute safety; V-head layout tiled and grouped on a tiny synthetic model (equal-head 2B case unchanged);
exporter zero-leak self-check (levels = {-d_fp16, 0, +d_fp16}, `prism.hadamard.*` preserved); `--resume-from` determinism over micro-tandas (see A2_REPORT for the diagnosis).

## NOT EXECUTED (reason -> exact command in RUN_ON_SCALEWAY.md)
| Item | Reason |
|---|---|
| `fla` (flash-linear-attention) gated-DeltaNet kernels | needs CUDA + Triton; CPU tests use the pure-torch GDN fallback (`--gdn-backend torch`). The `fla` path is UNTESTED here; numerical agreement fla vs torch is checked on GPU by Gate 0 (`--require-fla`). |
| `causal-conv1d` | optional; torch fallback used on CPU, never compiled. |
| Real-weight loading of the 2B/4B GGUFs, real data build (HF streaming) | no weight/dataset downloads allowed in this phase. |
| Real throughput, peak VRAM, loss curves, PPL, KL, leak | no GPU. The minute-2 gate floor (`--tok-s-floor 1500`) catches fallback paths only; it is not a performance claim. |
| 4B V-head order on real weights | orchestrator step (binding amendment 4 of PASS_A1) before any Scaleway spend. |
| `llama-quantize PQ2_0`, `llama-perplexity`, GTX 1050 VRAM | Docker/GPU; orchestrator. |

## 4B on GTX 1050: VRAM target UNPROVEN
Offline estimate (`n3a1_config.vram_check`): 2.01 GiB at `-c 2048 -ub 512` > 1.90 GiB target (weights 1082.8 + KV 64 + recurrent 50.3 +
compute buffer 613 + CUDA ctx 250 MiB; constants scaled from 2B logs = assumptions). Do NOT claim <= 1.90 GiB before measuring. Measurement plan (orchestrator, GTX 1050):
1. baseline `-c 2048 -ub 512`, record peak (nvidia-smi / `--verbose` buffer lines);
2. `-ub 256` then `-ub 128` (compute buffer ~ proportional to `-ub`; ~613 MiB at 512 is an estimate);
3. KV cache `-ctk q8_0 -ctv q8_0` (KV is only the 8 full-attention layers; the saving is small, the recurrent state is unaffected);
4. tied-output dequant buffer: for 2B the README notes ~969 MiB F16 dequant of the tied output; check whether the 4B PQ2_0 output matmul allocates the same (~1.2 GiB for 4B vocab 248320 x 2560 F16 would be fatal) and whether `-ngl` partial offload (output layer on CPU) is needed;
5. report peak per config; pass only if every config used for the claim is <= 1.90 GiB measured.

## H100 estimates (ESTIMATE, from `python klqat_train.py estimate --size 2b|4b`, micro_rows=4, seq=2048, full tied embedding trained)
Formulas: student = fp32 master (4 B) + fp32 grad (4 B) + AdamW m,v (8 B) = 16 B/param over trainable params (the printout is slightly lower because
`d_g` and some tensors are small; 2B: 28.3 GiB, 4B: 63.2 GiB); teacher BF16 = 2 B/param (3.5 / 7.8 GiB); embedding transients, checkpoint boundaries,
per-layer working set, chunked CE logits (`ce_chunk` x vocab fp32), 2 GiB CUDA/slack.
| | 2B | 4B |
|---|---|---|
| total before fragmentation | 48.1 GiB | 91.1 GiB |
| with 15 % fragmentation | 55.3 GiB | **104.7 GiB** |
| fits 80 GB H100? | yes (~55 GiB) | **NO as-is** (104.7 GiB > 80 GiB) |
Time = tokens x 10N FLOPs / (peak 756 TFLOPs dense BF16 x MFU) (8N student incl. recompute + 2N teacher; attention/GDN FLOPs ignored), 50 M tokens:
2B: 2.3 h (MFU 0.15) / 1.4 h (0.25) / 1.0 h (0.35); 4B: 5.2 h / 3.1 h / 2.2 h. MFU values are ASSUMPTIONS; GDN/`fla` and the 248k-vocab KL typically lower real MFU.
4B on one 80 GB H100 needs one of: `--embd-mode scales` (train only embedding scales, cuts the 635 M-param embedding master/Adam), 8-bit optimiser (not implemented),
or an H200/2xH100 (not implemented: single-GPU trainer). Decide after Gate 0 reports measured peak. Run 2B first.

## Staging / resume cost (Scaleway bills per minute)
`resume.pt` with optimiser state ~ 12 B/param (fp32 master + m + v): 2B ~ 26.7 GiB, 4B ~ 54 GiB (computed from param counts in `estimate`). `--resume-lite` drops m,v:
~ 4 B/param (2B ~ 8.9 GiB, 4B ~ 18 GiB), 3x smaller, but Adam restarts with zero moments (NOT bit-continuous; a few dozen steps of loss bump are expected, unmeasured).
If the volume/instance is destroyed after each tanda, the state must be uploaded to object storage and re-downloaded: transfer time at the actual link speed
x hourly rate is the cost; with a persistent block volume kept between tandas the cost is the volume only. Orchestrator chooses; see RUN_ON_SCALEWAY.md.

## Risks
* `fla` path untested offline; GDN numerical mismatch vs torch fallback would only show on GPU (Gate 0 fla-vs-torch check, minute-2 gate).
* 4B memory on an 80 GB H100 does not fit under the current estimate (see above).
* 4B V-head order unvalidated on real weights; wrong order silently degrades the 4B teacher/student match (Gate 0 KL at step 0 must be ~ the GPTQ KL).
* GPTQ warm-start quality, final PPL, leak are unknown (TARGET to be verified).
* Data licences: `klqat_data.py check-sources` is metadata-only; dataset content/licences need orchestrator confirmation at build time.
* Golden hashes in the A1 tests depend on the torch version.
