# RUN_ON_SCALEWAY — orchestrator runbook (KL-QAT N3A-1, 2B first, 4B only after the gates)

Nothing below was executed by the author. Placeholders in `<ANGLE>` are filled by the orchestrator. TARGETs are TARGET (to be verified).
Billing is per minute: stage cheap, fetch only outputs, destroy compute after EVERY tanda. Never print or store credentials (`HF_TOKEN`, Scaleway keys, `.env`).

## 0. Local / CPU-only prerequisites (free, before any spend)
```powershell
cd b3_1_hadamard_bonsai/artifacts/qat_handoff_2b_4b
..\..\..\.venv\Scripts\python.exe -m py_compile klqat_train.py klqat_model.py klqat_data.py klqat_eval.py klqat_export.py verify_offline.py make_manifest.py
..\..\..\.venv\Scripts\python.exe verify_offline.py
..\..\..\.venv\Scripts\python.exe make_manifest.py --check
```
Required inputs (all produced by the N3A-1 pipeline, see `RUN_N3A1_2B_4B.md`):
* `T.gguf`  = un-rotated F16 GGUF converted from the BF16 checkpoint (teacher).
* `S_rot.gguf` = N3A-1 rotated GPTQ F16 GGUF (student warm start; carries `prism.hadamard.*`).
* `tokenizer.json` (Qwen3.5, ~12.8 MB).
* 4B only: V-head order validated on real weights by the orchestrator (PASS_A1 amendment 4). No 4B spend before that.

Build the data once (needs the network for parquet streaming; no datasets-server; no API cost), then stage the small `DATA/` dir (~tens/hundreds of MB):
```powershell
$env:HF_HUB_OFFLINE="0"   # data build only; the trainer itself runs offline
..\..\..\.venv\Scripts\python.exe klqat_data.py check-sources
..\..\..\.venv\Scripts\python.exe klqat_data.py build --tokenizer-json <tokenizer.json> --out <DATA> --seq 2048 --train-tokens 28e6
..\..\..\.venv\Scripts\python.exe klqat_data.py verify-disjoint --data <DATA>
```

## 1. Instance (H100 80 GB, container pinned BY DIGEST, wheels pinned)
Use `infra/scaleway-train/run.ps1` conventions (reference). Inside the container, install pinned wheels (orchestrator fixes versions): torch, transformers (only for
config/tokenizer helpers), `flash-linear-attention` (MANDATORY), `gguf`, `safetensors`, `numpy`, `pyarrow`. `causal-conv1d` is optional: install only a prebuilt wheel; never compile CUDA.
`USE_HUB_KERNELS=NO` is set by the scripts before importing torch. Stage only: `T.gguf`, `S_rot.gguf`, `DATA/`, `tokenizer.json`, this folder.
Check `manifest.json` on the instance: `python make_manifest.py --check`.

## 2. Gate 0 + minute-2 gate (GPU, a few minutes; destroy immediately if it fails; exit code 3 = abort)
```bash
python klqat_train.py gate0 --out OUT/gate0 --device cuda --gdn-backend fla --require-fla
python klqat_train.py estimate --size 2b      # analytic (labelled ESTIMATE); compare with measured peak in gate0.json
```
Gate 0 includes the fla-vs-torch GDN parity check (GPU only, skipped on CPU). The first micro-tanda re-runs the minute-2 gate (forward+backward ok, throughput >= `--tok-s-floor`, default 1500 tok/s;
this only catches fallback paths). Stop and destroy on rc=3.

## 3. Micro-tandas with `--resume-from` (2B)
`--steps` is the TOTAL schedule and must be identical across tandas. Example: 400 steps in tandas of 100.
```bash
# tanda 1 (fresh)
python klqat_train.py train --teacher-gguf T.gguf --student-gguf S_rot.gguf --data DATA --out OUT \
  --device cuda --dtype bf16 --gdn-backend fla --require-gpu --require-fla --with-gate0 \
  --steps 400 --rows 32 --micro-rows 4 --max-steps-this-run 100 --max-minutes <M> --max-eur <E> --rate-eur-h <R>
# tanda k>1: same command + resume (no --with-gate0)
python klqat_train.py train ... --out OUT --resume-from OUT/resume.pt --max-steps-this-run 100
```
Cheap-resume option: add `--resume-lite` (drops AdamW moments).

Staging cost of the optimiser state (formula: fp32 master 4 B + m 4 B + v 4 B = 12 B/param; ESTIMATE from param counts):
| | full `resume.pt` | `--resume-lite` (4 B/param) |
|---|---|---|
| 2B (2.39 B params) | ~26.7 GiB | ~8.9 GiB |
| 4B (4.84 B params) | ~54 GiB | ~18 GiB |
Full resume is bit-continuous (checked offline on the tiny model). Lite restarts Adam from zero moments: smaller transfer, not bit-continuous, extra warm-up loss bump unmeasured.
Options: (a) persistent block volume kept between tandas (no transfer, pay storage only, still destroy the GPU instance); (b) object storage round trip: cost = (size / link speed) x hourly rate
twice per tanda, so prefer fewer, longer tandas and `--resume-lite` when the link is slow. Choose from the measured link speed; do not assume one.

After each tanda, fetch ONLY: `OUT/final.json` (`done:false` after a tanda), `OUT/train_log.jsonl`, `OUT/pack_best.safetensors`, `OUT/resume.pt` (if resuming elsewhere). Then **destroy the compute instance** (and the volume if (b)).
Verify destruction in the Scaleway console/CLI by the orchestrator (not by this package).

## 4. Eval and export (after the last tanda; GPU or CPU-capable, short)
```bash
python klqat_eval.py --teacher-gguf T.gguf --student-gguf S_rot.gguf --data DATA --out OUT/eval_warm.json
python klqat_export.py --pack OUT/pack_best.safetensors --template-gguf S_rot.gguf --out qat_F16.gguf --report OUT/export_report.json
```
Export projects `d_g` to exact fp16, levels {-d_fp16, 0, +d_fp16}, preserves `prism.hadamard.*`, runs the leak self-check. Then (orchestrator, Docker, local):
`llama-quantize qat_F16.gguf <out>.gguf PQ2_0`, `llama-perplexity` on the held-out and OOD split, compute `F16 -> PQ2_0` leak with `n3a1_config.leak_gate` (TARGET < 0.15 PPL, to be verified),
2B TARGET ~493.3 MiB / PPL ~53.12 (to be verified), 4B file name `qwen3.5-4b-N3A1-gptq-PQ2_0.gguf`.

## 5. 4B
Predicted not to fit 80 GB with the full tied embedding (ESTIMATE 104.7 GiB incl. 15 % fragmentation, see AUDIT_HANDOFF). Run Gate 0 on 4B and read the measured peak; if above 80 GiB use
`--embd-mode scales` (add `--micro-rows 2`) and re-check, or use a larger-memory instance (not implemented as multi-GPU). 4B GTX-1050 VRAM <= 1.90 GiB is UNPROVEN: follow the
measurement plan in AUDIT_HANDOFF (`-ub 128/256`, `-ctk/-ctv q8_0`, tied-output dequant buffer).
