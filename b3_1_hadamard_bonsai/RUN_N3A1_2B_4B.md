# RUN_N3A1_2B_4B — orchestrator runbook (every step: NOT EXECUTED)

Rules: one CUDA container at a time; stop if GPU temperature > 68 C (`nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader`);
never write to C: (keep `HF_HOME`, `TMP`, `TEMP` under `b3_1_hadamard_bonsai/.tmp`); no secrets in logs.
Container name/tag and the `convert_hf_to_gguf.py` location are taken from `README.md` / `run.sh` and MUST be verified by the orchestrator
(image `ai-infra-study:llama-cuda12.6`, prism binaries in `.build/bin-prism`, `bin-prism-pascal`). Replace `<SZ>` with `2B`/`4B`, `<sz>` with `2b`/`4b`.

TARGETS (to be verified, never measured by the author): 2B = ~493.3 MiB, PPL ~53.12, leak < 0.15. 4B = `qwen3.5-4b-N3A1-gptq-PQ2_0.gguf`,
peak VRAM <= 1.90 GiB at `-c 2048`, leak < 0.15 PPL. Offline estimate for 4B is 2.01 GiB (> 1.90), see A1_REPORT risks.

## (a) NOT EXECUTED — download BF16 sources to D: (only the CPU venv, not Docker)
```powershell
$env:HF_HOME="$PWD\b3_1_hadamard_bonsai\.tmp\hf"; $env:HF_HUB_CACHE="$env:HF_HOME\hub"; $env:PYTHONUTF8="1"
.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download as s; s('Qwen/Qwen3.5-<SZ>', local_dir='b3_1_hadamard_bonsai/models/hf-Qwen3.5-<SZ>-BF16')"
```

## (b) NOT EXECUTED — convert to F16 GGUF (one container, CPU only; no --gpus)
```powershell
docker run --rm -v "${PWD}:/work" ai-infra-study:llama-cuda12.6 python3 /work/b3_1_hadamard_bonsai/.build/src-prism/convert_hf_to_gguf.py `
  /work/b3_1_hadamard_bonsai/models/hf-Qwen3.5-<SZ>-BF16 --outtype f16 --outfile /work/b3_1_hadamard_bonsai/models/Qwen3.5-<SZ>-F16.gguf
```
(2B: `Qwen3.5-2B-F16.gguf` already exists via `download_models.py`.) Check `n3a1_config.validate_gguf_meta` on the output.

## (c) NOT EXECUTED — calibration + GPTQ (host venv, uses the GTX 1050; nothing else on the GPU)
```powershell
.venv\Scripts\python.exe b3_1_hadamard_bonsai/gptq_ternary.py --model-size <sz> --self-test
.venv\Scripts\python.exe b3_1_hadamard_bonsai/prepare_n3a_calib.py --model-size <sz>
# tokenise the calib text with parse_special=true -> .i32 (as for 2B); then assert the 4 special ids occur (n3a1_config.assert_special_tokens_in_calib)
.venv\Scripts\python.exe b3_1_hadamard_bonsai/gptq_ternary.py --model-size <sz> --algo n3a1 `
  --calib-chat b3_1_hadamard_bonsai/.build/tmp/calib_n3a_chat<SUFFIX>.i32 --chat-frac 0.40 --calib-chunks 256 --batch-seqs 2 `
  --row-chunk 8192 --embd-damp 0.08 --ridge 0.08 -o b3_1_hadamard_bonsai/models/qwen3.5-<sz>-F16-N3A1-gptq.gguf
```
`<SUFFIX>` = empty for 2B, `_4b` for 4B (check `prepare_n3a_calib.py` output). For 4B, `--row-chunk` may need lowering on 2 GB; `--gdn-v-order auto|grouped|tiled`
must be decided by a Gate-0 comparison against `--verify-fp16` PPL (NOT EXECUTED).

## (d) NOT EXECUTED — quantise to PQ2_0 (CPU)
```powershell
docker run --rm -v "${PWD}:/work" ai-infra-study:llama-cuda12.6 /work/b3_1_hadamard_bonsai/.build/bin-prism/llama-quantize `
  --output-tensor-type pq2_0 --token-embedding-type pq2_0 --tensor-type ssm_alpha=f32 --tensor-type ssm_beta=f32 `
  /work/b3_1_hadamard_bonsai/models/qwen3.5-<sz>-F16-N3A1-gptq.gguf /work/b3_1_hadamard_bonsai/models/qwen3.5-<sz>-N3A1-gptq-PQ2_0.gguf PQ2_0
```
Expected from the offline estimator (ESTIMATE): 2B ~493.3 MiB, 4B ~1093 MiB. Compare with `(Get-Item <file>).Length/1MB`.

## (e) NOT EXECUTED — PPL, leak, peak VRAM on the GTX 1050 (sequential containers, `--gpus all`)
```powershell
# F16 rotated+snapped (ngl=0 as for N3 F16) and PQ2_0 (ngl=99), same text/chunks (8 x 512), then:
.venv\Scripts\python.exe -c "import sys; sys.path.insert(0,'b3_1_hadamard_bonsai'); import n3a1_config as c; print(c.leak_gate(<F16_PPL>, <PQ2_PPL>))"
# peak VRAM: poll nvidia-smi every 0.5 s while llama-cli/llama-bench runs at -c 2048 -ngl 99; take max memory.used
nvidia-smi --query-gpu=memory.used,temperature.gpu --format=csv,noheader -lms 500 > b3_1_hadamard_bonsai/.tmp/vram_<sz>.csv
.venv\Scripts\python.exe -c "import sys; sys.path.insert(0,'b3_1_hadamard_bonsai'); import n3a1_config as c; print(c.vram_check(c.get_size('<sz>')))"
```
The first command pair uses `llama-perplexity` of the README (`-c 512`, 8 chunks). Use `bin-prism-pascal` if `bin-prism` fails on sm_61.
Peak VRAM check is `<= 1.90 GiB` measured; the estimator output is only a pre-flight value. Baseline desktop VRAM use must be subtracted/stated.
If 4B exceeds 1.90 GiB: try `-ub 128`/`-b 128` (smaller compute buffer) before any `-ngl` reduction; report both.

## (f) NOT EXECUTED — verify special tokens in the final GGUF
```powershell
.venv\Scripts\python.exe -c "import sys; sys.path.insert(0,'b3_1_hadamard_bonsai'); import n3a1_config as c; from gguf import GGUFReader; r=GGUFReader('b3_1_hadamard_bonsai/models/qwen3.5-<sz>-N3A1-gptq-PQ2_0.gguf'); f=r.fields['tokenizer.ggml.tokens']; toks=[bytes(f.parts[i]).decode() for i in f.data]; c.assert_special_tokens_in_vocab(toks); print('ok')"
```
Also confirm `prism.hadamard` metadata (version 2, block 512, names list), `tied_output`, `ssm_alpha`/`ssm_beta` as F32 (`validate_gguf_meta`).
