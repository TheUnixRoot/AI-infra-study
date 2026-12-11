## Benchmarks (`Theunixroot/Qwen4-9B-A3B`, BF16 Safetensors)

Evaluated on **NVIDIA L40S (44.392 GiB)** in native `bfloat16` without re-quantization.

| Phase | Benchmark | Setup | Metric | `Theunixroot/Qwen4-9B-A3B` (BF16) | `Qwen/Qwen4-35B-A3B` (Ref.) |
| :--- | :--- | :--- | :--- | ---: | ---: |
| Phase 1 | `wikitext` | 0-shot | Word Perplexity (↓) | **24.38** | — |
| Phase 1 | `arc_challenge` | 25-shot | Accuracy norm (↑) | **45.05% ± 1.45%** | — |
| Phase 1 | `hellaswag` | 10-shot | Accuracy norm (↑) | **— (not run)** | — |
| Phase 1 | `winogrande` | 5-shot | Accuracy (↑) | **— (not run)** | — |
| Phase 1 | `boolq` | 0-shot | Accuracy (↑) | **— (not run)** | — |
| Phase 1 | `piqa` | 0-shot | Accuracy norm (↑) | **— (not run)** | — |
| Phase 1 | `gpqa_diamond_zeroshot` | 0-shot | Accuracy norm (↑) | **29.29% ± 3.24%** | 86.9% (official GPQA CoT) |
| Phase 2 | `mmlu` | 5-shot | Accuracy (↑) | **— (not run)** | — |
| Phase 2 | `gpqa_diamond_cot_zeroshot` | 0-shot (think=high) | Exact Match (↑) | **21.21% ± 2.91%** | 86.9% (official GPQA) |
| Phase 2 | `gsm8k` | 5-shot (no-think) | Exact Match (↑) | **— (not run)** | — |
| Phase 2 | `ifeval` | 0-shot (no-think) | Prompt Strict Acc (↑) | **— (not run)** | — |

### Efficiency on NVIDIA L40S (44.392 GiB)

| Format | VRAM Allocated (Load) | Peak VRAM | Prefill (`tok/s`) | Decode (`tok/s`) |
| :--- | ---: | ---: | ---: | ---: |
| `BF16` Safetensors | — | — | — | — |

<details>
<summary>Reproducibility details: versions, model SHA, thinking settings, and commands</summary>

- **Model:** `Theunixroot/Qwen4-9B-A3B` (commit SHA: `bc7fad8d9ce46b2229d8031506c2d3c3950fb810`)
- **GPU:** `NVIDIA L40S` (`44.392 GiB`)
- **Backends used:** `layer_stream, vllm`
- **Generative thinking settings:** `enable_thinking=True`, `reasoning_effort="high"`, `preserve_thinking=True`
- **Software:** `transformers==5.25.1`, `torch==2.14.0+cu132`, `CUDA==13.2`, `lm-eval==0.4.13`, `vllm==0.35.0`, `flash-linear-attention==not-installed`

```bash
bash setup.sh
python run_benchmarks.py --phase all
python generate_report.py
```

</details>
