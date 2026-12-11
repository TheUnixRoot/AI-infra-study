# [Release / Benchmarks] `Theunixroot/Qwen4-9B-A3B`: 9B-A3B pruned + healed from `Qwen4-35B-A3B` — BF16 evaluation

We ran public benchmarks on [`Theunixroot/Qwen4-9B-A3B`](https://huggingface.co/Theunixroot/Qwen4-9B-A3B) (256 → 48 routed experts per layer, top-8 active / ~3B active params, compacted PLE n-gram table, and a ~4.6 EUR Level-1 healing pass).

## Why this exists (VRAM & deployment footprint)
- **Base `Qwen/Qwen4-35B-A3B`:** ~114 GB total Safetensors (256 experts/layer + 40.96 GB PLE table) — requires multi-GPU or heavy offloading.
- **`Theunixroot/Qwen4-9B-A3B` (BF16):** **~16.8 GiB** weights (`~16.8 GiB` allocated on load, **`— GiB`** peak VRAM).
- **GGUF (`Q4_K_M`):** **5.23 GiB** (`Qwen4-9B-v3-Q4_K_M.gguf`, `qwen4exp` architecture in upstream `llama.cpp`).

## BF16 Throughput & Benchmarks
- **Throughput (BF16, batch 1):** Prefill **— tok/s** · Decode **— tok/s**
- **WikiText-2 PPL:** `24.38`
- **MMLU (5-shot):** `— (not run)`
- **ARC-Challenge (25-shot):** `45.05% ± 1.45%`
- **HellaSwag (10-shot):** `— (not run)`
- **WinoGrande (5-shot):** `— (not run)`
- **BoolQ (0-shot) / PIQA (0-shot):** `— (not run)` / `— (not run)`
- **GPQA Diamond (0-shot MC / CoT):** `29.29% ± 3.24%` / `21.21% ± 2.91%` (vs `Qwen/Qwen4-35B-A3B` official `86.9%`)
- **GSM8K (5-shot, thinking off):** `— (not run)`
- **IFEval (0-shot, thinking off):** `— (not run)`

## Honest limitations
- Pruning 208/256 experts removes substantial factual capacity; expect weaker knowledge recall than the 35B-A3B teacher.
- Generative `gpqa_diamond_cot_zeroshot` ran with `enable_thinking=True` (`reasoning_effort="high"`).
- Full reproducible evaluation scripts and raw per-task JSONs are included in the repository.
