# Single-benchmark vLLM run on Scaleway L40S (48 GB VRAM, SM89): GPQA Diamond CoT 0-shot ONLY
# Matches Qwen/Qwen4-35B-A3B official Thinking Mode (enable_thinking=true, effort=high, 32K output limit).
# Hard watchdog ceiling: (45 + 10) min * 1.4699 EUR/h = 1.3474 EUR <= max_eur (1.40 EUR).
tanda                       = "qwen4_l40s_gpqa_cot"
zone                        = "pl-waw-2"
region                      = "pl-waw"
instance_type               = "L40S-1-48G"
container_image             = "vllm/vllm-openai:latest"
billing_granularity_minutes = 1
max_minutes                 = 45
boot_overhead_minutes       = 10
upload_interval_seconds     = 60
max_eur                     = 1.40
disk_gb                     = 120
bench_args                  = "--tasks gpqa_diamond_cot_zeroshot"
