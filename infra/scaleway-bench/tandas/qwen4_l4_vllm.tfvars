# Ultra-budget vLLM continuous-batching full benchmark run on Scaleway L4 (24 GB VRAM, SM89)
# Fallback option if L40S stock is unavailable in fr-par-2.
# Hard watchdog ceiling: (60 + 10) min * 0.7875 EUR/h = 0.92 EUR <= max_eur (1.00 EUR).
tanda                       = "qwen4_l4_vllm"
zone                        = "fr-par-1"
region                      = "fr-par"
instance_type               = "L4-1-24G"
container_image             = "vllm/vllm-openai:latest"
billing_granularity_minutes = 1
max_minutes                 = 60
boot_overhead_minutes       = 10
upload_interval_seconds     = 60
max_eur                     = 1.00
disk_gb                     = 120
bench_args                  = "--phase all"
