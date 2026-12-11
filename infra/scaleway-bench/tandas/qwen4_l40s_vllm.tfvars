# Fast vLLM continuous-batching full benchmark run on Scaleway L40S (48 GB VRAM, SM89)
# Expected runtime: ~15-20 min (~0.37-0.49 EUR) thanks to vLLM Qwen4Exp CUDA kernels + continuous batching.
# Hard watchdog ceiling: (110 + 10) min * 1.4699 EUR/h = 2.94 EUR <= max_eur (3.00 EUR).
tanda                       = "qwen4_l40s_vllm"
zone                        = "pl-waw-2"
region                      = "pl-waw"
instance_type               = "L40S-1-48G"
container_image             = "vllm/vllm-openai:latest"
billing_granularity_minutes = 1
max_minutes                 = 110
boot_overhead_minutes       = 10
upload_interval_seconds     = 60
max_eur                     = 3.00
disk_gb                     = 120
bench_args                  = "--phase all"
