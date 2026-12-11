# Smoke run on Scaleway L4 (24 GB VRAM) — budget guard: <= 1.00 EUR
# Validates HF download, BF16 load, Phase 0 telemetry, Phase 1 + Phase 2 (--smoke-limit 20), and S3 upload.
tanda                       = "qwen4_l4_smoke"
instance_type               = "L4-1-24G"
billing_granularity_minutes = 1
max_minutes                 = 55
boot_overhead_minutes       = 10
max_eur                     = 1.00
disk_gb                     = 120
bench_args                  = "--phase all --smoke-limit 20"
