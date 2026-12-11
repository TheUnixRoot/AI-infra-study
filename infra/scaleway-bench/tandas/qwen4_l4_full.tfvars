# Full benchmark run on Scaleway L4 (24 GB VRAM) — budget guard: <= 4.00 EUR
# Fits comfortably within the 7 EUR budget even after running the 0.59 EUR smoke test.
tanda                       = "qwen4_l4_full"
instance_type               = "L4-1-24G"
billing_granularity_minutes = 1
max_minutes                 = 240
boot_overhead_minutes       = 10
max_eur                     = 4.0
disk_gb                     = 120
bench_args                  = "--phase all"
