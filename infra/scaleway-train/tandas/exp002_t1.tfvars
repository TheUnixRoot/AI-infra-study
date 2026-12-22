# Exp002, TANDA 1 (healing del alumno B). TOTAL_STEPS y MICRO_ROWS se AJUSTAN con lo que mida la tanda 0 antes de lanzar (y se repite el preflight).
# model_family = exp002
# model_size = 4b
# keep_bucket = true
# Tope del dueño: 20 EUR en total antes del 2026-12-30 (t0 + t1). Peor caso t1 = 0.047775 x (320 + 10) = 15.77 EUR; con t0 (2.15) = 17.92 EUR.
tanda                       = "exp002"
instance_type               = "H100-1-80G"
eur_per_hour                = { "L4-1-24G" = 0.7875, "L40S-1-48G" = 1.4699, "H100-1-80G" = 2.8665 }
billing_granularity_minutes = 1
max_minutes                 = 320
boot_overhead_minutes       = 10
max_eur                     = 16
disk_gb                     = 150
bundle_dir                  = "./bundle_exp002"
train_command               = "PHASE=train ROWS=32 MICRO_ROWS=4 TOTAL_STEPS=1000 TRAIN_MAX_EUR=14 KEEP_STATE=full EXTRA_ARGS='--abort-step 200 --abort-kl-ratio 0.8 --min-tok-s 1500' bash run_exp002.sh"
