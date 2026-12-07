# KL-QAT N3A-1 de Qwen3.5-2B, TANDA 1 (entrenamiento de UNA pieza, sin --resume-from, cosine completo).
# keep_bucket = true
# *** PLACEHOLDER: STEPS, max_minutes, max_eur y TRAIN_MAX_EUR se CALIBRAN tras la Tanda 0 con el tok/s REAL, para que la bajada de LR
# *** complete limpia (si el ciclo completo de ~26 M tokens cabe en ~4-6 EUR se cierra entero; no se corta a ciegas). No lanzar tal cual. ***
# Valores provisionales (peor caso 0.047775 x (60 + 10) = 3.34 EUR; con el peor caso de t0 = 1.53 EUR suman 4.87 EUR <= 5 EUR de tope).
# Tokens por paso = ROWS x 2048 = 65 536 -> 400 pasos = 26,2 M tokens (DATA tiene ~28 M).
tanda                       = "klqat2b"
instance_type               = "H100-1-80G"
eur_per_hour                = { "L4-1-24G" = 0.7875, "L40S-1-48G" = 1.4699, "H100-1-80G" = 2.8665 }
billing_granularity_minutes = 1
max_minutes                 = 60
boot_overhead_minutes       = 10
max_eur                     = 3.4
disk_gb                     = 100
bundle_dir                  = "./bundle_klqat"
train_command               = "PHASE=train STEPS=400 ROWS=32 MICRO_ROWS=4 TRAIN_MAX_EUR=3.0 bash run_klqat.sh"
