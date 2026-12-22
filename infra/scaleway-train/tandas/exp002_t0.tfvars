# Exp002, TANDA 0 (sonda): gate0 en CUDA + descarga del profesor + 2 sondas (micro_rows 4 y 8) que miden tok/s y pico de VRAM REALES. NO entrena de verdad.
# model_family = exp002
# model_size = 4b
# keep_bucket = true
# Orden (cada paso que gasta, con OK explicito; ver LECCIONES_GPU_DE_PAGO.md):
#   python infra\scaleway-train\preflight_paid_exp002.py --tanda exp002_t0        # 0 EUR
#   terraform -chdir=infra\scaleway-train workspace new klqatexp002               # 0 EUR, una vez
#   run.ps1 -Job klqat -Stage -DryRun -Tanda exp002_t0                            # sin credenciales
#   run.ps1 -Job klqat -Stage -Tanda exp002_t0                                    # sube ~8,8 GiB (SIN GPU)
#   run.ps1 -Job klqat -Plan -Tanda exp002_t0 ; run.ps1 -Job klqat -Up -Tanda exp002_t0
#   run.ps1 -Job klqat -Fetch -Tanda exp002_t0 ; run.ps1 -Job klqat -Destroy -KeepBucket -Tanda exp002_t0
# Tarifa 0.047775 EUR/min (H100-1-80G). Peor caso = 0.047775 x (35 + 10) = 2.15 EUR <= max_eur.
tanda                       = "exp002"
instance_type               = "H100-1-80G"
eur_per_hour                = { "L4-1-24G" = 0.7875, "L40S-1-48G" = 1.4699, "H100-1-80G" = 2.8665 }
billing_granularity_minutes = 1
max_minutes                 = 35
boot_overhead_minutes       = 10
max_eur                     = 2.3
disk_gb                     = 150
bundle_dir                  = "./bundle_exp002"
train_command               = "PHASE=gate ROWS=16 MICRO_SWEEP='4 8' PROBE_STEPS=5 TRAIN_MAX_EUR=1.5 bash run_exp002.sh"
