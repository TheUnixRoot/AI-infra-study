# KL-QAT N3A-1 de Qwen3.5-2B, TANDA 2 = corrida LIMPIA DE CERO (427 pasos, cosine decay COMPLETO), repite la Tanda 1 corrigiendo lo que la cortó en el paso 300.
# keep_bucket = true
# CAMBIOS respecto a la Tanda 1 (nada de hiperparametros: micro_rows, LR, warmup, floor y datos son los de la Tanda 0/1):
#   --success-kl-ratio 0     desactiva la regla `success` (KL <= 0.5 x KL del paso 0 en 2 evals completas) que paro la Tanda 1 en el paso 300/427.
#   --abort-step 1000000     desactiva `abort_step100` (exige >= 3 % de mejora en el primer eval >= paso 100).
#   Siguen activas: divergence, worsen (KL > 1.05x el mejor en 2 evals seguidas), overfit, plateau (tras el paso 150), tope de tiempo y de EUR.
#   --gate-seconds 240       el gate del minuto 2 tardo 108-113 s con limite de 120 s (autotune de Triton).
#   KEEP_LATENT=1            conserva en el bucket el estado latente fp32 + escalas (resume-lite, ~9 GB, `latent_state_lite.ptstate`, sin Adam) para una continuacion
#                            exacta de los latentes; -Fetch NO lo baja salvo -All.
# Coste: 427 pasos x 65 536 tokens = 27,98 M tokens (1,0 epoca), ~108,6 min de entrenamiento + ~8,5 min de arranque + guardado/subida del estado latente (~4 min de margen).
#   Esperado ~6,2 EUR; peor caso por minuto 0.047775 x (143 + 10) = 7,31 EUR (max_eur 7,35). Fase 1: ~4-7 EUR de H100.
# Orden: python infra/scaleway-train/preflight_paid_run.py --tanda klqat2b_t2 --cap-eur 7.4  ->  run.ps1 -Job klqat -Plan  ->  -Up  ->  -Fetch (SIN -All)  ->  -Destroy -KeepBucket
tanda                       = "klqat2b"
instance_type               = "H100-1-80G"
eur_per_hour                = { "L4-1-24G" = 0.7875, "L40S-1-48G" = 1.4699, "H100-1-80G" = 2.8665 }
billing_granularity_minutes = 1
max_minutes                 = 143
boot_overhead_minutes       = 10
max_eur                     = 7.35
disk_gb                     = 150 # imagen + T.gguf + S_rot.gguf + DATA + estado latente (~9 GB) + packs
bundle_dir                  = "./bundle_klqat"
train_command               = "PHASE=train STEPS=427 ROWS=32 MICRO_ROWS=4 TRAIN_MAX_EUR=5.9 KEEP_LATENT=1 EXTRA_ARGS='--success-kl-ratio 0 --abort-step 1000000 --gate-seconds 240' bash run_klqat.sh"
