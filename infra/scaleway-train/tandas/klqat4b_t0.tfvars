# KL-QAT N3A-1 de Qwen3.5-4B, TANDA 0 (sonda): gate0 + 3 sondas cortas (micro_rows 4, 8, 16) que miden tok/s y pico de VRAM REALES del 4B. NO entrena de verdad.
# model_size = 4b
# ^ (comentario, no es una variable de terraform: run.ps1 -Stage lo lee para elegir models\qwen35_4b_n3a1_stage)
# keep_bucket = true
# ^ (idem: run.ps1 -Destroy lo lee) conserva proyecto + bucket + input/ (T.gguf, S_rot.gguf del 4B, DATA) para la Tanda 1 del 4B. El computo se destruye SIEMPRE y se verifica por API.
# Orden (todo a mano, con OK explicito en cada paso que gasta; el bucket del 2B se cierra ANTES con -PurgeBucket, no se reutiliza ni se toca terraform):
#   run.ps1 -Job klqat -Stage -DryRun -Tanda klqat4b_t0     # sin credenciales: comprueba entradas
#   run.ps1 -Job klqat -Stage -Tanda klqat4b_t0             # proyecto + bucket + subida de ~17 GiB (SIN GPU)
#   run.ps1 -Job klqat -Plan  -Tanda klqat4b_t0
#   run.ps1 -Job klqat -Up    -Tanda klqat4b_t0             # enciende la H100 (tras preflight_paid_run.py --tanda klqat4b_t0)
#   run.ps1 -Job klqat -Fetch -Tanda klqat4b_t0 ; run.ps1 -Job klqat -Destroy -KeepBucket -Tanda klqat4b_t0
# Tarifa: 0.047775 EUR/min (H100-1-80G). Peor caso = 0.047775 x (40 + 10) = 2.39 EUR <= max_eur. Esperado ~1.5-1.8 EUR (una sonda con micro_rows 16 probablemente falla por OOM en pocos minutos).
# `tanda` es IGUAL en t0 y t1 del 4B: comparten proyecto + bucket (un solo -Stage).
tanda                       = "klqat4b"
instance_type               = "H100-1-80G"
eur_per_hour                = { "L4-1-24G" = 0.7875, "L40S-1-48G" = 1.4699, "H100-1-80G" = 2.8665 }
billing_granularity_minutes = 1
max_minutes                 = 40 # tope duro de tiempo (watchdog de la instancia)
boot_overhead_minutes       = 10
max_eur                     = 2.5
disk_gb                     = 100 # imagen ~10 GB + T.gguf 8,4 + S_rot.gguf 8,4 + DATA + sondas (los packs de cada sonda se borran)
bundle_dir                  = "./bundle_klqat"
train_command               = "SIZE=4b PHASE=gate STEPS=400 ROWS=32 MICRO_ROWS=4 PROBE_STEPS=5 MICRO_SWEEP='4 8 16' TRAIN_MAX_EUR=2.0 EXTRA_ARGS='--tok-s-floor 100 --gate-seconds 600' bash run_klqat.sh"
