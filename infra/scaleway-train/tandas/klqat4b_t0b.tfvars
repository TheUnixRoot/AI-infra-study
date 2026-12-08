# KL-QAT N3A-1 de Qwen3.5-4B, TANDA 0b (sonda, continuacion del OOM de la Tanda 0): gate0 + sondas cortas (micro_rows 2, 4, 8, ascendente, se detiene en el primer fallo) con adamw8bit. NO entrena de verdad.
# model_size = 4b
# ^ (comentario, no es una variable de terraform: run.ps1 -Stage lo lee para elegir models\qwen35_4b_n3a1_stage)
# keep_bucket = true
# ^ (idem: run.ps1 -Destroy lo lee) conserva proyecto + bucket + input/ (T.gguf, S_rot.gguf del 4B, DATA) para la Tanda 1 del 4B. El computo se destruye SIEMPRE y se verifica por API.
# La Tanda 0 murio por OOM en el paso 2 (estado fp32 de AdamW). Aqui: OPTIMIZER=adamw8bit (defecto de run_klqat.sh en 4b), auditoria de arranque, gate del minuto 2 con el estado del optimizador residente.
# Orden (todo a mano, con OK explicito en cada paso que gasta; el bucket y las entradas ya estan subidos por la Tanda 0, hay que resubir el bundle):
#   run.ps1 -Job klqat -Stage -DryRun -Tanda klqat4b_t0b    # sin credenciales: comprueba entradas
#   run.ps1 -Job klqat -Stage -Tanda klqat4b_t0b            # SIN GPU
#   run.ps1 -Job klqat -Plan  -Tanda klqat4b_t0b
#   run.ps1 -Job klqat -Up    -Tanda klqat4b_t0b            # enciende la H100 (tras preflight_paid_run.py --tanda klqat4b_t0b)
#   run.ps1 -Job klqat -Fetch -Tanda klqat4b_t0b ; run.ps1 -Job klqat -Destroy -KeepBucket -Tanda klqat4b_t0b
# Tarifa: 0.047775 EUR/min (H100-1-80G). Peor caso = 0.047775 x (30 + 10) = 1.911 EUR <= max_eur.
# Resultado: out/klqat/sweep_summary.json ({micro_rows, rc} por sonda + omitidos). Un fallo de sonda es un DATO (la tanda termina con rc 0).
# `tanda` es IGUAL en t0, t0b y t1 del 4B: comparten proyecto + bucket.
tanda                       = "klqat4b"
instance_type               = "H100-1-80G"
eur_per_hour                = { "L4-1-24G" = 0.7875, "L40S-1-48G" = 1.4699, "H100-1-80G" = 2.8665 }
billing_granularity_minutes = 1
max_minutes                 = 30 # tope duro de tiempo (watchdog de la instancia)
boot_overhead_minutes       = 10
max_eur                     = 2.0
disk_gb                     = 100 # imagen ~10 GB + T.gguf 8,4 + S_rot.gguf 8,4 + DATA + sondas (los packs de cada sonda se borran)
bundle_dir                  = "./bundle_klqat"
train_command               = "SIZE=4b PHASE=gate STEPS=400 ROWS=32 MICRO_ROWS=2 PROBE_STEPS=5 MICRO_SWEEP='2 4 8' TRAIN_MAX_EUR=2.0 EXTRA_ARGS='--tok-s-floor 100 --gate-seconds 600' bash run_klqat.sh"
