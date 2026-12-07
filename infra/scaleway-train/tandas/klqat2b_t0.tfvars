# KL-QAT N3A-1 de Qwen3.5-2B, TANDA 0 (sonda): gate0 (paridad fla-vs-torch en GPU) + 6 pasos reales que miden tok/s y VRAM. NO entrena de verdad.
# keep_bucket = true
# ^ (no es una variable de terraform: run.ps1 -Destroy la lee) esta tanda CONSERVA siempre proyecto + bucket + input/ (T.gguf, S_rot.gguf, DATA)
#   aunque termine bien, para no repetir los ~16 min de subida antes de la Tanda 1. El computo se destruye SIEMPRE y se verifica por API.
# Orden (todo a mano, con TU OK explicito en cada paso que gasta):
#   run.ps1 -Job klqat -Stage -DryRun -Tanda klqat2b_t0     # sin credenciales: comprueba entradas
#   run.ps1 -Job klqat -Stage -Tanda klqat2b_t0             # proyecto + bucket + subida (SIN GPU)
#   run.ps1 -Job klqat -Plan  -Tanda klqat2b_t0
#   run.ps1 -Job klqat -Up    -Tanda klqat2b_t0             # enciende la H100
#   run.ps1 -Job klqat -Fetch -Tanda klqat2b_t0 ; run.ps1 -Job klqat -Destroy -Tanda klqat2b_t0   # (mueve results\klqat2b a results\klqat2b_t0 antes de la Tanda 1)
# Tarifa: 0.047775 EUR/min (H100-1-80G, catalogo de Scaleway leido en b3_5; VERIFICA en la consola). Peor caso por minuto = 0.047775 x (22 + 10) = 1.53 EUR <= max_eur.
# `tanda` es IGUAL en t0 y t1: comparten proyecto + bucket (un solo -Stage).
tanda                       = "klqat2b"
instance_type               = "H100-1-80G"
eur_per_hour                = { "L4-1-24G" = 0.7875, "L40S-1-48G" = 1.4699, "H100-1-80G" = 2.8665 }
billing_granularity_minutes = 1
max_minutes                 = 22 # tope duro de tiempo (watchdog de la instancia)
boot_overhead_minutes       = 10
max_eur                     = 1.6
disk_gb                     = 100 # imagen ~10 GB + T.gguf 3,6 + S_rot.gguf 3,6 + DATA + salidas (sin resume.pt)
bundle_dir                  = "./bundle_klqat"
train_command               = "PHASE=gate STEPS=400 ROWS=32 MICRO_ROWS=4 PROBE_STEPS=6 TRAIN_MAX_EUR=1.2 bash run_klqat.sh"
