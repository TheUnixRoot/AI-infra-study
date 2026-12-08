# KL-QAT N3A-1.5 de Gemma 4 E2B, TANDA 0 (sonda): gate0 + 3 sondas cortas (micro_rows 2, 4, 8) que miden tok/s y pico de VRAM REALES (con el estado de Adam alojado). NO entrena de verdad.
# model_family = gemma4
# model_size = e2b
# ^ (comentarios, no variables de terraform: run.ps1 lee la FAMILIA -> families\gemma4.json: modelo, corpus, comprobaciones de -Stage, bundle y preflight)
# keep_bucket = true
# ^ (idem: run.ps1 -Destroy lo lee) conserva proyecto + bucket + input/ (T.gguf, S_rot.gguf, DATA) para la Tanda 1. El computo se destruye SIEMPRE y se verifica por API.
#
# ATENCION: el state de terraform es UNO. Mientras el bucket del 4B (aiinfra-klqat4b-*) siga en el state, run.ps1 se NIEGA a -Stage/-Plan/-Up de esta tanda (aplicarla
# REEMPLAZARIA ese bucket y sus 15,8 GiB). Orden: terminar la tanda del 4B (-Fetch, -Destroy -KeepBucket o -PurgeBucket) y solo entonces esta. No se toca terraform.
# Orden de esta tanda (todo a mano, con OK explicito en cada paso que gasta):
#   python b3_2_gemma4_edge\stage_gemma4.py                    # 0 EUR: enlaces duros + stage_report.json (pass=true)
#   python infra\scaleway-train\preflight_paid_gemma4.py --tanda klqat_gemma4_t0     # 0 EUR: tests, smoke en CUDA local, bundle, politica, disco, peor caso
#   run.ps1 -Job klqat -Stage -DryRun -Tanda klqat_gemma4_t0   # sin credenciales: comprueba entradas
#   run.ps1 -Job klqat -Stage -Tanda klqat_gemma4_t0           # proyecto + bucket + subida de ~17,7 GiB (SIN GPU; ~75 min a 4 MB/s)
#   run.ps1 -Job klqat -Plan  -Tanda klqat_gemma4_t0
#   run.ps1 -Job klqat -Up    -Tanda klqat_gemma4_t0           # enciende la H100: SOLO con OK explicito y stock
#   run.ps1 -Job klqat -Fetch -Tanda klqat_gemma4_t0 ; run.ps1 -Job klqat -Destroy -KeepBucket -Tanda klqat_gemma4_t0
# Tarifa: 0.047775 EUR/min (H100-1-80G). Peor caso = 0.047775 x (45 + 10) = 2.63 EUR <= max_eur. La estimacion analitica (artifacts/b3_2_klqat_estimate.json) da 53-57 GiB de VRAM a micro_rows 2-4;
# micro_rows 8 puede no caber (se mide, no se supone) y micro_rows 16 NO se sonda (superaria los 80 GiB). Un OOM de una sonda no aborta las demas.
# `tanda` es IGUAL en t0 y t1 de Gemma: comparten proyecto + bucket (un solo -Stage).
tanda                       = "klqatgemma4"
instance_type               = "H100-1-80G"
eur_per_hour                = { "L4-1-24G" = 0.7875, "L40S-1-48G" = 1.4699, "H100-1-80G" = 2.8665 }
billing_granularity_minutes = 1
max_minutes                 = 45 # tope duro de tiempo (watchdog de la instancia)
boot_overhead_minutes       = 10
max_eur                     = 2.7
disk_gb                     = 100 # imagen ~10 GB + T.gguf 8,6 + S_rot.gguf 8,6 + DATA + sondas (no guardan resume.pt ni pack)
bundle_dir                  = "./bundle_gemma4"
train_command               = "SIZE=e2b PHASE=gate STEPS=400 ROWS=32 MICRO_ROWS=2 PROBE_STEPS=5 MICRO_SWEEP='2 4 8' TRAIN_MAX_EUR=2.0 EXTRA_ARGS='--tok-s-floor 100 --gate-seconds 900' bash run_gemma4.sh"
