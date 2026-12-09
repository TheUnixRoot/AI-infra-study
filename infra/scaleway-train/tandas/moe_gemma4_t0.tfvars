# Gemma 4 26B-A4B -> MoE podado, TANDA 0 (PHASE=prune): descarga UNA vez el 26B, UN pase del profesor (cache top-64 + estadisticas de expertos), planes + mask-eval, PODA de las dos variantes
# (A=37 y B=24 expertos) y sonda de micro_rows que mide los tok/s para dimensionar la Tanda 1. NO entrena. Deja en el bucket los podados SIN ENTRENAR (el "antes" de la comparativa), la cache y los planes.
# Entre la Tanda 0 y la 1 se hace OFFLINE (sin GPU) todo lo demas: bajar los podados, convertir a GGUF, cuantizar, evaluar contra E4B y Qwen4. La Tanda 1 (moe_gemma4_t1.tfvars) solo CURA: no vuelve a descargar el 26B.
# model_family = moe_gemma4
# model_size = 26b
# ^ (comentarios, no variables de terraform: run.ps1 lee la FAMILIA -> families\moe_gemma4.json: informe de etapa, corpus, bundle y preflight)
# keep_bucket = true
# ^ (idem: run.ps1 -Destroy lo lee) conserva proyecto + bucket + input/ + out/ para la Tanda 1: el computo se destruye SIEMPRE y se verifica por API. `tanda` es IGUAL en t0 y t1 (un solo -Stage).
#
# Orden (todo a mano, con OK explicito en cada paso que gasta):
#   python b3_8_gemma4_26b_moe_prune\build_moe_corpus.py --out b3_8_gemma4_26b_moe_prune\data\moe_calib   # 0 EUR (ya hecho)
#   python b3_8_gemma4_26b_moe_prune\stage_moe.py                                                          # 0 EUR: informe con commit y SHA-256 de los shards (pass=true)
#   python infra\scaleway-train\preflight_paid_moe_gemma4.py --tanda moe_gemma4_t0                         # 0 EUR: tests, verify_offline en CUDA local, bundle, politica, disco, peor caso
#   run.ps1 -Job klqat -Stage -Tanda moe_gemma4_t0                                                         # (ya hecho: proyecto + bucket + 31 MiB)
#   run.ps1 -Job klqat -Plan -Tanda moe_gemma4_t0 ; run.ps1 -Job klqat -Up -Tanda moe_gemma4_t0            # enciende la H100: SOLO con OK explicito y stock
#   run.ps1 -Job klqat -Fetch -All -Tanda moe_gemma4_t0     # -All: los podados son .safetensors (~29 GiB) y el Fetch normal los excluye
#   .\verify_outputs.ps1 -Tanda moe_gemma4_t0               # ANTES de -Destroy: tamanos locales == remotos y 0 subidas multiparte pendientes (leccion del 2026-12-09)
#   run.ps1 -Job klqat -Destroy -KeepBucket -Tanda moe_gemma4_t0   # destruye el computo, conserva el bucket; verificar por API 0 servidores/volumenes/IPs
# Tarifa: 0.047775 EUR/min (H100-1-80G). Peor caso = 0.047775 x (120 + 10) = 6.21 EUR <= max_eur.
# Estimacion (NO medida): descarga 3-10 min, hash 2-3, profesor 10-30, mask-eval 3-8, podas 6-10, sonda ~8, subida de salidas ~5 => 45-80 min = 2,2-3,9 EUR.
tanda                       = "moegemma4"
instance_type               = "H100-1-80G"
eur_per_hour                = { "L4-1-24G" = 0.7875, "L40S-1-48G" = 1.4699, "H100-1-80G" = 2.8665 }
billing_granularity_minutes = 1
max_minutes                 = 120 # tope duro de tiempo (watchdog de la instancia)
boot_overhead_minutes       = 10
max_eur                     = 6.3
disk_gb                     = 150 # imagen ~10 GB + 26B original 48,1 + cache ~3,1 + 2 podados 29,2 (pico ~91 GiB, antes de borrar el original) + holgura
bundle_dir                  = "./bundle_moe_gemma4"
train_command               = "PHASE=prune VARIANTS='37 24' EXTRA_PLANS='64 48 40' CRITERIA='reap count' MICRO_SWEEP='1 2 4' ROWS_PER_STEP=16 BUDGET_RESERVE=12 EXTRA_ARGS='--tok-s-floor 50 --gate-seconds 900 --lr-lora 2e-4' bash run_moe_gemma4.sh"
