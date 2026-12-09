# Gemma 4 26B-A4B -> MoE podado (variantes A=37 y B=24 expertos) + healing, TODO EN UNA INSTANCIA H100: las dos variantes comparten el MISMO profesor congelado (una descarga de 48 GiB, un pase del
# profesor para cache top-64 + estadisticas de expertos), y de ahi salen mask-eval, las dos podas y los dos healings. NO es una sonda aparte + una tanda 1: tiene puertas con aborto temprano
# (hash de shards, estadisticas/cache, mask-eval, poda, sonda de micro_rows en orden ascendente con fail-fast, guarda de divergencia) y reparte el tiempo entre variantes con los tok/s MEDIDOS.
# model_family = moe_gemma4
# model_size = 26b
# ^ (comentarios, no variables de terraform: run.ps1 lee la FAMILIA -> families\moe_gemma4.json: informe de etapa, corpus, bundle y preflight)
#
# Orden (todo a mano, con OK explicito en cada paso que gasta):
#   python b3_8_gemma4_26b_moe_prune\build_moe_corpus.py --out b3_8_gemma4_26b_moe_prune\data\moe_calib   # 0 EUR (ya hecho)
#   python b3_8_gemma4_26b_moe_prune\stage_moe.py                                                          # 0 EUR: informe con commit y SHA-256 de los shards (pass=true)
#   python infra\scaleway-train\preflight_paid_moe_gemma4.py --tanda moe_gemma4_t0                         # 0 EUR: tests, verify_offline en CUDA local, bundle, politica, disco, peor caso
#   run.ps1 -Job klqat -Stage -DryRun -Tanda moe_gemma4_t0 ; run.ps1 -Job klqat -Stage -Tanda moe_gemma4_t0   # proyecto + bucket + subida de ~35 MiB (SIN GPU)
#   run.ps1 -Job klqat -Plan -Tanda moe_gemma4_t0
#   run.ps1 -Job klqat -Up   -Tanda moe_gemma4_t0           # enciende la H100: SOLO con OK explicito y stock
#   run.ps1 -Job klqat -Fetch -All -Tanda moe_gemma4_t0     # -All: los modelos fusionados son .safetensors (~29 GiB) y el Fetch normal los excluye
#   .\verify_outputs.ps1 -Tanda moe_gemma4_t0               # ANTES de -Destroy: tamanos locales == remotos y 0 subidas multiparte pendientes (leccion del 2026-12-09)
#   run.ps1 -Job klqat -Destroy -Tanda moe_gemma4_t0        # destruye computo, bucket y proyecto; verificar por API 0 servidores/volumenes/IPs
# Tarifa: 0.047775 EUR/min (H100-1-80G). Peor caso = 0.047775 x (240 + 10) = 11.94 EUR <= max_eur. El runner se da un presupuesto interno de max_minutes - 14 min, asi que un
# recorrido completo cuesta ~10 EUR y un aborto temprano solo el tiempo hasta la puerta que falla (descarga + profesor ~25-45 min = 1,2-2,2 EUR).
# Estimacion (NO medida): descarga 3-10 min, profesor 10-30 min, mask-eval 3-8 min, podas 6-10 min, sonda ~8 min; el resto (~110-150 min) se reparte entre los dos healings.
tanda                       = "moegemma4"
instance_type               = "H100-1-80G"
eur_per_hour                = { "L4-1-24G" = 0.7875, "L40S-1-48G" = 1.4699, "H100-1-80G" = 2.8665 }
billing_granularity_minutes = 1
max_minutes                 = 240 # tope duro de tiempo (watchdog de la instancia; el maximo que admite variables.tf)
boot_overhead_minutes       = 10
max_eur                     = 12.0
disk_gb                     = 200 # imagen ~10 GB + 26B original 48,1 + cache ~3,1 + 2 podados 29,2 + 2 fusionados 29,2 + estados ~3 (pico ~92 GiB tras podar, antes de borrar el original) + holgura
bundle_dir                  = "./bundle_moe_gemma4"
train_command               = "VARIANTS='37 24' EXTRA_PLANS='64 48 40' CRITERIA='reap count' MICRO_SWEEP='1 2 4' ROWS_PER_STEP=16 STEPS_MAX=400 BUDGET_RESERVE=14 EXPORT_MARGIN=6 EXTRA_ARGS='--tok-s-floor 50 --gate-seconds 900 --lr-lora 2e-4' bash run_moe_gemma4.sh"
