# KL-QAT N3A-1.5 de Gemma 4 E2B, TANDA 1 (entrenamiento REAL): UNA corrida de 400 pasos (32 filas x 2047 tokens = ~26,2 M tokens), cosine completo, micro_rows 8.
# model_family = gemma4
# model_size = e2b
# keep_bucket = true
# Comparte proyecto + bucket con la Tanda 0 (misma `tanda`, workspace klqatgemma4): las entradas ya estan subidas. Antes de -Up: -Fetch de la Tanda 0 (hecho) y `-ClearOut`.
# Medido en la Tanda 0 (H100 PCIe, 5 pasos por sonda, con Adam): micro_rows 8 -> ~52 GiB reales y ~3.018 tok/s = ~20 s por paso de 65.536 tokens => 400 pasos ~ 2,3 h + evaluaciones
# (~10 min) + arranque (~2 min). Orden de magnitud, no una medicion de la corrida completa (los 5 pasos de la sonda tenian el lr en calentamiento).
# Orden: preflight_paid_gemma4.py --tanda klqat_gemma4_t1 --cap-eur 9.2 ; run.ps1 -Job klqat -ClearOut -Tanda klqat_gemma4_t1 ; -Up ; -Status/-Logs ; -Fetch ; -Destroy -KeepBucket.
# Peor caso = 0.047775 EUR/min x (180 + 10) = 9.08 EUR <= max_eur. TRAIN_MAX_EUR=7.8 hace que el propio entrenador pare (exportando el ultimo estado) a ~163 min de entrenamiento.
# Politica de parada EXPLICITA (leccion de la Tanda 1 de la 2B): success-kl-ratio 0 (no se para por "exito": se completa el cosine) y abort-step 100 (si en el paso 100 la KL held-out
# no ha mejorado un 3 % respecto al paso 0, se aborta y se ahorran ~2 h de H100). Suelo de 1500 tok/s en el gate del minuto 2 (medido 3.018; detecta caminos lentos).
tanda                       = "klqatgemma4"
instance_type               = "H100-1-80G"
eur_per_hour                = { "L4-1-24G" = 0.7875, "L40S-1-48G" = 1.4699, "H100-1-80G" = 2.8665 }
billing_granularity_minutes = 1
max_minutes                 = 180 # tope duro de tiempo (watchdog de la instancia)
boot_overhead_minutes       = 10
max_eur                     = 9.1
disk_gb                     = 150 # imagen ~10 + T 8,6 + S_rot 8,6 + DATA + estado completo con Adam (~22 GiB, torch.save escribe un .tmp junto al anterior) + packs
bundle_dir                  = "./bundle_gemma4"
train_command               = "SIZE=e2b PHASE=train STEPS=400 ROWS=32 MICRO_ROWS=8 TRAIN_MAX_EUR=7.8 KEEP_STATE=full EXTRA_ARGS='--success-kl-ratio 0 --abort-step 100 --tok-s-floor 1500 --gate-seconds 300' bash run_gemma4.sh"
