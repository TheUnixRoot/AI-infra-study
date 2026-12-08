# KL-QAT N3A-1 de Qwen3.5-4B, TANDA 1 (entrenamiento REAL): UNA corrida de 400 pasos (32 filas x 2047 tokens = ~26,2 M tokens), cosine completo, micro_rows 8, AdamW8bit.
# model_size = 4b
# keep_bucket = true
# Comparte proyecto + bucket con las Tandas 0 y 0b (misma `tanda`, workspace default): las entradas (T.gguf, S_rot.gguf, DATA) ya estan subidas. Antes de -Up: -Fetch (hecho) y -ClearOut.
# MEDIDO en la Tanda 0b (H100 PCIe, 5 pasos por sonda, con AdamW8bit y su estado residente): micro_rows 8 -> 2.632 tok/s (~25 s por paso de 65.536 tokens), pico de torch 57,7 GiB,
# reservado 65,8 GiB (nvidia-smi max 66,4 GiB de 80). micro_rows 2 y 4 dieron 2.131 y 2.437 tok/s. 400 pasos ~ 166 min + evaluaciones (~4 min) + checkpoints cada 100 pasos (~8 min) + arranque (~7 min).
# Estimacion ~185 min = ~8,8 EUR (tarifa x tiempo; orden de magnitud, los 5 pasos de la sonda tenian el lr en calentamiento).
# TOPE: peor caso = 0.047775 EUR/min x (220 + 10) = 10.99 EUR <= max_eur. TRAIN_MAX_EUR=9.9 hace que el propio entrenador pare (exportando el ultimo estado) a ~207 min de entrenamiento.
# Politica de parada EXPLICITA (leccion de la Tanda 1 de la 2B): success-kl-ratio 0 (se completa el cosine) y abort-step 100 (si en el paso 100 la KL held-out no ha mejorado un 3 % respecto al
# paso 0 se aborta y se ahorran ~2 h de H100). Suelo de 1500 tok/s en el gate del minuto 2 (medido 2.685). Seguridad de corrida larga (ronda 4): excepciones/OOM -> final.json rc 4 + pack_last,
# resume.pt periodico cada 100 pasos (CKPT_EVERY por defecto en 4b/train), reanudacion rechazada si cambia el tipo de optimizador.
# Orden: preflight_paid_run.py --tanda klqat4b_t1 --cap-eur 11.2 ; run.ps1 -Job klqat -ClearOut -Tanda klqat4b_t1 ; -Up ; -Status/-Logs ; -Fetch ; -Destroy -KeepBucket.
tanda                       = "klqat4b"
instance_type               = "H100-1-80G"
eur_per_hour                = { "L4-1-24G" = 0.7875, "L40S-1-48G" = 1.4699, "H100-1-80G" = 2.8665 }
billing_granularity_minutes = 1
max_minutes                 = 220 # tope duro de tiempo (watchdog de la instancia)
boot_overhead_minutes       = 10
max_eur                     = 11.0
disk_gb                     = 150 # imagen ~10 + T 8,4 + S_rot 8,4 + DATA + resume.pt periodico (~20 GiB con Adam 8 bit, torch.save escribe un .tmp junto al anterior) + packs
bundle_dir                  = "./bundle_klqat"
train_command               = "SIZE=4b PHASE=train STEPS=400 ROWS=32 MICRO_ROWS=8 TRAIN_MAX_EUR=9.9 KEEP_STATE=full EXTRA_ARGS='--success-kl-ratio 0 --abort-step 100 --tok-s-floor 1500 --gate-seconds 600' bash run_klqat.sh"
