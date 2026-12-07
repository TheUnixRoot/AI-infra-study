# KL-QAT N3A-1 de Qwen3.5-2B, TANDA 1 (entrenamiento de UNA pieza, sin --resume-from, cosine completo).
# keep_bucket = true
# CALIBRADA con la Tanda 0 (calibrate_klqat_t1.py) con numeros MEDIDOS en la H100: 4 464 tok/s en estado estacionario (mediana de los pasos 1-6),
# pico de VRAM 26,8 GiB con micro_rows 4, ~8,5 min desde el arranque hasta el primer paso, evaluacion completa ~17-20 s. Supuestos declarados: evaluacion ligera 10 s,
# margen de seguridad 12 %.
# 427 pasos x 65 536 tokens = 27,98 M tokens = 1,0 epoca de DATA: el cosine decay cierra entero. Tiempo ~108,6 min de entrenamiento; coste esperado ~5,98 EUR;
# peor caso por minuto 0.047775 x (139 + 10) = 7,12 EUR (max_eur 7,17). Fase 1: ~4-7 EUR de H100.
# EXTRA_ARGS --gate-seconds 240: en T0 el gate del minuto 2 tardo 108 s con limite de 120 s (autotune de Triton): margen insuficiente.
tanda                       = "klqat2b"
instance_type               = "H100-1-80G"
eur_per_hour                = { "L4-1-24G" = 0.7875, "L40S-1-48G" = 1.4699, "H100-1-80G" = 2.8665 }
billing_granularity_minutes = 1
max_minutes                 = 139
boot_overhead_minutes       = 10
max_eur                     = 7.17
disk_gb                     = 100
bundle_dir                  = "./bundle_klqat"
train_command               = "PHASE=train STEPS=427 ROWS=32 MICRO_ROWS=4 TRAIN_MAX_EUR=5.83 EXTRA_ARGS='--gate-seconds 240' bash run_klqat.sh"
