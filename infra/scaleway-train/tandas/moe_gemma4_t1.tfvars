# Gemma 4 26B-A4B -> MoE podado, TANDA 1 (PHASE=heal): CURA las dos variantes (A=37 y B=24 expertos) partiendo de lo que dejo la Tanda 0 en el bucket (podados sin entrenar + cache top-64 del profesor).
# NO descarga el 26B ni repasa el profesor. La ventana de cada healing se reparte segun los tok/s medidos en una sonda corta (y en la Tanda 0). Entre las dos tandas se hizo offline la comparativa "antes".
# model_family = moe_gemma4
# model_size = 26b
# ^ (comentarios, no variables de terraform)
#
# Orden (todo a mano, con OK explicito en cada paso que gasta):
#   - Tanda 0 terminada, descargada (-Fetch -All), verificada (verify_outputs.ps1) y destruida con -Destroy -KeepBucket.
#   - Revisar plan_t1.json (tok/s y VRAM medidos) y AJUSTAR aqui MICRO_SWEEP / STEPS_MAX / max_minutes con esos datos (esta tanda se afina con medidas, no con estimaciones).
#   .\promote_moe.ps1 -Tanda moe_gemma4_t1            # copia EN el bucket (sin bajar nada) out/.../K<K>/pruned -> input/pruned/K<K>/ y out/.../cache -> input/cache/ ; verifica tamanos
#   python infra\scaleway-train\preflight_paid_moe_gemma4.py --tanda moe_gemma4_t1
#   run.ps1 -Job klqat -Plan -Tanda moe_gemma4_t1 ; run.ps1 -Job klqat -Up -Tanda moe_gemma4_t1            # SOLO con OK explicito y stock
#   run.ps1 -Job klqat -Fetch -All -Tanda moe_gemma4_t1 ; .\verify_outputs.ps1 -Tanda moe_gemma4_t1 ; run.ps1 -Job klqat -Destroy -Tanda moe_gemma4_t1
# Tarifa: 0.047775 EUR/min. Peor caso = 0.047775 x (210 + 10) = 10.51 EUR <= max_eur. El runner se da un presupuesto interno de max_minutes - 14 min.
tanda                       = "moegemma4"
instance_type               = "H100-1-80G"
eur_per_hour                = { "L4-1-24G" = 0.7875, "L40S-1-48G" = 1.4699, "H100-1-80G" = 2.8665 }
billing_granularity_minutes = 1
max_minutes                 = 210 # tope duro de tiempo (watchdog de la instancia)
boot_overhead_minutes       = 10
max_eur                     = 10.6
disk_gb                     = 130 # imagen ~10 GB + 2 podados 29,2 + cache 3,1 + 2 fusionados 29,2 + estados ~3 + holgura
bundle_dir                  = "./bundle_moe_gemma4"
train_command               = "PHASE=heal VARIANTS='37 24' MICRO_SWEEP='2 4' ROWS_PER_STEP=16 STEPS_MAX=400 BUDGET_RESERVE=14 EXPORT_MARGIN=6 EXTRA_ARGS='--tok-s-floor 50 --gate-seconds 900 --lr-lora 2e-4' bash run_moe_gemma4.sh"
