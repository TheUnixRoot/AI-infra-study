# Healing Nivel 1 de Qwen4-9B-v2-BF16 (Tanda 1) en UNA H100 de 80 GB. Diseno: infra/scaleway-train/HEALING_N1_DESIGN.md
# NO SE HA APLICADO NUNCA. Orden (todo a mano, con TU OK explicito en cada paso que gasta):
#   run.ps1 -Stage -DryRun -Tanda tanda1_heal      # sin credenciales: comprueba entradas y estima la subida
#   run.ps1 -Stage -Tanda tanda1_heal              # crea proyecto + bucket y sube v2 + corpus (sin GPU)
#   run.ps1 -Plan  -Tanda tanda1_heal              # muestra recursos y peor caso
#   run.ps1 -Up    -Tanda tanda1_heal              # enciende la H100 (smoke Gate 0 + entrenamiento encadenados)
# Tarifas: precio por MINUTO del catalogo publico de Scaleway (product-catalog, fr-par-2, 2026-12-06, leido en b3_5) x 60.
#   H100-1-80G 0.047775 EUR/min. Peor caso con facturacion por minuto = 2.8665 x (165 + 10) / 60 = 8.36 EUR <= max_eur 8.5.
# VERIFICA en la consola de Scaleway antes del primer -Up: tarifa vigente, facturacion por minuto (b3_5: 1,27 EUR por ~27 min,
# coherente pero no probado) y cuota/stock de H100.
tanda                       = "healn1"
instance_type               = "H100-1-80G"
eur_per_hour                = { "L4-1-24G" = 0.7875, "L40S-1-48G" = 1.4699, "H100-1-80G" = 2.8665 }
billing_granularity_minutes = 1
max_minutes                 = 165 # tope duro de tiempo (vigilante de la instancia): 8 min arranque + Gate 0 + <= 130 min de entrenamiento + exportacion
boot_overhead_minutes       = 10
max_eur                     = 8.5 # tope duro de gasto (peor caso con facturacion por minuto)
disk_gb                     = 150 # modelo 16,8 GiB + corpus 0,1 GiB + checkpoints (estado completo ~8,6 GB cada 100 pasos)
bundle_dir                  = "../../b3_4_qwen4_9b_surgery/train"
# La imagen (digest fijado en variables.tf) y los kernels (flash-linear-attention==0.6.1) ya corrieron en una H100 de Scaleway en b3_5.
train_command               = "bash run_heal.sh"
