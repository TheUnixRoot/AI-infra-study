# Mini-tanda de diagnostico H100 (<= 15-20 min, peor caso <= 1,50 EUR): compara el 26B-A4B oficial (`AutoModelForCausalLM.from_pretrained`) vs `moe_common.load_text_causal_lm`
# y compara capa a capa `grouped_mm` vs `eager` vs `batched_mm` en bf16 + `generate` de prueba. NO entrena ni toca los podados/cache del bucket.
# model_family = moe_gemma4
# model_size = 26b
# keep_bucket = true
tanda                       = "moegemma4"
instance_type               = "H100-1-80G"
eur_per_hour                = { "L4-1-24G" = 0.7875, "L40S-1-48G" = 1.4699, "H100-1-80G" = 2.8665 }
billing_granularity_minutes = 1
max_minutes                 = 20
boot_overhead_minutes       = 10
max_eur                     = 1.5
disk_gb                     = 100
bundle_dir                  = "./bundle_moe_gemma4"
train_command               = "PHASE=diag bash run_moe_diag.sh"
