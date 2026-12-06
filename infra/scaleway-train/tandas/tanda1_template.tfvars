# Tanda 1 (piloto real, tope ~3-5 EUR). PLANTILLA: no se puede aplicar hasta que exista train/qat_kl_recover.py
# y se haya elegido el SKU con los datos de la Tanda 0. Copia este fichero a tanda1.tfvars y rellena.
tanda         = "tanda1"
instance_type = "L4-1-24G"   # decidir con tflops_bf16 y mem_bandwidth_gbs medidos
max_minutes   = 90           # tope duro de tiempo
max_eur       = 5            # tope duro de gasto (peor caso con horas facturadas)
bundle_dir    = "../../train" # carpeta con qat_kl_recover.py, requirements.txt, etc.
# train_command se ejecuta DENTRO del contenedor con cwd = bundle; $OUT_DIR, $TANDA, $RESUME_FROM, $HF_HOME disponibles.
# Patron "una instancia": smoke de ~5 min y, si pasa (set -e corta el encadenado), entrenamiento real en la misma sesion.
train_command = <<-CMD
  pip install --no-cache-dir -r requirements.txt
  python probe_gpu.py
  python qat_kl_recover.py --smoke-steps 50 --out-dir "$OUT_DIR/smoke"
  python qat_kl_recover.py --tanda "$TANDA" --out-dir "$OUT_DIR" --max-minutes "$MAX_MINUTES"
CMD
# Tanda 2+: resume_checkpoint = "D:/ruta/al/checkpoint.pt"   # se sube como input/resume/ y llega en $RESUME_FROM
