# Sonda de GPU (sin entrenar), SOLO para un SKU ya elegido. NO se lanzan 3 sondas (L4/L40S/H100) por separado si rige el
# minimo de 60 min: ver README ("Decision de patron"). Se usa como primer paso del smoke encadenado con el entrenamiento.
#   run.ps1 -Preflight
#   run.ps1 -Up -Tanda tanda0_probe -Type L4-1-24G      # luego -Status, -Fetch, -Destroy
# Facturacion: con minimo de 60 min (nota de b2bmodels) cada sonda cuesta ~1 hora de tarifa, NO ~5 minutos. Verifica la
# facturacion vigente de Scaleway antes de aplicar nada.
tanda         = "tanda0"
max_minutes   = 20
max_eur       = 3.5 # H100 (2.73 x 1 h facturada) cabe; L4 y L40S sobran
train_command = "python probe_gpu.py"
