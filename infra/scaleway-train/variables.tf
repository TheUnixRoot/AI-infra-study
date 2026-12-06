variable "zone" {
  description = "Zona de la GPU. fr-par-2 / fr-par-1 / pl-waw-2 (verifica stock y cuota con preflight.ps1)."
  type        = string
  default     = "fr-par-2"
}

variable "region" {
  type    = string
  default = "fr-par"
}

variable "instance_type" {
  description = "L4-1-24G | L40S-1-48G | H100-1-80G (debe existir en eur_per_hour)."
  type        = string
  default     = "L4-1-24G"
}

variable "eur_per_hour" {
  description = "Tarifas de REFERENCIA (EUR/h, sin IVA) para el tope de gasto. Verifica en la consola de Scaleway antes de aplicar."
  type        = map(number)
  default = {
    "L4-1-24G"   = 0.79
    "L40S-1-48G" = 1.47
    "H100-1-80G" = 2.73
  }
}

variable "max_eur" {
  description = "Tope duro de gasto de esta tanda. terraform rechaza el apply si el peor caso lo supera."
  type        = number
  default     = 2
}

variable "max_minutes" {
  description = "Parada dura: la instancia se borra sola a los N minutos, haya terminado o no."
  type        = number
  default     = 30
  validation {
    condition     = var.max_minutes >= 5 && var.max_minutes <= 240
    error_message = "max_minutes debe estar entre 5 y 240."
  }
}

variable "boot_overhead_minutes" {
  description = "Margen de arranque/pull de imagen que cuenta para el peor caso de facturacion."
  type        = number
  default     = 10
}

variable "tanda" {
  description = "Nombre de la tanda (prefijo de recursos y de la carpeta out/<tanda>/ en el bucket)."
  type        = string
  default     = "tanda0"
}

variable "image" {
  description = "Etiqueta Marketplace de la imagen GPU OS (driver NVIDIA + Docker + container toolkit). Si plan falla: scw marketplace image list | grep gpu"
  type        = string
  default     = "ubuntu_jammy_gpu_os_12"
}

variable "disk_gb" {
  description = "Volumen raiz. Cabe imagen PyTorch (~8 GB), cachés HF, profesor F16 y checkpoints."
  type        = number
  default     = 150
}

variable "container_image" {
  description = "Imagen donde corre el entrenamiento. VERIFICA el tag vigente (cambia rapido) antes de aplicar."
  type        = string
  default     = "pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime"
}

variable "train_command" {
  description = "Comando bash que se ejecuta dentro del contenedor, con cwd = bundle. Por defecto: sonda de GPU (Tanda 0)."
  type        = string
  default     = "python probe_gpu.py"
}

variable "bundle_dir" {
  description = "Carpeta local que se sube como bundle.zip y se extrae en /opt/train/bundle (codigo de entrenamiento)."
  type        = string
  default     = "./bundle"
}

variable "input_files" {
  description = "Ficheros PEQUENOS extra: clave bajo input/files/ -> ruta local. Los modelos grandes se descargan desde HF dentro de la instancia."
  type        = map(string)
  default     = {}
}

variable "resume_checkpoint" {
  description = "Ruta local de un checkpoint para --resume-from (Tanda 2+). Se expone al contenedor como $RESUME_FROM."
  type        = string
  default     = ""
}

variable "hf_token" {
  description = "OPCIONAL. Queda en user_data y en el state local: dejalo vacio si el streaming anonimo basta."
  type        = string
  default     = ""
  sensitive   = true
}

variable "upload_interval_seconds" {
  description = "Cada cuanto se sincronizan out/ y el log al bucket (si algo falla, los checkpoints ya estan fuera)."
  type        = number
  default     = 300
}
