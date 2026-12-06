# Una tanda = un proyecto dedicado + un bucket + una clave IAM acotada + UNA instancia GPU que se borra sola.
# `terraform destroy` (run.ps1 -Destroy) elimina todo, volumenes huerfanos incluidos: 0 EUR/h entre tandas.
# Una GPU parada TAMBIEN factura en Scaleway: el final de la instancia es siempre un DELETE por API.

locals {
  rate = lookup(var.eur_per_hour, var.instance_type, -1)
  # Peor caso con facturacion por MINUTO (billing_granularity_minutes = 1): tarifa x (max_minutes + arranque) / 60.
  # Evidencia: la corrida H100 de b3_5_bonsai_lora_agents cobro 1,27 EUR por ~27 min (2,73 EUR/h x 28 min / 60 = 1,27), no una hora.
  # Con billing_granularity_minutes = 60 se recupera el calculo antiguo por horas completas. VERIFICA en la consola antes del primer -Up.
  billed_minutes = ceil((var.max_minutes + var.boot_overhead_minutes) / var.billing_granularity_minutes) * var.billing_granularity_minutes
  worst_case_eur = local.rate * local.billed_minutes / 60
  resume_name    = var.resume_checkpoint == "" ? "" : basename(var.resume_checkpoint)
}

resource "random_id" "suffix" { byte_length = 4 }

resource "scaleway_account_project" "train" {
  name = "aiinfra-${var.tanda}-${random_id.suffix.hex}"
}

resource "scaleway_object_bucket" "train" {
  name          = "aiinfra-${var.tanda}-${random_id.suffix.hex}"
  project_id    = scaleway_account_project.train.id
  region        = var.region
  force_destroy = true
}

data "archive_file" "bundle" {
  type        = "zip"
  source_dir  = abspath(var.bundle_dir)
  output_path = "${path.module}/.build/bundle.zip"
  excludes    = ["**/__pycache__", "**/*.pyc", "**/.venv", "**/*.gguf", "**/*.safetensors", "**/*.pt"]
}

resource "scaleway_object" "bundle" {
  bucket     = scaleway_object_bucket.train.name
  project_id = scaleway_account_project.train.id
  region     = var.region
  key        = "input/bundle.zip"
  file       = data.archive_file.bundle.output_path
  hash       = data.archive_file.bundle.output_md5
}

resource "scaleway_object" "input" {
  for_each   = var.input_files
  bucket     = scaleway_object_bucket.train.name
  project_id = scaleway_account_project.train.id
  region     = var.region
  key        = "input/files/${each.key}"
  file       = each.value
  hash       = filemd5(each.value)
}

resource "scaleway_object" "resume" {
  count      = var.resume_checkpoint == "" ? 0 : 1
  bucket     = scaleway_object_bucket.train.name
  project_id = scaleway_account_project.train.id
  region     = var.region
  key        = "input/resume/${local.resume_name}"
  file       = var.resume_checkpoint
  hash       = filemd5(var.resume_checkpoint)
}

# Identidad de la instancia: lee entradas, escribe salidas, se borra a si misma, solo dentro del proyecto de la tanda.
resource "scaleway_iam_application" "train" {
  name = "aiinfra-${var.tanda}-${random_id.suffix.hex}"
}

resource "scaleway_iam_policy" "train" {
  name           = "aiinfra-${var.tanda}-${random_id.suffix.hex}"
  application_id = scaleway_iam_application.train.id
  rule {
    project_ids          = [scaleway_account_project.train.id]
    permission_set_names = ["InstancesFullAccess", "ObjectStorageObjectsRead", "ObjectStorageObjectsWrite", "ObjectStorageBucketsRead"]
  }
}

resource "scaleway_iam_api_key" "train" {
  application_id     = scaleway_iam_application.train.id
  default_project_id = scaleway_account_project.train.id
  description        = "tanda ${var.tanda} (se borra con terraform destroy)"
}

resource "scaleway_instance_ip" "train" {
  project_id = scaleway_account_project.train.id
}

# Sin entrada: ni SSH. El log y los checkpoints salen por el bucket.
resource "scaleway_instance_security_group" "train" {
  project_id              = scaleway_account_project.train.id
  name                    = "train-no-inbound"
  inbound_default_policy  = "drop"
  outbound_default_policy = "accept"
}

resource "scaleway_instance_server" "train" {
  project_id        = scaleway_account_project.train.id
  name              = "train-${var.tanda}"
  type              = var.instance_type
  image             = var.image
  ip_id             = scaleway_instance_ip.train.id
  security_group_id = scaleway_instance_security_group.train.id
  tags              = ["train", var.tanda]

  root_volume {
    size_in_gb            = var.disk_gb
    volume_type           = "sbs_volume" # la imagen GPU OS es de bloque (Marketplace: instance_sbs)
    delete_on_termination = true
  }

  user_data = {
    cloud-init = replace(templatefile("${path.module}/user_data.sh.tftpl", {
      bucket          = scaleway_object_bucket.train.name
      region          = var.region
      zone            = var.zone
      access_key      = scaleway_iam_api_key.train.access_key
      secret_key      = scaleway_iam_api_key.train.secret_key
      max_minutes     = var.max_minutes
      tanda           = var.tanda
      container_image = var.container_image
      train_command   = var.train_command
      hf_token        = var.hf_token
      resume_name     = local.resume_name
      upload_interval = var.upload_interval_seconds
    }), "\r\n", "\n") # bash en Linux: nunca CRLF
  }

  lifecycle {
    precondition {
      condition     = local.rate > 0
      error_message = "instance_type no esta en eur_per_hour: anade su tarifa para poder calcular el tope de gasto."
    }
    precondition {
      condition     = local.worst_case_eur <= var.max_eur
      error_message = "Peor caso ${local.worst_case_eur} EUR (${local.billed_minutes} min facturados x ${local.rate} EUR/h) > max_eur=${var.max_eur}. Baja max_minutes o sube max_eur de forma consciente."
    }
  }

  depends_on = [scaleway_object.bundle, scaleway_object.input, scaleway_object.resume, scaleway_iam_policy.train]
}
