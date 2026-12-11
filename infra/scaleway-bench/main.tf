locals {
  rate           = lookup(var.eur_per_hour, var.instance_type, -1)
  billed_minutes = ceil((var.max_minutes + var.boot_overhead_minutes) / var.billing_granularity_minutes) * var.billing_granularity_minutes
  worst_case_eur = local.rate * local.billed_minutes / 60
}

resource "random_id" "suffix" {
  byte_length = 4
}

resource "scaleway_account_project" "bench" {
  name = "aiinfra-q4bench-${var.tanda}-${random_id.suffix.hex}"
}

# Cross-region IAM propagation buffer (creating a project in fr-par and polling servers in pl-waw-2 within <60s can hit 403).
resource "time_sleep" "iam_propagation" {
  depends_on      = [scaleway_account_project.bench]
  create_duration = "75s"
}

resource "scaleway_object_bucket" "bench" {
  name          = "aiinfra-q4bench-${replace(var.tanda, "_", "-")}-${random_id.suffix.hex}"
  project_id    = scaleway_account_project.bench.id
  region        = var.region
  force_destroy = true
}

data "archive_file" "bundle" {
  type        = "zip"
  source_dir  = abspath(var.bundle_dir)
  output_path = "${path.module}/.build/bench_bundle.zip"
  excludes    = ["**/.venv/**", "**/__pycache__/**", "**/*.pyc", "**/results/**", "**/logs/**", "**/artifacts/**", "**/.cache/**", "**/.env"]
}

resource "scaleway_object" "bundle" {
  bucket     = scaleway_object_bucket.bench.name
  project_id = scaleway_account_project.bench.id
  region     = var.region
  key        = "input/bench_bundle.zip"
  file       = data.archive_file.bundle.output_path
  hash       = data.archive_file.bundle.output_md5
}

resource "scaleway_iam_application" "bench" {
  name = "aiinfra-q4bench-${var.tanda}-${random_id.suffix.hex}"
}

resource "scaleway_iam_policy" "bench" {
  name           = "aiinfra-q4bench-${var.tanda}-${random_id.suffix.hex}"
  application_id = scaleway_iam_application.bench.id
  rule {
    project_ids          = [scaleway_account_project.bench.id]
    permission_set_names = ["InstancesFullAccess", "ObjectStorageObjectsRead", "ObjectStorageObjectsWrite", "ObjectStorageBucketsRead"]
  }
}

resource "scaleway_iam_api_key" "bench" {
  application_id     = scaleway_iam_application.bench.id
  default_project_id = scaleway_account_project.bench.id
  description        = "qwen4 bench ${var.tanda} (destroyed with terraform destroy)"
}

resource "scaleway_instance_ip" "bench" {
  project_id = scaleway_account_project.bench.id
}

resource "scaleway_instance_security_group" "bench" {
  project_id              = scaleway_account_project.bench.id
  name                    = "q4bench-no-inbound"
  inbound_default_policy  = "drop"
  outbound_default_policy = "accept"
}

resource "scaleway_instance_server" "bench" {
  project_id        = scaleway_account_project.bench.id
  name              = "q4bench-${var.tanda}"
  type              = var.instance_type
  image             = var.image
  ip_id             = scaleway_instance_ip.bench.id
  security_group_id = scaleway_instance_security_group.bench.id
  tags              = ["q4bench", var.tanda]

  root_volume {
    size_in_gb            = var.disk_gb
    volume_type           = "sbs_volume"
    delete_on_termination = true
  }

  user_data = {
    cloud-init = replace(templatefile("${path.module}/user_data.sh.tftpl", {
      bucket          = scaleway_object_bucket.bench.name
      region          = var.region
      zone            = var.zone
      access_key      = scaleway_iam_api_key.bench.access_key
      secret_key      = scaleway_iam_api_key.bench.secret_key
      project_id      = scaleway_account_project.bench.id
      max_minutes     = var.max_minutes
      tanda           = var.tanda
      container_image = var.container_image
      bench_args      = var.bench_args
      hf_token        = var.hf_token
      upload_interval = var.upload_interval_seconds
    }), "\r\n", "\n")
  }

  lifecycle {
    precondition {
      condition     = local.rate > 0
      error_message = "instance_type must exist in eur_per_hour."
    }
    precondition {
      condition     = local.worst_case_eur <= var.max_eur
      error_message = "Worst case ${local.worst_case_eur} EUR (${local.billed_minutes} min x ${local.rate} EUR/h) exceeds max_eur=${var.max_eur}."
    }
  }

  depends_on = [scaleway_object.bundle, scaleway_iam_policy.bench, time_sleep.iam_propagation]
}
