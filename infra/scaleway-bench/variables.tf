variable "zone" {
  description = "Scaleway GPU zone (L4-1-24G is offered in fr-par-1 and pl-waw-2; H100-1-80G in fr-par-2 and pl-waw-2)."
  type        = string
  default     = "fr-par-1"
}

variable "region" {
  type    = string
  default = "fr-par"
}

variable "instance_type" {
  description = "L4-1-24G | L40S-1-48G | H100-1-80G (must exist in eur_per_hour)."
  type        = string
  default     = "L4-1-24G"
}

variable "eur_per_hour" {
  description = "Reference rates (EUR/h, ex-VAT) from Scaleway catalog (fr-par-2, 2026-12-06). Verify in Scaleway console before -Up."
  type        = map(number)
  default = {
    "L4-1-24G"   = 0.7875
    "L40S-1-48G" = 1.4699
    "H100-1-80G" = 2.8665
  }
}

variable "max_eur" {
  description = "Hard spend ceiling for this run (EUR). Budget wallet is 7 EUR total."
  type        = number
  default     = 4.0
}

variable "max_minutes" {
  description = "Hard instance lifetime in minutes (watchdog terminates instance)."
  type        = number
  default     = 240
  validation {
    condition     = var.max_minutes >= 10 && var.max_minutes <= 360
    error_message = "max_minutes must be between 10 and 360."
  }
}

variable "boot_overhead_minutes" {
  description = "Conservative margin for VM boot, image pull, pip install, and HF model download."
  type        = number
  default     = 10
}

variable "billing_granularity_minutes" {
  description = "1 = per-minute billing (verified on Scaleway GPU instances); 60 = hourly."
  type        = number
  default     = 1
  validation {
    condition     = var.billing_granularity_minutes >= 1 && var.billing_granularity_minutes <= 60
    error_message = "billing_granularity_minutes must be between 1 and 60."
  }
}

variable "tanda" {
  description = "Run identifier (prefix for Scaleway project, bucket, and S3 output folder)."
  type        = string
  default     = "qwen4_l4_smoke"
}

variable "image" {
  description = "Scaleway Marketplace GPU OS image label."
  type        = string
  default     = "ubuntu_jammy_gpu_os_12"
}

variable "disk_gb" {
  description = "Root block volume size in GB (PyTorch image ~8GB + Qwen4-9B ~17GB + HF datasets + results)."
  type        = number
  default     = 120
}

variable "container_image" {
  description = "Pinned PyTorch CUDA 12.6 runtime digest (verified on Scaleway GPU OS)."
  type        = string
  default     = "pytorch/pytorch@sha256:1262abc856a428933c0477b4be87079173a0b087b7691c47fcb396b7b5775c56"
}

variable "bundle_dir" {
  description = "Local benchmark suite folder packed into bundle.zip."
  type        = string
  default     = "../../b3_4_qwen4_9b_surgery/bench"
}

variable "bench_args" {
  description = "CLI arguments passed to run_benchmarks.py."
  type        = string
  default     = "--phase all --smoke-limit 20"
}

variable "hf_token" {
  description = "Optional HF token (leave empty for public models)."
  type        = string
  default     = ""
  sensitive   = true
}

variable "upload_interval_seconds" {
  description = "Periodic S3 backup interval for logs and partial results."
  type        = number
  default     = 180
}
