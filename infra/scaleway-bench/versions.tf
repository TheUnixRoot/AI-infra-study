# Scaleway L4 benchmarking micro-runs with hard budget cap and auto-termination.
# Credentials (SCW_ACCESS_KEY, SCW_SECRET_KEY, SCW_DEFAULT_ORGANIZATION_ID) come from env; never committed.
terraform {
  required_version = ">= 1.6"
  required_providers {
    scaleway = { source = "scaleway/scaleway", version = "~> 2.44" }
    archive  = { source = "hashicorp/archive", version = "~> 2.4" }
    random   = { source = "hashicorp/random", version = "~> 3.6" }
    time     = { source = "hashicorp/time", version = "~> 0.12" }
  }
}

provider "scaleway" {
  zone   = var.zone
  region = var.region
}
