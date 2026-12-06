# Micro-tandas de entrenamiento en Scaleway (patrón de b2bmodels/infra/realtime/bench-scaleway).
# Una instancia GPU por tanda: arranca, entrena, sube checkpoints a Object Storage y se BORRA sola.
# Las credenciales (SCW_ACCESS_KEY, SCW_SECRET_KEY, SCW_DEFAULT_ORGANIZATION_ID) vienen del entorno; nunca van al repo.
terraform {
  required_version = ">= 1.6"
  required_providers {
    scaleway = { source = "scaleway/scaleway", version = "~> 2.44" }
    archive  = { source = "hashicorp/archive", version = "~> 2.4" }
    random   = { source = "hashicorp/random", version = "~> 3.6" }
  }
}

provider "scaleway" {
  zone   = var.zone
  region = var.region
}
