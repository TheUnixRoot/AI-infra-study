output "bucket" {
  value = scaleway_object_bucket.train.name
}

output "project_id" {
  value = scaleway_account_project.train.id
}

output "server_id" {
  value = scaleway_instance_server.train.id
}

output "worst_case_eur" {
  description = "Gasto maximo posible de esta tanda (horas facturadas x tarifa de referencia)."
  value       = local.worst_case_eur
}

output "status" {
  value = "La instancia se borra sola al terminar o a los ${var.max_minutes} min. Termina cuando el servidor ya no existe: run.ps1 -Status. Luego run.ps1 -Fetch y run.ps1 -Destroy (obligatorio: libera volumenes y proyecto)."
}
