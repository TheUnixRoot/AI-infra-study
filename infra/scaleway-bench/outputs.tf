output "bucket" {
  value = scaleway_object_bucket.bench.name
}

output "project_id" {
  value = scaleway_account_project.bench.id
}

output "server_id" {
  value = scaleway_instance_server.bench.id
}

output "worst_case_eur" {
  description = "Worst-case spend in EUR based on reference catalog rate and billing granularity."
  value       = local.worst_case_eur
}

output "status" {
  value = "Instance self-terminates on completion or at ${var.max_minutes} min. Check with run.ps1 -Status, then -Fetch and -Destroy."
}
