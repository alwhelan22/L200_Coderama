output "service_account_email" {
  description = "Least-privilege runtime service account for ClusterGuard."
  value       = google_service_account.agent_runtime.email
}

output "artifact_registry_repository" {
  description = "Artifact Registry Docker repository ID."
  value       = google_artifact_registry_repository.agent_images.name
}

output "secret_manager_secret_id" {
  description = "Secret Manager resource name for runtime API keys."
  value       = google_secret_manager_secret.gemini_api_key.secret_id
}

output "artifacts_bucket_name" {
  description = "Private GCS bucket for eval datasets and runbook artifacts."
  value       = google_storage_bucket.agent_artifacts.name
}

output "cloud_run_service_uri" {
  description = "Cloud Run v2 endpoint URI for the deployed ClusterGuard ADK server."
  value       = google_cloud_run_v2_service.clusterguard_api.uri
}
