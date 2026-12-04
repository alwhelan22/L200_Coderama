variable "project_id" {
  description = "Google Cloud project ID for deploying ClusterGuard."
  type        = string
}

variable "region" {
  description = "Google Cloud region for Cloud Run, Vertex AI, and Artifact Registry."
  type        = string
  default     = "us-central1"
}

variable "service_name" {
  description = "Base name for ClusterGuard Cloud resources."
  type        = string
  default     = "clusterguard"
}

variable "container_image" {
  description = "Container image URI pushed to Artifact Registry for the ClusterGuard runtime."
  type        = string
  default     = "us-central1-docker.pkg.dev/PROJECT_ID/clusterguard/clusterguard:latest"
}

variable "enable_cloud_dlp" {
  description = "Enable Google Cloud DLP API for PII redaction in logs and memory pipelines."
  type        = bool
  default     = true
}

variable "enable_cloud_trace" {
  description = "Enable OpenTelemetry span export to Google Cloud Trace."
  type        = bool
  default     = true
}

variable "min_instances" {
  description = "Minimum Cloud Run instances."
  type        = number
  default     = 0
}

variable "max_instances" {
  description = "Maximum Cloud Run instances."
  type        = number
  default     = 4
}
