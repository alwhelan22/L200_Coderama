locals {
  required_apis = toset([
    "aiplatform.googleapis.com",
    "artifactregistry.googleapis.com",
    "cloudtrace.googleapis.com",
    "dlp.googleapis.com",
    "logging.googleapis.com",
    "run.googleapis.com",
    "secretmanager.googleapis.com",
  ])

  agent_sa_roles = toset([
    "roles/aiplatform.user",
    "roles/cloudtrace.agent",
    "roles/dlp.user",
    "roles/logging.logWriter",
    "roles/secretmanager.secretAccessor",
  ])
}

resource "google_project_service" "apis" {
  for_each           = local.required_apis
  project            = var.project_id
  service            = each.value
  disable_on_destroy = false
}

resource "google_service_account" "agent_runtime" {
  account_id   = "${var.service_name}-agent"
  display_name = "ClusterGuard ADK Agent Runtime Service Account"
  description  = "Least-privilege identity for ClusterGuard Vertex AI, Secret Manager, DLP, and Cloud Trace."
}

resource "google_project_iam_member" "agent_sa_roles" {
  for_each = local.agent_sa_roles
  project  = var.project_id
  role     = each.value
  member   = "serviceAccount:${google_service_account.agent_runtime.email}"

  depends_on = [google_project_service.apis]
}

resource "google_artifact_registry_repository" "agent_images" {
  location      = var.region
  repository_id = var.service_name
  description   = "Container images for ClusterGuard ADK multi-agent runtime."
  format        = "DOCKER"

  depends_on = [google_project_service.apis]
}

# Secret container only; populate versions out-of-band via `gcloud secrets versions add`.
resource "google_secret_manager_secret" "gemini_api_key" {
  secret_id = "${var.service_name}-gemini-api-key"

  replication {
    auto {}
  }

  depends_on = [google_project_service.apis]
}

resource "google_storage_bucket" "agent_artifacts" {
  name                        = "${var.project_id}-${var.service_name}-artifacts"
  location                    = var.region
  uniform_bucket_level_access = true
  public_access_prevention    = "enforced"
  force_destroy               = false

  versioning {
    enabled = true
  }
}

resource "google_cloud_run_v2_service" "clusterguard_api" {
  name     = var.service_name
  location = var.region
  ingress  = "INGRESS_TRAFFIC_INTERNAL_LOAD_BALANCER"

  template {
    service_account = google_service_account.agent_runtime.email

    scaling {
      min_instance_count = var.min_instances
      max_instance_count = var.max_instances
    }

    containers {
      image = var.container_image

      env {
        name  = "GOOGLE_GENAI_USE_VERTEXAI"
        value = "TRUE"
      }
      env {
        name  = "GOOGLE_CLOUD_PROJECT"
        value = var.project_id
      }
      env {
        name  = "GOOGLE_CLOUD_LOCATION"
        value = var.region
      }
      env {
        name  = "CLUSTERGUARD_USE_SECRET_MANAGER"
        value = "true"
      }
      env {
        name  = "CLUSTERGUARD_API_KEY_SECRET_NAME"
        value = google_secret_manager_secret.gemini_api_key.secret_id
      }
      env {
        name  = "CLUSTERGUARD_ENABLE_CLOUD_DLP"
        value = tostring(var.enable_cloud_dlp)
      }
      env {
        name  = "CLUSTERGUARD_ENABLE_CLOUD_TRACE"
        value = tostring(var.enable_cloud_trace)
      }
    }
  }

  depends_on = [
    google_project_service.apis,
    google_project_iam_member.agent_sa_roles,
  ]
}
