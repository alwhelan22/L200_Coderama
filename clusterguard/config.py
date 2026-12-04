"""Centralized configuration, strategic model routing, and secure secret loading.

Secrets are never hardcoded. When running on Google Cloud with
``CLUSTERGUARD_USE_SECRET_MANAGER=true``, API keys and credentials are fetched
from Google Cloud Secret Manager. Local development falls back cleanly to
environment variables.
"""

from __future__ import annotations

from functools import lru_cache
import logging
import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class ModelRoutingConfig(BaseModel):
    """Maps agent roles to cost- and capability-appropriate Gemini models.

    - Fast tasks (intake, telemetry retrieval, RAG lookup, compaction, execution):
      ``gemini-2.5-flash``
    - Deep reasoning tasks (root-cause MFU diagnosis, FinOps optimization planning,
      policy self-evaluation): ``gemini-2.5-pro``
    """

    fast_model: str = Field(
        default_factory=lambda: os.getenv("CLUSTERGUARD_FAST_MODEL", "gemini-2.5-flash"),
        description="Low-latency model for routing, telemetry lookups, and summarization.",
    )
    reasoning_model: str = Field(
        default_factory=lambda: os.getenv("CLUSTERGUARD_REASONING_MODEL", "gemini-2.5-pro"),
        description="High-reasoning model for MFU root-cause analysis and policy self-evaluation.",
    )

    def select_model(
        self,
        task_complexity: Literal["fast", "reasoning"],
    ) -> str:
        """Selects the appropriate Gemini model based on task complexity."""
        if task_complexity == "reasoning":
            return self.reasoning_model
        return self.fast_model


class SecretManagerLoader:
    """Loads runtime secrets securely from Google Cloud Secret Manager with env fallback.

    Never logs secret values and never falls back to hardcoded defaults.
    """

    def __init__(
        self,
        project_id: str | None = None,
        use_secret_manager: bool = False,
    ) -> None:
        self.project_id = project_id
        self.use_secret_manager = use_secret_manager

    def get_secret(
        self,
        secret_name: str,
        env_var: str,
        version: str = "latest",
    ) -> str | None:
        """Retrieves a secret from Secret Manager if enabled, else from environment.

        Args:
            secret_name: Secret Manager secret ID (e.g., ``clusterguard-gemini-api-key``).
            env_var: Fallback environment variable name for local development.
            version: Secret version identifier (defaults to ``latest``).

        Returns:
            The secret string if available, or ``None`` if unset.
        """
        if self.use_secret_manager and self.project_id:
            try:
                from google.cloud import secretmanager  # type: ignore[import-untyped]

                client = secretmanager.SecretManagerServiceClient()
                resource_name = (
                    f"projects/{self.project_id}/secrets/{secret_name}/versions/{version}"
                )
                response = client.access_secret_version(request={"name": resource_name})
                return response.payload.data.decode("utf-8").strip()
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Secret Manager lookup failed for '%s'; falling back to env var '%s': %s",
                    secret_name,
                    env_var,
                    type(exc).__name__,
                )

        value = os.getenv(env_var)
        return value.strip() if value else None


class ClusterGuardSettings(BaseModel):
    """Runtime settings for the ClusterGuard application."""

    app_name: str = Field(default="clusterguard")
    gcp_project_id: str | None = Field(
        default_factory=lambda: os.getenv("GOOGLE_CLOUD_PROJECT") or None
    )
    gcp_location: str = Field(
        default_factory=lambda: os.getenv("GOOGLE_CLOUD_LOCATION", "us-central1")
    )
    use_vertex_ai: bool = Field(
        default_factory=lambda: os.getenv("GOOGLE_GENAI_USE_VERTEXAI", "FALSE").upper() == "TRUE"
    )
    use_secret_manager: bool = Field(
        default_factory=lambda: os.getenv("CLUSTERGUARD_USE_SECRET_MANAGER", "false").lower()
        == "true"
    )
    api_key_secret_name: str = Field(
        default_factory=lambda: os.getenv(
            "CLUSTERGUARD_API_KEY_SECRET_NAME", "clusterguard-gemini-api-key"
        )
    )
    session_db_url: str = Field(
        default_factory=lambda: os.getenv(
            "CLUSTERGUARD_SESSION_DB_URL",
            "sqlite+aiosqlite:///./.clusterguard_data/sessions.db",
        )
    )
    runbook_db_path: Path = Field(
        default_factory=lambda: Path(
            os.getenv("CLUSTERGUARD_RUNBOOK_DB_PATH", "./.clusterguard_data/runbooks.db")
        )
    )
    memory_db_path: Path = Field(
        default_factory=lambda: Path(
            os.getenv("CLUSTERGUARD_MEMORY_DB_PATH", "./.clusterguard_data/memory_bank.db")
        )
    )
    vertex_agent_engine_id: str | None = Field(
        default_factory=lambda: os.getenv("VERTEX_AGENT_ENGINE_ID") or None
    )
    log_level: str = Field(default_factory=lambda: os.getenv("CLUSTERGUARD_LOG_LEVEL", "INFO"))
    enable_cloud_trace: bool = Field(
        default_factory=lambda: os.getenv("CLUSTERGUARD_ENABLE_CLOUD_TRACE", "false").lower()
        == "true"
    )
    enable_cloud_dlp: bool = Field(
        default_factory=lambda: os.getenv("CLUSTERGUARD_ENABLE_CLOUD_DLP", "false").lower()
        == "true"
    )
    hitl_cost_threshold_usd: float = Field(
        default_factory=lambda: float(
            os.getenv("CLUSTERGUARD_HITL_COST_THRESHOLD_USD", "500.0")
        )
    )
    max_autonomous_node_delta: int = Field(
        default_factory=lambda: int(os.getenv("CLUSTERGUARD_MAX_AUTONOMOUS_NODE_DELTA", "4"))
    )
    compaction_interval: int = Field(default=4, gt=0)
    compaction_overlap_size: int = Field(default=1, ge=0)
    compaction_token_threshold: int = Field(default=6000, gt=0)
    compaction_event_retention_size: int = Field(default=4, ge=0)
    models: ModelRoutingConfig = Field(default_factory=ModelRoutingConfig)

    def ensure_local_data_dirs(self) -> None:
        """Creates parent directories for local SQLite databases if needed."""
        self.runbook_db_path.parent.mkdir(parents=True, exist_ok=True)
        self.memory_db_path.parent.mkdir(parents=True, exist_ok=True)
        if self.session_db_url.startswith("sqlite"):
            Path("./.clusterguard_data").mkdir(parents=True, exist_ok=True)

    def bootstrap_runtime_secrets(self) -> None:
        """Injects API keys from Secret Manager into runtime env if not using Vertex AI."""
        if self.use_vertex_ai:
            return
        loader = SecretManagerLoader(
            project_id=self.gcp_project_id,
            use_secret_manager=self.use_secret_manager,
        )
        api_key = loader.get_secret(
            secret_name=self.api_key_secret_name,
            env_var="GOOGLE_API_KEY",
        )
        if api_key and not os.getenv("GOOGLE_API_KEY"):
            os.environ["GOOGLE_API_KEY"] = api_key


@lru_cache(maxsize=1)
def get_settings() -> ClusterGuardSettings:
    """Returns cached application settings."""
    settings = ClusterGuardSettings()
    settings.ensure_local_data_dirs()
    return settings
