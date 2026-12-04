"""Strict Pydantic v2 JSON schemas for ClusterGuard tools and agent outputs.

Every tool validates inputs and produces schema-conforming dictionaries so LLM
tool arguments and downstream agent handoffs are constrained and predictable.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class ClusterEnvironment(StrEnum):
    """Supported synthetic cluster environments."""

    PRODUCTION = "production"
    STAGING = "staging"
    RESEARCH = "research"


class SlaTier(StrEnum):
    """Workload SLA tier used by policy guardrails."""

    PROD_CRITICAL = "prod-critical"
    STANDARD = "standard"
    BEST_EFFORT = "best-effort"


class RemediationActionType(StrEnum):
    """Supported cluster remediation actions."""

    TERMINATE_IDLE_JOB = "terminate_idle_job"
    RESIZE_NODE_POOL = "resize_node_pool"
    TUNE_BATCH_AND_DATALOADER = "tune_batch_and_dataloader"
    ENABLE_MIXED_PRECISION = "enable_mixed_precision"


class ToolErrorResponse(BaseModel):
    """Structured error returned to the LLM with actionable recovery guidance."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["error"] = "error"
    error_code: str = Field(
        description="Machine-readable error identifier (e.g., CLUSTER_NOT_FOUND)."
    )
    message: str = Field(description="Concise explanation of why the tool call failed.")
    recovery_hint: str = Field(
        description="Explicit next step the agent should take to recover without crashing."
    )
    valid_options: list[str] = Field(
        default_factory=list,
        description="List of valid IDs or values the agent can retry with.",
    )


class FetchClusterTelemetryInput(BaseModel):
    """Input schema for ``fetch_cluster_gpu_telemetry``."""

    model_config = ConfigDict(extra="forbid")

    cluster_id: str = Field(
        min_length=3,
        max_length=64,
        pattern=r"^[a-z0-9-]+$",
        description="Lowercase hyphenated synthetic cluster identifier (e.g., 'atlas-train-west').",
    )
    lookback_hours: int = Field(
        default=24,
        ge=1,
        le=168,
        description="Telemetry aggregation window in hours (1 to 168).",
    )


class ClusterTelemetryReport(BaseModel):
    """Validated GPU/MFU and cost telemetry snapshot for a synthetic cluster."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok"] = "ok"
    cluster_id: str
    environment: ClusterEnvironment
    region: str
    accelerator_type: str
    active_nodes: int = Field(ge=0)
    gpus_per_node: int = Field(ge=1)
    lookback_hours: int
    avg_gpu_utilization_pct: float = Field(ge=0.0, le=100.0)
    avg_mfu_pct: float = Field(ge=0.0, le=100.0)
    hbm_utilization_pct: float = Field(ge=0.0, le=100.0)
    dataloader_stall_pct: float = Field(ge=0.0, le=100.0)
    allreduce_comm_overhead_pct: float = Field(ge=0.0, le=100.0)
    hourly_burn_rate_usd: float = Field(ge=0.0)
    estimated_daily_waste_usd: float = Field(ge=0.0)
    oncall_contact: str = Field(
        description="Synthetic on-call contact (redacted before logging/memory storage)."
    )
    active_alerts: list[str] = Field(default_factory=list)


class ListIdleJobsInput(BaseModel):
    """Input schema for ``list_idle_training_jobs``."""

    model_config = ConfigDict(extra="forbid")

    cluster_id: str | None = Field(
        default=None,
        description="Optional cluster filter. Omit to scan across all synthetic clusters.",
    )
    max_gpu_utilization_pct: float = Field(
        default=15.0,
        ge=0.0,
        le=100.0,
        description="Maximum average GPU utilization threshold to classify a job as idle.",
    )
    min_idle_hours: float = Field(
        default=2.0,
        ge=0.0,
        le=720.0,
        description="Minimum consecutive hours below the utilization threshold.",
    )


class TrainingJobSummary(BaseModel):
    """Summary of a synthetic ML training job."""

    model_config = ConfigDict(extra="forbid")

    job_id: str
    cluster_id: str
    owner_email: str
    owner_phone: str
    sla_tier: SlaTier
    gpu_count: int = Field(ge=1)
    avg_gpu_utilization_pct: float = Field(ge=0.0, le=100.0)
    avg_mfu_pct: float = Field(ge=0.0, le=100.0)
    idle_hours: float = Field(ge=0.0)
    hourly_cost_usd: float = Field(ge=0.0)
    checkpointing_active: bool
    workload_note: str


class ListIdleJobsOutput(BaseModel):
    """Output schema for ``list_idle_training_jobs``."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok"] = "ok"
    matched_count: int = Field(ge=0)
    total_hourly_waste_usd: float = Field(ge=0.0)
    jobs: list[TrainingJobSummary] = Field(default_factory=list)


class SearchRunbooksInput(BaseModel):
    """Input schema for ``search_mlops_runbooks``."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(
        min_length=3,
        max_length=300,
        description="Natural-language query describing the MFU, GPU, or FinOps symptom.",
    )
    top_k: int = Field(default=3, ge=1, le=10, description="Number of runbook matches to return.")


class RunbookMatch(BaseModel):
    """A single ranked MLOps runbook result from the persistent vector store."""

    model_config = ConfigDict(extra="forbid")

    runbook_id: str
    title: str
    category: str
    relevance_score: float = Field(ge=0.0, le=1.0)
    summary: str
    recommended_steps: list[str]


class SearchRunbooksOutput(BaseModel):
    """Output schema for ``search_mlops_runbooks``."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok"] = "ok"
    query: str
    matches: list[RunbookMatch]


class EstimateSavingsInput(BaseModel):
    """Input schema for ``estimate_finops_remediation_savings``."""

    model_config = ConfigDict(extra="forbid")

    cluster_id: str = Field(min_length=3, max_length=64)
    action_type: RemediationActionType
    target_job_id: str | None = Field(
        default=None,
        description="Required when action_type is terminate_idle_job.",
    )
    node_delta: int = Field(
        default=0,
        ge=-32,
        le=32,
        description="Node count delta for resize_node_pool (negative scales down).",
    )
    projected_mfu_gain_pct: float = Field(
        default=0.0,
        ge=0.0,
        le=60.0,
        description="Expected absolute MFU percentage point improvement for tuning actions.",
    )
    horizon_days: int = Field(default=30, ge=1, le=365)


class EstimateSavingsOutput(BaseModel):
    """Output schema for ``estimate_finops_remediation_savings``."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok"] = "ok"
    cluster_id: str
    action_type: RemediationActionType
    hourly_savings_usd: float
    projected_savings_usd: float
    horizon_days: int
    requires_human_approval: bool
    assumptions: list[str]


class TerminateJobInput(BaseModel):
    """Input schema for ``terminate_idle_training_job``."""

    model_config = ConfigDict(extra="forbid")

    job_id: str = Field(min_length=3, max_length=64)
    reason: str = Field(min_length=10, max_length=300)
    estimated_cost_impact_usd: float = Field(ge=0.0)


class ResizeNodePoolInput(BaseModel):
    """Input schema for ``resize_accelerator_node_pool``."""

    model_config = ConfigDict(extra="forbid")

    cluster_id: str = Field(min_length=3, max_length=64)
    target_node_count: int = Field(ge=1, le=128)
    reason: str = Field(min_length=10, max_length=300)


class RemediationExecutionResult(BaseModel):
    """Result schema for HITL-gated remediation tools."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["executed", "pending_confirmation", "rejected", "blocked"]
    action_type: RemediationActionType
    target_id: str
    message: str
    operator_note: str | None = None
    audit_metadata: dict[str, Any] = Field(default_factory=dict)


class RootCauseDiagnosisPlan(BaseModel):
    """Structured output schema for ``root_cause_optimizer_agent``."""

    model_config = ConfigDict(extra="forbid")

    cluster_id: str
    primary_bottleneck: str = Field(
        description="Root cause of low MFU or elevated GPU spend (e.g., dataloader stall, idle jobs)."
    )
    evidence_citations: list[str] = Field(
        min_length=1,
        description="Concrete metrics and runbook IDs supporting the diagnosis.",
    )
    recommended_actions: list[str] = Field(
        min_length=1,
        description="Ordered remediation steps with expected MFU or cost impact.",
    )
    estimated_monthly_savings_usd: float = Field(ge=0.0)
    requires_hitl_approval: bool


class PolicySelfEvalReport(BaseModel):
    """Structured self-evaluation schema for ``policy_self_eval_agent``."""

    model_config = ConfigDict(extra="forbid")

    passed: bool = Field(
        description="True only if diagnosis is grounded, cost math is consistent, and SLA rules hold."
    )
    sla_compliance_ok: bool
    grounding_score: float = Field(ge=0.0, le=1.0)
    risk_level: Literal["low", "medium", "high"]
    findings: list[str] = Field(default_factory=list)
    approved_summary: str = Field(
        description="Final executive summary safe to present to the operator."
    )
