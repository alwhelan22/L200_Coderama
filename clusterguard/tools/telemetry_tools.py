"""Synthetic GPU cluster telemetry and idle training job inspection tools.

Every tool validates inputs against strict Pydantic v2 schemas and returns
structured, guided error payloads instead of raising unhandled exceptions.
"""

from __future__ import annotations

from typing import Any

from pydantic import ValidationError

from clusterguard.data.synthetic_fixtures import CLUSTER_STORE
from clusterguard.schemas import (
    ClusterTelemetryReport,
    FetchClusterTelemetryInput,
    ListIdleJobsInput,
    ListIdleJobsOutput,
    ToolErrorResponse,
    TrainingJobSummary,
)


def fetch_cluster_gpu_telemetry(
    cluster_id: str,
    lookback_hours: int = 24,
) -> dict[str, Any]:
    """Fetches synthetic GPU utilization, MFU, bottleneck metrics, and cost telemetry.

    Use this tool when diagnosing why a training or inference cluster has low
    Model Flops Utilization (MFU), elevated dataloader stalls, heavy all-reduce
    communication overhead, or excessive hourly GPU spend.

    Args:
        cluster_id: Lowercase hyphenated identifier of the synthetic cluster
            (for example, ``"atlas-train-west"``, ``"nova-inference-east"``, or
            ``"orion-research-central"``).
        lookback_hours: Aggregation window in hours between 1 and 168
            (defaults to 24).

    Returns:
        A schema-validated dictionary containing cluster MFU, GPU utilization,
        HBM utilization, dataloader stall percentage, collective communication
        overhead, hourly burn rate, estimated daily waste, and active alerts;
        or a guided ``ToolErrorResponse`` dictionary with recovery instructions
        if validation fails or the cluster ID does not exist.
    """
    try:
        validated = FetchClusterTelemetryInput(
            cluster_id=cluster_id.strip().lower(),
            lookback_hours=lookback_hours,
        )
    except ValidationError as exc:
        return ToolErrorResponse(
            error_code="INVALID_TELEMETRY_ARGS",
            message=f"Invalid arguments for fetch_cluster_gpu_telemetry: {exc.errors()[0]['msg']}",
            recovery_hint=(
                "Provide a lowercase hyphenated cluster_id (e.g. 'atlas-train-west') and "
                "lookback_hours between 1 and 168, then retry."
            ),
            valid_options=sorted(CLUSTER_STORE.clusters.keys()),
        ).model_dump()

    cluster = CLUSTER_STORE.clusters.get(validated.cluster_id)
    if cluster is None:
        return ToolErrorResponse(
            error_code="CLUSTER_NOT_FOUND",
            message=f"Synthetic cluster '{validated.cluster_id}' does not exist.",
            recovery_hint=(
                "Retry fetch_cluster_gpu_telemetry with one of the cluster IDs listed in "
                "'valid_options', or ask the operator to confirm the cluster name."
            ),
            valid_options=sorted(CLUSTER_STORE.clusters.keys()),
        ).model_dump()

    hourly_burn = round(cluster["active_nodes"] * cluster["hourly_rate_per_node_usd"], 2)
    idle_fraction = max(0.0, (100.0 - cluster["avg_gpu_utilization_pct"]) / 100.0)
    daily_waste = round(hourly_burn * 24.0 * idle_fraction, 2)

    report = ClusterTelemetryReport(
        cluster_id=cluster["cluster_id"],
        environment=cluster["environment"],
        region=cluster["region"],
        accelerator_type=cluster["accelerator_type"],
        active_nodes=cluster["active_nodes"],
        gpus_per_node=cluster["gpus_per_node"],
        lookback_hours=validated.lookback_hours,
        avg_gpu_utilization_pct=cluster["avg_gpu_utilization_pct"],
        avg_mfu_pct=cluster["avg_mfu_pct"],
        hbm_utilization_pct=cluster["hbm_utilization_pct"],
        dataloader_stall_pct=cluster["dataloader_stall_pct"],
        allreduce_comm_overhead_pct=cluster["allreduce_comm_overhead_pct"],
        hourly_burn_rate_usd=hourly_burn,
        estimated_daily_waste_usd=daily_waste,
        oncall_contact=cluster["oncall_contact"],
        active_alerts=list(cluster["active_alerts"]),
    )
    return report.model_dump()


def list_idle_training_jobs(
    cluster_id: str | None = None,
    max_gpu_utilization_pct: float = 15.0,
    min_idle_hours: float = 2.0,
) -> dict[str, Any]:
    """Lists active synthetic ML training jobs below a GPU utilization threshold.

    Use this tool during FinOps audits or incident triage to identify idle,
    stalled, or zombie training workloads that are burning accelerator budget.

    Args:
        cluster_id: Optional synthetic cluster ID filter. Leave ``None`` to scan
            across all synthetic clusters.
        max_gpu_utilization_pct: Upper bound on average GPU utilization (0 to 100,
            defaults to 15.0) to qualify a job as idle.
        min_idle_hours: Minimum consecutive idle hours (0 to 720, defaults to 2.0)
            before flagging a workload.

    Returns:
        A schema-validated dictionary listing matched jobs, total hourly waste,
        and SLA tiers (note: ``prod-critical`` jobs are protected by policy);
        or a guided ``ToolErrorResponse`` dictionary if parameters are invalid.
    """
    normalized_cluster = cluster_id.strip().lower() if cluster_id else None
    try:
        validated = ListIdleJobsInput(
            cluster_id=normalized_cluster,
            max_gpu_utilization_pct=max_gpu_utilization_pct,
            min_idle_hours=min_idle_hours,
        )
    except ValidationError as exc:
        return ToolErrorResponse(
            error_code="INVALID_IDLE_JOB_FILTER",
            message=f"Invalid filter parameters: {exc.errors()[0]['msg']}",
            recovery_hint=(
                "Ensure max_gpu_utilization_pct is within [0, 100] and min_idle_hours is "
                "within [0, 720], then retry list_idle_training_jobs."
            ),
            valid_options=sorted(CLUSTER_STORE.clusters.keys()),
        ).model_dump()

    if validated.cluster_id and validated.cluster_id not in CLUSTER_STORE.clusters:
        return ToolErrorResponse(
            error_code="CLUSTER_NOT_FOUND",
            message=f"Cannot filter idle jobs: cluster '{validated.cluster_id}' was not found.",
            recovery_hint=(
                "Retry list_idle_training_jobs using one of the valid cluster IDs in "
                "'valid_options', or omit cluster_id to scan all clusters."
            ),
            valid_options=sorted(CLUSTER_STORE.clusters.keys()),
        ).model_dump()

    matched: list[TrainingJobSummary] = []
    for job_id, job in CLUSTER_STORE.jobs.items():
        if job_id in CLUSTER_STORE.terminated_jobs:
            continue
        if validated.cluster_id and job["cluster_id"] != validated.cluster_id:
            continue
        if (
            job["avg_gpu_utilization_pct"] <= validated.max_gpu_utilization_pct
            and job["idle_hours"] >= validated.min_idle_hours
        ):
            matched.append(TrainingJobSummary(**job))

    total_hourly_waste = round(sum(job.hourly_cost_usd for job in matched), 2)
    output = ListIdleJobsOutput(
        matched_count=len(matched),
        total_hourly_waste_usd=total_hourly_waste,
        jobs=matched,
    )
    return output.model_dump()
