"""FinOps savings estimation and Human-in-the-Loop (HITL) remediation tools.

High-stakes mutating actions (terminating a training job or resizing an
accelerator node pool) enforce explicit human confirmation via ADK's
``tool_context.request_confirmation()`` hook before executing.
"""

from __future__ import annotations

from typing import Any

from google.adk.tools import ToolContext
from pydantic import ValidationError

from clusterguard.config import get_settings
from clusterguard.data.synthetic_fixtures import CLUSTER_STORE
from clusterguard.schemas import (
    EstimateSavingsInput,
    EstimateSavingsOutput,
    RemediationActionType,
    RemediationExecutionResult,
    ResizeNodePoolInput,
    SlaTier,
    TerminateJobInput,
    ToolErrorResponse,
)


def estimate_finops_remediation_savings(
    cluster_id: str,
    action_type: str,
    target_job_id: str | None = None,
    node_delta: int = 0,
    projected_mfu_gain_pct: float = 0.0,
    horizon_days: int = 30,
) -> dict[str, Any]:
    """Calculates projected hourly and multi-day FinOps savings for a remediation.

    Always call this tool before proposing or executing a cost-impacting action
    so both the self-evaluation agent and human approver see transparent math.

    Args:
        cluster_id: Synthetic cluster ID (e.g., ``"atlas-train-west"``).
        action_type: Remediation category; one of ``"terminate_idle_job"``,
            ``"resize_node_pool"``, ``"tune_batch_and_dataloader"``, or
            ``"enable_mixed_precision"``.
        target_job_id: Required synthetic job ID when ``action_type`` is
            ``"terminate_idle_job"``.
        node_delta: Signed node count change when ``action_type`` is
            ``"resize_node_pool"`` (use negative numbers to scale down, e.g., ``-4``).
        projected_mfu_gain_pct: Expected absolute MFU percentage-point gain
            (0 to 60) for software optimization actions.
        horizon_days: Savings projection window in days (1 to 365, defaults to 30).

    Returns:
        A schema-validated ``EstimateSavingsOutput`` dictionary containing
        hourly/projected savings and whether HITL approval is required, or a
        guided ``ToolErrorResponse`` dictionary with recovery instructions.
    """
    try:
        validated = EstimateSavingsInput(
            cluster_id=cluster_id.strip().lower(),
            action_type=RemediationActionType(action_type.strip().lower()),
            target_job_id=target_job_id.strip() if target_job_id else None,
            node_delta=node_delta,
            projected_mfu_gain_pct=projected_mfu_gain_pct,
            horizon_days=horizon_days,
        )
    except (ValidationError, ValueError) as exc:
        return ToolErrorResponse(
            error_code="INVALID_SAVINGS_ESTIMATE_ARGS",
            message=f"Could not validate savings estimate request: {exc}",
            recovery_hint=(
                "Pass a valid cluster_id and action_type from 'valid_options'. "
                "Provide target_job_id for terminate_idle_job or negative node_delta for resize_node_pool."
            ),
            valid_options=[member.value for member in RemediationActionType],
        ).model_dump()

    cluster = CLUSTER_STORE.clusters.get(validated.cluster_id)
    if cluster is None:
        return ToolErrorResponse(
            error_code="CLUSTER_NOT_FOUND",
            message=f"Synthetic cluster '{validated.cluster_id}' does not exist.",
            recovery_hint="Retry estimate_finops_remediation_savings with a cluster_id from 'valid_options'.",
            valid_options=sorted(CLUSTER_STORE.clusters.keys()),
        ).model_dump()

    settings = get_settings()
    assumptions: list[str] = []
    hourly_savings = 0.0

    if validated.action_type == RemediationActionType.TERMINATE_IDLE_JOB:
        if not validated.target_job_id or validated.target_job_id not in CLUSTER_STORE.jobs:
            return ToolErrorResponse(
                error_code="JOB_NOT_FOUND",
                message=f"Job '{validated.target_job_id}' was not found for savings calculation.",
                recovery_hint=(
                    "Call list_idle_training_jobs first to get a valid job_id, then retry "
                    "estimate_finops_remediation_savings."
                ),
                valid_options=sorted(CLUSTER_STORE.jobs.keys()),
            ).model_dump()
        job = CLUSTER_STORE.jobs[validated.target_job_id]
        hourly_savings = float(job["hourly_cost_usd"])
        assumptions.append(
            f"Reclaiming idle job '{job['job_id']}' ({job['gpu_count']} GPUs) saves "
            f"${hourly_savings:.2f}/hr."
        )
    elif validated.action_type == RemediationActionType.RESIZE_NODE_POOL:
        if validated.node_delta >= 0:
            return ToolErrorResponse(
                error_code="NON_NEGATIVE_NODE_DELTA",
                message="node_delta must be negative (e.g., -4) to estimate scale-down savings.",
                recovery_hint=(
                    "Retry with a negative node_delta representing the number of nodes to remove."
                ),
            ).model_dump()
        nodes_removed = abs(validated.node_delta)
        hourly_savings = round(nodes_removed * float(cluster["hourly_rate_per_node_usd"]), 2)
        assumptions.append(
            f"Removing {nodes_removed} {cluster['accelerator_type']} nodes at "
            f"${cluster['hourly_rate_per_node_usd']:.2f}/node-hr."
        )
    else:
        if validated.projected_mfu_gain_pct <= 0:
            return ToolErrorResponse(
                error_code="MISSING_MFU_GAIN",
                message="projected_mfu_gain_pct must be > 0 for MFU optimization savings estimates.",
                recovery_hint=(
                    "Provide a realistic projected_mfu_gain_pct (e.g., 12.0 based on RB-MFU-001) "
                    "and retry."
                ),
            ).model_dump()
        current_mfu = max(1.0, float(cluster["avg_mfu_pct"]))
        new_mfu = min(90.0, current_mfu + validated.projected_mfu_gain_pct)
        efficiency_reduction = 1.0 - (current_mfu / new_mfu)
        cluster_hourly = float(cluster["active_nodes"] * cluster["hourly_rate_per_node_usd"])
        hourly_savings = round(cluster_hourly * efficiency_reduction, 2)
        assumptions.append(
            f"Improving MFU from {current_mfu:.1f}% to {new_mfu:.1f}% reduces equivalent "
            f"compute hours by {efficiency_reduction * 100:.1f}%."
        )

    projected_savings = round(hourly_savings * 24.0 * validated.horizon_days, 2)
    requires_hitl = (
        validated.action_type
        in {RemediationActionType.TERMINATE_IDLE_JOB, RemediationActionType.RESIZE_NODE_POOL}
        or projected_savings >= settings.hitl_cost_threshold_usd
    )

    return EstimateSavingsOutput(
        cluster_id=validated.cluster_id,
        action_type=validated.action_type,
        hourly_savings_usd=hourly_savings,
        projected_savings_usd=projected_savings,
        horizon_days=validated.horizon_days,
        requires_human_approval=requires_hitl,
        assumptions=assumptions,
    ).model_dump()


def terminate_idle_training_job(
    job_id: str,
    reason: str,
    estimated_cost_impact_usd: float,
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Terminates a synthetic idle training job after explicit human confirmation.

    High-stakes remediation tool. Enforces two safety layers:
    1. Rejects any workload tagged ``sla_tier="prod-critical"``.
    2. Pauses execution via ADK ``tool_context.request_confirmation()`` so a
       human operator explicitly approves or rejects termination before state
       is mutated.

    Args:
        job_id: Exact synthetic training job ID (e.g., ``"job-vit-idle-07"``).
        reason: Concise FinOps/incident justification (at least 10 characters).
        estimated_cost_impact_usd: Projected savings or cost impact in USD.
        tool_context: ADK runtime ``ToolContext`` injected automatically.

    Returns:
        A schema-validated ``RemediationExecutionResult`` dictionary indicating
        ``pending_confirmation``, ``executed``, ``rejected``, or ``blocked``;
        or a guided ``ToolErrorResponse`` dictionary if arguments are invalid.
    """
    try:
        validated = TerminateJobInput(
            job_id=job_id.strip(),
            reason=reason.strip(),
            estimated_cost_impact_usd=estimated_cost_impact_usd,
        )
    except ValidationError as exc:
        return ToolErrorResponse(
            error_code="INVALID_TERMINATE_ARGS",
            message=f"Invalid termination request: {exc.errors()[0]['msg']}",
            recovery_hint=(
                "Provide a valid job_id, a clear reason (>= 10 chars), and non-negative "
                "estimated_cost_impact_usd."
            ),
            valid_options=sorted(CLUSTER_STORE.jobs.keys()),
        ).model_dump()

    job = CLUSTER_STORE.jobs.get(validated.job_id)
    if job is None:
        return ToolErrorResponse(
            error_code="JOB_NOT_FOUND",
            message=f"Job '{validated.job_id}' does not exist in synthetic cluster inventory.",
            recovery_hint="Call list_idle_training_jobs to inspect active job IDs before retrying.",
            valid_options=sorted(CLUSTER_STORE.jobs.keys()),
        ).model_dump()

    if validated.job_id in CLUSTER_STORE.terminated_jobs:
        return ToolErrorResponse(
            error_code="JOB_ALREADY_TERMINATED",
            message=f"Job '{validated.job_id}' was already terminated earlier in this session.",
            recovery_hint="Inform the operator that no further action is needed for this job.",
        ).model_dump()

    if job["sla_tier"] == SlaTier.PROD_CRITICAL:
        return RemediationExecutionResult(
            status="blocked",
            action_type=RemediationActionType.TERMINATE_IDLE_JOB,
            target_id=validated.job_id,
            message=(
                f"Blocked by SLA policy: '{validated.job_id}' is tagged 'prod-critical' and "
                "cannot be terminated automatically."
            ),
            audit_metadata={"sla_tier": job["sla_tier"], "cluster_id": job["cluster_id"]},
        ).model_dump()

    # Human-in-the-Loop (HITL) approval gate
    confirmation = getattr(tool_context, "tool_confirmation", None)
    if confirmation is None:
        checkpoint_warning = (
            " WARNING: checkpointing is currently active."
            if job["checkpointing_active"]
            else ""
        )
        tool_context.request_confirmation(
            hint=(
                f"Approve termination of synthetic job '{validated.job_id}' on "
                f"'{job['cluster_id']}' ({job['gpu_count']} GPUs, est. impact "
                f"${validated.estimated_cost_impact_usd:.2f})? Reason: {validated.reason}."
                f"{checkpoint_warning}"
            ),
            payload={
                "action": "terminate_idle_training_job",
                "job_id": validated.job_id,
                "cluster_id": job["cluster_id"],
                "gpu_count": job["gpu_count"],
                "estimated_cost_impact_usd": validated.estimated_cost_impact_usd,
                "operator_note": "",
            },
        )
        return RemediationExecutionResult(
            status="pending_confirmation",
            action_type=RemediationActionType.TERMINATE_IDLE_JOB,
            target_id=validated.job_id,
            message=(
                f"Paused for human-in-the-loop approval before terminating '{validated.job_id}'."
            ),
            audit_metadata={"cluster_id": job["cluster_id"], "hitl_gate": True},
        ).model_dump()

    if not confirmation.confirmed:
        operator_note = (
            confirmation.payload.get("operator_note")
            if isinstance(confirmation.payload, dict)
            else None
        )
        return RemediationExecutionResult(
            status="rejected",
            action_type=RemediationActionType.TERMINATE_IDLE_JOB,
            target_id=validated.job_id,
            message=f"Operator rejected termination of job '{validated.job_id}'. No changes made.",
            operator_note=operator_note,
            audit_metadata={"cluster_id": job["cluster_id"], "hitl_confirmed": False},
        ).model_dump()

    # Approved -> mutate synthetic store
    CLUSTER_STORE.terminated_jobs.add(validated.job_id)
    operator_note = (
        confirmation.payload.get("operator_note")
        if isinstance(confirmation.payload, dict)
        else None
    )
    return RemediationExecutionResult(
        status="executed",
        action_type=RemediationActionType.TERMINATE_IDLE_JOB,
        target_id=validated.job_id,
        message=(
            f"Successfully terminated synthetic idle job '{validated.job_id}' on "
            f"'{job['cluster_id']}', reclaiming {job['gpu_count']} GPUs "
            f"(${job['hourly_cost_usd']:.2f}/hr)."
        ),
        operator_note=operator_note,
        audit_metadata={
            "cluster_id": job["cluster_id"],
            "reclaimed_gpus": job["gpu_count"],
            "hourly_savings_usd": job["hourly_cost_usd"],
            "hitl_confirmed": True,
        },
    ).model_dump()


def resize_accelerator_node_pool(
    cluster_id: str,
    target_node_count: int,
    reason: str,
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Resizes a synthetic accelerator node pool with HITL approval for large deltas.

    Requires human confirmation whenever the cluster is in ``production``,
    whenever the requested node delta exceeds ``max_autonomous_node_delta``, or
    whenever the estimated 30-day cost delta exceeds ``hitl_cost_threshold_usd``.

    Args:
        cluster_id: Synthetic cluster identifier (e.g., ``"orion-research-central"``).
        target_node_count: Desired new node count (between 1 and 128).
        reason: Concise capacity or FinOps rationale (at least 10 characters).
        tool_context: ADK runtime ``ToolContext`` injected automatically.

    Returns:
        A schema-validated ``RemediationExecutionResult`` dictionary, or a
        guided ``ToolErrorResponse`` dictionary if arguments or cluster ID are invalid.
    """
    try:
        validated = ResizeNodePoolInput(
            cluster_id=cluster_id.strip().lower(),
            target_node_count=target_node_count,
            reason=reason.strip(),
        )
    except ValidationError as exc:
        return ToolErrorResponse(
            error_code="INVALID_RESIZE_ARGS",
            message=f"Invalid node-pool resize arguments: {exc.errors()[0]['msg']}",
            recovery_hint=(
                "Provide a valid cluster_id, target_node_count between 1 and 128, "
                "and a reason of at least 10 characters."
            ),
            valid_options=sorted(CLUSTER_STORE.clusters.keys()),
        ).model_dump()

    cluster = CLUSTER_STORE.clusters.get(validated.cluster_id)
    if cluster is None:
        return ToolErrorResponse(
            error_code="CLUSTER_NOT_FOUND",
            message=f"Synthetic cluster '{validated.cluster_id}' not found.",
            recovery_hint="Retry resize_accelerator_node_pool with a valid cluster_id.",
            valid_options=sorted(CLUSTER_STORE.clusters.keys()),
        ).model_dump()

    current_nodes = int(cluster["active_nodes"])
    node_delta = validated.target_node_count - current_nodes
    if node_delta == 0:
        return ToolErrorResponse(
            error_code="NOOP_RESIZE",
            message=f"Cluster '{validated.cluster_id}' already has {current_nodes} active nodes.",
            recovery_hint="Choose a target_node_count different from the current count.",
        ).model_dump()

    settings = get_settings()
    monthly_cost_delta = abs(node_delta) * float(cluster["hourly_rate_per_node_usd"]) * 24.0 * 30.0
    requires_hitl = (
        cluster["environment"] == "production"
        or abs(node_delta) > settings.max_autonomous_node_delta
        or monthly_cost_delta >= settings.hitl_cost_threshold_usd
    )

    confirmation = getattr(tool_context, "tool_confirmation", None)
    if requires_hitl and confirmation is None:
        tool_context.request_confirmation(
            hint=(
                f"Approve resizing '{validated.cluster_id}' ({cluster['environment']}) from "
                f"{current_nodes} to {validated.target_node_count} nodes "
                f"(30-day cost delta ${monthly_cost_delta:,.2f})? Reason: {validated.reason}"
            ),
            payload={
                "action": "resize_accelerator_node_pool",
                "cluster_id": validated.cluster_id,
                "current_nodes": current_nodes,
                "target_node_count": validated.target_node_count,
                "monthly_cost_delta_usd": round(monthly_cost_delta, 2),
                "operator_note": "",
            },
        )
        return RemediationExecutionResult(
            status="pending_confirmation",
            action_type=RemediationActionType.RESIZE_NODE_POOL,
            target_id=validated.cluster_id,
            message=(
                f"Paused for human-in-the-loop approval before resizing "
                f"'{validated.cluster_id}' ({current_nodes} -> {validated.target_node_count} nodes)."
            ),
            audit_metadata={
                "current_nodes": current_nodes,
                "target_node_count": validated.target_node_count,
                "monthly_cost_delta_usd": round(monthly_cost_delta, 2),
                "hitl_gate": True,
            },
        ).model_dump()

    if confirmation is not None and not confirmation.confirmed:
        operator_note = (
            confirmation.payload.get("operator_note")
            if isinstance(confirmation.payload, dict)
            else None
        )
        return RemediationExecutionResult(
            status="rejected",
            action_type=RemediationActionType.RESIZE_NODE_POOL,
            target_id=validated.cluster_id,
            message=f"Operator rejected resizing '{validated.cluster_id}'. Keeping {current_nodes} nodes.",
            operator_note=operator_note,
            audit_metadata={"current_nodes": current_nodes, "hitl_confirmed": False},
        ).model_dump()

    cluster["active_nodes"] = validated.target_node_count
    operator_note = (
        confirmation.payload.get("operator_note")
        if confirmation is not None and isinstance(confirmation.payload, dict)
        else None
    )
    return RemediationExecutionResult(
        status="executed",
        action_type=RemediationActionType.RESIZE_NODE_POOL,
        target_id=validated.cluster_id,
        message=(
            f"Resized synthetic cluster '{validated.cluster_id}' from {current_nodes} to "
            f"{validated.target_node_count} nodes."
        ),
        operator_note=operator_note,
        audit_metadata={
            "previous_nodes": current_nodes,
            "new_nodes": validated.target_node_count,
            "hitl_confirmed": confirmation.confirmed if confirmation else False,
        },
    ).model_dump()
