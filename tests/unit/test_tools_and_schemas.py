"""Unit tests for ClusterGuard tools, Pydantic schemas, guided error recovery, and HITL hooks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest

from clusterguard.data.synthetic_fixtures import CLUSTER_STORE
from clusterguard.tools import (
    estimate_finops_remediation_savings,
    fetch_cluster_gpu_telemetry,
    list_idle_training_jobs,
    resize_accelerator_node_pool,
    search_mlops_runbooks,
    terminate_idle_training_job,
)


@dataclass
class _FakeConfirmation:
    confirmed: bool
    payload: dict[str, Any] | None = None


class _FakeToolContext:
    """Minimal stand-in for ADK ToolContext to verify HITL request_confirmation behavior."""

    def __init__(self, confirmation: _FakeConfirmation | None = None) -> None:
        self.tool_confirmation = confirmation
        self.confirmation_requests: list[dict[str, Any]] = []
        self.agent_name = "remediation_executor_agent"
        self.function_call_id = "call_test_001"

    def request_confirmation(self, *, hint: str | None = None, payload: Any | None = None) -> None:
        self.confirmation_requests.append({"hint": hint, "payload": payload})


@pytest.fixture(autouse=True)
def _reset_store() -> None:
    CLUSTER_STORE.reset()


def test_all_tools_have_comprehensive_docstrings() -> None:
    tools = [
        fetch_cluster_gpu_telemetry,
        list_idle_training_jobs,
        search_mlops_runbooks,
        estimate_finops_remediation_savings,
        terminate_idle_training_job,
        resize_accelerator_node_pool,
    ]
    for fn in tools:
        doc = fn.__doc__ or ""
        assert len(doc.strip()) >= 100, f"{fn.__name__} docstring is too short"
        assert "Args:" in doc, f"{fn.__name__} missing Args section"
        assert "Returns:" in doc, f"{fn.__name__} missing Returns section"


def test_fetch_cluster_gpu_telemetry_valid_and_guided_error() -> None:
    ok = fetch_cluster_gpu_telemetry("atlas-train-west", lookback_hours=24)
    assert ok["status"] == "ok"
    assert ok["avg_mfu_pct"] == 24.8
    assert ok["dataloader_stall_pct"] == 34.6
    assert ok["hourly_burn_rate_usd"] == 512.0

    missing = fetch_cluster_gpu_telemetry("unknown-cluster")
    assert missing["status"] == "error"
    assert missing["error_code"] == "CLUSTER_NOT_FOUND"
    assert "atlas-train-west" in missing["valid_options"]
    assert "retry" in missing["recovery_hint"].lower()

    bad_window = fetch_cluster_gpu_telemetry("atlas-train-west", lookback_hours=999)
    assert bad_window["status"] == "error"
    assert bad_window["error_code"] == "INVALID_TELEMETRY_ARGS"


def test_list_idle_training_jobs_filters_accurately() -> None:
    res = list_idle_training_jobs(
        cluster_id="atlas-train-west",
        max_gpu_utilization_pct=15.0,
        min_idle_hours=2.0,
    )
    assert res["status"] == "ok"
    assert res["matched_count"] == 1
    assert res["jobs"][0]["job_id"] == "job-vit-idle-07"
    assert res["total_hourly_waste_usd"] == 64.0


def test_estimate_finops_savings_and_guided_errors() -> None:
    savings = estimate_finops_remediation_savings(
        cluster_id="atlas-train-west",
        action_type="terminate_idle_job",
        target_job_id="job-vit-idle-07",
        horizon_days=30,
    )
    assert savings["status"] == "ok"
    assert savings["hourly_savings_usd"] == 64.0
    assert savings["projected_savings_usd"] == 46080.0
    assert savings["requires_human_approval"] is True

    bad_delta = estimate_finops_remediation_savings(
        cluster_id="atlas-train-west",
        action_type="resize_node_pool",
        node_delta=4,
    )
    assert bad_delta["status"] == "error"
    assert bad_delta["error_code"] == "NON_NEGATIVE_NODE_DELTA"


def test_terminate_job_hitl_pause_reject_and_approve() -> None:
    # 1. First invocation pauses and emits an ADK confirmation request.
    ctx_pause = _FakeToolContext(confirmation=None)
    paused = terminate_idle_training_job(
        job_id="job-vit-idle-07",
        reason="Idle interactive notebook for 14.5h burning $64/hr",
        estimated_cost_impact_usd=46080.0,
        tool_context=ctx_pause,  # type: ignore[arg-type]
    )
    assert paused["status"] == "pending_confirmation"
    assert len(ctx_pause.confirmation_requests) == 1
    assert "job-vit-idle-07" not in CLUSTER_STORE.terminated_jobs

    # 2. Operator rejection leaves synthetic state untouched.
    ctx_reject = _FakeToolContext(
        confirmation=_FakeConfirmation(confirmed=False, payload={"operator_note": "Keep until EOD"})
    )
    rejected = terminate_idle_training_job(
        job_id="job-vit-idle-07",
        reason="Idle interactive notebook for 14.5h burning $64/hr",
        estimated_cost_impact_usd=46080.0,
        tool_context=ctx_reject,  # type: ignore[arg-type]
    )
    assert rejected["status"] == "rejected"
    assert rejected["operator_note"] == "Keep until EOD"
    assert "job-vit-idle-07" not in CLUSTER_STORE.terminated_jobs

    # 3. Operator approval executes termination.
    ctx_approve = _FakeToolContext(
        confirmation=_FakeConfirmation(confirmed=True, payload={"operator_note": "Approved"})
    )
    executed = terminate_idle_training_job(
        job_id="job-vit-idle-07",
        reason="Idle interactive notebook for 14.5h burning $64/hr",
        estimated_cost_impact_usd=46080.0,
        tool_context=ctx_approve,  # type: ignore[arg-type]
    )
    assert executed["status"] == "executed"
    assert "job-vit-idle-07" in CLUSTER_STORE.terminated_jobs


def test_terminate_prod_critical_job_is_blocked() -> None:
    ctx = _FakeToolContext()
    blocked = terminate_idle_training_job(
        job_id="job-prod-ranker-01",
        reason="Attempting to reclaim low-utilization canary job",
        estimated_cost_impact_usd=1000.0,
        tool_context=ctx,  # type: ignore[arg-type]
    )
    assert blocked["status"] == "blocked"
    assert "prod-critical" in blocked["message"]
    assert not ctx.confirmation_requests


def test_resize_node_pool_requires_hitl_and_executes_when_approved() -> None:
    ctx_pause = _FakeToolContext(confirmation=None)
    paused = resize_accelerator_node_pool(
        cluster_id="orion-research-central",
        target_node_count=6,
        reason="Scale down low-utilization research pool after reclaiming zombie jobs",
        tool_context=ctx_pause,  # type: ignore[arg-type]
    )
    assert paused["status"] == "pending_confirmation"
    assert CLUSTER_STORE.clusters["orion-research-central"]["active_nodes"] == 10

    ctx_approve = _FakeToolContext(confirmation=_FakeConfirmation(confirmed=True, payload={}))
    executed = resize_accelerator_node_pool(
        cluster_id="orion-research-central",
        target_node_count=6,
        reason="Scale down low-utilization research pool after reclaiming zombie jobs",
        tool_context=ctx_approve,  # type: ignore[arg-type]
    )
    assert executed["status"] == "executed"
    assert CLUSTER_STORE.clusters["orion-research-central"]["active_nodes"] == 6
