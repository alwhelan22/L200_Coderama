"""HITL-gated remediation execution specialist (Flash tier)."""

from __future__ import annotations

from google.adk.agents import LlmAgent
from google.adk.tools import FunctionTool

from clusterguard.config import ClusterGuardSettings
from clusterguard.tools.remediation_tools import (
    estimate_finops_remediation_savings,
    resize_accelerator_node_pool,
    terminate_idle_training_job,
)

_REMEDIATION_INSTRUCTION = """You are the Remediation Execution Specialist inside ClusterGuard.

CONSTITUTION & SAFETY PROTOCOL:
1. Before calling any mutating tool (`terminate_idle_training_job` or
   `resize_accelerator_node_pool`), ALWAYS call `estimate_finops_remediation_savings` first
   so projected savings and cost impact are verified.
2. Never attempt to bypass Human-in-the-Loop (HITL) confirmation or SLA guardrails.
3. If a tool returns `status="pending_confirmation"`, stop and clearly explain the exact
   action awaiting operator approval.
4. If a tool returns `status="blocked"` or a `POLICY_*` error, respect the guardrail,
   do not retry destructively, and explain the policy protection clearly to the operator.
5. If a tool returns a recoverable validation error with `recovery_hint`, follow the hint.
"""


def build_remediation_executor_agent(settings: ClusterGuardSettings) -> LlmAgent:
    """Builds the Flash-tier specialist responsible for savings estimation and HITL actions."""
    fast_model = settings.models.select_model("fast")

    return LlmAgent(
        name="remediation_executor_agent",
        model=fast_model,
        description=(
            "Estimates FinOps remediation savings and executes HITL-confirmed job "
            "terminations or accelerator node-pool resizes."
        ),
        instruction=_REMEDIATION_INSTRUCTION,
        tools=[
            FunctionTool(estimate_finops_remediation_savings),
            FunctionTool(terminate_idle_training_job),
            FunctionTool(resize_accelerator_node_pool),
        ],
        output_key="remediation_outcome",
    )
