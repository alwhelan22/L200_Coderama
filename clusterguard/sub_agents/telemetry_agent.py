"""Parallel telemetry gathering and MLOps runbook research stage (Flash tier)."""

from __future__ import annotations

from google.adk.agents import LlmAgent, ParallelAgent
from google.adk.tools import FunctionTool

from clusterguard.config import ClusterGuardSettings
from clusterguard.tools.runbook_tools import search_mlops_runbooks
from clusterguard.tools.telemetry_tools import (
    fetch_cluster_gpu_telemetry,
    list_idle_training_jobs,
)

_TELEMETRY_INSTRUCTION = """You are the GPU Telemetry Specialist inside ClusterGuard.

CONSTITUTION & RESPONSIBILITIES:
1. Retrieve accurate, factual metrics for the cluster(s) mentioned by the operator using
   `fetch_cluster_gpu_telemetry` and `list_idle_training_jobs`.
2. Never fabricate metrics or job IDs. If a tool returns a structured error with
   `recovery_hint` and `valid_options`, follow the hint immediately and retry cleanly.
3. Highlight key MFU indicators: avg_mfu_pct, avg_gpu_utilization_pct,
   dataloader_stall_pct, allreduce_comm_overhead_pct, estimated_daily_waste_usd,
   active alerts, and idle jobs with their SLA tiers.
4. Never include raw personal emails or phone numbers in your final summary; refer to
   owners generically (e.g., "workload owner" or "on-call engineer").
"""

_RUNBOOK_INSTRUCTION = """You are the MLOps Runbook Research Specialist inside ClusterGuard.

CONSTITUTION & RESPONSIBILITIES:
1. Search the persistent MLOps runbook vector store via `search_mlops_runbooks` for playbooks
   relevant to the operator's symptoms (MFU drops, dataloader stalls, collective all-reduce
   overhead, idle GPU reclamation, or node-pool right-sizing).
2. Cite exact runbook IDs (e.g., RB-MFU-001, RB-FINOPS-002) and concise recommended steps.
3. Never invent playbook procedures that were not returned by `search_mlops_runbooks`.
"""


def build_telemetry_and_research_stage(settings: ClusterGuardSettings) -> ParallelAgent:
    """Builds the parallel Flash-tier evidence-gathering stage."""
    fast_model = settings.models.select_model("fast")

    gpu_telemetry_agent = LlmAgent(
        name="gpu_telemetry_agent",
        model=fast_model,
        description=(
            "Fetches synthetic GPU/MFU cluster telemetry, burn rates, alerts, and idle "
            "training workloads."
        ),
        instruction=_TELEMETRY_INSTRUCTION,
        tools=[
            FunctionTool(fetch_cluster_gpu_telemetry),
            FunctionTool(list_idle_training_jobs),
        ],
        output_key="telemetry_findings",
    )

    runbook_research_agent = LlmAgent(
        name="runbook_research_agent",
        model=fast_model,
        description=(
            "Searches the persistent MLOps runbook vector store for relevant remediation "
            "and optimization playbooks."
        ),
        instruction=_RUNBOOK_INSTRUCTION,
        tools=[FunctionTool(search_mlops_runbooks)],
        output_key="runbook_findings",
    )

    return ParallelAgent(
        name="telemetry_and_research_stage",
        description=(
            "Concurrently gathers synthetic GPU/FinOps telemetry and searches persistent "
            "MLOps runbooks before root-cause reasoning."
        ),
        sub_agents=[gpu_telemetry_agent, runbook_research_agent],
    )
