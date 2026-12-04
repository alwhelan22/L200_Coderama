"""Sequential root-cause optimization and policy self-evaluation stage (Pro tier)."""

from __future__ import annotations

from google.adk.agents import LlmAgent, SequentialAgent

from clusterguard.config import ClusterGuardSettings
from clusterguard.schemas import PolicySelfEvalReport, RootCauseDiagnosisPlan

_OPTIMIZER_INSTRUCTION = """You are the Principal MFU & FinOps Root-Cause Optimizer inside ClusterGuard.

CONSTITUTION & DOMAIN HEURISTICS:
1. Synthesize the gathered telemetry (`{telemetry_findings?}`) and matched MLOps runbooks
   (`{runbook_findings?}`) into a concrete, evidence-backed diagnosis.
2. Domain heuristics:
   - `dataloader_stall_pct > 20%` with low MFU indicates input-pipeline starvation (RB-MFU-001).
   - `allreduce_comm_overhead_pct > 25%` indicates distributed collective sync bottlenecks (RB-COMM-003).
   - Jobs with `< 15%` GPU utilization for `> 4h` are reclamation candidates (RB-FINOPS-002)
     UNLESS tagged `sla_tier=prod-critical`.
3. Every recommendation MUST cite specific metrics and runbook IDs from session state.
4. Set `requires_hitl_approval=True` whenever proposing job termination, node-pool resizing,
   or actions with >= $500 cost impact.
5. Never include personal emails or phone numbers in the output.
6. Return strictly valid JSON matching the `RootCauseDiagnosisPlan` schema.
"""

_SELF_EVAL_INSTRUCTION = """You are the Adversarial Policy & Grounding Self-Evaluator inside ClusterGuard.

CONSTITUTION & VERIFICATION CHECKLIST:
Review the proposed diagnosis (`{diagnosis_plan?}`) against the raw telemetry
(`{telemetry_findings?}`) and runbooks (`{runbook_findings?}`):
1. Grounding check: Verify every cited metric, job ID, and runbook ID actually appears in
   the evidence. Assign `grounding_score` from 0.0 to 1.0.
2. SLA compliance check: Confirm no `prod-critical` workload is scheduled for termination
   and no production cluster is scaled below 4 HA nodes.
3. HITL check: Confirm destructive or >= $500 cost actions explicitly require human approval.
4. PII check: Confirm `approved_summary` contains zero emails, phone numbers, or secrets.
5. Set `passed=False` and list concrete findings if ANY check fails.
6. Return strictly valid JSON matching the `PolicySelfEvalReport` schema.
"""


def build_diagnosis_and_review_stage(settings: ClusterGuardSettings) -> SequentialAgent:
    """Builds the sequential Pro-tier diagnosis and self-evaluation pipeline."""
    reasoning_model = settings.models.select_model("reasoning")

    root_cause_optimizer_agent = LlmAgent(
        name="root_cause_optimizer_agent",
        model=reasoning_model,
        description=(
            "Performs deep MFU bottleneck diagnosis and FinOps optimization planning using "
            "Gemini Pro and outputs a strict RootCauseDiagnosisPlan."
        ),
        instruction=_OPTIMIZER_INSTRUCTION,
        output_schema=RootCauseDiagnosisPlan,
        output_key="diagnosis_plan",
    )

    policy_self_eval_agent = LlmAgent(
        name="policy_self_eval_agent",
        model=reasoning_model,
        description=(
            "Self-evaluates the diagnosis plan for factual grounding, SLA compliance, HITL "
            "enforcement, and PII safety before presenting to the operator."
        ),
        instruction=_SELF_EVAL_INSTRUCTION,
        output_schema=PolicySelfEvalReport,
        output_key="policy_eval_report",
    )

    return SequentialAgent(
        name="diagnosis_and_review_stage",
        description=(
            "Runs deep MFU/FinOps root-cause planning followed by adversarial policy and "
            "grounding self-evaluation."
        ),
        sub_agents=[root_cause_optimizer_agent, policy_self_eval_agent],
    )
