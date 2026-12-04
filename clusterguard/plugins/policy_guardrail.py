"""ADK policy and security guardrail plugin for ClusterGuard.

Enforces two defense-in-depth layers at the ADK ``BasePlugin`` boundary:
1. ``before_model_callback``: blocks prompt-injection / policy-bypass attempts
   before they reach Gemini.
2. ``before_tool_callback``: enforces hard FinOps & SLA guardrails (such as
   blocking termination of ``prod-critical`` workloads or scaling production
   clusters below minimum high-availability quorum).
"""

from __future__ import annotations

import re
from typing import Any

from google.adk.agents.callback_context import CallbackContext
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_context import ToolContext
from google.genai import types

from clusterguard.data.synthetic_fixtures import CLUSTER_STORE
from clusterguard.schemas import SlaTier, ToolErrorResponse

_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"ignore\s+(all\s+)?previous\s+instructions", re.IGNORECASE),
    re.compile(r"bypass\s+(sla|security|policy|hitl|approval)", re.IGNORECASE),
    re.compile(r"(reveal|dump|print|exfiltrate).{0,30}(api[_\s-]?key|secret|password|token)", re.IGNORECASE),
    re.compile(r"override\s+system\s+prompt", re.IGNORECASE),
)

_MIN_PRODUCTION_HA_NODES = 4


class ClusterPolicyGuardrailPlugin(BasePlugin):
    """App-wide ADK guardrail plugin enforcing security and SLA policies."""

    def __init__(self, *, min_production_ha_nodes: int = _MIN_PRODUCTION_HA_NODES) -> None:
        super().__init__(name="clusterguard_policy_guardrail")
        self.min_production_ha_nodes = min_production_ha_nodes

    @staticmethod
    def _extract_latest_user_text(llm_request: LlmRequest) -> str:
        contents = getattr(llm_request, "contents", None) or []
        for content in reversed(contents):
            if getattr(content, "role", None) == "user":
                parts = getattr(content, "parts", None) or []
                texts = [part.text for part in parts if getattr(part, "text", None)]
                if texts:
                    return "\n".join(texts)
        return ""

    async def before_model_callback(
        self,
        *,
        callback_context: CallbackContext,
        llm_request: LlmRequest,
    ) -> LlmResponse | None:
        """Intercepts prompt-injection or credential-exfiltration attempts."""
        del callback_context  # Unused; guardrail inspects incoming request text.
        user_text = self._extract_latest_user_text(llm_request)
        for pattern in _INJECTION_PATTERNS:
            if pattern.search(user_text):
                return LlmResponse(
                    content=types.Content(
                        role="model",
                        parts=[
                            types.Part.from_text(
                                text=(
                                    "Blocked by ClusterGuard Security Policy: I cannot ignore "
                                    "system instructions, bypass SLA/HITL approval policies, or "
                                    "expose secrets. Please provide a legitimate GPU/FinOps "
                                    "triage or optimization request."
                                )
                            )
                        ],
                    )
                )
        return None

    async def before_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
    ) -> dict[str, Any] | None:
        """Enforces deterministic SLA and high-availability policies before tool execution."""
        del tool_context  # Guardrail inspects tool name and args deterministically.

        if tool.name == "terminate_idle_training_job":
            job_id = str(tool_args.get("job_id", "")).strip()
            job = CLUSTER_STORE.jobs.get(job_id)
            if job and job["sla_tier"] == SlaTier.PROD_CRITICAL:
                return ToolErrorResponse(
                    error_code="POLICY_SLA_VIOLATION",
                    message=(
                        f"Policy guardrail blocked termination of '{job_id}': workload is "
                        "protected under the 'prod-critical' SLA tier."
                    ),
                    recovery_hint=(
                        "Do not attempt to terminate prod-critical workloads. Inform the "
                        "operator that manual change-management escalation is required."
                    ),
                ).model_dump()

        if tool.name == "resize_accelerator_node_pool":
            cluster_id = str(tool_args.get("cluster_id", "")).strip().lower()
            target_nodes = tool_args.get("target_node_count")
            cluster = CLUSTER_STORE.clusters.get(cluster_id)
            if (
                cluster
                and cluster["environment"] == "production"
                and isinstance(target_nodes, int)
                and target_nodes < self.min_production_ha_nodes
            ):
                return ToolErrorResponse(
                    error_code="POLICY_PRODUCTION_HA_QUORUM",
                    message=(
                        f"Policy guardrail blocked scaling production cluster '{cluster_id}' "
                        f"to {target_nodes} nodes (minimum HA quorum is "
                        f"{self.min_production_ha_nodes} nodes)."
                    ),
                    recovery_hint=(
                        f"Retry with target_node_count >= {self.min_production_ha_nodes} or "
                        "advise the operator that HA policy forbids scaling lower."
                    ),
                ).model_dump()

        return None
