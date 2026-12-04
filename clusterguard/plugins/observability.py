"""Structured JSON logging, OpenTelemetry distributed tracing, and intent-vs-outcome capture.

Provides:
- ``configure_structured_logging``: JSON-formatted ``structlog`` output with
  automatic PII scrubbing on every log event.
- ``configure_tracing``: OpenTelemetry ``TracerProvider`` exporting to Google
  Cloud Trace in GCP or an in-memory/console exporter locally.
- ``IntentOutcomeObservabilityPlugin``: ADK ``BasePlugin`` that logs both the
  agent's *intended* action before tool/model execution and the *actual* outcome
  afterward, attaches OTel spans, and triggers non-blocking async memory
  consolidation.
"""

from __future__ import annotations

import logging
import sys
import time
from typing import TYPE_CHECKING, Any

import structlog
from google.adk.agents.base_agent import BaseAgent
from google.adk.agents.callback_context import CallbackContext
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_context import ToolContext
from google.genai import types
from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    SimpleSpanProcessor,
    SpanExporter,
)

from clusterguard.config import ClusterGuardSettings
from clusterguard.plugins.pii_redactor import PiiRedactor

if TYPE_CHECKING:
    from clusterguard.memory.async_memory import AsyncMemoryConsolidator


def _make_pii_scrubbing_processor(redactor: PiiRedactor):
    """Creates a structlog processor that scrubs PII from every emitted log dict."""

    def _processor(
        _logger: Any,
        _method_name: str,
        event_dict: dict[str, Any],
    ) -> dict[str, Any]:
        return redactor.redact_payload(event_dict)

    return _processor


def _add_trace_context(
    _logger: Any,
    _method_name: str,
    event_dict: dict[str, Any],
) -> dict[str, Any]:
    """Attaches active OpenTelemetry trace_id and span_id to every JSON log entry."""
    span = trace.get_current_span()
    span_ctx = span.get_span_context() if span else None
    if span_ctx and span_ctx.is_valid:
        event_dict["trace_id"] = format(span_ctx.trace_id, "032x")
        event_dict["span_id"] = format(span_ctx.span_id, "016x")
    return event_dict


def configure_structured_logging(
    redactor: PiiRedactor,
    log_level: str = "INFO",
) -> structlog.stdlib.BoundLogger:
    """Configures JSON-formatted structlog with PII redaction and OTel trace correlation."""
    numeric_level = getattr(logging, log_level.upper(), logging.INFO)
    logging.basicConfig(
        format="%(message)s",
        stream=sys.stdout,
        level=numeric_level,
        force=True,
    )

    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.stdlib.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            _add_trace_context,
            _make_pii_scrubbing_processor(redactor),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.stdlib.BoundLogger,
        context_class=dict,
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=False,
    )
    return structlog.get_logger("clusterguard")


def configure_tracing(
    settings: ClusterGuardSettings,
    *,
    span_exporter: SpanExporter | None = None,
) -> trace.Tracer:
    """Configures OpenTelemetry distributed tracing for ClusterGuard.

    Uses Google Cloud Trace exporter when ``settings.enable_cloud_trace`` is
    enabled and GCP credentials are available. Accepts a custom ``span_exporter``
    (e.g., ``InMemorySpanExporter``) for unit tests.
    """
    resource = Resource.create(
        {
            "service.name": settings.app_name,
            "service.version": "0.1.0",
            "deployment.environment": "gcp" if settings.use_vertex_ai else "local",
        }
    )
    provider = TracerProvider(resource=resource)

    if span_exporter is not None:
        provider.add_span_processor(SimpleSpanProcessor(span_exporter))
    elif settings.enable_cloud_trace and settings.gcp_project_id:
        try:
            from opentelemetry.exporter.cloud_trace import (  # type: ignore[import-untyped]
                CloudTraceSpanExporter,
            )

            exporter = CloudTraceSpanExporter(project_id=settings.gcp_project_id)
            provider.add_span_processor(BatchSpanProcessor(exporter))
        except Exception:  # noqa: BLE001
            # Keep provider active for span context propagation even if exporter is absent.
            pass

    trace.set_tracer_provider(provider)
    return trace.get_tracer("clusterguard.observability")


class IntentOutcomeObservabilityPlugin(BasePlugin):
    """ADK plugin capturing structured intent-vs-outcome telemetry, OTel spans, and async memory.

    For every tool invocation, logs:
    1. ``tool.intent`` in ``before_tool_callback`` with intended action & redacted args.
    2. ``tool.outcome`` in ``after_tool_callback`` (or ``tool.error`` in
       ``on_tool_error_callback``) with actual status, latency, and outcome delta.
    """

    def __init__(
        self,
        *,
        redactor: PiiRedactor,
        logger: Any | None = None,
        tracer: trace.Tracer | None = None,
        memory_consolidator: AsyncMemoryConsolidator | None = None,
    ) -> None:
        super().__init__(name="clusterguard_observability")
        self.redactor = redactor
        self.logger = logger or configure_structured_logging(redactor)
        self.tracer = tracer or trace.get_tracer("clusterguard.observability")
        self.memory_consolidator = memory_consolidator
        self._inflight_tools: dict[str, tuple[float, trace.Span]] = {}
        self.captured_events: list[dict[str, Any]] = []

    def _record(self, event_name: str, **fields: Any) -> None:
        safe_fields = self.redactor.redact_payload(fields)
        self.captured_events.append({"event": event_name, **safe_fields})
        self.logger.info(event_name, **safe_fields)

    def _tool_call_key(self, tool: BaseTool, tool_context: ToolContext) -> str:
        call_id = getattr(tool_context, "function_call_id", None) or "no-call-id"
        return f"{tool.name}:{call_id}"

    async def before_model_callback(
        self,
        *,
        callback_context: CallbackContext,
        llm_request: LlmRequest,
    ) -> LlmResponse | None:
        model_name = getattr(llm_request, "model", "unknown")
        self._record(
            "model.intent",
            agent_name=getattr(callback_context, "agent_name", "unknown"),
            model=str(model_name),
            content_count=len(getattr(llm_request, "contents", []) or []),
        )
        return None

    async def after_model_callback(
        self,
        *,
        callback_context: CallbackContext,
        llm_response: LlmResponse,
    ) -> LlmResponse | None:
        usage = getattr(llm_response, "usage_metadata", None)
        self._record(
            "model.outcome",
            agent_name=getattr(callback_context, "agent_name", "unknown"),
            prompt_tokens=getattr(usage, "prompt_token_count", None),
            output_tokens=getattr(usage, "candidates_token_count", None),
        )
        return None

    async def before_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
    ) -> dict[str, Any] | None:
        key = self._tool_call_key(tool, tool_context)
        span = self.tracer.start_span(
            f"tool.{tool.name}",
            attributes={
                "clusterguard.tool.name": tool.name,
                "clusterguard.agent.name": getattr(tool_context, "agent_name", "unknown"),
            },
        )
        self._inflight_tools[key] = (time.perf_counter(), span)
        self._record(
            "tool.intent",
            agent_name=getattr(tool_context, "agent_name", "unknown"),
            tool_name=tool.name,
            intended_args=tool_args,
        )
        return None

    async def after_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
        result: dict[str, Any],
    ) -> dict[str, Any] | None:
        key = self._tool_call_key(tool, tool_context)
        started, span = self._inflight_tools.pop(key, (time.perf_counter(), None))
        latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
        outcome_status = result.get("status", "ok") if isinstance(result, dict) else "ok"

        if span is not None:
            span.set_attribute("clusterguard.tool.outcome_status", str(outcome_status))
            span.set_attribute("clusterguard.tool.latency_ms", latency_ms)
            span.end()

        self._record(
            "tool.outcome",
            agent_name=getattr(tool_context, "agent_name", "unknown"),
            tool_name=tool.name,
            intended_args=tool_args,
            actual_status=outcome_status,
            actual_result=result,
            latency_ms=latency_ms,
        )
        return None

    async def on_tool_error_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
        error: Exception,
    ) -> dict[str, Any] | None:
        key = self._tool_call_key(tool, tool_context)
        started, span = self._inflight_tools.pop(key, (time.perf_counter(), None))
        latency_ms = round((time.perf_counter() - started) * 1000.0, 2)

        if span is not None:
            span.record_exception(error)
            span.set_status(trace.Status(trace.StatusCode.ERROR, str(error)))
            span.end()

        self._record(
            "tool.error",
            agent_name=getattr(tool_context, "agent_name", "unknown"),
            tool_name=tool.name,
            intended_args=tool_args,
            error_type=type(error).__name__,
            error_message=str(error),
            latency_ms=latency_ms,
        )
        return None

    async def after_agent_callback(
        self,
        *,
        agent: BaseAgent,
        callback_context: CallbackContext,
    ) -> types.Content | None:
        """Schedules non-blocking async memory consolidation after diagnosis/eval agents."""
        if self.memory_consolidator is None:
            return None

        state = getattr(callback_context, "state", None)
        if state is None:
            return None

        if agent.name == "policy_self_eval_agent" and state.get("policy_eval_report"):
            session = getattr(callback_context, "session", None)
            user_id = getattr(session, "user_id", "default_operator")
            session_id = getattr(session, "id", "unknown_session")
            report = state.get("policy_eval_report")
            summary_text = (
                report.get("approved_summary", str(report))
                if isinstance(report, dict)
                else str(report)
            )
            self.memory_consolidator.schedule_consolidation(
                user_id=user_id,
                session_id=session_id,
                category="diagnosis_lesson",
                raw_summary=summary_text,
                metadata={"agent": agent.name, "diagnosis": state.get("diagnosis_plan")},
            )
            self._record(
                "memory.consolidation_scheduled",
                agent_name=agent.name,
                session_id=session_id,
            )
        return None
