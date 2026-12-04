"""Runbook vector retrieval and long-term operational memory search tools."""

from __future__ import annotations

from typing import Any

from google.adk.tools import ToolContext
from pydantic import ValidationError

from clusterguard.config import get_settings
from clusterguard.memory.async_memory import AsyncMemoryConsolidator
from clusterguard.memory.runbook_store import PersistentRunbookVectorStore
from clusterguard.plugins.pii_redactor import PiiRedactor
from clusterguard.schemas import (
    RunbookMatch,
    SearchRunbooksInput,
    SearchRunbooksOutput,
    ToolErrorResponse,
)

_RUNBOOK_STORE: PersistentRunbookVectorStore | None = None


def _get_runbook_store() -> PersistentRunbookVectorStore:
    global _RUNBOOK_STORE
    if _RUNBOOK_STORE is None:
        settings = get_settings()
        _RUNBOOK_STORE = PersistentRunbookVectorStore(settings.runbook_db_path)
    return _RUNBOOK_STORE


def search_mlops_runbooks(
    query: str,
    top_k: int = 3,
) -> dict[str, Any]:
    """Searches the persistent vector store of synthetic MLOps & FinOps runbooks.

    Use this tool to ground root-cause diagnoses and optimization steps in
    verified operational playbooks (for example, dataloader stalls, collective
    all-reduce bottlenecks, idle GPU reclamation, or node-pool right-sizing).

    Args:
        query: Natural-language description of the observed cluster symptom or
            optimization goal (minimum 3 characters).
        top_k: Maximum number of ranked runbook matches to return (1 to 10,
            defaults to 3).

    Returns:
        A schema-validated dictionary of ranked ``RunbookMatch`` records with
        relevance scores and recommended steps, or a guided ``ToolErrorResponse``
        dictionary if the query is too short or malformed.
    """
    try:
        validated = SearchRunbooksInput(query=query.strip(), top_k=top_k)
    except ValidationError as exc:
        return ToolErrorResponse(
            error_code="INVALID_RUNBOOK_QUERY",
            message=f"Invalid runbook search input: {exc.errors()[0]['msg']}",
            recovery_hint=(
                "Provide a descriptive query of at least 3 characters (such as "
                "'dataloader stall low MFU' or 'idle GPU reclamation') and top_k between 1 and 10."
            ),
        ).model_dump()

    raw_matches = _get_runbook_store().search(validated.query, top_k=validated.top_k)
    output = SearchRunbooksOutput(
        query=validated.query,
        matches=[RunbookMatch(**match) for match in raw_matches],
    )
    return output.model_dump()


def recall_past_cluster_memories(
    query: str,
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Recalls PII-redacted operational lessons from prior ClusterGuard sessions.

    Use this tool to check whether the operator previously set SLA preferences,
    approved past cluster remediations, or documented recurring MFU bottlenecks.

    Args:
        query: Short keyword or cluster name to match against stored memories.
        tool_context: ADK runtime tool context injected automatically.

    Returns:
        A dictionary containing matched consolidated memories for the current
        user, or a guided error dictionary if the query is empty.
    """
    cleaned = query.strip()
    if len(cleaned) < 2:
        return ToolErrorResponse(
            error_code="INVALID_MEMORY_QUERY",
            message="Memory recall query must be at least 2 characters long.",
            recovery_hint="Pass a cluster ID or topic keyword (e.g. 'atlas-train-west' or 'MFU').",
        ).model_dump()

    settings = get_settings()
    redactor = PiiRedactor(
        gcp_project_id=settings.gcp_project_id,
        enable_cloud_dlp=settings.enable_cloud_dlp,
    )
    consolidator = AsyncMemoryConsolidator(settings.memory_db_path, redactor=redactor)
    user_id = getattr(getattr(tool_context, "session", None), "user_id", "default_operator")
    memories = consolidator.query_memories(user_id=user_id, keyword=cleaned, limit=5)
    return {
        "status": "ok",
        "query": cleaned,
        "matched_count": len(memories),
        "memories": memories,
    }
