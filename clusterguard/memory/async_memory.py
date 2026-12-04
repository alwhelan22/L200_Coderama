"""Persistent ADK session/memory factories and non-blocking async memory consolidation.

Expensive memory extraction and consolidation runs as background ``asyncio``
tasks so operator turns never stall waiting on persistence. All consolidated
memories pass through ``PiiRedactor`` prior to storage.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
import json
import logging
from pathlib import Path
import sqlite3
from typing import Any

from google.adk.memory import (
    BaseMemoryService,
    InMemoryMemoryService,
    VertexAiMemoryBankService,
)
from google.adk.sessions import (
    BaseSessionService,
    DatabaseSessionService,
    InMemorySessionService,
    VertexAiSessionService,
)

from clusterguard.config import ClusterGuardSettings
from clusterguard.plugins.pii_redactor import PiiRedactor

logger = logging.getLogger(__name__)


def build_session_service(settings: ClusterGuardSettings) -> BaseSessionService:
    """Builds the persistent ADK session service for local or GCP runtime.

    - If Vertex AI Agent Engine is configured, returns ``VertexAiSessionService``.
    - Otherwise returns ``DatabaseSessionService`` backed by SQLite or Cloud SQL
      Postgres (falling back to ``InMemorySessionService`` only if DB drivers are
      unavailable).
    """
    if settings.use_vertex_ai and settings.gcp_project_id and settings.vertex_agent_engine_id:
        return VertexAiSessionService(
            project=settings.gcp_project_id,
            location=settings.gcp_location,
            agent_engine_id=settings.vertex_agent_engine_id,
        )

    settings.ensure_local_data_dirs()
    try:
        return DatabaseSessionService(db_url=settings.session_db_url)
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "DatabaseSessionService unavailable (%s); falling back to InMemorySessionService.",
            type(exc).__name__,
        )
        return InMemorySessionService()


def build_memory_service(settings: ClusterGuardSettings) -> BaseMemoryService:
    """Builds the ADK long-term memory service (Vertex AI Memory Bank or local)."""
    if settings.use_vertex_ai and settings.gcp_project_id and settings.vertex_agent_engine_id:
        return VertexAiMemoryBankService(
            project=settings.gcp_project_id,
            location=settings.gcp_location,
            agent_engine_id=settings.vertex_agent_engine_id,
        )
    return InMemoryMemoryService()


class AsyncMemoryConsolidator:
    """Runs background memory consolidation without blocking agent responses.

    Every fact written to the persistent SQLite memory bank is scrubbed via
    ``PiiRedactor`` first, preventing accidental retention of emails, phone
    numbers, or secrets across sessions.
    """

    def __init__(
        self,
        db_path: Path | str,
        redactor: PiiRedactor,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.redactor = redactor
        self._pending_tasks: set[asyncio.Task[None]] = set()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS consolidated_memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    category TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )

    def schedule_consolidation(
        self,
        *,
        user_id: str,
        session_id: str,
        category: str,
        raw_summary: str,
        metadata: dict[str, Any] | None = None,
    ) -> asyncio.Task[None]:
        """Schedules PII-redacted memory consolidation asynchronously in the background."""
        task = asyncio.create_task(
            self._consolidate_async(
                user_id=user_id,
                session_id=session_id,
                category=category,
                raw_summary=raw_summary,
                metadata=metadata or {},
            )
        )
        self._pending_tasks.add(task)
        task.add_done_callback(self._pending_tasks.discard)
        return task

    async def _consolidate_async(
        self,
        *,
        user_id: str,
        session_id: str,
        category: str,
        raw_summary: str,
        metadata: dict[str, Any],
    ) -> None:
        """Scrubs PII and persists consolidated memory in a worker thread."""
        clean_summary = self.redactor.redact_text(raw_summary)
        clean_metadata = self.redactor.redact_payload(metadata)
        timestamp = datetime.now(UTC).isoformat()

        def _write() -> None:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO consolidated_memories (
                        user_id, session_id, category, summary, metadata_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        user_id,
                        session_id,
                        category,
                        clean_summary,
                        json.dumps(clean_metadata, sort_keys=True),
                        timestamp,
                    ),
                )

        await asyncio.to_thread(_write)

    async def flush(self) -> None:
        """Awaits all in-flight background consolidation tasks (useful in tests/shutdown)."""
        if self._pending_tasks:
            await asyncio.gather(*list(self._pending_tasks), return_exceptions=True)

    def query_memories(
        self,
        *,
        user_id: str,
        keyword: str | None = None,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        """Retrieves previously consolidated memories for a user."""
        with self._connect() as conn:
            if keyword:
                rows = conn.execute(
                    """
                    SELECT id, user_id, session_id, category, summary, metadata_json, created_at
                    FROM consolidated_memories
                    WHERE user_id = ? AND lower(summary) LIKE ?
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (user_id, f"%{keyword.lower()}%", limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT id, user_id, session_id, category, summary, metadata_json, created_at
                    FROM consolidated_memories
                    WHERE user_id = ?
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (user_id, limit),
                ).fetchall()

        return [
            {
                "id": row["id"],
                "user_id": row["user_id"],
                "session_id": row["session_id"],
                "category": row["category"],
                "summary": row["summary"],
                "metadata": json.loads(row["metadata_json"]),
                "created_at": row["created_at"],
            }
            for row in rows
        ]
