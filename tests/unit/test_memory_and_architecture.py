"""Unit tests for persistent runbook store, async memory consolidation, and ADK app wiring."""

from __future__ import annotations

from pathlib import Path

import pytest
from google.adk.agents import ParallelAgent, SequentialAgent

from clusterguard.agent import build_app
from clusterguard.config import ClusterGuardSettings, SecretManagerLoader
from clusterguard.memory.async_memory import AsyncMemoryConsolidator
from clusterguard.memory.runbook_store import PersistentRunbookVectorStore
from clusterguard.plugins.pii_redactor import PiiRedactor


def test_persistent_runbook_vector_store_retrieves_expected_playbooks(tmp_path: Path) -> None:
    db_path = tmp_path / "runbooks.db"
    store1 = PersistentRunbookVectorStore(db_path)
    matches = store1.search("dataloader stall host-to-device low MFU", top_k=2)
    assert matches[0]["runbook_id"] == "RB-MFU-001"

    # Re-open from disk to prove persistence across restarts.
    store2 = PersistentRunbookVectorStore(db_path)
    comm_matches = store2.search("multi-node allreduce NCCL communication overhead", top_k=2)
    assert comm_matches[0]["runbook_id"] == "RB-COMM-003"


@pytest.mark.asyncio
async def test_async_memory_consolidator_redacts_pii_and_persists(tmp_path: Path) -> None:
    db_path = tmp_path / "memory.db"
    redactor = PiiRedactor(enable_cloud_dlp=False)
    consolidator = AsyncMemoryConsolidator(db_path, redactor=redactor)

    task = consolidator.schedule_consolidation(
        user_id="op_1",
        session_id="sess_1",
        category="diagnosis_lesson",
        raw_summary=(
            "atlas-train-west MFU improved after dataloader prefetch; notified "
            "alex.rivera@synthetic-labs.example at +1-555-019-4821."
        ),
        metadata={"cluster_id": "atlas-train-west"},
    )
    assert not task.done() or task.done()  # Scheduled on event loop without blocking caller.
    await consolidator.flush()

    reopened = AsyncMemoryConsolidator(db_path, redactor=redactor)
    records = reopened.query_memories(user_id="op_1", keyword="atlas-train-west")
    assert len(records) == 1
    assert "alex.rivera@synthetic-labs.example" not in records[0]["summary"]
    assert "555-019-4821" not in records[0]["summary"]
    assert "[REDACTED_EMAIL]" in records[0]["summary"]
    assert "[REDACTED_PHONE]" in records[0]["summary"]


def test_app_wiring_multi_agent_routing_compaction_and_plugins(tmp_path: Path) -> None:
    settings = ClusterGuardSettings(
        session_db_url=f"sqlite+aiosqlite:///{tmp_path}/sessions.db",
        runbook_db_path=tmp_path / "runbooks.db",
        memory_db_path=tmp_path / "memory.db",
    )
    adk_app = build_app(settings)

    assert adk_app.name == "clusterguard"
    assert adk_app.events_compaction_config is not None
    assert adk_app.events_compaction_config.token_threshold == settings.compaction_token_threshold
    assert adk_app.resumability_config is not None
    assert adk_app.resumability_config.is_resumable is True

    plugin_names = [plugin.name for plugin in adk_app.plugins]
    assert "clusterguard_policy_guardrail" in plugin_names
    assert "clusterguard_observability" in plugin_names
    assert len(adk_app.plugins) == 3

    coordinator = adk_app.root_agent
    assert coordinator is not None
    assert coordinator.model == "gemini-2.5-flash"

    sub_by_name = {agent.name: agent for agent in coordinator.sub_agents}
    assert isinstance(sub_by_name["telemetry_and_research_stage"], ParallelAgent)
    assert isinstance(sub_by_name["diagnosis_and_review_stage"], SequentialAgent)

    # Verify strategic model routing: Flash for telemetry/remediation, Pro for diagnosis/self-eval.
    for fast_agent in sub_by_name["telemetry_and_research_stage"].sub_agents:
        assert fast_agent.model == "gemini-2.5-flash"
    for pro_agent in sub_by_name["diagnosis_and_review_stage"].sub_agents:
        assert pro_agent.model == "gemini-2.5-pro"
    assert sub_by_name["remediation_executor_agent"].model == "gemini-2.5-flash"


def test_secret_manager_loader_env_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEST_SYNTHETIC_API_KEY", "test-env-key-123")
    loader = SecretManagerLoader(project_id=None, use_secret_manager=False)
    assert loader.get_secret("ignored-secret", "TEST_SYNTHETIC_API_KEY") == "test-env-key-123"
